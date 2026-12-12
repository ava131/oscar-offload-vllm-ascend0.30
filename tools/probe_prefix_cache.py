"""Archive #26/#37-49/#126/#127/#128/#142/#148/#157: real APC storage gate.

D.4: exercises the real bounded snapshot writer and fused INT2 reader, never a
serving full-history restore. This is a synthetic physical-page contract, not
a service/cache-hit-rate or performance benchmark. Native allocator admission
is covered separately by test_prefix_caching; no allocator semantics change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import traceback

from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout
from oscar_ascend.ops.cv_dispatch import select_cv_op
from .phase import atomic_json
from .probe_current_only import selected_writer, target_probe_geometry
from .probe_native_current_fia import qwen27b_geometry
from . import probe_history_reuse as reuse

ROOT = Path(__file__).resolve().parents[1]
SCOPE = "synthetic_page_owned_prefix_writer_reader_graph"
BLOCKS, GQA_RATIO, DIM, QUERIES = 7, 6, 256, 8
STATES = ("shared_prefix_forks", "partial_hit_changed_graph", "released_tail_reuse")
SOURCE_PATHS = (
    "oscar_ascend/lifecycle.py", "oscar_ascend/layout.py",
    "oscar_ascend/ops/cv_dispatch.py", "csrc/kernels/rotate_clip_store_striped.cpp",
    "csrc/kernels/rotate_vector_init.cpp", "csrc/kernels/attention_tasks.cpp",
    "csrc/kernels/attention_cv_mdl_decode.cpp", "csrc/kernels/merge_lse.cpp",
    "csrc/kernels/attention_cv_bf16_decode.cpp", "csrc/include/oscar_bf16_decode_launch.h",
    "tools/bf16_reference.py", "tools/bf16_runtime_oracle.py", "configs/acceptance_bf16.json",
    "tools/aligned_reference.py", "tools/aligned_runtime_oracle.py", "configs/acceptance_aligned_bf16.json",
    "csrc/kernels/attention_cv_aligned_decode.cpp", "csrc/kernels/attention_aligned_unpack.h",
    "csrc/kernels/store_aligned_int2.cpp", "csrc/include/oscar_aligned_decode_launch.h",
    "csrc/include/oscar_aligned_store_launch.h", "tools/probe_prefix_cache.py",
    "tools/official_reference.py", "tools/official_runtime_oracle.py", "configs/acceptance_official_bf16.json",
    "csrc/kernels/attention_official_tasks.cpp", "csrc/kernels/attention_cv_official_decode.cpp",
    "oscar_ascend/integration/official_math.py", "oscar_ascend/integration/aligned_math.py",
)


def source_binding(root=ROOT):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in SOURCE_PATHS}


def fixture_layout(*, aligned=False, kv_heads=1):
    # Scale the synthetic GDN/physical page by the number of local KV heads
    # so the two forks retain the same 2304-token block and 128-token view.
    slot = SlotLayout(DIM, num_kv_heads=kv_heads, metadata_bytes=4 if aligned else 2)
    return SnapshotLayout(HybridPageLayout(slot, 30720 * kv_heads, 393216 * kv_heads, 768,
                          native_page_size_bytes=817152 * kv_heads), 64, 256, 3)


def selected_reader(config):
    if config.get("enable_prefix_caching") is not True:
        raise ValueError("prefix gate requires explicit prefix caching enabled")
    if config.get("experimental_request_windows", False):
        raise ValueError("prefix gate requires physical-page snapshots")
    if not config.get("experimental_striped_cache", False):
        raise ValueError("prefix gate requires the candidate striped writer/reader")
    heads, kv_heads, _ = qwen27b_geometry(config.get("tensor_parallel_size", 4))
    selected = select_cv_op(16, heads, kv_heads, QUERIES, 4,
        fast_unpack=config.get("experimental_fast_unpack", False),
        mixed_cv=config.get("experimental_mixed_cv", False), striped_cache=True,
        decode_bundle=config.get("experimental_decode_bundle", False),
        c4_member_pipeline=config.get("experimental_c4_member_pipeline", False),
        mdl_decode=config.get("experimental_mdl_decode", False),
        bf16_attention=config.get("experimental_bf16_attention", False))
    if config.get("experimental_official_math",False):
        from oscar_ascend.ops.cv_dispatch import OFFICIAL_CV_MAP
        return OFFICIAL_CV_MAP[selected]
    if config.get("experimental_aligned_math",False):
        from oscar_ascend.ops.cv_dispatch import ALIGNED_CV_MAP
        return ALIGNED_CV_MAP[selected]
    return selected


def make_inputs(torch, logical, pages, seed, *, gqa_ratio=GQA_RATIO):
    """Independent logical K/V and fixed-size native virtual128 metadata."""
    generator = torch.Generator().manual_seed(seed)
    contexts = tuple(k.shape[0] for k, _ in logical)
    if len(logical) != 2 or any(c < 320 or c + 4 > 3 * 2304 for c in contexts):
        raise ValueError("APC fixture needs two bounded positive-context forks")
    kv_heads = logical[0][0].shape[1]
    q = torch.randn((QUERIES, gqa_ratio * kv_heads, DIM), generator=generator).to(torch.bfloat16)
    key = torch.randn((QUERIES, kv_heads, DIM), generator=generator).to(torch.bfloat16)
    value = torch.randn((QUERIES, kv_heads, DIM), generator=generator).to(torch.bfloat16)
    table = torch.full((2, 54), -1, dtype=torch.int32)
    slots = torch.empty(QUERIES, dtype=torch.int64)
    for r, (context, mapping) in enumerate(zip(contexts, pages)):
        if len(mapping) * 2304 < context + 4 or len(set(mapping)) != len(mapping):
            raise ValueError("invalid physical page chain")
        for p, physical in enumerate(mapping):
            table[r, p * 18:(p + 1) * 18] = torch.arange(physical * 18, (physical + 1) * 18)
        for i in range(4):
            position = context + i
            slots[r * 4 + i] = mapping[position // 2304] * 2304 + position % 2304
    return {"q": q, "key": key, "value": value, "table": table, "slots": slots,
            "starts": torch.tensor([0, 4, 8], dtype=torch.int32),
            "lens": torch.tensor([c + 4 for c in contexts], dtype=torch.int32)}


def oracle(torch, logical, inputs, *, bf16=False, aligned=False, official=False, k_clip=.96, v_clip=.92,
           dequant_mode=1):
    from oscar_ascend.ops.reference import attention, encode_kv, decode_kv
    outputs, lses = [], []
    for r, (key, value) in enumerate(logical):
        context = key.shape[0]
        # Identity rotation isolates physical caching from rotation accuracy;
        # the MDL gate separately exercises the production Hadamard rotation.
        if official:
            from .official_reference import pack_kv, unpack_kv
            restored_k, restored_v = unpack_kv(pack_kv(key, value, k_clip, v_clip), DIM, dequant_mode)
        elif aligned:
            from .aligned_reference import pack_kv, unpack_kv
            restored_k, restored_v = unpack_kv(pack_kv(key, value, k_clip, v_clip), DIM, dequant_mode)
        else:
            restored_k, restored_v = decode_kv(encode_kv(key.float(), value.float()), DIM)
        if bf16:
            if official:
                from .official_runtime_oracle import request_samples
            elif aligned:
                from .aligned_runtime_oracle import request_samples
            else:
                from .bf16_runtime_oracle import request_samples
            query=inputs['q'][r*4:r*4+4]
            result=request_samples(query,query.float(),inputs['key'][r*4:r*4+4],inputs['value'][r*4:r*4+4],
                context,torch.eye(DIM),lambda p:(restored_k[p],restored_v[p]),
                lambda p:(key[p],value[p]),range(4),native_current=False,
                **({'dequant_mode':dequant_mode} if aligned else {}),
                **({'cached_quant_end':max(min(64,context),context+1-256)} if official else {}))
            outputs.extend(result[i][0] for i in range(4));lses.extend(result[i][1] for i in range(4));continue
        for i in range(4):
            cut = min(context, max(64, context + i + 1 - 256))
            k, v = key.float().clone(), value.float().clone()
            k[64:cut], v[64:cut] = restored_k[64:cut], restored_v[64:cut]
            index = r * 4 + i
            k = torch.cat((k, inputs["key"][r * 4:index + 1].float()))
            v = torch.cat((v, inputs["value"][r * 4:index + 1].float()))
            result = attention(inputs["q"][index:index + 1], k, v,
                               scale=DIM ** -0.5, causal=False)
            outputs.append(result.output[0]); lses.append(result.lse[0])
    return torch.stack(outputs), torch.stack(lses)


def page_bytes(torch, raw, layout, page):
    intervals = (layout.page.packed_interval(BLOCKS, page), layout.interval(BLOCKS, page))
    return torch.cat([raw[a:b] for a, b in intervals]).clone()


def _store(torch, ops, state, key, value, slots, positions):
    status = torch.empty(key.shape[:2], dtype=torch.int32, device=key.device)
    _launch_store(ops, state, key, value, slots, positions, status)
    torch.npu.synchronize()
    if bool(status.cpu().ne(0).any()):
        raise RuntimeError("APC real prefix writer reported nonzero status")


def _launch_store(ops, state, key, value, slots, positions, status):
    layout = state['layout']
    if state.get('aligned_math', False):
        # This page-isolation fixture deliberately uses identity rotations;
        # the new core gate checks nontrivial BF16 rotations separately.
        flags = state['writer_flags']
        extras = (flags, None) if flags else ()
        getattr(ops, state['writer'])(key, value, key, value, slots, positions,
            state['raw'], state['wk'], state['wv'], state['tags'], status,
            layout.page.block_size, BLOCKS, BLOCKS * layout.page.conv_bytes,
            layout.page.ssm_bytes, layout.sink_tokens, layout.ring_tokens,
            state['k_clip'], state['v_clip'], *extras)
    else:
        ops.rotate_clip_store_striped_out(key, value, state['rotation'], state['rotation'],
            slots, positions, state['raw'], state['wk'], state['wv'], state['tags'], status,
            layout.page.block_size, BLOCKS, BLOCKS * layout.page.conv_bytes,
            layout.page.ssm_bytes, layout.sink_tokens, layout.ring_tokens, 0., 0., False)


def seed_page_chain(torch, ops, state, logical, pages):
    key, value = logical
    positions = torch.arange(key.shape[0], dtype=torch.int64)
    mapping = torch.tensor(pages, dtype=torch.int64)
    slots = mapping[positions // 2304] * 2304 + positions % 2304
    _store(torch, ops, state, key.to(state["raw"].device), value.to(state["raw"].device),
           slots.to(state["raw"].device), positions.to(state["raw"].device))


def allocate(torch, device, cores, *, bf16=False, aligned=False, official=False, k_clip=.96, v_clip=.92,
             dequant_mode=1, kv_heads=1, gqa_ratio=GQA_RATIO, config=None):
    from oscar_ascend.attention_options import writer_flags
    writer_config = config if config is not None else {"experimental_aligned_math": aligned,
                                                       "experimental_official_math": official}
    layout = fixture_layout(aligned=aligned, kv_heads=kv_heads)
    raw = torch.full((BLOCKS * layout.page.page_size_bytes,), 0x55, dtype=torch.uint8, device=device)
    wk, wv, tags = layout.views(raw, BLOCKS); tags.fill_(-1)
    n, h, d = QUERIES, gqa_ratio * kv_heads, DIM
    return {"layout": layout, "raw": raw, "wk": wk, "wv": wv, "tags": tags,
        "rotation": torch.eye(d, dtype=torch.float32, device=device),
        "rotation_bf16": torch.eye(d, dtype=torch.bfloat16, device=device) if bf16 else None,
        "bf16_attention":bf16,
        "aligned_math":aligned, "official_math":official, "k_clip":k_clip, "v_clip":v_clip,
        "writer": selected_writer(writer_config), "writer_flags": writer_flags(writer_config) if official else 0,
        "dequant_mode":dequant_mode,
        "tasks": torch.empty((n * kv_heads * 3, 16), dtype=torch.int64, device=device),
        "positions": torch.empty(n, dtype=torch.int64, device=device),
        "qr": torch.empty((n, h, d), dtype=torch.bfloat16 if aligned else torch.float32, device=device),
        "rotate_status": torch.empty((n, h), dtype=torch.int32, device=device),
        "partial": torch.empty((n, h, 3, d), dtype=torch.float32, device=device),
        "lse": torch.empty((n, h, 3), dtype=torch.float32, device=device),
        "status": torch.empty((n * kv_heads * 3, 2), dtype=torch.int32, device=device),
        "workspace": torch.empty(cores * 1146880, dtype=torch.uint8, device=device),
        "output": torch.empty((n * h, d), dtype=torch.float32, device=device),
        "output_lse": torch.empty(n * h, dtype=torch.float32, device=device),
        "merge_status": torch.empty(n * h, dtype=torch.int32, device=device),
        "bf16": torch.empty((n, h, d), dtype=torch.bfloat16, device=device),
        **({"rotated_bf16":torch.empty((n,h,d),dtype=torch.bfloat16,device=device),
            "inverse_bf16":torch.empty((n,h,d),dtype=torch.bfloat16,device=device),
            "final_lse":torch.empty((n,h),dtype=torch.float32,device=device),
            "final_status":torch.empty((n,h),dtype=torch.int32,device=device)} if official else {}),
        "store_status": torch.empty((n, kv_heads), dtype=torch.int32, device=device)}


def execute(ops, state, inputs, reader, rotate, cores):
    layout = state["layout"]
    heads, kv_heads = inputs['q'].shape[1], inputs['key'].shape[1]
    prepare=(ops.prepare_official_attention_tasks_out if state.get("official_math",False) else ops.prepare_attention_tasks_out)
    prepare(inputs["starts"], inputs["lens"], inputs["slots"],
        state["tasks"], state["positions"], heads, kv_heads, 64, 256, 1)
    if state.get('aligned_math', False):
        ops.copy_validate_bf16_query_out(inputs['q'], inputs['slots'], state['qr'], state['rotate_status'], cores)
    else:
        getattr(ops, rotate)(inputs["q"], state["rotation"], state["qr"], state["rotate_status"],
                             False, inputs["slots"])
    getattr(ops, reader)(inputs["q"], state["qr"], inputs["key"], inputs["value"],
        state["rotation_bf16"] if state.get("bf16_attention",False) else state["rotation"], state["raw"], inputs["table"], state["wk"], state["wv"], state["tags"],
        state["tasks"], state["partial"], state["lse"], state["status"], state["workspace"],
        layout.page.block_size, BLOCKS, BLOCKS * layout.page.conv_bytes, layout.page.ssm_bytes,
        64, 256, 3, 1, DIM ** -0.5,
        *([state['dequant_mode'], cores] if state.get('aligned_math',False) else [cores]))
    ops.merge_lse_out(state["partial"].view(QUERIES * heads, 3, DIM),
        state["lse"].view(QUERIES * heads, 3), state["output"], state["output_lse"], state["merge_status"])
    if state.get("official_math",False):
        import torch
        state["rotated_bf16"].copy_(state["output"].view(QUERIES,heads,DIM))
        torch.matmul(state["rotated_bf16"],state["rotation_bf16"].T,out=state["inverse_bf16"])
        ops.copy_validate_current_out(state["inverse_bf16"],state["output_lse"].view(QUERIES,heads,1),
            state["bf16"],state["final_lse"],state["final_status"])
    else:
        state["bf16"].copy_(state["output"].view(QUERIES, heads, DIM))
    # Same read-before-write sequence as integration.impl.forward.
    _launch_store(ops, state, inputs['key'], inputs['value'], inputs['slots'], state['positions'], state['store_status'])


def check_state(torch, state, inputs, logical, immutable, tolerance):
    torch.npu.synchronize()
    heads = inputs["q"].shape[1]
    for name in ("status", "rotate_status", "merge_status", "store_status", *( ("final_status",) if state.get("official_math",False) else () )):
        if bool(state[name].cpu().ne(0).any()):
            raise RuntimeError("APC forward status failed: " + name)
    expected, expected_lse = oracle(torch, logical, inputs,bf16=state.get('bf16_attention',False),
        aligned=state.get('aligned_math',False),official=state.get('official_math',False),
        k_clip=state['k_clip'],v_clip=state['v_clip'],dequant_mode=state['dequant_mode'])
    torch.testing.assert_close(state["output"].view(QUERIES, heads, DIM).cpu(), expected, **tolerance)
    torch.testing.assert_close(state["bf16"].float().cpu(), expected, **tolerance)
    torch.testing.assert_close(state["output_lse"].view(QUERIES, heads).cpu(), expected_lse, **tolerance)
    for page, before in immutable.items():
        if not torch.equal(page_bytes(torch, state["raw"], state["layout"], page), before):
            raise RuntimeError("APC suffix modified shared immutable page " + str(page))
    tasks = state["tasks"].cpu()
    counts = {str(i): int(((tasks[:, 7] == i) & (tasks[:, 1] > 0) & (tasks[:, 4] > tasks[:, 3])).sum()) for i in range(3)}
    if any(v <= 0 for v in counts.values()):
        raise RuntimeError("APC gate omitted a live history/window/current source")
    return {"status": "passed", "oracle_queries": QUERIES, "source_leaders": counts,
            "shared_pages_unchanged": True,
            "input_sha256": reuse._fingerprint(inputs), "tasks_sha256": reuse._fingerprint({"tasks": tasks})}


def run_device(torch, ops, config, cores, tolerance):
    device = torch.device("npu:0")
    from .probe_current_only import CountedOps
    ops=CountedOps(ops)
    heads, kv_heads, _ = qwen27b_geometry(config.get("tensor_parallel_size", 4))
    ratio = heads // kv_heads
    reader = selected_reader(config)
    rotate = "rotate_vector_init_out" if config.get("experimental_quantization_bundle", False) else "rotate_out"
    bf16=config.get('experimental_bf16_attention',False)
    aligned=config.get('experimental_aligned_math',False)
    official=config.get('experimental_official_math',False)
    from oscar_ascend.integration.aligned_math import dequant_mode
    mode = dequant_mode(SimpleNamespace(attn_state=SimpleNamespace(name='SpecDecoding')), config) if aligned else 1
    if bf16 and reader!=('attention_cv_official_decode_out' if official else 'attention_cv_aligned_decode_out' if aligned else 'attention_cv_bf16_decode_out'):
        raise RuntimeError('APC BF16 config did not select the matching versioned reader')
    state = allocate(torch, device, cores,bf16=bf16,aligned=aligned,official=official,
        k_clip=config.get('k_clip_ratio',.96),v_clip=config.get('v_clip_ratio',.92),
        dequant_mode=mode, kv_heads=kv_heads, gqa_ratio=ratio, config=config)
    generator = torch.Generator().manual_seed(137081)
    shared = tuple(torch.randn((4608, kv_heads, DIM), generator=generator).to(torch.bfloat16) for _ in range(2))
    seed_page_chain(torch, ops, state, shared, (3, 1))
    immutable = {p: page_bytes(torch, state["raw"], state["layout"], p) for p in (3, 1)}
    logical = (shared, shared)
    cpu = make_inputs(torch, logical, ((3, 1, 5), (3, 1, 2)), 81923, gqa_ratio=ratio)
    inputs = {k: v.to(device) for k, v in cpu.items()}
    execute(ops, state, inputs, reader, rotate, cores)
    first = check_state(torch, state, cpu, logical, immutable, tolerance)
    # Exact suffix bytes independently prove both real stores hit private rows.
    for request, page in enumerate((5, 2)):
        for i in range(4):
            row = 64 + i
            for name, source in (("wk", "key"), ("wv", "value")):
                if not torch.equal(state[name][page, row].cpu().view(torch.int16), cpu[source][request * 4 + i].view(torch.int16)):
                    raise RuntimeError("APC fork suffix bytes differ from original BF16")
    protected_tail = page_bytes(torch, state["raw"], state["layout"], 2)
    first.update(case=STATES[0], contexts=[4608, 4608], suffix_isolation=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        execute(ops, state, inputs, reader, rotate, cores)
    addresses = {k: v.data_ptr() for k, v in inputs.items()}
    logical = (shared, tuple(v[:2304] for v in shared))
    cpu = make_inputs(torch, logical, ((3, 1, 5), (3, 4)), 81924, gqa_ratio=ratio)
    for k, v in cpu.items(): inputs[k].copy_(v)
    graph.replay()
    second = check_state(torch, state, cpu, logical, immutable, tolerance)
    captured = state["bf16"].clone()
    execute(ops, state, inputs, reader, rotate, cores)
    check_state(torch, state, cpu, logical, immutable, tolerance)
    if not torch.equal(captured.view(torch.int16), state["bf16"].view(torch.int16)):
        raise RuntimeError("APC changed-metadata graph differs from eager")
    if not torch.equal(protected_tail, page_bytes(torch, state["raw"], state["layout"], 2)):
        raise RuntimeError("APC changed fork wrote the detached private suffix")
    second.update(case=STATES[1], contexts=[4608, 2304], suffix_isolation=True)
    # Simulate native free/reallocation of private page5 after previous work
    # completed. The pinned native allocator itself is exercised in host tests.
    replacement = tuple(torch.randn((512, kv_heads, DIM), generator=generator).to(torch.bfloat16) for _ in range(2))
    seed_page_chain(torch, ops, state, replacement, (5,))
    logical = (replacement, tuple(v[:2304] for v in shared))
    cpu = make_inputs(torch, logical, ((5,), (3, 4)), 81925, gqa_ratio=ratio)
    for k, v in cpu.items(): inputs[k].copy_(v)
    graph.replay()
    third = check_state(torch, state, cpu, logical, immutable, tolerance)
    third.update(case=STATES[2], contexts=[512, 2304], suffix_isolation=True)
    if addresses != {k: v.data_ptr() for k, v in inputs.items()}:
        raise RuntimeError("APC graph changed input addresses")
    return {"reader": reader, "writer": state["writer"], "cases": [first, second, third],
            "real_operator_calls":dict(ops.calls),
            "graph_capture": "passed", "graph_replay": "passed", "graph_same_addresses": True,
            "graph_eager_bitwise": "passed", "device_completion": "passed", "precision": "passed"}


def validate_evidence(report):
    wanted = {"status": "passed", "scope": SCOPE, "prefix_caching": True,
              "device_completion": "passed", "precision": "passed", "graph_capture": "passed",
              "graph_replay": "passed", "graph_same_addresses": True, "graph_eager_bitwise": "passed",
              "writer": selected_writer(report), "rotation_scope": "identity_storage_contract"}
    bad = [k for k, v in wanted.items() if not isinstance(report, dict) or report.get(k) != v]
    if report.get("official_math",False):
        from .probe_current_only import validate_aligned_calls
        try:validate_aligned_calls(report.get("real_operator_calls"),report)
        except RuntimeError:bad.append("official_operator_witnesses")
        if report.get("reader")!="attention_cv_official_decode_out" or report.get("real_operator_calls",{}).get("attention_cv_official_decode_out",0)<1:
            bad.append("official_reader")
    cases = report.get("cases", []) if isinstance(report, dict) else []
    if not isinstance(cases, list) or len(cases) != len(STATES): return bad + ["cases"]
    for name, row, contexts in zip(STATES, cases, ([4608, 4608], [4608, 2304], [512, 2304])):
        if not isinstance(row, dict) or any(row.get(k) != v for k, v in {
            "case": name, "contexts": contexts, "status": "passed", "oracle_queries": QUERIES,
            "shared_pages_unchanged": True, "suffix_isolation": True}.items()):
            bad.append(name + ".contract"); continue
        counts = row.get("source_leaders", {})
        if set(counts) != {"0", "1", "2"} or any(type(v) is not int or v <= 0 for v in counts.values()):
            bad.append(name + ".sources")
    if len({c.get("input_sha256") for c in cases if isinstance(c, dict)}) != len(STATES):
        bad.append("changed_inputs")
    if len({c.get("tasks_sha256") for c in cases if isinstance(c, dict)}) != len(STATES):
        bad.append("changed_metadata")
    return bad


def probe(config_path, acceptance_path):
    config = json.loads(config_path.read_text()); selected_reader(config)
    from .probe_current_only import aligned_source_snapshot
    bindings=aligned_source_snapshot(config)
    if config.get('experimental_bf16_attention',False):
        if config.get('experimental_official_math',False):
            from .official_reference import load_acceptance
        elif config.get('experimental_aligned_math',False):
            from .aligned_reference import load_acceptance
        else:
            from .bf16_reference import load_acceptance
        load_acceptance()
    acceptance = json.loads(acceptance_path.read_text())
    if acceptance.get("frozen_before_measurement") is not True or acceptance["fused_attention"] != {"atol": .005, "rtol": .005}:
        raise RuntimeError("APC frozen precision contract changed")
    reuse._active_device(config)
    import torch
    import torch_npu  # noqa: F401
    if not torch.npu.is_available(): raise RuntimeError("prefix gate requires real NPU; no CPU substitution")
    torch.npu.set_device(0); torch.set_num_threads(min(4, torch.get_num_threads()))
    from .build_ops import normalize_soc
    query_heads, kv_heads, dim = target_probe_geometry(config)
    if normalize_soc(torch.npu.get_device_name(0)) != config["soc_version"]: raise RuntimeError("APC target SoC differs")
    from oscar_ascend.ops.loader import validate_build_artifacts, require_capabilities
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    rotate = "rotate_vector_init_out" if config.get("experimental_quantization_bundle", False) else "rotate_out"
    aligned=config.get('experimental_aligned_math',False)
    from .probe_current_only import selected_prepare
    require_capabilities({selected_reader(config), selected_prepare(config), "merge_lse_out"} |
        ({"copy_validate_current_out"} if config.get("experimental_official_math",False) else set()) |
        ({'copy_validate_bf16_query_out',selected_writer(config)} if aligned else {rotate,'rotate_clip_store_striped_out'}))
    report = {"status": "passed", "scope": SCOPE, "prefix_caching": True,
        "rotation_scope": "identity_storage_contract", "native_allocator": "host_contract_only",
        "model_quality": "not_established", "service_performance": "not_established",
        "head_geometry": {"query": query_heads, "kv": kv_heads, "dim": dim},
        "fixture_geometry": {"full_block": 2304, "mamba_block": 768, "virtual_block": 128},
        "source_binding": source_binding(), "artifact_signature": manifest["signature"],
        "artifact_sha256": manifest["sha256"],
        **run_device(torch, torch.ops.oscar_ascend_ops, config, reuse._core_count(torch, config), acceptance["fused_attention"])}
    if config.get('experimental_bf16_attention',False):
        from .probe_current_only import precision_fields,bind_aligned_evidence
        report.update(precision_fields(config))
        bind_aligned_evidence(report,config,bindings)
    bad = validate_evidence(report)
    if bad: report.update(status="failed", evidence_mismatches=bad)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, default=ROOT / "configs/acceptance.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try: report = probe(args.config, args.acceptance)
    except Exception as error:
        traceback.print_exc(); report = {"status": "failed", "first_error": str(error)}
    atomic_json(args.output, report)
    print("[oscar] PERF_PREFIX_CACHE " + json.dumps({"status": report["status"],
        "device_completion": report.get("device_completion", "not_established"),
        "graph_replay": report.get("graph_replay", "not_established"), "report": str(args.output)}), flush=True)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__": raise SystemExit(main())
