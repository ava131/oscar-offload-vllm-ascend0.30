"""Exercise pinned v0.30 worker and scheduler code without an Ascend device."""
from collections import defaultdict, namedtuple
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from math import prod
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from oscar_ascend.cli_bootstrap import parse_oscar_config
from oscar_ascend.integration.cache_release import init_release_zero_meta, zero_release_cache_blocks
from oscar_ascend.integration.metadata import OscarMetadata
from oscar_ascend.integration.mixed_attention import (
    RouteEntries, compact, dispatch, masked_decode, route,
)
from oscar_ascend.integration.mixed_length import (
    Geometry, install_scheduler, install_table, native_views, native_segments, pin_request,
)
from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout
from oscar_ascend.offload.plans import PayloadPlan, expected_keys, prefix_plan, snapshot_key
from test_runtime_native import definitions, load_our_module
from test_offload_release_scheduler import connector_module

V = "references/vllm-v0.30.0/vllm/v1/"
A = "references/vllm-ascend-v0.30.0/vllm_ascend/"


def request(length, rid="r"):
    req = NS(num_prompt_tokens=length, request_id=rid, cache_salt="tenant",
             block_hashes=[bytes([i]) for i in range(64)])
    pin_request(req)
    return req


def test_threshold_pinned_before_hash_and_after_generation():
    assert parse_oscar_config(None)["mixed_length_threshold"] == 16384
    assert parse_oscar_config(None)["mixed_length"]
    assert not parse_oscar_config({"mixed_length": False})["mixed_length"]
    short, edge, long = request(16383), request(16384), request(16385)
    assert short._oscar_native and not edge._oscar_native and not long._oscar_native
    assert short.cache_salt != edge.cache_salt == long.cache_salt
    salt = short.cache_salt
    short.num_prompt_tokens = 40000
    pin_request(short)
    assert short._oscar_native and short.cache_salt == salt and salt.endswith("tenant")
    batch = NS(req_ids=["a", "b"])
    provider = NS(mixed_batch=batch, mixed_routes={"a": True, "b": False})
    assert route(provider, NS(num_reqs=3)) == ("mixed", (True, False))
    batch.req_ids.reverse()
    assert route(provider, NS(num_reqs=2)) == ("mixed", (False, True))


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "disable", "null", "16K"])
def test_invalid_mixed_threshold(value):
    from oscar_ascend.runtime import AscendRuntimeProvider
    config = {"mixed_length": True, "mixed_length_threshold": value}
    for load in (parse_oscar_config, AscendRuntimeProvider):
        with pytest.raises(ValueError, match="mixed_length_threshold"):
            load(config)


def test_threshold_json_file(tmp_path):
    path = tmp_path / "serve.json"
    path.write_text('{"mixed_length_threshold": 65536}')
    assert parse_oscar_config(str(path))["mixed_length_threshold"] == 65536
    path.write_text('{"mixed_length_threshold": null}')
    assert not parse_oscar_config(str(path))["mixed_length"]


@pytest.mark.parametrize("config, expected", [
    ({}, None),  # Old raw target files did not enable routing.
    ({"mixed_length_threshold": 12345}, 12345),
    ({"mixed_length": True}, 16384),
    ({"mixed_length": True, "mixed_length_threshold": None}, None),
    ({"mixed_length": False, "mixed_length_threshold": 32768}, None),
])
def test_direct_target_scheduler_and_worker_agree(tmp_path, monkeypatch, config, expected):
    import json
    from oscar_ascend import plugin
    from oscar_ascend.runtime import AscendRuntimeProvider
    path = tmp_path / "target.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("OSCAR_TARGET_CONFIG", str(path))
    target = plugin._read_target_config()
    provider = AscendRuntimeProvider()
    assert target["mixed_length"] == provider.mixed_length == (expected is not None)
    assert target["mixed_length_threshold"] == provider.mixed_length_threshold == expected


def layer(tp, n=4):
    h = max(1, 4 // tp)
    conv, s = 122880 // tp, 1572864 // tp
    size = s // (512 * h)
    p = 2*s if tp == 8 else s
    layout = HybridPageLayout(SlotLayout(256, 256, h, 4), conv, s, size,
                              native_page_size_bytes=conv+s+p)
    spec = NS(layout=layout, head_size=256, head_size_v=256, num_kv_heads=h,
              block_size=layout.block_size)
    raw = torch.full((layout.page_size_bytes * n,), 23, dtype=torch.uint8)
    snaps = SnapshotLayout(layout, 64, 256, 3)
    wk, wv, tags = snaps.views(raw, n)
    state = NS(spec=spec, num_blocks=n, raw=raw, window_key=wk, window_value=wv, window_tags=tags)
    state.native_kv = native_views(state)
    return state


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_page_aliases_recycling_and_actual_ascend_slot_mapping(monkeypatch, tp):
    state = layer(tp)
    geo = Geometry.from_spec(state.spec)
    layout = state.spec.layout
    assert geo.tokens == (384 if tp == 8 else 768)
    assert layout.block_size == 3 * geo.tokens
    table_api = definitions(A + "worker/block_table.py", "mixed_table", {"BlockTable"},
        dict(torch=torch, np=np, get_dcp_group=lambda: NS(world_size=1, rank_in_group=0),
             is_circular_kv_cache_spec=lambda _: False), monkeypatch)

    def buffer(self, *shape, dtype):
        data = torch.zeros(shape, dtype=dtype)
        return NS(np=data.numpy(), gpu=data, cpu=data, copy_to_gpu=lambda _: None)
    monkeypatch.setattr(table_api.BlockTable, "_make_buffer", buffer)
    table = table_api.BlockTable(layout.block_size, 2, 2, 8, False, torch.device("cpu"), [128])
    batch = NS(_req_ids=["short", "long"])
    install_table(table, batch, {"short": True, "long": False}, geo)
    table.add_row([3], 0)
    table.append_row([1], 0)
    table.add_row([2], 1)
    pos = np.array([0, geo.tokens-1, geo.tokens, layout.block_size-1])
    table.compute_slot_mapping_draft(np.array([0, 0, 0, 1]), pos)
    assert table.slot_mapping.np[:4].tolist() == [
        3*geo.stride*128, 3*geo.stride*128+geo.tokens-1, geo.stride*128, 3*layout.block_size-1]
    for bnsd in (True, False):
        for stream, kv in enumerate(native_views(state, bnsd)):
            assert kv.is_contiguous()
            for page in (3, 1):
                view = kv[page*geo.stride:page*geo.stride+geo.tokens//128]
                assert native_segments(state, page)[stream] == (view.data_ptr(), view.nbytes)
                view.fill_(stream+1)
    runner = NS(kv_cache_config=NS(num_blocks=4), runner_only_attn_layers=set())
    init_release_zero_meta(runner, lambda r: None, {"f": state})
    zero_release_cache_blocks(runner, [1, 1], lambda r, ids: None)
    assert (state.window_tags[1] == -1).all()
    assert (state.window_key[1] == 0).all()
    assert (state.raw[:4*layout.conv_bytes] == 23).all()
    for page in (0, 2):
        a, b = layout.ssm_interval(4, page)
        assert (state.raw[a:b] == 23).all()
        assert (state.window_key[page].view(torch.uint8) == 23).all()
    for stream, kv in enumerate(state.native_kv):
        assert (kv[3*geo.stride:] == stream + 1).all()


def test_scoped_manager_real_vllm_allocation(monkeypatch):
    size = lambda dtype: torch.empty((), dtype=dtype).element_size()
    api = definitions(V + "kv_cache_interface.py", "vllm.v1.kv_cache_interface",
        {"KVQuantMode", "KVCacheSpec", "AttentionSpec", "FullAttentionSpec", "MambaSpec",
         "KVCacheGroupSpec", "KVCacheGroupRole"}, dict(Enum=Enum, dataclass=dataclass, prod=prod, field=field, IntEnum=IntEnum,
         torch=torch, replace=replace, get_dtype_size=size, MambaAttentionBackendEnum=NS(MAMBA2="m")),
        monkeypatch)
    for key, val in (("vllm.utils.torch_utils", NS(get_dtype_size=size)),
                     ("vllm.v1.core.single_type_kv_cache_manager", NS(FullAttentionManager=object)),
                     ("vllm.v1.kv_cache_spec_registry", NS(KVCacheSpecRegistry=object))):
        monkeypatch.setitem(sys.modules, key, val)
    spec_module = load_our_module("oscar_ascend.integration.specs", monkeypatch)
    full = spec_module.OscarFullAttentionSpec(
        block_size=2304, head_size=256, num_kv_heads=1, dtype=torch.bfloat16,
        conv_bytes=30720, ssm_bytes=393216, native_mamba_block_size=768,
        native_page_size_bytes=817152, metadata_bytes=4)
    method = definitions(V + "core/single_type_kv_cache_manager.py", "mixed_alloc", set(),
        {"cdiv": lambda n, d: (n+d-1)//d}, monkeypatch,
        methods=[("SingleTypeKVCacheManager", "allocate_new_blocks")])
    counter = iter(range(1, 100))
    pool = NS(get_new_blocks=lambda n: [NS(block_id=next(counter)) for _ in range(n)])
    group = NS(kv_cache_spec=full, block_size=2304, _partial_hit_reqs={}, block_pool=pool,
               _record_new_block_ids=True, new_block_ids=[], req_to_blocks=defaultdict(list))
    config = NS(kv_cache_groups=[api.KVCacheGroupSpec(layer_names=["f"], kv_cache_spec=full)])
    SpecGroup = namedtuple("SpecGroup", "spec group_ids")
    coord = NS(hash_block_size=768, scheduler_block_size=2304,
        single_type_managers=[group], kv_cache_config=config, attention_groups=[SpecGroup(full, [0])])
    def allocate(req, n):
        assert group.block_size == coord.attention_groups[0].spec.block_size
        assert group.kv_cache_spec is coord.kv_cache_config.kv_cache_groups[0].kv_cache_spec
        if n < 0:
            raise ValueError("abort")
        return method.allocate_new_blocks(group, req.request_id, n, n)
    mgr = NS(coordinator=coord, allocate_slots=allocate, kv_cache_config=config)
    scheduler = NS(kv_cache_manager=mgr, cache_config=NS(enable_prefix_caching=True))
    install_scheduler(scheduler)
    a, b = request(2000, "a"), request(33000, "b")
    assert len(mgr.allocate_slots(a, 2304)) == 3
    assert len(mgr.allocate_slots(b, 2304)) == 1
    assert len(mgr.allocate_slots(a, 2305)) == 1
    assert group.new_block_ids == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        mgr.allocate_slots(a, -1)
    assert group.kv_cache_spec is full and coord.kv_cache_config is config


def metadata(monkeypatch, ends, draft=0):
    api = definitions(A + "attention/attention_v1.py", "native_metadata",
        {"AscendAttentionState", "AscendMetadata"}, dict(torch=torch, dataclass=dataclass,
        Enum=Enum, field=field), monkeypatch)
    table = torch.arange(1, 13, dtype=torch.int32).view(3, 4)
    lengths = torch.tensor([18, 22, 42], dtype=torch.int32)
    n = ends[-1]
    slots = torch.arange(1, n+1, dtype=torch.long)
    starts = torch.tensor([0, *ends], dtype=torch.int32)
    native = api.AscendMetadata(num_actual_tokens=n, num_decodes=1, num_prefills=2,
        seq_lens=lengths, seq_lens_gpu=lengths, seq_lens_cpu=lengths, seq_lens_list=lengths.tolist(),
        slot_mapping=slots, block_tables=table, actual_seq_lengths_q=ends)
    native.oscar_route = "mixed"
    oscar = OscarMetadata(starts, lengths, table, slots, 3, n, 4, 42, num_input_tokens=n,
                          draft_index=draft, is_draft=bool(draft))
    return native, oscar


class Backend:
    use_bnsd_kv_cache = False

    def __init__(self, delta):
        self.delta = delta
        self.writes = []

    def forward(self, layer, q, k, v, cache, meta, output):
        self.writes += [x for x in meta.slot_mapping.tolist() if x >= 0]
        output.copy_(q+self.delta)
        return output


@pytest.mark.parametrize("draft,ends", [(0, [1, 6, 8]), (1, [1, 2, 3]), (2, [1, 2, 3])])
def test_compact_eager_reorders_and_preserves_mtp_discard(monkeypatch, draft, ends):
    native, oscar = metadata(monkeypatch, ends, draft)
    if draft:
        oscar.slot_mapping[2] = -1
    compact(native, oscar, (True, False, True))
    short, _, long, _ = native.oscar_parts
    assert short.actual_seq_lengths_q == [1, 1+ends[2]-ends[1]]
    assert long.query_start_loc.tolist() == [0, ends[1]-1]
    assert long.draft_index == draft
    impl = Backend(100)
    impl.native_impl = Backend(10)
    q = torch.arange(ends[-1]+1).view(-1, 1)
    result = dispatch(impl, NS(native_kv=()), None, q, q, q, (), native, torch.empty_like(q))
    assert result.flatten().tolist() == [10] + [i+100 for i in range(1, ends[1])] + [
        i+10 for i in range(ends[1], ends[2])] + [0]
    assert not set(impl.writes).intersection(impl.native_impl.writes)
    assert sorted(impl.writes+impl.native_impl.writes) == list(range(1, ends[-1]+1-int(bool(draft))))


@pytest.mark.parametrize("q", [1, 4])
def test_graph_reuse_with_reversed_routes(monkeypatch, q):
    buffers = {}
    addresses = []
    entries = RouteEntries()
    for mode in ("native", "mixed", "oscar"):
        entries.route = mode
        assert 12 not in entries
        entries[12] = mode
    assert len(entries) == 3
    for flags in [(True, False, True), (False, True, False)]:
        native, oscar = metadata(monkeypatch, [q, 2*q, 3*q])
        masked_decode(buffers, native, oscar, flags)
        buf = next(iter(buffers.values()))
        addresses.append([t.data_ptr() for t in (buf.mask, buf.short_slots, buf.long_slots, buf.short_table)])
        for i, short in enumerate(flags):
            assert native.seq_lens_list[i] == ([18, 22, 42][i] if short else q)
            assert bool(native.block_tables[i].any()) == short
        impl = Backend(100)
        impl.native_impl = Backend(10)
        x = torch.zeros((3*q, 1, 1))
        result = dispatch(impl, NS(native_kv=()), None, x, x, x, (), native, torch.empty_like(x))
        assert result.flatten().tolist() == [10 if s else 100 for s in flags for _ in range(q)]
        assert sorted(impl.writes+impl.native_impl.writes) == list(range(1, 3*q+1))
    assert addresses[0] == addresses[1]


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("private", [False, True])
def test_connector_native_plans_and_restore_segments(connector_module, tp, private):
    state = layer(tp)
    width = Geometry.from_spec(state.spec).tokens
    geometry = (dict(layer_name="f", cache_family="oscar_full", storage_block_size=3*width,
                     native_block_size=width),)
    plan = prefix_plan(request(9000), 1, 0, 3*width, ((3, 2, 1),), geometry, width)
    assert plan.native and len(plan.page_hashes[0][1]) == 3
    if private:
        snap = NS(request_id="r", generation=1, version=1, epoch=0, native=True)
        key = snapshot_key("session", snap, 2*width+1)
        plan = PayloadPlan("r", 1, 1, 0, 2*width+1, plan.block_ids, key, native=True)
        assert key != snapshot_key("session", replace(plan, native=False), plan.committed_tokens)
    cls = connector_module.OscarAscendStoreConnector
    connector = object.__new__(cls)
    connector.geometry = geometry
    connector._native_layers = {"f": state}
    connector._group_for_layer = {"f": 0}
    connector.namespace, connector.rank = "ns", 0
    objects, stats = connector._objects_with_stats(plan)
    assert tuple(o.key for o in objects) == expected_keys("ns", 1, plan, geometry)
    assert stats["bytes_total"] == 6*state.spec.layout.ssm_bytes
    assert stats["window_bytes"] == 0
    partial = replace(plan, block_ids=((1, 3, 2),), local_tokens=width)
    restored, _ = connector._objects_with_stats(partial, loading=True)
    assert [o.key for o in restored] == [o.key for o in objects[1:]]
    assert restored[0].segments == objects[0].segments
    # Drive actual transport scatter/gather and verify the untouched local
    # prefix alongside remapped K and V. The store is an in-process SDK double.
    from test_offload_native_bridge import PointerStore
    from oscar_ascend.offload.transport import ByteSegment, StrictMemcacheTransport
    store = PointerStore()
    transport = StrictMemcacheTransport(store, scheduler=False,
        registration_alignment=1, _watchdog=NS(run=lambda operation, call: call(), close=lambda: None))
    transport.register_buffers([ByteSegment(state.raw.data_ptr(), state.raw.nbytes)], owners=[state.raw])
    geo = Geometry.from_spec(state.spec)
    def page(tensor, i):
        return tensor[geo.stride*i:geo.stride*i+geo.tokens//128]
    for stream, kv in enumerate(state.native_kv):
        for i in range(1, 4):
            page(kv, i).fill_(10*stream+i)
    transport.put(objects)
    for kv in state.native_kv:
        page(kv, 3).zero_()
        page(kv, 2).zero_()
    # A synchronous preflight must agree with the actual scatter list.
    connector.dp_index, connector.world_size = 0, 1
    connector.transport, connector.load_async = transport, False
    store.objects.pop(objects[0].key)
    connector._load_payload(partial)
    assert expected_keys("ns", 1, partial, geometry) == tuple(o.key for o in objects)
    for stream, kv in enumerate(state.native_kv):
        assert (page(kv, 1) == 10*stream+1).all()
        assert (page(kv, 3) == 10*stream+2).all()
        assert (page(kv, 2) == 10*stream+1).all()
    transport.close()


def test_worker_pin_preemption_async_lengths_and_reuse():
    from oscar_ascend.integration.mixed_length import prepare_worker
    provider = NS(mixed_routes={})
    runner = NS(input_batch=NS(block_table=NS(block_tables=[])))
    output = NS(finished_req_ids=set(), scheduled_new_reqs=[
        NS(req_id="short", prompt_len=12, block_ids=([5], [7])),
        NS(req_id="long", prompt_len=32768, block_ids=([2], [9]))],
        scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[]), new_block_ids_to_zero=[2, 5])
    prepare_worker(runner, provider, output)
    assert runner._needs_seq_lens_cpu_sync
    assert 5 in runner._oscar_native_zero and 2 not in runner._oscar_native_zero
    output.scheduled_new_reqs = []
    output.scheduled_cached_reqs = NS(req_ids=["long"], new_block_ids=[None])
    prepare_worker(runner, provider, output)
    assert not runner._needs_seq_lens_cpu_sync
    output.scheduled_cached_reqs = NS(req_ids=["short"], new_block_ids=[([1], [2])])
    prepare_worker(runner, provider, output)
    assert runner._needs_seq_lens_cpu_sync and 1 in runner._oscar_native_zero
    output.finished_req_ids = {"short"}
    output.scheduled_new_reqs = [NS(req_id="short", prompt_len=36000, block_ids=([1], [2]))]
    output.scheduled_cached_reqs = NS(req_ids=[], new_block_ids=[])
    prepare_worker(runner, provider, output)
    assert not provider.mixed_routes["short"]


def test_prefix_native_vs_compressed_alignment():
    from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy
    policy = PrefixCheckpointPolicy(2304, 768, ((2304, False),), 768)
    assert policy.for_request(request(3000)).terminal_position(3000) == 2304
    assert policy.for_request(request(2000)).terminal_position(2000) == 1536
    assert policy.for_request(request(40000)).terminal_position(2000) == 0
    assert policy.for_request(request(3000)).terminal_position(2304) == 1536


def test_three_captures_and_native_replay_rebinding(monkeypatch):
    from oscar_ascend.integration import runtime_api
    from oscar_ascend.integration.mixed_attention import capture_routes, graph_call
    provider = NS(capture_route=None)
    monkeypatch.setattr(runtime_api, "require_runtime", lambda: provider)
    native_backend = object()
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.attention_v1",
                        NS(AscendAttentionBackend=native_backend))
    full = NS(name="FULL")
    wrapper = NS(runtime_mode=full, concrete_aclgraph_entries={}, attn_backend="custom")
    ctx = NS(cudagraph_runtime_mode=full, batch_descriptor=8)
    def descriptor(mode):
        return NS() if mode == "oscar" else NS(
            oscar_route=mode, slot_mapping=slots, oscar_mask=mask, oscar_compressed=compressed)
    slots = mask = torch.zeros(8)
    compressed = NS(slot_mapping=slots, block_tables=slots, query_start_loc=slots, seq_lens=slots)
    backend_calls = []

    def run(w):
        entries = w.concrete_aclgraph_entries
        if 8 not in entries:
            entries[8] = provider.capture_route
        backend_calls.append(w.attn_backend)
        return entries[8]
    graph = graph_call(run, NS(get_forward_context=lambda: ctx))
    def build(_, desc, mode):
        ctx.attn_metadata = {"gdn": NS(), "full": descriptor(provider.capture_route)}
        assert graph(wrapper) == provider.capture_route
    capture_routes(build)(None, NS(num_reqs=2), full)
    assert provider.capture_route is None and len(wrapper.concrete_aclgraph_entries) == 3
    assert backend_calls == ["custom", native_backend, native_backend]
    for route_name in ["native", "mixed", "oscar", "mixed"]:
        ctx.attn_metadata = {"full": descriptor(route_name)}
        assert graph(wrapper) == route_name
        assert wrapper.attn_backend == "custom"
    mask = mask.clone()
    ctx.attn_metadata = {"full": descriptor("mixed")}
    with pytest.raises(RuntimeError, match="inputs moved"):
        graph(wrapper)


@pytest.mark.parametrize("threshold", [16384, 32768, 777])
def test_mixed_probe_compares_correct_reference_and_detects_first_difference(monkeypatch, tmp_path, threshold):
    import json
    from tools import verify_mixed_length as probe
    assert probe.DEFAULT_THRESHOLD == 16384
    reports = {}
    for mode in ("native", "oscar", "mixed"):
        def respond(req, timeout):
            from io import BytesIO
            body = json.loads(req.data)
            n = len(body["prompt"])
            short = mode == "native" or (mode == "mixed" and n < threshold)
            chunk = dict(choices=[dict(token_ids=[1, 2 if short else 3])],
                         usage=dict(prompt_tokens=n))
            return BytesIO(b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n")
        monkeypatch.setattr(probe, "urlopen", respond)
        out = tmp_path / (mode + ".json")
        probe.run(NS(mode=mode, model="test", url="http://localhost", output=out, rounds=1,
                     generate=2, concurrency=4, seed=19, timeout=1, threshold=threshold))
        reports[mode] = json.loads(out.read_text())
    if threshold == 32768:
        for report in reports.values():
            del report["threshold"]  # Reports created before configurable thresholds.
    assert probe.compare(reports)["first_token_differences"] == []
    reports["mixed"]["rows"][4]["requests"][1]["ids"][1] = 99
    assert probe.compare(reports)["first_token_differences"] == [("mixed", 0, 0, threshold, 1)]
    reports["native"]["threshold"] = threshold + 1
    with pytest.raises(ValueError, match="mismatched routing thresholds"):
        probe.compare(reports)


def test_tp8_oversized_slab_and_native_vector_limit(monkeypatch):
    from oscar_ascend import plugin
    from oscar_ascend.integration.cache_release import align_hybrid_cache
    from oscar_ascend.offload.plans import full_layer_groups
    backend = object()
    model = NS(architecture="test", use_mla=False, dtype=torch.bfloat16,
               get_num_kv_heads=lambda _: 1, get_head_size=lambda: 256)
    cls = NS(get_mamba_state_shape_from_config=lambda _: ((6, 1280), (6, 128, 128)),
             get_mamba_state_dtype_from_config=lambda _: (torch.bfloat16, torch.bfloat16))
    cache = NS(cache_dtype="auto", block_size=128, mamba_cache_mode="align", prefix_match_unit=None)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models",
                        NS(ModelRegistry=NS(resolve_model_cls=lambda *a, **kw: (cls, None))))
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", NS(get_dtype_size=lambda dtype: 2))
    monkeypatch.setitem(sys.modules, "oscar_ascend.integration.backend", NS(OscarAttentionBackend=backend))
    monkeypatch.setattr(plugin, "_read_target_config", lambda: {
        "mixed_length": True, "sink_tokens": 64, "recent_tokens": 256,
        "speculative_config": {"num_speculative_tokens": 3}})
    align_hybrid_cache(None, NS(model_config=model, cache_config=cache, parallel_config=None), backend, None)
    assert cache.mamba_page_size_padded == layer(8).spec.layout.page_size_bytes == 605184
    geometry = [dict(cache_family="oscar_full", native_block_size=384, storage_block_size=1152)]*17
    assert [len(g[2]) for g in full_layer_groups(geometry, native=True)] == [16, 1]


@pytest.mark.parametrize("first_draft", [False, True])
@pytest.mark.parametrize("history", [0, 16384])
def test_issue4_preserve_fresh_fia_and_decode_split(monkeypatch, first_draft, history):
    from oscar_ascend.integration.metadata import from_common
    from oscar_ascend.integration.mixed_decode_split import plan_mixed_decode
    from oscar_ascend.integration.prepare_reuse import registered_prepare_owner
    # One long decode, one long prefill, one native decode. The native row
    # deliberately hides the fresh suffix in the original interleaved batch.
    n = 16384
    native, parent = metadata(monkeypatch, [4, n-4, n])
    state = Enum("AscendAttentionState", ["ChunkedPrefill"]).ChunkedPrefill
    upper = torch.tensor([35004, history + n-8, 2141], dtype=torch.int32)
    common = NS(causal=True, num_reqs=3, num_actual_tokens=n, num_input_tokens=n+8,
                max_query_len=n-8, max_seq_len=35004, seq_lens=upper.clone(),
                seq_lens_cpu_upper_bound=upper, block_table_tensor=parent.block_tables,
                slot_mapping=parent.slot_mapping, query_start_loc=parent.query_start_loc,
                query_start_loc_cpu=parent.query_start_loc, attn_state=state)
    oscar = from_common(common, current_only=True, is_draft=first_draft,
                        first_draft_current_only=first_draft, first_draft_current_fia=first_draft,
                        mixed_decode_split=True)
    assert oscar.current_only_plan is None
    upper.zero_()  # the builder's proof must outlive reuse of the CPU mirror
    compact(native, oscar, (False, False, True))
    long = native.oscar_parts[2]
    assert long.num_input_tokens == n-4
    assert long.current_cumulative == (4, n-4)
    assert long.first_draft_current_only == first_draft
    if history:
        assert long.current_only_plan is None
        split = plan_mixed_decode(long, n-4)
        assert (split.prefix_requests, split.prefix_tokens) == (1, 4)
    else:
        plan = long.current_only_plan
        assert (plan.prefix_requests, plan.prefix_tokens) == (1, 4)
        assert (plan.fresh_tokens, plan.padded_tokens, plan.cumulative) == (n-8, 0, (n-8,))
    ctx = NS(attn_metadata={"layer": native})
    assert registered_prepare_owner(long, "layer", ctx)
    assert not registered_prepare_owner(replace(long), "layer", ctx)
    assert not registered_prepare_owner(long, "different", ctx)
    ctx.capturing = True
    assert not registered_prepare_owner(long, "layer", ctx)
