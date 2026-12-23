"""Exercise traced writer calls and graph entry reuse with CPU tensors."""
from collections import namedtuple
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration import mixed_trace, runtime_api
from oscar_ascend.integration.cache_storage_ops import store_current
from oscar_ascend.integration.dummy_context import native_dummy_run
from oscar_ascend.integration.mixed_attention import compact, dispatch, graph_call, masked_decode
from oscar_ascend.integration.mixed_length import prepare_worker
from test_mixed_length import A, metadata
from test_runtime_native import definitions


@pytest.fixture
def worker(monkeypatch):
    from oscar_ascend.runtime import AscendRuntimeProvider
    provider = AscendRuntimeProvider({"mixed_length": True})
    trace = provider.mixed_trace
    runner = NS(input_batch=NS(block_table=NS(block_tables=[]), req_ids=["s", "l", "x"]),
                parallel_config=NS(rank=0))
    output = NS(scheduled_new_reqs=[NS(req_id=rid, prompt_len=n)
                for rid, n in zip(runner.input_batch.req_ids, (32767, 32768, 10))],
                scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[]),
                finished_req_ids=set(), new_block_ids_to_zero=[])
    prepare_worker(runner, provider, output)
    calls = []
    native = definitions(A + "attention/attention_v1.py", "trace_native", set(),
        dict(torch=torch, AttentionType=NS(ENCODER_DECODER="cross"),
             DeviceOperator=NS(reshape_and_cache=lambda **kw: calls.append("bf16")),
             notify_kv_cache_written=lambda: None), monkeypatch,
        methods=[("AscendAttentionBackendImpl", "reshape_and_cache")])

    class AscendAttentionBackendImpl:
        reshape_and_cache = native.reshape_and_cache
        key_cache = value_cache = kv_sharing_target_layer_name = None
        use_bnsd_kv_cache = False
        attn_type = "decoder"

        def forward(self, layer, q, k, v, cache, meta, output):
            self.reshape_and_cache(q, k, v, cache, meta, output)
            return output.zero_()

    x = torch.zeros(8, 1, 256, dtype=torch.bfloat16)
    state = NS(native_kv=(x, x.clone()), cache_format="striped_rotated_fp32_v3",
               workspace=NS(store_status=torch.zeros(8)), num_blocks=2,
               window_key=x, window_value=x, window_tags=x, raw=x.view(torch.uint8),
               spec=NS(block_size=2304, conv_bytes=30720, ssm_bytes=393216),
               snapshots=NS(sink_tokens=64, ring_tokens=256), mixed_trace=trace)
    ops = NS(store_aligned_int2_runs_out=lambda *args: calls.append("int2"))

    class Impl:
        native_impl = AscendAttentionBackendImpl()

        def forward(self, layer, query, key, value, kv_cache, attn_metadata, output):
            if hasattr(attn_metadata, "oscar_route"):
                return dispatch(self, state, layer, query, key, value, kv_cache, attn_metadata, output)
            store_current(ops, state, key, value, attn_metadata.slot_mapping, None, None, None,
                          {"experimental_official_math": True, "experimental_coalesce_history_writes": True},
                          rotated_kv=(key, value))
            return output.zero_()

    impl = Impl()
    impl.provider = provider
    trace.instrument(impl)

    def run(meta):
        q = x[:meta.num_actual_tokens]
        return impl.forward(NS(layer_name="full"), q, q, q, (), meta, output=torch.empty_like(q))

    return provider, run, calls


def test_eager_writer_evidence_and_discard(worker, monkeypatch, capsys):
    provider, run, calls = worker
    native, oscar = metadata(monkeypatch, [1, 6, 8])
    compact(native, oscar, (True, False, True))
    run(native)
    run(native)
    assert calls == ["bf16", "int2"] * 2
    logs = capsys.readouterr().out
    assert logs.count("MIXED_KV") == 3
    assert ('req_id="s" prompt_tokens=32767 layer=full stage=target execution=eager batch=mixed route=native kv=BF16 '
            'writer=AscendAttentionBackendImpl.reshape_and_cache native_slots=1 oscar_slots=0 status=OK') in logs
    assert ('req_id="l" prompt_tokens=32768 layer=full stage=target execution=eager batch=mixed route=oscar kv=INT2 '
            'writer=store_aligned_int2_runs_out native_slots=0 oscar_slots=5 status=OK') in logs
    assert "native_slots=2 oscar_slots=0 status=OK" in logs
    native.oscar_draft = True
    native.oscar_parts[0].slot_mapping[1:] = -1
    run(native)
    logs = capsys.readouterr().out
    assert logs.count("stage=mtp") == 3 and logs.count("status=NO_WRITE") == 1
    assert "kv=unknown writer=unknown native_slots=0 oscar_slots=0" in logs
    provider.mixed_trace.update(NS(), NS(finished_req_ids={"s"}, scheduled_new_reqs=[]))
    assert "s" not in provider.mixed_trace.seen and "s" not in provider.mixed_trace.prompts


@pytest.mark.parametrize("route", ["native", "oscar", "mixed"])
def test_graph_no_capture_readback_or_false_success(worker, monkeypatch, capsys, route):
    provider, run, calls = worker
    monkeypatch.setattr(runtime_api, "require_runtime", lambda: provider)
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.attention_v1",
                        NS(AscendAttentionBackend=object()))
    full = NS(name="FULL")
    wrapper = NS(runtime_mode=full, concrete_aclgraph_entries={}, attn_backend="custom")
    desc = namedtuple("Descriptor", "num_tokens")(3)
    ctx = NS(cudagraph_runtime_mode=full, batch_descriptor=desc)
    native, oscar = metadata(monkeypatch, [1, 2, 3])
    buffers = {}
    native.oscar_route = route
    if route == "mixed":
        masked_decode(buffers, native, oscar, (True, False, True))
    meta = oscar if route == "oscar" else native
    ctx.attn_metadata = {"gdn": NS(), "full": meta}
    fail = True

    def execute(w):
        entries = w.concrete_aclgraph_entries
        if desc not in entries:
            entries[desc] = NS(aclgraph=None)
            run(meta)
            entries[desc].aclgraph = object()
        elif fail:
            raise RuntimeError("failed graph")

    graph = graph_call(execute, NS(get_forward_context=lambda: ctx))
    with monkeypatch.context() as m, native_dummy_run():
        m.setattr(mixed_trace, "_host", lambda t: pytest.fail("read during capture"))
        graph(wrapper)
    assert "MIXED_KV" not in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="failed graph"):
        graph(wrapper)
    assert "MIXED_KV" not in capsys.readouterr().out
    fail = False
    if route == "mixed":
        provider.mixed_batch.req_ids[:] = ["l", "s", "x"]
        native, _ = metadata(monkeypatch, [1, 2, 3])
        ctx.attn_metadata["full"] = masked_decode(buffers, native, oscar, (False, True, True))
        native.oscar_compressed.slot_mapping[2] = 3  # deliberate cross-write
    else:
        provider.mixed_batch.req_ids[:] = ["s" if route == "native" else "l"]
    graph(wrapper)
    graph(wrapper)
    logs = capsys.readouterr().out
    assert logs.count("execution=replay") == len(provider.mixed_batch.req_ids)
    if route != "oscar":
        assert "route=native kv=BF16" in logs and "native_slots=1 oscar_slots=0 status=OK" in logs
    if route != "native":
        assert "route=oscar kv=INT2" in logs and "native_slots=0 oscar_slots=1 status=OK" in logs
    if route == "mixed":
        assert "native_slots=1 oscar_slots=1 status=MISMATCH" in logs
    assert len(calls) == (2 if route == "mixed" else 1)


def test_no_success_log_after_eager_writer_failure(worker, monkeypatch, capsys):
    from oscar_ascend.integration import official_math
    provider, run, _ = worker
    native, oscar = metadata(monkeypatch, [1, 2, 3])
    compact(native, oscar, (True, False, True))

    def fail(*args, **kwargs):
        raise RuntimeError("writer failed")

    with monkeypatch.context() as m:
        m.setattr(official_math, "store_rotated", fail)
        with pytest.raises(RuntimeError, match="writer failed"):
            run(native)
    assert "MIXED_KV" not in capsys.readouterr().out
    assert provider.mixed_trace.active is None
    run(native)
    assert capsys.readouterr().out.count("status=OK") == 3


def test_default_mixed_route_logs_without_slot_readback(monkeypatch, capsys):
    from oscar_ascend.integration.mixed_length import log_worker_config
    from oscar_ascend.integration.mixed_attention import route
    from oscar_ascend.runtime import AscendRuntimeProvider
    from tools.phase import _compact_should_mirror
    monkeypatch.setattr(mixed_trace, "_host", lambda t: pytest.fail("unexpected device readback"))
    runner = NS(tp_rank=0, input_batch=NS(block_table=NS(block_tables=[]), req_ids=["l", "s"]))
    provider = AscendRuntimeProvider({"mixed_length": True})
    log_worker_config(runner, provider)
    output = NS(scheduled_new_reqs=[NS(req_id="s", prompt_len=32767), NS(req_id="l", prompt_len=32768)],
                scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[]),
                finished_req_ids=set(), new_block_ids_to_zero=[])
    prepare_worker(runner, provider, output)
    for _ in range(2):
        assert route(provider, NS(num_reqs=2)) == ("mixed", (False, True))
    logs = capsys.readouterr().out
    assert "MIXED_CONFIG mixed_length=True" in logs
    assert "mixed_trace=" not in logs
    assert 'req_id="s" prompt_tokens=32767 route=native kv=BF16' in logs
    assert 'req_id="l" prompt_tokens=32768 route=oscar kv=INT2' in logs
    assert logs.count("MIXED_BATCH batch=mixed native_rows=1 oscar_rows=1") == 1
    assert "MIXED_KV" not in logs
    for line in logs.splitlines() + ["[oscar] MIXED_KV status=OK", "[oscar-stats] MIXED_ROUTES registered_native_bf16=1"]:
        assert _compact_should_mirror("(Worker_TP0 pid=42) " + line, {})
    runner.tp_rank = 1
    log_worker_config(runner, provider)
    prepare_worker(runner, provider, output)
    assert not capsys.readouterr().out
    runner.tp_rank = 0
    log_worker_config(runner, AscendRuntimeProvider({"mixed_length": False}))
    assert "mode=all_oscar" in capsys.readouterr().out


def test_cli_always_records_writer_evidence(tmp_path, monkeypatch):
    from oscar_ascend import cli_bootstrap as cli
    from oscar_ascend.runtime import AscendRuntimeProvider
    from oscar_ascend.rotations import checkpoint_identity
    from test_serve_plugin_cli import _make_fake_model, _make_serve_args, _write_complete_rotation
    model = _make_fake_model(tmp_path)
    rotations = tmp_path / "rotations"
    _write_complete_rotation(rotations, checkpoint_identity(model)[2])
    cfg = {"rotation_dir": str(rotations)}
    args = _make_serve_args(model, enable_oscar=True, oscar_config=cfg)
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    cli.bootstrap_from_cli_args(args, env=env, activate_hooks=False, validate_ops=False)
    monkeypatch.setenv("OSCAR_TARGET_CONFIG", env["OSCAR_TARGET_CONFIG"])
    provider = AscendRuntimeProvider()
    assert provider.mixed_length
    assert "mixed_trace" not in provider.config
    assert provider.mixed_trace is not None


def test_issue4_mtp_bridge_first_appears_when_oscar_joins(worker, monkeypatch, capsys):
    """An MTP bridge line counts the entire proposal, including native rows."""
    from test_runtime_native import load_our_module
    from oscar_ascend.integration.draft_discard import native_draft_scope
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", NS(
        AttentionBackend=object, AttentionMetadataBuilder=object,
        AttentionCGSupport=NS(UNIFORM_BATCH=object())))
    backend = load_our_module("oscar_ascend.integration.backend", monkeypatch)
    provider, run, _ = worker
    builder = object.__new__(backend.OscarMetadataBuilder)
    builder._mixed = builder._requires_native_mtp_discard = True
    builder._provider = provider
    builder._request_window_provider = builder.capacity = None
    builder.bindings = NS(bind=lambda m: m)
    native, oscar = metadata(monkeypatch, [1, 2, 3])
    builder._native = NS(build_for_drafting=lambda *_: native)
    common = NS(causal=True, num_reqs=3, num_actual_tokens=3, num_input_tokens=3,
                max_query_len=1, max_seq_len=42, seq_lens=oscar.seq_lens,
                block_table_tensor=oscar.block_tables, slot_mapping=oscar.slot_mapping,
                query_start_loc=oscar.query_start_loc)
    runner = NS(input_batch=NS(num_reqs=3), discard_request_mask=NS(gpu=torch.zeros(3, dtype=torch.bool)))
    proposer = NS(runner=runner, max_model_len=262144,
                  slot_mapping_group=[oscar.slot_mapping.clone(), oscar.slot_mapping],
                  seq_lens_group=[oscar.seq_lens-1, oscar.seq_lens])
    provider.mixed_routes["other_short"] = True
    provider.mixed_batch.req_ids[1] = "other_short"
    with native_draft_scope(proposer):
        assert builder.build_for_drafting(common, 1).oscar_route == "native"
    assert "MTP_DISCARD_BRIDGE" not in capsys.readouterr().out
    provider.mixed_batch.req_ids[1] = "l"
    for _ in range(2):
        with native_draft_scope(proposer):
            mixed = builder.build_for_drafting(common, 1)
            assert mixed.oscar_route == "mixed"
            run(mixed)
    log = capsys.readouterr().out
    assert log.count("MTP_DISCARD_BRIDGE") == 1 and "requests=3" in log
    assert log.count("kv=BF16") == 2 and log.count("kv=INT2") == 1


def test_delayed_log_keeps_original_rows_slots_and_mask(worker, monkeypatch, capsys):
    from contextlib import nullcontext
    from threading import Event
    provider, _, _ = worker
    trace = provider.mixed_trace
    native, oscar = metadata(monkeypatch, [1, 2, 3])
    masked_decode({}, native, oscar, (True, False, True))
    writes = mixed_trace.Writes("full", {"native": "reshape_and_cache", "oscar": "store_aligned_int2_out"})
    snapshot = mixed_trace._snapshot(native, writes, True, 3)
    args = (0, ("replay", "mixed", "target"), tuple(provider.mixed_batch.req_ids),
            dict(trace.prompts), writes.layer, writes.writers, snapshot)
    provider.mixed_batch.req_ids.reverse()
    trace.prompts.clear()
    native.slot_mapping.fill_(-1)
    native.oscar_compressed.slot_mapping.fill_(-1)
    native.oscar_mask.zero_()
    native.actual_seq_lengths_q[:] = [0, 0, 0]
    monkeypatch.setattr(torch, "get_device_module", lambda device: NS(device=lambda _: nullcontext()))
    gate = Event()
    assert trace.capacity.acquire(blocking=False)
    with mixed_trace.ThreadPoolExecutor(max_workers=1) as pool:
        done = pool.submit(trace._drain, "npu", NS(synchronize=lambda: gate.wait(3)), args)
        assert "MIXED_KV" not in capsys.readouterr().out
        gate.set()
        done.result(timeout=5)
    logs = capsys.readouterr().out
    assert logs.count("status=OK") == 3
    assert 'req_id="l" prompt_tokens=32768' in logs
    assert logs.count("native_slots=1 oscar_slots=0") == 2


@pytest.mark.parametrize("history", [0, 16284])
def test_issue4_25_native_decodes_and_one_long_chunk(monkeypatch, capsys, history):
    """Reproduce issue #4's row mix using the README budget and MTP3."""
    from test_runtime_native import load_our_module
    from oscar_ascend.integration.metadata import from_common
    from enum import Enum
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", NS(
        AttentionBackend=object, AttentionMetadataBuilder=object,
        AttentionCGSupport=NS(UNIFORM_BATCH=object())))
    backend = load_our_module("oscar_ascend.integration.backend", monkeypatch)
    builder = object.__new__(backend.OscarMetadataBuilder)
    builder._provider = NS(mixed_batches_logged=set(), in_full_graph=False)
    builder._request_window_provider = None
    builder.bindings = NS(bind=lambda m: m)
    n = 16384
    ends = [*range(4, 101, 4), n]
    native, _ = metadata(monkeypatch, ends)
    native.num_decodes = 25
    native.num_prefills = 1
    native.seq_lens = native.seq_lens_gpu = torch.tensor([2200]*25 + [history+n-100], dtype=torch.int32)
    native.block_tables = torch.zeros((26, 260), dtype=torch.int32)
    starts = torch.tensor([0, *ends], dtype=torch.int32)
    common = NS(causal=True, num_reqs=26, num_actual_tokens=n, num_input_tokens=n,
                max_query_len=n-100, max_seq_len=history+n-100, seq_lens=native.seq_lens,
                seq_lens_cpu_upper_bound=native.seq_lens, block_table_tensor=native.block_tables,
                slot_mapping=native.slot_mapping, query_start_loc=starts, query_start_loc_cpu=starts,
                attn_state=Enum("AscendAttentionState", ["ChunkedPrefill"]).ChunkedPrefill)
    original = from_common(common, current_only=True, mixed_decode_split=True)
    batch = builder._finish(native, (True,)*25 + (False,), original)
    short, _, long, _ = batch.oscar_parts
    assert short.slot_mapping.tolist() == list(range(1, 101))
    assert torch.equal(long.slot_mapping, common.slot_mapping[100:])
    logs = capsys.readouterr().out
    assert "MIXED_PREFILL native_tokens=100 native_decode_rows=25 oscar_tokens=16284" in logs
    if history:
        assert long.current_only_plan is None
        assert "fresh_fia_tokens=0 cv_tokens=16284" in logs
    else:
        assert long.current_only_plan.prefix_tokens == 0
        assert long.current_only_plan.fresh_tokens == 16284
        assert "fresh_fia_tokens=16284 cv_tokens=0" in logs
