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
    monkeypatch.setenv("OSCAR_MIXED_TRACE", "1")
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


def test_disabled_by_default(monkeypatch):
    from oscar_ascend.runtime import AscendRuntimeProvider
    monkeypatch.delenv("OSCAR_MIXED_TRACE", raising=False)
    assert AscendRuntimeProvider({"mixed_length": True}).mixed_trace is None
