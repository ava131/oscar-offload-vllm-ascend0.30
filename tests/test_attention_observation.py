import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from oscar_ascend import attention_observation as ao
from oscar_ascend import attention_receipt as ar
from oscar_ascend.integration.dummy_context import native_dummy_run
from oscar_ascend.runtime import AscendRuntimeProvider
from tools.phase import atomic_json
from test_runtime_native import definitions


@pytest.mark.parametrize("ubatch_size,enable_dbo,rank,observe", [
    (0, False, 0, True), (1, False, 0, True), (2, False, 0, False),
    (0, True, 0, False), (0, False, 1, False),
])
def test_release_worker_binds_target_layer_before_control(monkeypatch, ubatch_size, enable_dbo, rank, observe):
    native = definitions("references/vllm-v0.30.0/vllm/config/parallel.py", "observation_parallel",
                         set(), {}, monkeypatch, methods=[("ParallelConfig", "num_ubatches"),
                                                         ("ParallelConfig", "use_ubatching")])
    class Parallel:
        num_ubatches = native.num_ubatches
        use_ubatching = native.use_ubatching

    parallel = Parallel()
    parallel.ubatch_size, parallel.enable_dbo = ubatch_size, enable_dbo
    runner = SimpleNamespace(parallel_config=parallel, device="cpu")
    monkeypatch.setenv("OSCAR_ATTENTION_RUN_ID", "service")
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_tensor_model_parallel_rank=lambda: rank))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda device: None), raising=False)
    monkeypatch.setattr(ao, "worker_observation", ao.WorkerObservation())
    # Supply transformed FULL specs at the worker's post-conversion seam.
    class Full:
        pass
    monkeypatch.setitem(sys.modules, "oscar_ascend.integration.specs", SimpleNamespace(
        transform_native_specs=lambda specs, **kwargs: specs, OscarFullAttentionSpec=Full))
    provider = AscendRuntimeProvider({})
    monkeypatch.setattr(provider, "_snapshot_layout", lambda spec: None)
    first = "language_model.model.layers.3.self_attn.attn"
    later = "language_model.model.layers.11.self_attn.attn"
    draft = "mtp.layers.0.self_attn.attn"
    provider.transform_kv_cache_specs(runner, {later: Full(), draft: Full(), first: Full(), "gdn": object()})

    started = ao.worker_control(None, "begin", "service", "trial")
    assert provider._attention_counters(draft) is provider._attention_counters(later) is None
    if observe:
        assert started == {"layer": first, "tp_rank": 0}
        sampled = provider._attention_counters(first)
        assert sampled is ao.worker_observation.device_counts
        sampled[0] += torch.tensor([1, 4, 2, 5])
        report = ao.worker_control(None, "end", "service", "trial")
        assert report["layer"] == first and report["visited_writer_records"] == 5
    else:
        assert provider._attention_counters(first) is None
        assert started == (None if rank else {"error": "sample_layer_unavailable"})


def test_capture_and_replay_charge_actual_submissions_and_live_slots(monkeypatch):
    obs = ao.WorkerObservation()
    monkeypatch.setattr(ao, "worker_observation", obs)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda device: None), raising=False)
    obs.layer = "model.layers.3.self_attn.attn"
    obs.device_counts = torch.zeros(32, 4, dtype=torch.int64)
    state = SimpleNamespace(attention_counters=obs.device_counts)
    wrapper = SimpleNamespace(runtime_mode="full", concrete_aclgraph_entries={})
    ctx = SimpleNamespace(cudagraph_runtime_mode="full", batch_descriptor=12)
    def capture(owner):
        ao.record_projection(state, SimpleNamespace(dummy_origin=True), "contiguous", "copied", "bypass", 512)
        owner.concrete_aclgraph_entries[12] = SimpleNamespace(aclgraph=object())
    with native_dummy_run():
        obs.graph_call(capture, wrapper, ctx, (), {})
    obs.device_counts[0] = torch.tensor([9, 100, 100, 109])  # startup
    obs.control("begin", "first")
    def replay(first):
        obs.device_counts[0] += torch.tensor([2, 5, 2, 7] if first else [0, 6, 1, 6])
    obs.graph_call(lambda _: replay(True), wrapper, ctx, (), {})
    obs.graph_call(lambda _: replay(False), wrapper, ctx, (), {})
    ao.record_crop(state, 3, 2)
    ao.record_projection(state, SimpleNamespace(), "bypass", "contiguous", "contiguous", 256)
    result = obs.control("end", "first")
    assert result["coverage_errors"] == []
    assert (result["graph_replays"], result["eager_projection_calls"]) == (2, 1)
    assert result["opt2"]["avoided_explicit_copy_bytes"] == 1280
    assert result["opt2"]["v_bypass"] == result["opt2"]["k_copied"] == 2
    assert result["opt3"] == {"cropped_token_rows": 3, "skipped_negative_records": 2,
                              "avoided_kv_quant_calls": 16}
    assert result["opt4"] == {"history_records": 11, "history_dma": 3, "avoided_history_dma": 8}
    obs.control("begin", "second")
    with native_dummy_run():
        obs.graph_call(lambda _: None, wrapper, ctx, (), {})
    assert obs.control("end", "second")["coverage_errors"] == ["dummy_replayed_during_benchmark"]


def test_shared_files_rpc_service_output_and_request_coverage(tmp_path, capsys):
    env = {}
    ar.prepare_run(tmp_path, env, dict.fromkeys(ar.FLAGS.values(), True))
    run_id = env["OSCAR_ATTENTION_RUN_ID"]
    class Engine:
        _client_count = 1
        _oscar_num_admitted = 0
        def get_num_unfinished_requests(self):
            return 0
        async def collective_rpc(self, method, timeout, args):
            assert method == "oscar_attention_observation" and args[1] == run_id
            row = {"layer": "model.layers.3.self_attn.attn", "tp_rank": 0}
            if args[0] == "end":
                row.update(opt2={"q_contiguous": 2}, opt3={"skipped_negative_records": 0},
                           opt4={"history_dma": 3}, visited_writer_records=4,
                           graph_replays=1, eager_projection_calls=1)
            return [row, None, None, None]
    async def poll(name, trial):
        while True:
            msg = ar.read_message(tmp_path / name, run_id)
            if msg and msg["benchmark_id"] == trial:
                return msg
            await asyncio.sleep(.01)
    def wait(name, trial):
        return asyncio.wait_for(poll(name, trial), timeout=5)
    async def test():
        engine = Engine()
        watcher = asyncio.create_task(ar.watch(engine, tmp_path, run_id))
        try:
            for i, expected in enumerate(("complete", "unavailable")):
                identity = {"run_id": run_id, "benchmark_id": str(i)}
                atomic_json(tmp_path / "attention-begin.json", identity)
                assert (await wait("attention-ready.json", str(i)))["status"] == "ready"
                engine._oscar_num_admitted += 1 + i
                receipt = dict(**identity, status="complete", duration_s=1, generated_tokens=10,
                               requests=1, success=1, failed=0, output_tok_s=10.)
                atomic_json(tmp_path / "attention-end.json", receipt)
                summary = await wait("attention-summary.json", str(i))
                assert summary["status"] == expected
                if i:
                    assert summary["coverage_errors"] == ["request_coverage_mismatch"]
                    assert summary["opt3"] is None
                else:
                    assert summary["opt3"]["skipped_negative_records"] == 0
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    asyncio.run(test())
    output = capsys.readouterr().out
    assert output.count("[oscar] attention_opt=") == 6
    assert output.count("per_opt_e2e_saved_s=unmeasured") == 2
    assert json.loads((tmp_path / "attention-observation.json").read_text())["options"]["2"]


def test_missing_graph_template_keeps_device_work_counts():
    receipt = dict(run_id="service", benchmark_id="trial", status="complete",
                   duration_s=2., requests=1, success=1, failed=0, generated_tokens=4)
    sample = {"layer": "model.layers.3.self_attn.attn", "visited_writer_records": 4,
              "coverage_errors": ["unobserved_projection_graph"], "opt2": {},
              "opt3": {"skipped_negative_records": 0}, "opt4": {"avoided_history_dma": 3}}
    result = ar.make_summary(receipt, sample, 1, dict.fromkeys(("2", "3", "4"), True))
    assert result["status"] == "partial" and result["opt2"] is None
    assert result["opt3"]["skipped_negative_records"] == 0
    assert result["opt4"]["avoided_history_dma"] == 3
