"""Archive #37-49/#127/#128/#163/#171/#179/#180: repeated canonical state use.

Pinned Ascend preprocess/postprocess and native copy specifications execute on
CPU. Token-count markers replace GDN arithmetic so the test isolates accepted
column, physical destination and cursor contracts; this is not NPU acceptance.
"""
from dataclasses import dataclass
import itertools
from types import MethodType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

from oscar_ascend.offload import state
from test_runtime_native import definitions


ASCEND = "references/vllm-ascend-v0.30.0/vllm_ascend/"
VLLM = "references/vllm-v0.30.0/vllm/"


def _case(monkeypatch):
    funcs = definitions(VLLM + "model_executor/layers/mamba/mamba_utils.py",
        "canonical_cycle_copy_specs", {"MambaCopySpec", "get_conv_copy_spec", "get_temporal_copy_spec"},
        dict(dataclass=dataclass, torch=torch, is_conv_state_dim_first=lambda: False), monkeypatch)
    native = definitions(ASCEND + "patch/worker/patch_mamba_utils.py", "canonical_cycle_preprocess", {
        "_get_state_copy_funcs_for_layer", "_tensor_view_from_data_ptr", "_get_tensor_copy_pairs",
        "_collect_mamba_copy_meta_torch", "_do_mamba_copy_block_torch", "_reset_layerwise_copy_meta",
        "preprocess_mamba", "_postprocess_mamba_align_gpu_cpu_fallback"},
        dict(torch=torch, itertools=itertools, MambaSpec=NS,
             UniformTypeKVCacheSpecs=type("Uniform", (), {}),
             cdiv=lambda a, b: (a+b-1)//b,
             _can_launch_triton_batch_memcpy=lambda: False), monkeypatch)
    native.mamba_utils = NS(collect_mamba_copy_meta=native._collect_mamba_copy_meta_torch)
    group = NS(layer_names=["gdn"], kv_cache_spec=NS(block_size=8,
        num_speculative_blocks=3, mamba_type="gdn"))
    conv = torch.empty(64, 6, 2)
    temporal = torch.empty(64, 2, 2)
    copy_buffers = NS(offset=0, sizes=NS(np=np.zeros(2, dtype=np.int64)),
                      mamba_group_ids=[0], mamba_spec=group.kv_cache_spec)
    accepted_cpu = torch.ones(1, dtype=torch.int32)
    postprocess = NS(block_size=8, mamba_group_ids=[0],
        mamba_state_idx_buf=NS(np=np.zeros(1, dtype=np.int32)),
        num_scheduled_tokens_buf=NS(np=np.zeros(1, dtype=np.int32)),
        num_computed_tokens_buf=NS(np=np.zeros(1, dtype=np.int32)),
        num_draft_tokens_buf=NS(np=np.zeros(1, dtype=np.int32)),
        num_accepted_tokens_out=accepted_cpu)
    runner = NS(device=torch.device("cpu"), cache_config=NS(mamba_cache_mode="align"),
        kv_cache_config=NS(kv_cache_groups=[group]), mamba_state_idx={}, requests={},
        _get_ascend_mamba_state_copy_funcs=lambda: {"gdn": (funcs.get_conv_copy_spec, funcs.get_temporal_copy_spec)},
        compilation_config=NS(static_forward_context={"gdn": NS(kv_cache=(conv, temporal))}),
        input_batch=NS(req_ids=["r"], req_id_to_index={"r": 0},
            num_accepted_tokens_cpu=accepted_cpu.numpy(), prev_req_id_to_index={}),
        num_accepted_tokens=NS(gpu=torch.ones(1, dtype=torch.int32), np=np.ones(1, dtype=np.int32)),
        num_computed_tokens=torch.zeros(1, dtype=torch.int32),
        _get_mamba_bufs=lambda: NS(preprocess=copy_buffers, postprocess_align=postprocess))
    class Event:
        def record(self):
            pass
        def synchronize(self):
            pass
    monkeypatch.setattr(torch.cpu, "Event", Event, raising=False)
    monkeypatch.setattr(state, "_mamba_groups", lambda runner: [(0, group)])
    return runner, native, conv, temporal, copy_buffers, postprocess


@pytest.mark.parametrize("initial_base", [4, 5, 6, 7, 8, 12, 13, 14, 15, 16])
@pytest.mark.parametrize("first_accepted", [1, 2, 3, 4])
def test_repeated_swap_canonical_state_survives_native_preprocess_and_boundary_normalization(
        monkeypatch, initial_base, first_accepted):
    runner, native, conv, temporal, copy_buffers, postprocess = _case(monkeypatch)
    base = initial_base
    canonical = (
        state.CanonicalMambaTensor("gdn", 0, 0,
            torch.arange(base-2, base+1, dtype=torch.float32).repeat_interleave(2)),
        state.CanonicalMambaTensor("gdn", 0, 1, torch.full((4,), float(base))),
    )
    tracker = state.WorkerCheckpointTracker()
    normalizations = []
    for cycle, accepted in enumerate((first_accepted, 5-first_accepted, 2, 4), 1):
        # Alternate allocations, then reuse the first physical range again.
        # Poison every byte before restoring so stale speculative columns
        # cannot accidentally validate a wrong state selection.
        conv.fill_(float("nan"))
        temporal.fill_(float("nan"))
        ids = tuple(range(16 if cycle % 2 else 32, 32 if cycle % 2 else 48))
        blocks = (ids,)
        state.restore_canonical_mamba(runner, canonical, blocks, base, "align")
        runner.requests["r"] = NS(block_ids=blocks, num_computed_tokens=base, prev_num_draft_len=3)
        runner.input_batch.num_accepted_tokens_cpu[0] = 4
        runner.input_batch.prev_req_id_to_index = {"r": 0}
        runner.mamba_state_idx["r"] = 99
        state.reset_restored_cursor(runner, "r")
        assert runner.input_batch.num_accepted_tokens_cpu[0] == 1
        assert "r" not in runner.input_batch.prev_req_id_to_index
        output = NS(num_scheduled_tokens={"r": 4}, scheduled_spec_decode_tokens={"r": [1, 2, 3]},
            finished_req_ids=set(), preempted_req_ids=set(),
            scheduled_cached_reqs=NS(resumed_req_ids=["r"]))
        native.preprocess_mamba(output, runner.kv_cache_config, runner.cache_config,
            runner.mamba_state_idx, runner.input_batch, runner.requests,
            runner.compilation_config.static_forward_context,
            runner._get_ascend_mamba_state_copy_funcs(), copy_buffers)
        native._do_mamba_copy_block_torch(copy_buffers)
        running = runner.mamba_state_idx["r"]
        assert running == (base + 3) // 8
        assert temporal[ids[running]].eq(base).all()
        assert conv[ids[running], :3, 0].tolist() == [base-2, base-1, base]

        # Mark the genuine target forward's K+1 state outcomes, then execute
        # the actual native accepted-state postprocessor before checkpointing.
        conv[ids[running]].copy_(torch.arange(base-1, base+5).float()[:, None].expand(6, 2))
        for index in range(4):
            temporal[ids[running+index]].fill_(base+index+1)
        postprocess.mamba_state_idx_buf.np[0] = running
        postprocess.num_scheduled_tokens_buf.np[0] = 4
        postprocess.num_computed_tokens_buf.np[0] = base
        postprocess.num_draft_tokens_buf.np[0] = 3
        runner.num_accepted_tokens.gpu[0] = accepted
        runner.input_batch.block_table = [NS(get_numpy_array=lambda: np.array([ids]))]
        native._postprocess_mamba_align_gpu_cpu_fallback(
            bufs=runner._get_mamba_bufs(), num_reqs=1,
            num_accepted_tokens_gpu=runner.num_accepted_tokens.gpu,
            num_accepted_tokens_cpu_tensor=postprocess.num_accepted_tokens_out,
            input_batch=runner.input_batch, kv_cache_config=runner.kv_cache_config,
            forward_context=runner.compilation_config.static_forward_context,
            mamba_state_copy_funcs=runner._get_ascend_mamba_state_copy_funcs())
        runner.num_computed_tokens[0] = base
        tracker.record_step(runner, output, generations={"r": 1}, step_id=cycle)
        resolved = tracker.resolve(runner, NS(request_id="r", generation=1,
            mamba_mode="align", num_computed_hint=base))
        committed = base + accepted
        assert resolved.committed_tokens == committed
        assert resolved.mamba[1].values.eq(committed).all()
        assert resolved.mamba[0].values[:6].view(3, 2)[:, 0].tolist() == [committed-2, committed-1, committed]
        normalizations.append(int(postprocess.num_accepted_tokens_out[0]))
        canonical = resolved.mamba
        base = committed
        tracker.forget("r")
    # At least the matrix as a whole exercises both normalized and retained
    # accepted cursors; per-case values must always stay within native width.
    assert all(1 <= count <= 4 for count in normalizations)


@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_restored_identity_bypasses_native_previous_gpu_correction(monkeypatch, accepted):
    mapping = definitions(VLLM + "v1/worker/gpu_model_runner.py", "canonical_resume_previous_map",
        set(), {}, monkeypatch, methods=[("GPUModelRunner", "_compute_prev_positions")])
    native = definitions(ASCEND + "worker/model_runner_v1.py", "canonical_resume_accepted_map",
        set(), {"np": np}, monkeypatch, methods=[("NPUModelRunner", "_sync_num_accepted_tokens")])
    correction = definitions(ASCEND + "spec_decode/utils.py", "canonical_resume_gpu_correction",
        {"update_num_computed_tokens_for_batch_change"}, {"torch": torch}, monkeypatch)
    # Previous batch A,R; immediately preempted/restored R is now first.
    # R's checkpoint is already canonical at 500 and must not get another
    # correction based on its old GPU slot (300 plus stale valid_count 2).
    runner = NS(use_async_scheduling=True,
        input_batch=NS(req_ids=["R", "A"], req_id_to_index={"R": 0, "A": 1},
            prev_req_id_to_index={"A": 0, "R": 1},
            num_accepted_tokens_cpu=np.array([8, 9], dtype=np.int32)),
        prev_positions=NS(np=np.empty(2, dtype=np.int64)),
        num_accepted_tokens=NS(np=np.array([accepted, 2], dtype=np.int32)),
        requests={"R": NS(prev_num_draft_len=3)}, mamba_state_idx={"R": 17})
    state.reset_restored_cursor(runner, "R")
    runner._compute_prev_positions = MethodType(mapping._compute_prev_positions, runner)
    runner._compute_prev_positions(2)
    native._sync_num_accepted_tokens(runner, 2, has_prev_mapping=True)
    assert runner.prev_positions.np.tolist() == [-1, 0]
    assert runner.num_accepted_tokens.np.tolist() == [1, accepted]

    computed = torch.tensor([100, 300], dtype=torch.int32)
    accepted_gpu = torch.from_numpy(runner.num_accepted_tokens.np.copy())
    correction.update_num_computed_tokens_for_batch_change(
        computed, accepted_gpu, torch.from_numpy(runner.prev_positions.np),
        torch.tensor([accepted, 2], dtype=torch.int32),
        torch.tensor([3, 3], dtype=torch.int32),
        torch.tensor([500, 104], dtype=torch.int32))
    assert computed.tolist() == [500, 100 + accepted]
    assert accepted_gpu.tolist() == [1, accepted]
    # Deferred CPU corrections use the same original index for A; R's old
    # identity is absent and cannot receive a second speculative correction.
    assert runner.input_batch.prev_req_id_to_index == {"A": 0}
