"""Archive #37-49/#127/#128/#157/#163/#171/#179/#180: resume row ownership.

Run pinned MRV1's real previous-row mapping and accepted-count publication.
The CPU D2H completion stand-in controls timing; it is not an NPU DMA test.
"""
from dataclasses import dataclass
from types import MethodType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

from oscar_ascend.offload.state import reset_restored_cursor
from test_runtime_native import definitions


@pytest.fixture
def native(monkeypatch):
    mapping = definitions(
        "references/vllm-v0.30.0/vllm/v1/worker/gpu_model_runner.py",
        "offload_restore_previous_rows", set(), {}, monkeypatch,
        methods=[("GPUModelRunner", "_compute_prev_positions")])
    sync = definitions(
        "references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py",
        "offload_restore_native_accepted", set(), {"np": np}, monkeypatch,
        methods=[("NPUModelRunner", "_sync_num_accepted_tokens")])
    copies = definitions(
        "references/vllm-v0.30.0/vllm/model_executor/layers/mamba/mamba_utils.py",
        "offload_restore_native_temporal", {"MambaCopySpec", "get_temporal_copy_spec"},
        {"dataclass": dataclass, "torch": torch}, monkeypatch)
    return mapping, sync, copies


@pytest.mark.parametrize("completion", ["before_reset", "after_reset"])
@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
@pytest.mark.parametrize("legacy_write", [False, True])
def test_resumed_row_does_not_clobber_another_requests_previous_count(
        native, completion, accepted, legacy_write):
    mapping, sync, copies = native
    # Previous order is A,B. The scheduler removes/reorders rows, admits a
    # restored R at row zero, and keeps A at row one. R can also have a stale
    # previous identity after an immediately resumed preemption.
    previous = np.array([accepted, 2], dtype=np.int32)
    cpu = np.full(4, 99, dtype=np.int32)
    runner = NS(
        use_async_scheduling=True,
        num_accepted_tokens=NS(np=cpu),
        prev_positions=NS(np=np.empty(2, dtype=np.int32)),
        input_batch=NS(req_ids=["R", "A"], req_id_to_index={"R": 0, "A": 1},
            prev_req_id_to_index={"A": 0, "B": 1, "R": 1},
            num_accepted_tokens_cpu=np.array([7, 8], dtype=np.int32)),
        requests={"R": NS(prev_num_draft_len=3)}, mamba_state_idx={"R": 9})
    runner._compute_prev_positions = MethodType(mapping._compute_prev_positions, runner)
    if completion == "before_reset":
        cpu[:2] = previous

    reset_restored_cursor(runner, "R")
    if legacy_write:
        # Negative control reinstates the old current-row write into a
        # previous-row buffer. An already-completed D2H cannot repair it.
        cpu[runner.input_batch.req_id_to_index["R"]] = 1
    if completion == "after_reset":
        cpu[:2] = previous  # native event.synchronize completes pending D2H

    runner._compute_prev_positions(2)
    assert runner.prev_positions.np.tolist() == [-1, 0]
    sync._sync_num_accepted_tokens(runner, 2, has_prev_mapping=True)
    expected_a = 1 if legacy_write and completion == "before_reset" else accepted
    assert cpu[:2].tolist() == [1, expected_a]
    assert runner.input_batch.num_accepted_tokens_cpu.tolist() == [1, expected_a]
    assert runner.requests["R"].prev_num_draft_len == 0
    assert "R" not in runner.mamba_state_idx

    # These counts select real native GDN temporal state columns. The legacy
    # path can select column zero instead of the previously accepted column.
    states = torch.arange(8, dtype=torch.float32).reshape(8, 1)
    spec = copies.get_temporal_copy_spec(states, list(range(8)), 0, expected_a)
    offset = (spec.start_addr - states.data_ptr()) // states.element_size()
    assert states.view(-1)[offset].item() == expected_a - 1
    if not legacy_write:
        assert expected_a == accepted


def test_multiple_restores_preserve_reordered_live_requests(native):
    mapping, sync, _ = native
    runner = NS(
        use_async_scheduling=True, num_accepted_tokens=NS(np=np.array([4, 3, 2, 1])),
        prev_positions=NS(np=np.empty(4, dtype=np.int32)),
        input_batch=NS(req_ids=["R", "B", "S", "A"],
            req_id_to_index={"R": 0, "B": 1, "S": 2, "A": 3},
            prev_req_id_to_index={"A": 0, "B": 1, "C": 2},
            num_accepted_tokens_cpu=np.array([7, 8, 9, 10])),
        requests={rid: NS(prev_num_draft_len=3) for rid in ("R", "S")},
        mamba_state_idx={"R": 5, "S": 6})
    for rid in ("R", "S"):
        reset_restored_cursor(runner, rid)
    mapping._compute_prev_positions(runner, 4)
    sync._sync_num_accepted_tokens(runner, 4, has_prev_mapping=True)
    assert runner.num_accepted_tokens.np.tolist() == [1, 3, 1, 4]


@pytest.mark.parametrize("previous_mapping", [None, {}])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_resume_without_previous_mapping_uses_native_new_row_rule(
        native, previous_mapping, asynchronous):
    _, sync, _ = native
    runner = NS(use_async_scheduling=asynchronous,
        input_batch=NS(req_id_to_index={"R": 0}, prev_req_id_to_index=previous_mapping,
            num_accepted_tokens_cpu=np.array([7])),
        num_accepted_tokens=NS(np=np.array([4])), requests={"R": NS(prev_num_draft_len=3)},
        mamba_state_idx={"R": 2})
    reset_restored_cursor(runner, "R")
    sync._sync_num_accepted_tokens(runner, 1, has_prev_mapping=False)
    assert runner.num_accepted_tokens.np.tolist() == [1]


@pytest.mark.parametrize("legacy_write", [False, True])
def test_native_decode_prefill_reorder_preserves_live_gdn_cursor(
        native, monkeypatch, legacy_write):
    """A finished row plus restored prefill reaches the bug via native sorting.

    GPU position correction uses its independent valid-count input and can
    remain correct even while GDN preprocess receives a corrupted CPU cursor.
    This distinguishes a proven state-column error from an assumed slot error.
    """
    mapping, sync, copies = native
    reorder = definitions(
        "references/vllm-v0.30.0/vllm/v1/attention/backends/utils.py",
        "restore_native_decode_prefill_order", {"reorder_batch_to_split_decodes_and_prefills"},
        {"np": np}, monkeypatch)
    correction = definitions(
        "references/vllm-ascend-v0.30.0/vllm_ascend/spec_decode/utils.py",
        "restore_reordered_position_correction", {"update_num_computed_tokens_for_batch_change"},
        {"torch": torch}, monkeypatch)
    # Old rows were [finished A, live C]. R fills A's freed row before the
    # real backend reorder moves C's short decode ahead of R's resumed prefill.
    batch = NS(req_ids=["R", "C"], req_id_to_index={"R": 0, "C": 1},
        prev_req_id_to_index={"A": 0, "C": 1},
        num_computed_tokens_cpu=np.array([37334, 104], dtype=np.int32),
        num_prompt_tokens=np.array([40000, 100], dtype=np.int32),
        num_accepted_tokens_cpu=np.array([1, 4], dtype=np.int32))

    def swap_current_rows(left, right):
        # InputBatch owns only current rows; runner's previous D2H snapshot
        # must not follow this swap. Token/model buffers are outside this test.
        batch.req_ids[left], batch.req_ids[right] = batch.req_ids[right], batch.req_ids[left]
        for array in (batch.num_computed_tokens_cpu, batch.num_prompt_tokens,
                      batch.num_accepted_tokens_cpu):
            array[[left, right]] = array[[right, left]]
        batch.req_id_to_index = {rid: index for index, rid in enumerate(batch.req_ids)}

    batch.swap_states = swap_current_rows
    previous_counts = np.array([2, 4], dtype=np.int32)
    runner = NS(use_async_scheduling=True, input_batch=batch,
        num_accepted_tokens=NS(np=previous_counts), prev_positions=NS(np=np.empty(2, dtype=np.int32)),
        requests={"R": NS(prev_num_draft_len=3)}, mamba_state_idx={"R": 17})
    assert reorder.reorder_batch_to_split_decodes_and_prefills(
        batch, NS(num_scheduled_tokens={"R": 66, "C": 4}), decode_threshold=4)
    assert batch.req_ids == ["C", "R"]
    assert previous_counts.tolist() == [2, 4]

    reset_restored_cursor(runner, "R")
    if legacy_write:
        previous_counts[batch.req_id_to_index["R"]] = 1
    mapping._compute_prev_positions(runner, 2)
    assert runner.prev_positions.np.tolist() == [1, -1]
    sync._sync_num_accepted_tokens(runner, 2, has_prev_mapping=True)
    expected_c = 1 if legacy_write else 4
    assert batch.num_accepted_tokens_cpu.tolist() == [expected_c, 1]

    # The exact Ascend correction does not use that CPU accepted count to
    # compute positions. It preserves the canonical restored cursor and the
    # live request's valid-count correction in either control branch.
    computed = torch.tensor([900, 100], dtype=torch.int32)  # previous A,C order
    gpu_accepted = torch.from_numpy(previous_counts.copy())
    correction.update_num_computed_tokens_for_batch_change(
        computed, gpu_accepted, torch.from_numpy(runner.prev_positions.np),
        torch.tensor([2, 4], dtype=torch.int32), torch.tensor([3, 3], dtype=torch.int32),
        torch.from_numpy(batch.num_computed_tokens_cpu))
    assert computed.tolist() == [104, 37334]
    assert gpu_accepted.tolist() == [4, 1]
    assert batch.num_accepted_tokens_cpu.tolist() == [expected_c, 1]

    states = torch.arange(8, dtype=torch.float32).reshape(8, 1)
    spec = copies.get_temporal_copy_spec(states, list(range(8)), 0,
                                         int(batch.num_accepted_tokens_cpu[0]))
    offset = (spec.start_addr - states.data_ptr()) // states.element_size()
    assert states.view(-1)[offset].item() == (0 if legacy_write else 3)
