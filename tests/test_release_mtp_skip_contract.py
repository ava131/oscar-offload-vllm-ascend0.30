"""Archive #37-49/#157-163/#179: skipped draft forwards leave history holes.

Execute pinned v0.30 gate, skip and first-pass preparation unchanged. The tag
ledger below models only which logical rows a forward can materialize; it is
not an NPU writer/reader or a reproduction of the reported device Trap.
"""
import copy
from enum import Enum
from types import MethodType, SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.lifecycle import causal_segments
from oscar_ascend.integration.draft_discard import (
    later_draft_lengths_copy, later_draft_slot_copy, native_draft_scope)
from test_mtp_logical_slots import _case
from test_runtime_native import definitions


ASCEND = "references/vllm-ascend-v0.30.0/vllm_ascend/"
VLLM = "references/vllm-v0.30.0/vllm/"


def _native_runner(monkeypatch, limit):
    native = definitions(
        ASCEND + "worker/model_runner_v1.py", "release_mtp_skip_contract", set(),
        {"torch": torch, "AscendDSparkProposer": type("DSpark", (), {})},
        monkeypatch, methods=[("NPUModelRunner", name) for name in (
            "_num_drafter_query_tokens", "_input_fits_in_drafter", "_skip_drafting")])
    calls = []
    runner = NS(
        speculative_config=NS(use_dflash=lambda: False), num_spec_tokens=3,
        effective_drafter_max_model_len=limit, device="cpu",
        valid_sampled_token_count_event=object(), requests={},
        input_batch=NS(req_ids=["long", "short"]),
        discard_request_indices=NS(gpu=torch.empty(0, dtype=torch.int32)),
        num_discarded_requests=0, parallel_config=NS(data_parallel_size=1),
        drafter=NS(prepare_next_token_ids_padded=lambda *args: (
            torch.tensor([10, 20]), torch.tensor([1, 1]))),
        _drafter_runs_model_forward=lambda: True,
        _copy_valid_sampled_token_count=lambda *args: calls.append("accepted"),
        _copy_draft_token_ids_to_cpu=lambda *args, **kwargs: calls.append(kwargs),
    )
    for name in ("_num_drafter_query_tokens", "_input_fits_in_drafter", "_skip_drafting"):
        setattr(runner, name, MethodType(getattr(native, name), runner))
    return runner, calls


@pytest.mark.parametrize("limit", [32768, 262144])
def test_native_batch_skip_does_not_maintain_short_peer_draft_history(monkeypatch, limit):
    runner, calls = _native_runner(monkeypatch, limit)
    # A short peer is far below the limit, but one boundary row stops every
    # draft forward. _skip_drafting preserves sampler bookkeeping, not KV.
    assert not runner._input_fits_in_drafter(NS(max_seq_len=limit - 2))
    runner._skip_drafting(NS(), torch.tensor([[10], [20]]))
    assert runner._draft_token_ids.tolist() == [[0, 0, 0], [0, 0, 0]]
    assert calls == ["accepted", {"zeros_only": True}]

    # The short peer commits one token while drafting is skipped. Next time,
    # native first-pass preparation submits only the newly scheduled chunk;
    # it does not replay/re-prefill the short peer's missed position 1000.
    native = definitions(
        ASCEND + "spec_decode/llm_base_proposer.py", "release_mtp_first_after_skip", set(),
        {"torch": torch}, monkeypatch,
        methods=[("AscendSpecDecodeBaseProposer", "set_inputs_first_pass")])
    written = set(range(1000))
    positions = torch.arange(1001, 1005)
    common = NS(query_start_loc=torch.tensor([0, 4]), seq_lens=torch.tensor([1005]),
                slot_mapping=positions.clone())
    proposer = NS(
        needs_extra_input_slots=False, runner=NS(dcp_manager=None),
        input_ids=torch.empty(4, dtype=torch.int64), hidden_states=torch.empty(4, 2),
        _set_positions=lambda count, value: None,
    )
    count, sample, returned, cp = native.set_inputs_first_pass(
        proposer, torch.arange(4), torch.tensor([99]), positions,
        torch.zeros(4, 2), torch.tensor([3]), common, torch.tensor([0]))
    assert count == 4 and returned is common and cp is None
    assert sample.tolist() == [3]
    written.update(returned.slot_mapping.tolist())
    recent_begin, recent_end = causal_segments(1001, 1001, 64, 256)[2]
    assert 1000 in range(recent_begin, recent_end)
    assert 1000 not in written  # frozen exact-window reader must reject it.
    assert runner._input_fits_in_drafter(NS(max_seq_len=1005))


def test_draft_limit_can_remain_smaller_than_target_limit(monkeypatch):
    native = definitions(
        VLLM + "config/speculative.py", "release_independent_draft_limit", set(),
        {"logger": NS(info=lambda *args: None)}, monkeypatch,
        methods=[("SpeculativeConfig", "_maybe_override_draft_max_model_len")])
    determine = native._maybe_override_draft_max_model_len
    assert determine(None, 32768, 262144) == 32768
    assert determine(None, 262144, 262144) == 262144
    assert determine(16384, 32768, 262144) == 16384


def test_relaxing_batch_gate_alone_is_unsafe_for_negative_mrope_boundary(monkeypatch):
    """Do not "fix" skipped KV by bypassing the gate without a boundary policy.

    Native pads by model coordinate. OSCAR indexes KV by logical ordinal. At
    the maximum context those can disagree; this remains a strict live-row
    error and cannot silently be relabeled as native discard.
    """
    class Mode(Enum):
        NONE = 0
        FULL = 1

    native = definitions(
        ASCEND + "spec_decode/llm_base_proposer.py", "release_mtp_boundary_update", set(),
        {"torch": torch, "CUDAGraphMode": Mode, "PADDING_SLOT_ID": -1,
         "AscendAttentionState": NS(SpecDecoding=object())}, monkeypatch,
        methods=[("AscendSpecDecodeBaseProposer", "attn_update_stack_num_spec_norm")])
    proposer, common = _case()
    proposer.max_model_len = 128
    proposer.sliding_window = None
    proposer.token_arange_np = proposer.token_arange_np.numpy()
    proposer.shallow_copy_metadata = copy.copy
    proposer._common_attn_metadata_for_draft_group = lambda cad, *args: cad

    def build(cad, index):
        slots = later_draft_slot_copy(cad, draft_index=index)
        lengths = later_draft_lengths_copy(cad, slots, draft_index=index)
        return NS(slot_mapping=slots, seq_lens=lengths)

    group = NS(get_metadata_builder=lambda: NS(build_for_drafting=build))
    positions = torch.full((3, 1), 127 - 17, dtype=torch.int64)
    with native_draft_scope(proposer, common=common,
                            rejected_tokens=torch.tensor([0]), native_corrects_lengths=True):
        _, metadata = native.attn_update_stack_num_spec_norm(
            proposer, 1, common, 1, 4, positions, Mode.NONE, attn_group=group)
    assert positions[0, 0].item() == 111
    assert proposer.slot_mapping_group[1][0].item() >= 0  # native did not pad.
    assert metadata.slot_mapping[0].item() >= 0  # no fabricated discard.
    assert metadata.seq_lens[0].item() == 0  # strict invalid logical position.
