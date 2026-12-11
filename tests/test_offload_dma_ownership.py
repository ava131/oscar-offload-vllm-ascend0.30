"""Archive #37-49/#127/#128/#157/#163/#171/#179/#180: restore page ownership.

The production connector and pointer transport move actual CPU tensor bytes.
Pinned native accepted-state copy decisions supply the canonical GDN payload.
This checks scatter destinations and shared/null-page preservation, not NPU
stream execution or the deployed memcache SDK's DMA completion semantics.
"""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.offload.plans import PayloadPlan
from oscar_ascend.offload.scheduler import RequestSnapshot, token_digest
from test_offload_async_load import wait_until
from test_offload_native_bridge import (
    bridge_module, connector_pair, native_postprocess, scheduled,
)


@pytest.mark.parametrize("load_async", [False, True])
def test_restore_writes_only_remote_suffix_and_live_gdn_destination(
        bridge_module, monkeypatch, load_async):
    sender, worker, runner, tensors, group, store = connector_pair(
        bridge_module, monkeypatch, "align")
    source_ids = ((9, 10), (1, 2, 3, 4, 5, 6, 7, 8))
    runner.requests["r"] = NS(block_ids=source_ids, prev_num_draft_len=3)
    runner.num_accepted_tokens.gpu[0] = 2
    native_postprocess(monkeypatch, runner, group, source_ids[1], 2)
    worker.tracker.record_step(runner, scheduled(), generations={"r": 1}, step_id=1)
    snapshot = RequestSnapshot("r", 1, 1, 0, source_ids, 10, 3, 9,
                               token_digest(range(9)), "align")
    resolved = worker.tracker.resolve(runner, snapshot, clone=False)
    assert resolved.committed_tokens == 8
    saved = PayloadPlan("r", 1, 1, 0, 8, source_ids, "private-saved-checkpoint")
    worker._save_resolved(saved, resolved)

    full_tensors, conv, temporal = tensors
    expected_suffix = tuple(t[10].clone() for t in full_tensors)
    expected_conv = resolved.mamba[0].values.clone()
    expected_temporal = resolved.mamba[1].values.clone()

    # Four local tokens reuse physical FULL page 9, which may be shared by
    # other requests. Its bytes must not be overwritten by the remote GET.
    # GDN's skipped history points at null page 0; only final state page 10
    # is live. The tail allocations are lookahead and must remain untouched.
    destination = ((9, 12, 13), (0, 0, 0, 10, 11, 12, 13))
    plan = replace(saved, block_ids=destination, local_tokens=4)
    for tensor in full_tensors:
        tensor[12].fill_(-57)
    conv[10].fill_(-71)
    temporal[10].fill_(-83)
    before_full = tuple(t.clone() for t in full_tensors)
    before_conv, before_temporal = conv.clone(), temporal.clone()
    worker._init_load_state(load_async)
    worker.metadata = NS(restores=(plan,), retired_loads=())
    try:
        worker.start_load_kv(None)
        if load_async:
            wait_until(lambda: bool(worker._load_queue._completed))
            assert worker.get_finished(set()) == (set(), {"r"})
        for tensor, expected, before in zip(full_tensors, expected_suffix, before_full):
            assert torch.equal(tensor[12], expected)
            untouched = [page for page in range(tensor.shape[0]) if page != 12]
            assert torch.equal(tensor[untouched], before[untouched])

        actual_conv = conv[10].flatten()
        assert torch.equal(actual_conv[:expected_conv.numel()], expected_conv)
        assert torch.count_nonzero(actual_conv[expected_conv.numel():]) == 0
        assert torch.equal(temporal[10].flatten(), expected_temporal)
        untouched = [page for page in range(conv.shape[0]) if page != 10]
        assert torch.equal(conv[untouched], before_conv[untouched])
        assert torch.equal(temporal[untouched], before_temporal[untouched])
        # In particular, every FULL component's shared local prefix, GDN null
        # page and both families' unconsumed lookahead pages are unchanged.
        assert worker._loading_request_ids == set()
    finally:
        if worker._load_queue is not None:
            worker._load_queue.shutdown()
