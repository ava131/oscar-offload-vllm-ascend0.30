"""Archive #37-49/#94/#95/#127/#128/#157/#163/#171/#179/#180: transfer evidence.

Run the production all-TP receipt joins with real CPU byte-store transfers.
A logical completion is one checkpoint, not one TP shard or proof of model
admission. These host tests do not establish NPU or memcache SDK acceptance.
"""
from types import SimpleNamespace as NS

import pytest

from test_offload_cleanup import deliver, saved_tp_swap
from test_offload_native_bridge import (
    bridge_module, connector_pair, scheduler_for, scheduled,
)


def completions(capsys, action):
    return [line for line in capsys.readouterr().out.splitlines()
            if "KV_OFFLOAD_SWAP_COMPLETE" in line and f"action={action}" in line]


def test_save_completion_waits_for_last_unique_tp_receipt(bridge_module, monkeypatch, capsys):
    sender, _, _, _, _, _, _, receipts, _ = saved_tp_swap(bridge_module, monkeypatch)
    capsys.readouterr()
    deliver(sender, receipts[0])
    assert not completions(capsys, "save")
    deliver(sender, receipts[0])
    assert not completions(capsys, "save")
    deliver(sender, receipts[1])
    lines = completions(capsys, "save")
    assert len(lines) == 1
    assert "request=r" in lines[0] and "tokens=8" in lines[0] and "ranks=2/2" in lines[0]
    assert "discarded=false" in lines[0]
    # The snapshot remains in the scheduler ledger until load/discard. A
    # duplicate full aggregate must not report another logical completion.
    deliver(sender, receipts[0].aggregate(receipts[1]))
    assert not completions(capsys, "save")


@pytest.mark.parametrize("cancel_during_load", [False, True])
def test_restore_completion_joins_tp_once_even_when_request_is_cancelled(
        bridge_module, monkeypatch, capsys, cancel_during_load):
    sender, worker, _, _, request, _, snapshot, receipts, store = saved_tp_swap(
        bridge_module, monkeypatch)
    deliver(sender, receipts[0].aggregate(receipts[1]))
    sender.update_state_after_alloc(request, ((0, 12, 13), (10, 11, 12, 13)), 8)
    metadata = sender.build_connector_meta(scheduled(1, ()))
    worker.metadata = metadata
    capsys.readouterr()

    worker.rank = 0
    worker.start_load_kv(None)
    first = worker.build_connector_worker_meta()
    deliver(sender, first)
    assert not completions(capsys, "restore")
    deliver(sender, first)
    assert not completions(capsys, "restore")
    assert snapshot.identity in sender._swap_payloads and store.objects
    if cancel_during_load:
        sender.scheduler_state.finish(request.request_id)
        assert snapshot.identity in sender._swap_payloads and store.objects

    worker.rank = 1
    worker.start_load_kv(None)
    second = worker.build_connector_worker_meta()
    deliver(sender, second)
    lines = completions(capsys, "restore")
    assert len(lines) == 1
    assert "request=r" in lines[0] and "tokens=8" in lines[0] and "ranks=2/2" in lines[0]
    assert f"discarded={str(cancel_during_load).lower()}" in lines[0]
    assert "admitted" not in lines[0] and "consumed" not in lines[0]
    # The final receipt proves all copies finished, even if cancellation
    # prevents native model admission. Payload cleanup still happens normally.
    assert snapshot.identity not in sender._swap_payloads and not store.objects
    deliver(sender, first.aggregate(second))
    assert not completions(capsys, "restore")


def test_cancelled_save_is_reported_once_only_after_all_writers_finish(
        bridge_module, monkeypatch, capsys):
    sender, _, _, _, request, pages, snapshot, receipts, store = saved_tp_swap(
        bridge_module, monkeypatch)
    sender.request_finished_all_groups(request, pages["r"])
    capsys.readouterr()
    deliver(sender, receipts[0])
    assert not completions(capsys, "save")
    assert snapshot.identity in sender._swap_payloads and store.objects
    deliver(sender, receipts[1])
    lines = completions(capsys, "save")
    assert len(lines) == 1 and "discarded=true" in lines[0]
    assert snapshot.identity not in sender._swap_payloads and not store.objects
    deliver(sender, receipts[0].aggregate(receipts[1]))
    assert not completions(capsys, "save")


def test_zero_token_snapshot_reports_no_data_transfer_completion(
        bridge_module, monkeypatch, capsys):
    sender, worker, _, _, _, store = connector_pair(bridge_module, monkeypatch, "none")
    sender.world_size = worker.world_size = 2
    _, request, _ = scheduler_for(sender, "none", tokens=10)
    sender.scheduler_state.world_size = 2
    request.num_computed_tokens = 0
    sender.scheduler_state.before_preempt(request)
    metadata = sender.build_connector_meta(NS(num_scheduled_tokens={}, scheduled_spec_decode_tokens={}))
    capsys.readouterr()
    for rank in range(2):
        worker.rank = rank
        worker.handle_preemptions(metadata)
        receipt = worker.build_connector_worker_meta()
        assert receipt.acknowledgements[0].committed_tokens == 0
        deliver(sender, receipt)
    assert not store.objects and store.put_calls == 0
    assert not completions(capsys, "save")
