"""Archive #86/#97/#127/#128/#157/#163/#171/#179/#180: stale checkpoint fencing.

Run the production identity, publication and lookup against actual CPU payload
bytes. Old objects remain in the store, but their producer protocol must not
be accepted after a lifecycle repair. This is not NPU/SDK DMA acceptance.
"""
import hashlib
import json
from types import SimpleNamespace as NS

from oscar_ascend.offload.identity import CHECKPOINT_PROTOCOL, build_namespace_identity
from oscar_ascend.offload.scheduler import OffloadSchedulerState
from test_offload_identity import namespace_case
from test_offload_native_bridge import (
    bridge_module, connector_pair, native_postprocess, scheduled, scheduler_for,
)


def _identity(case, layouts=None, *, world=4, rank=0):
    config, exports, rotations, _ = case
    return build_namespace_identity(
        dict(config, tensor_parallel_size=world), exports if layouts is None else layouts,
        tp_rank=rank, tp_size=world, rotation_path=rotations)


def _legacy_digest(identity):
    # Reconstruct the exact pre-repair producer manifest, not a new config
    # with an arbitrary changed model/PT/format value.
    manifest = identity.manifest
    del manifest["checkpoint_protocol"]
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def test_protocol_namespace_is_stable_for_restarts_and_all_tp_ranks(namespace_case):
    first = _identity(namespace_case)
    assert first.manifest["checkpoint_protocol"] == CHECKPOINT_PROTOCOL
    assert first.manifest["schema"] == "oscar-vllm-v0.30-physical-cache-v1"
    assert first.digest != _legacy_digest(first)
    # No process/session identifier participates, so the repaired producer can
    # still reuse its prefixes after restart and across the complete TP world.
    restarted = [_identity(namespace_case, rank=rank) for rank in range(4)]
    assert {item.digest for item in restarted} == {first.digest}
    assert len({item.shard_key("state") for item in restarted}) == 4


def test_old_complete_payloads_miss_until_current_protocol_publishes(
        namespace_case, bridge_module, monkeypatch):
    sender, worker, runner, _, group, store = connector_pair(
        bridge_module, monkeypatch, "align")
    current = _identity(namespace_case, worker.exports, world=1)
    legacy = _legacy_digest(current)
    sender.namespace = worker.namespace = legacy
    scheduler, request, pages = scheduler_for(sender, "align", tokens=12, prompt=12)
    scheduler._oscar_prefix_checkpoint_policy = NS(
        alignment_tokens=4, terminal_position=lambda count: 8)
    request.num_computed_tokens = 4
    runner.num_computed_tokens[0] = 4
    runner.mamba_state_idx["r"] = 3
    runner.requests["r"] = NS(block_ids=pages["r"], prev_num_draft_len=0)

    def publish():
        output = scheduled(4, ())
        output.kv_connector_metadata = sender.build_connector_meta(output)
        assert len(output.kv_connector_metadata.prefixes) == 1
        native_postprocess(monkeypatch, runner, group, pages["r"][1], 1,
                           base=4, count=4, spec=0)
        worker.metadata = output.kv_connector_metadata
        worker.wait_for_save()
        worker.observe_and_save(runner, None, output)
        sender.update_connector_output(NS(
            kv_connector_worker_meta=worker.build_connector_worker_meta()))
        return output

    legacy_output = publish()
    legacy_plan = legacy_output.kv_connector_metadata.prefixes[0]
    old_index = sender._prefix_index_key(legacy_plan.base_key)
    old_manifest = sender.metadata_client.get(old_index)
    old_objects = dict(store.objects)
    assert old_objects and old_manifest and all(old_objects.values())
    # Negative control: the old identity really selects this complete payload.
    assert sender.get_num_new_matched_tokens(request, 0) == (8, False)

    sender.namespace = worker.namespace = current.digest
    sender._prefix_matches.clear()
    assert sender.get_num_new_matched_tokens(request, 0) == (0, False)
    # Isolation must not delete shared objects or depend on an SDK flush.
    assert store.objects == old_objects
    assert sender.metadata_client.get(old_index) == old_manifest

    current_output = publish()
    new_index = sender._prefix_index_key(
        current_output.kv_connector_metadata.prefixes[0].base_key)
    assert new_index != old_index
    assert sender.get_num_new_matched_tokens(request, 0) == (8, False)
    assert all(store.objects[key] == value for key, value in old_objects.items())

    # A new scheduler connector (new session and empty local lookup state)
    # can still reuse the repaired producer's checkpoint after restart.
    restarted = object.__new__(bridge_module.OscarAscendStoreConnector)
    restarted.namespace = _identity(namespace_case, worker.exports, world=1).digest
    restarted.session = "a-different-server-session"
    restarted.world_size = sender.world_size
    restarted.geometry = sender.geometry
    restarted._prefix_view = "shared"
    restarted._prefix_matches = {}
    restarted.metadata_client = sender.metadata_client
    restarted.transport = sender.transport
    restarted.scheduler_state = OffloadSchedulerState(scheduler)
    again = NS(**vars(request))
    again.request_id = "again"
    scheduler.requests[again.request_id] = again
    restarted.load_async = False
    assert restarted.get_num_new_matched_tokens(again, 0) == (8, False)
    assert restarted._prefix_matches[again.request_id].base_key.startswith("prefix/data/")
