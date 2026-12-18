"""Exercise v0.30 connector polling, native preemption, and all-rank admission."""
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field
import enum
import functools
import logging
import sys
from threading import Event
from types import MethodType, SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy
from oscar_ascend.offload.plans import PayloadPlan, snapshot_key
from oscar_ascend.offload.scheduler import OffloadSchedulerState, SnapshotAck
from test_runtime_native import definitions, load_our_module

VLLM = "references/vllm-v0.30.0/vllm/"
NATIVE_SCHEDULER = VLLM + "v1/core/sched/scheduler.py"
LOGGER = logging.getLogger(__name__)


@pytest.fixture
def connector_module(monkeypatch):
    definitions(VLLM + "distributed/kv_transfer/kv_connector/v1/base.py",
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        {"KVConnectorRole", "KVConnectorMetadata", "KVConnectorHandshakeMetadata",
         "KVConnectorTransferResults", "KVConnectorWorkerMetadata", "KVConnectorBase_V1", "SupportsHMA"},
        dict(ABC=ABC, abstractmethod=abstractmethod, enum=enum, dataclass=dataclass, field=field,
             logger=LOGGER),
        monkeypatch)
    return load_our_module("oscar_ascend.offload.connector", monkeypatch)


def test_preemption_drains_native_inflight_tokens_before_swap_admission(connector_module, monkeypatch):
    native = definitions(NATIVE_SCHEDULER, "release_preempt_swap", set(),
        {"RequestStatus": NS(RUNNING="running", PREEMPTED="preempted")}, monkeypatch,
        methods=[("Scheduler", "_preempt_request")])
    source_pages = ((3, 4), (7, 8))
    actions = []
    class Scheduler:
        _preempt_request = native._preempt_request

        def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
            return True

        def _update_request_as_session(self, session, update):
            pass

        def _free_request_blocks(self, request):
            actions.append(self.connector.scheduler_state._requests[request.request_id].snapshot.block_ids)

    monkeypatch.setattr(plugin, "_patches", [])
    plugin._patch_offload_scheduler(NS(Scheduler=Scheduler))
    scheduler = Scheduler()
    scheduler.kv_cache_manager = NS(get_blocks=lambda rid: source_pages)
    scheduler.parallel_config = NS(tensor_parallel_size=2)
    scheduler.cache_config = NS(mamba_cache_mode="align")
    scheduler.encoder_cache_manager = NS(free=lambda request: None)
    scheduler.waiting = NS(prepend_request=lambda request: None)
    scheduler.log_stats = False
    scheduler.reset_preempted_req_ids = set()
    scheduler._inflight_prefills = NS(discard=lambda request: None)
    request = NS(request_id="r", num_computed_tokens=8, num_prompt_tokens=8,
                 num_stale_output_tokens=0, drop_stale_output=False, num_in_flight_tokens=2,
                 num_preemptions=0, status="running", spec_token_ids=[7],
                 all_token_ids=list(range(8)))
    scheduler.requests = {"r": request}
    connector = object.__new__(connector_module.OscarAscendStoreConnector)
    connector._init_load_state(True)
    scheduler.connector = connector
    state = connector.scheduler_state = OffloadSchedulerState(scheduler)
    prior = NS(num_scheduled_tokens={"r": 2})
    state.begin_step(prior)
    scheduler._preempt_request(request, 0, drop_stale_output=connector.requires_kv_delivery)
    assert not request.drop_stale_output and request.num_stale_output_tokens == 2
    assert actions == [source_pages] and scheduler.reset_preempted_req_ids == {"r"}
    snapshot, = state.drain_preemptions()
    for rank in range(2):
        state.acknowledge(SnapshotAck(*snapshot.identity, 8, rank, "private"))
    assert state.match_resume(request, 0) == (None, False)
    request.all_token_ids.append(8)
    state.after_output(prior)
    assert state.match_resume(request, 0) == (8, False)


def test_skip_reading_external_prefix_honors_request_policy(connector_module):
    connector = object.__new__(connector_module.OscarAscendStoreConnector)
    connector.namespace = "registered"
    connector.scheduler_state = NS(scheduler=object(), match_resume=lambda req, local: None)
    connector._prefix_matches = {"r": object()}
    assert connector.get_num_new_matched_tokens(
        NS(request_id="r", skip_reading_prefix_cache=True), 0) == (0, False)
    assert not connector._prefix_matches


def test_colocated_store_chunks_to_joint_boundary_and_keeps_warm_verifier(monkeypatch):
    def cold_split(scheduler, request, count, local, external):
        return count
    ascend = definitions("references/vllm-ascend-v0.30.0/vllm_ascend/patch/platform/"
                         "patch_mamba_block_aligned_split.py", "release_store_split",
        {"_mamba_block_aligned_split"}, dict(functools=functools,
            _original_mamba_block_aligned_split=cold_split), monkeypatch)
    class Scheduler:
        _mamba_block_aligned_split = ascend._mamba_block_aligned_split
    monkeypatch.setattr(plugin, "_patches", [])
    plugin._patch_prefix_checkpoint_split(NS(Scheduler=Scheduler))
    scheduler = Scheduler()
    scheduler.connector = NS(_oscar_offload=True)
    scheduler.vllm_config = NS(kv_transfer_config=NS(is_kv_consumer=True))
    scheduler._oscar_prefix_checkpoint_policy = PrefixCheckpointPolicy(2304, 768, ((2304, True),))
    req = NS(num_computed_tokens=1536, num_prompt_tokens=7600, num_tokens=7600)
    assert scheduler._mamba_block_aligned_split(req, 6064) == 4608 - 1536
    req.num_computed_tokens = 7599
    assert scheduler._mamba_block_aligned_split(req, 4) == 4


def test_handshake_binds_each_tp_rank_to_native_key(connector_module):
    sender = object.__new__(connector_module.OscarAscendStoreConnector)
    sender.world_size = 2
    sender.dp_index = 0
    shards = {(0, rank): connector_module.OscarOffloadHandshake("identity", (), rank, 2, 0)
              for rank in range(2)}
    sender.set_xfer_handshake_metadata_pp_aware(shards)
    assert sender.namespace == "identity"
    with pytest.raises(connector_module.OffloadLifecycleError, match="layout handshake"):
        sender.set_xfer_handshake_metadata_pp_aware({(0, 0): shards[0, 1], (0, 1): shards[0, 0]})


@pytest.mark.parametrize("dp,tp", [(1, 4), (2, 4), (4, 2), (8, 1)])
def test_dense_dp_owns_separate_tp_handshakes_and_private_swaps(connector_module, monkeypatch, dp, tp):
    from oscar_ascend.offload import metadata
    from oscar_ascend.offload.config import transfer_config

    native = definitions(VLLM + "config/parallel.py", "dense_dp_parallel", set(), {}, monkeypatch,
                         methods=[("ParallelConfig", "reconfigure_for_independent_dp_rank")])
    # Keep rpc_endpoint's actual engine-id derivation. The lookup path on its
    # own is identical for every independent engine with data_parallel_rank=0.
    monkeypatch.setitem(sys.modules, "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler",
                        NS(get_zmq_rpc_path_lookup=lambda _: "ipc:///tmp/lookup"))
    monkeypatch.setattr(metadata, "MetadataClient", lambda endpoint, **kw: NS(endpoint=endpoint))
    monkeypatch.setattr(metadata, "MetadataServer",
                        lambda transport, endpoint, **kw: NS(endpoint=endpoint, start=lambda: None))
    monkeypatch.setattr(connector_module.StrictMemcacheTransport, "from_vllm_config", lambda *a, **kw: None)
    roles = connector_module.KVConnectorRole
    connector = connector_module.OscarAscendStoreConnector
    cache = NS(kv_cache_groups=[])
    snap = NS(request_id="same", generation=1, version=1, epoch=0)
    endpoints, private_keys, prefix_keys = set(), set(), set()
    first_shard = None
    for index in range(dp):
        parallel = NS(data_parallel_size=dp, data_parallel_index=index, data_parallel_rank=index,
                      tensor_parallel_size=tp, nnodes_within_dp=1, node_rank_within_dp=0)
        native.reconfigure_for_independent_dp_rank(parallel)
        assert parallel.data_parallel_rank == 0
        transfer = transfer_config({"kv_offload": {"enabled": True}})
        engine_id = f"engine_dp{index}" if dp > 1 else "engine"
        config = NS(parallel_config=parallel, kv_transfer_config=NS(**transfer, engine_id=engine_id))
        scheduler = connector(config, roles.SCHEDULER, cache)
        assert (scheduler.dp_index, scheduler.world_size) == (index, tp)
        shards = {}
        for rank in range(tp):
            parallel.rank = rank
            worker = connector(config, roles.WORKER, cache)
            worker.namespace = "same-weights-geometry"
            shards[0, rank] = worker.get_handshake_metadata()
            if rank == 0:
                assert worker.metadata_server.endpoint == scheduler.metadata_client.endpoint
            else:
                assert worker.metadata_server is None
        scheduler.set_xfer_handshake_metadata_pp_aware(shards)
        endpoints.add(scheduler.metadata_client.endpoint)
        private_keys.add(snapshot_key(scheduler.session, snap, 8))
        prefix_keys.add(scheduler._prefix_index_key("prefix/state/same"))
        if first_shard is None:
            first_shard = shards[0, 0]
        else:
            shards[0, 0] = first_shard
            with pytest.raises(connector_module.OffloadLifecycleError, match="different DP replica"):
                scheduler.set_xfer_handshake_metadata_pp_aware(shards)
    assert len(endpoints) == len(private_keys) == dp
    assert len(prefix_keys) == 1


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("cancelled", [False, True])
def test_async_empty_step_waits_for_all_ranks_before_admission_or_free(connector_module, monkeypatch, cancelled, tp):
    statuses = NS(WAITING_FOR_REMOTE_KVS="remote", WAITING="waiting", PREEMPTED="preempted",
                  is_finished=lambda status: status == "aborted")
    native = definitions(NATIVE_SCHEDULER, "release_remote_admission", set(),
        {"RequestStatus": statuses, "logger": LOGGER}, monkeypatch,
        methods=[("Scheduler", name) for name in ("_update_from_kv_xfer_finished",
                 "_try_promote_blocked_waiting_request", "_update_waiting_for_remote_kv")])
    outputs = definitions(VLLM + "v1/outputs.py", "release_transfer_outputs",
        {"KVConnectorOutput", "ModelRunnerOutput"}, dict(dataclass=dataclass, field=field, copy=copy),
        monkeypatch)
    outputs.EMPTY_MODEL_RUNNER_OUTPUT = outputs.ModelRunnerOutput([], {})
    group = [None]
    mixin = definitions(VLLM + "v1/worker/kv_connector_model_runner_mixin.py",
        "release_remote_mixin", {"KVConnectorModelRunnerMixin"},
        dict(contextmanager=contextmanager, nullcontext=nullcontext, get_forward_context=lambda: None,
             set_forward_context=lambda *args: nullcontext(), get_kv_transfer_group=lambda: group[0],
             KVConnectorBase=connector_module.KVConnectorBase_V1, KVConnectorOutput=outputs.KVConnectorOutput,
             ModelRunnerOutput=outputs.ModelRunnerOutput), monkeypatch).KVConnectorModelRunnerMixin
    aggregator = definitions(VLLM + "distributed/kv_transfer/kv_connector/utils.py",
        "release_transfer_aggregator", {"KVOutputAggregator"},
        dict(KVConnectorOutput=outputs.KVConnectorOutput, logger=LOGGER), monkeypatch).KVOutputAggregator(tp)

    request = NS(request_id="r", status="remote", num_tokens=12, num_computed_tokens=8, num_preemptions=0)
    freed, cached = [], []
    sender = object.__new__(connector_module.OscarAscendStoreConnector)
    sender._init_load_state(True)
    sender._swap_payloads = {}
    scheduler = NS(requests={"r": request}, parallel_config=NS(tensor_parallel_size=tp),
                   connector=sender, finished_recving_kv_req_ids=set(), failed_recving_kv_req_ids=set(),
                   kv_cache_manager=NS(cache_blocks=lambda req, n: cached.append(n)),
                   _free_blocks=lambda req: freed.append(req))
    scheduler._update_waiting_for_remote_kv = MethodType(native._update_waiting_for_remote_kv, scheduler)
    sender.scheduler_state = None
    sender.bind_scheduler(scheduler)
    gen = sender.scheduler_state.observe_request(request)
    sender._prefix_matches = {"r": PayloadPlan("r", gen, 0, 0, 8, (), "shared")}
    sender._restores = []
    sender.update_state_after_alloc(request, ((1, 2), (3,)), 8)
    plan, = sender._restores
    initial = connector_module.OscarOffloadMetadata("s", 1, {}, restores=(plan,))

    workers, fences, reads = [], [], []
    from oscar_ascend.offload.state import WorkerCheckpointTracker
    for rank in range(tp):
        worker = object.__new__(connector_module.OscarAscendStoreConnector)
        worker.rank = rank
        worker.dp_index = 0
        worker.runner = None  # No earlier NPU postprocessing event in this host fixture.
        worker._init_load_state(True)
        worker.tracker = WorkerCheckpointTracker()
        worker._acks, worker._prefix_acks, worker._load_acks = [], [], []
        worker._setup_load_device = lambda: None
        ready = Event()
        worker._record_producer_event = lambda ready=ready: ready
        def read(plan, fence, rank=rank):
            assert fence.wait(10)
            reads.append(rank)
            return plan
        worker._load_payload = read
        workers.append(worker)
        fences.append(ready)

    def poll(metadata, finished=()):
        frame = NS(kv_connector_metadata=metadata, finished_req_ids=set(finished), has_sync_kv_loads=False)
        results = []
        for worker in workers:
            group[0] = worker
            results.append(mixin.kv_connector_no_forward(frame, None))
        merged = aggregator.aggregate(results).kv_connector_output
        native._update_from_kv_xfer_finished(scheduler, merged)
        return merged.finished_recving

    try:
        assert not poll(initial)
        if cancelled:
            request.status = "aborted"
            assert sender.request_finished_all_groups(request, plan.block_ids) == (False, None)
        retired = tuple(sender._retired_loads)
        metadata = connector_module.OscarOffloadMetadata("s", 2, {}, retired_loads=retired)
        for i in range(tp - 1):
            fences[i].set()
            workers[i]._load_queue.shutdown()
        assert not poll(metadata, ("r",) if cancelled else ())
        assert not freed and not scheduler.finished_recving_kv_req_ids
        fences[-1].set()
        workers[-1]._load_queue.shutdown()
        assert poll(connector_module.OscarOffloadMetadata("s", 3, {})) == {"r"}
        assert reads == list(range(tp)) and not sender._scheduled_loads
        if cancelled:
            assert freed == [request]
            assert all(not w._restored_cursors for w in workers)
        else:
            assert native._try_promote_blocked_waiting_request(scheduler, request)
            assert request.status == "waiting" and cached == [8]
            assert all(w._restored_cursors == {"r": plan} for w in workers)
    finally:
        for fence in fences:
            fence.set()
        for worker in workers:
            if worker._load_queue:
                worker._load_queue.shutdown()
