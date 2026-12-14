"""Deterministic CPU regressions for async Mamba/MTP stream fences, unscheduled
accepted-token preservation, async restore cursor isolation, and MTP KV zeroing.

Runs with stdlib unittest (no torch/numpy required on dev hosts) and is also
collected cleanly by pytest on Ascend nodes.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import sys
import types
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from oscar_ascend import plugin
from oscar_ascend.integration.runtime_api import clear_runtime, install_runtime
from oscar_ascend.offload.state import reset_restored_cursor


@contextmanager
def _connector_module():
    try:
        from oscar_ascend.offload import connector
        yield connector
        return
    except ModuleNotFoundError as exc:
        if exc.name != "vllm" and not (exc.name or "").startswith("vllm."):
            raise
    stub_names = (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
    )
    stubs = {name: types.ModuleType(name) for name in stub_names}
    base = stubs["vllm.distributed.kv_transfer.kv_connector.v1.base"]
    base.KVConnectorBase_V1 = type("KVConnectorBase_V1", (), {})
    base.KVConnectorRole = NS(SCHEDULER="SCHEDULER", WORKER="WORKER")
    base.KVConnectorMetadata = type("KVConnectorMetadata", (), {})
    base.KVConnectorWorkerMetadata = type("KVConnectorWorkerMetadata", (), {})
    base.KVConnectorHandshakeMetadata = type("KVConnectorHandshakeMetadata", (), {})
    base.SupportsHMA = type("SupportsHMA", (), {})
    with patch.dict(sys.modules, stubs):
        try:
            import importlib
            connector = importlib.import_module("oscar_ascend.offload.connector")
            yield connector
        finally:
            sys.modules.pop("oscar_ascend.offload.connector", None)


class _FakeDeviceRuntime:
    """Minimal multi-stream FIFO queue simulator to prove cross-stream ordering."""

    def __init__(self):
        self.log: list[tuple[str, str]] = []
        self.streams: dict[str, _FakeStream] = {}
        self.default_stream = self.stream_named("default")
        self.global_stream = self.stream_named("global")
        self.copy_stream = self.stream_named("copy")
        self._stack: list[_FakeStream] = [self.default_stream]
        self._next_event_id = 1

    def stream_named(self, name: str) -> _FakeStream:
        if name not in self.streams:
            self.streams[name] = _FakeStream(self, name)
        return self.streams[name]

    def current_stream(self) -> _FakeStream:
        return self._stack[-1]

    @contextmanager
    def stream(self, target: _FakeStream):
        self._stack.append(target)
        try:
            yield target
        finally:
            self._stack.pop()

    def Event(self, *args, **kwargs) -> _FakeEvent:
        eid = self._next_event_id
        self._next_event_id += 1
        return _FakeEvent(self, eid)

    def make_torch_module(self) -> types.ModuleType:
        mod = types.ModuleType("torch")
        mod.npu = NS(
            Event=self.Event,
            current_stream=self.current_stream,
            stream=self.stream,
        )
        return mod


class _FakeEvent:
    def __init__(self, runtime: _FakeDeviceRuntime, event_id: int):
        self.runtime = runtime
        self.event_id = event_id
        self.recorded_stream: _FakeStream | None = None
        self.recorded_seq: int | None = None
        self.record_count = 0

    def record(self, stream: _FakeStream | None = None) -> None:
        target = stream if stream is not None else self.runtime.current_stream()
        self.recorded_stream = target
        self.recorded_seq = target.enqueue_marker(f"record(e{self.event_id})")
        self.record_count += 1

    def synchronize(self) -> None:
        if self.recorded_stream is None or self.recorded_seq is None:
            raise AssertionError(f"synchronized unrecorded event e{self.event_id}")
        self.recorded_stream.drain_until(self.recorded_seq)
        self.runtime.log.append(("host", f"sync(e{self.event_id})"))


class _FakeStream:
    def __init__(self, runtime: _FakeDeviceRuntime, name: str):
        self.runtime = runtime
        self.name = name
        self._ops: list[tuple[int, str, object]] = []
        self._next_seq = 1
        self._done_seq = 0

    def enqueue(self, label: str, fn) -> int:
        seq = self._next_seq
        self._next_seq += 1
        self._ops.append((seq, label, fn))
        return seq

    def enqueue_marker(self, label: str) -> int:
        return self.enqueue(label, lambda: None)

    def wait_event(self, event: _FakeEvent) -> int:
        if event.recorded_stream is None or event.recorded_seq is None:
            raise AssertionError(f"{self.name}.wait_event called on unrecorded event e{event.event_id}")
        target_stream = event.recorded_stream
        target_seq = event.recorded_seq

        def _wait():
            target_stream.drain_until(target_seq)

        return self.enqueue(f"wait(e{event.event_id}@{target_stream.name})", _wait)

    def wait_stream(self, other: _FakeStream) -> int:
        ev = self.runtime.Event()
        ev.record(other)
        return self.wait_event(ev)

    def synchronize(self) -> None:
        self.drain_all()
        self.runtime.log.append(("host", f"sync_stream({self.name})"))

    def drain_until(self, seq: int) -> None:
        while self._ops and self._ops[0][0] <= seq:
            op_seq, label, fn = self._ops.pop(0)
            self.runtime.log.append((self.name, label))
            fn()
            self._done_seq = op_seq

    def drain_all(self) -> None:
        if self._ops:
            self.drain_until(self._ops[-1][0])


class _FakePage:
    def __init__(self, backing: list[int], start: int, length: int):
        self._backing = backing
        self._start = start
        self._length = length

    def zero_(self):
        for i in range(self._start, self._start + self._length):
            self._backing[i] = 0
        return self

    def fill_(self, value: int):
        for i in range(self._start, self._start + self._length):
            self._backing[i] = value
        return self

    def tolist(self) -> list[int]:
        return self._backing[self._start:self._start + self._length]


class _FakeStridedTensor:
    """Emulates a non-contiguous physical-page KV tensor without torch/numpy."""

    def __init__(self, backing: list[int], num_blocks: int, page_len: int, stride: int, offset: int):
        self._backing = backing
        self.shape = (num_blocks, page_len)
        self._page_len = page_len
        self._stride = stride
        self._offset = offset

    def __getitem__(self, index: int) -> _FakePage:
        start = self._offset + index * self._stride
        return _FakePage(self._backing, start, self._page_len)

    def index_fill_(self, *args, **kwargs):
        raise AssertionError("index_fill_ must not be called on non-contiguous KV pool views")


class _Provider:
    def __init__(self, *, layers=None, request_windows=False, offload_runner=None):
        self.layers = layers if layers is not None else {}
        self.request_windows_enabled = request_windows
        self._offload_runner = offload_runner

    def assert_ready(self):
        return None

    def get_impl_cls(self):
        return _Provider

    def transform_kv_cache_specs(self, runner, native_specs):
        return native_specs

    def allocate_kv_cache_tensors(self, runner, config, native_allocate):
        return native_allocate(config)

    def reshape_kv_cache_tensors(self, runner, config, raw, native_reshape):
        return native_reshape(config, raw)


def _make_runner_module(dev: _FakeDeviceRuntime):
    module = types.ModuleType("vllm_ascend.worker.model_runner_v1")

    class NPUModelRunner:
        def __init__(self, *, use_async=True, hybrid=True, spec=True, offload=True):
            self.device = NS(type="npu")
            self.vllm_config = NS(
                kv_transfer_config=NS(kv_connector="OscarAscendStoreConnector") if offload else None
            )
            self.use_async_scheduling = use_async
            self.model_config = NS(is_hybrid=hybrid)
            self.speculative_config = NS(method="mtp", num_speculative_tokens=3) if spec else None
            self.cache_config = NS(mamba_cache_mode="align")
            self.num_accepted_tokens_event = dev.Event()
            self.async_output_copy_stream = dev.copy_stream
            self.requests: dict[str, NS] = {}
            self.mamba_state_idx: dict[str, int] = {}
            self.runner_only_attn_layers: set[str] = set()
            self.kv_cache_config = NS(num_blocks=4)
            self.input_batch = NS(
                req_ids=[],
                req_id_to_index={},
                prev_req_id_to_index={},
                num_accepted_tokens_cpu=[1] * 8,
            )
            self.num_accepted_tokens = NS(np=[1] * 8)
            self.prev_positions = NS(np=[-1] * 8)
            self.block_table_gpu = [10, 11, 12, 13]
            self.mamba_pages = {10: "old10", 11: "old11", 20: "live20"}
            self.postprocess_observed_blocks: list[int] = []
            self.zero_init_calls = 0
            self.native_zero_calls: list[list[int]] = []

        def get_kv_cache_spec(self):
            return {}

        def _allocate_kv_cache_tensors(self, kv_cache_config):
            return {}

        def _reshape_kv_cache_tensors(self, kv_cache_config, kv_cache_raw_tensors, kernel_block_sizes=None):
            return {}

        def _dummy_run(self, *args, **kwargs):
            return None

        def _init_kv_zero_meta(self):
            self.zero_init_calls += 1

        def _zero_block_ids(self, block_ids):
            self.native_zero_calls.append(list(block_ids))

        def _update_states(self, scheduler_output):
            dev.current_stream().enqueue("zero_and_update", lambda: None)
            if scheduler_output.new_block_ids_to_zero:
                self._zero_block_ids(scheduler_output.new_block_ids_to_zero)
            for rid in scheduler_output.finished_req_ids:
                self.requests.pop(rid, None)
                self.mamba_state_idx.pop(rid, None)
            # Remove unscheduled requests from input_batch and pop from prev_req_id_to_index
            scheduled = scheduler_output.num_scheduled_tokens
            kept = []
            for rid in self.input_batch.req_ids:
                if rid in scheduled and rid not in scheduler_output.finished_req_ids:
                    kept.append(rid)
                else:
                    if self.input_batch.prev_req_id_to_index is not None:
                        self.input_batch.prev_req_id_to_index.pop(rid, None)
            for req in scheduler_output.scheduled_new_reqs:
                self.requests[req.req_id] = NS(num_computed_tokens=0, prev_num_draft_len=0)
                kept.append(req.req_id)
            cached = scheduler_output.scheduled_cached_reqs
            for rid, num_computed in zip(cached.req_ids, cached.num_computed_tokens):
                self.requests[rid].num_computed_tokens = num_computed
                if rid not in kept:
                    kept.append(rid)
            self.input_batch.req_ids = kept
            self.input_batch.req_id_to_index = {rid: idx for idx, rid in enumerate(kept)}
            return None

        def commit_block_table_on_default(self, new_row0_block: int):
            def _commit():
                self.block_table_gpu[0] = new_row0_block

            dev.current_stream().enqueue(f"commit_bt(row0={new_row0_block})", _commit)

        def _sync_num_accepted_tokens(self, num_reqs: int, has_prev_mapping: bool) -> None:
            accepted = self.num_accepted_tokens.np
            if not self.use_async_scheduling:
                accepted[:num_reqs] = self.input_batch.num_accepted_tokens_cpu[:num_reqs]
                return
            if has_prev_mapping:
                snapshot = list(accepted)
                for i in range(num_reqs):
                    p = self.prev_positions.np[i]
                    accepted[i] = snapshot[p] if p >= 0 else 1
            else:
                for i in range(num_reqs):
                    accepted[i] = 1
            self.input_batch.num_accepted_tokens_cpu[:num_reqs] = accepted[:num_reqs]

        def _update_states_after_model_execute(self, output_token_ids, scheduler_output):
            def _postprocess():
                # Reads block_table_gpu[0] and writes physical Mamba page!
                blk = self.block_table_gpu[0]
                self.postprocess_observed_blocks.append(blk)
                self.mamba_pages[blk] = "postprocessed_mamba_state"

            dev.current_stream().enqueue("postprocess_mamba", _postprocess)
            self.num_accepted_tokens_event.record()

        def sample_tokens(self, scheduler_output):
            with dev.stream(dev.global_stream):
                self._update_states_after_model_execute(None, scheduler_output)
            ready = dev.Event()
            with dev.stream(dev.copy_stream):
                dev.copy_stream.wait_stream(dev.default_stream)
                dev.copy_stream.enqueue("d2h_sampled", lambda: None)
                ready.record()
            return NS(async_copy_ready_event=ready)

    module.NPUModelRunner = NPUModelRunner
    return module


def _sched_out(
    scheduled: dict[str, int],
    *,
    finished=(),
    preempted=None,
    new_reqs=(),
    cached_ids=(),
    cached_computed=(),
    resumed=(),
    zero_ids=None,
):
    return NS(
        num_scheduled_tokens=dict(scheduled),
        total_num_scheduled_tokens=sum(scheduled.values()),
        finished_req_ids=set(finished),
        preempted_req_ids=set(preempted) if preempted is not None else None,
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=NS(
            req_ids=list(cached_ids),
            num_computed_tokens=list(cached_computed),
            resumed_req_ids=set(resumed),
        ),
        new_block_ids_to_zero=zero_ids,
        kv_cache_block_copies=None,
    )


class AsyncMambaPreemptionFixTests(unittest.TestCase):
    def setUp(self):
        clear_runtime()
        plugin.unregister()

    def tearDown(self):
        plugin.unregister()
        clear_runtime()

    def test_stream_fence_prevents_block_table_race_with_negative_control(self):
        # Negative control: WITHOUT OSCAR hooks, default_stream commits new
        # block_table_gpu[0]=20 BEFORE global_stream's postprocess_mamba runs,
        # corrupting live page 20 instead of writing page 10.
        dev_bad = _FakeDeviceRuntime()
        mod_bad = _make_runner_module(dev_bad)
        runner_bad = mod_bad.NPUModelRunner()
        runner_bad.sample_tokens(_sched_out({}))
        runner_bad._update_states(_sched_out({}))
        runner_bad.commit_block_table_on_default(20)
        # Default stream runs ahead of global stream (no cross-stream wait).
        dev_bad.default_stream.drain_all()
        dev_bad.global_stream.drain_all()
        self.assertEqual(runner_bad.postprocess_observed_blocks, [20])
        self.assertEqual(runner_bad.mamba_pages[20], "postprocessed_mamba_state")
        self.assertEqual(runner_bad.mamba_pages[10], "old10")

        # Fixed path: WITH OSCAR plugin hooks, Step 0 never waits on an
        # unrecorded event, and Step T's default_stream waits on
        # _oscar_postprocess_done_event before _update_states & commit_block_table.
        dev = _FakeDeviceRuntime()
        mod = _make_runner_module(dev)
        fake_torch = dev.make_torch_module()
        with patch.dict(sys.modules, {"torch": fake_torch, mod.__name__: mod}), \
                patch.dict(os.environ, {"OSCAR_ENABLED": "1"}):
            install_runtime(_Provider())
            plugin.register()
            runner = mod.NPUModelRunner()
            # Step 0 before any postprocess must not touch an unrecorded event.
            runner._update_states(_sched_out({}))
            dev.default_stream.drain_all()
            self.assertFalse(hasattr(runner, "_oscar_postprocess_done_event"))

            # Step T-1 queues postprocess_mamba on global_stream and records fence.
            runner.sample_tokens(_sched_out({}))
            self.assertIsNotNone(getattr(runner, "_oscar_postprocess_done_event", None))

            # Step T runs _update_states + commit_block_table on default_stream.
            runner._update_states(_sched_out({}))
            runner.commit_block_table_on_default(20)
            # Draining default_stream MUST first drain global_stream via wait_event.
            dev.default_stream.drain_all()
            self.assertEqual(runner.postprocess_observed_blocks, [10])
            self.assertEqual(runner.mamba_pages[10], "postprocessed_mamba_state")
            self.assertEqual(runner.mamba_pages[20], "live20")

    def test_connector_handle_preemptions_and_start_load_kv_wait_for_global_stream(self):
        for load_async in (False, True):
            with self.subTest(load_async=load_async):
                plugin.unregister()
                clear_runtime()
                dev = _FakeDeviceRuntime()
                mod = _make_runner_module(dev)
                fake_torch = dev.make_torch_module()
                with patch.dict(sys.modules, {"torch": fake_torch, mod.__name__: mod}), \
                        patch.dict(os.environ, {"OSCAR_ENABLED": "1"}):
                    install_runtime(_Provider())
                    plugin.register()
                    runner = mod.NPUModelRunner()
                    runner.sample_tokens(_sched_out({}))
                    # Also seed saved unscheduled count for preempted req "p" to verify cleanup.
                    runner._oscar_saved_unscheduled_accepted = {"p": 4, "keep": 3}

                    with _connector_module() as connector_mod:
                        connector = object.__new__(connector_mod.OscarAscendStoreConnector)
                        connector.runner = runner
                        connector.rank = 0
                        connector.load_async = load_async
                        connector._transfer_session = "sess"
                        connector.metadata_server = None
                        connector._acks = []
                        connector._load_acks = []
                        connector._loading_request_ids = set()
                        connector._restored_cursors = {}
                        connector._async_loads = {}
                        connector._load_queue = NS(submit=lambda key, fn: fn())
                        connector.tracker = NS(
                            apply_branches=lambda r, b: None,
                            resolve=lambda r, s, clone=False: NS(committed_tokens=0, block_ids=()),
                            forget=lambda rid: None,
                        )
                        events_seen = []
                        connector._synchronize = lambda: (
                            dev.current_stream().synchronize(),
                            events_seen.append("sync"),
                        )
                        connector._load_payload = lambda plan, event=None: (
                            event.synchronize() if event is not None else None,
                            events_seen.append(f"load:{plan.request_id}"),
                        )
                        connector._record_restored = lambda plan: events_seen.append(f"rec:{plan.request_id}")

                        # 1) handle_preemptions queues wait_event before saving and clears saved count.
                        from oscar_ascend.offload.scheduler import RequestSnapshot
                        snap = RequestSnapshot("p", 1, 1, 1, ((), ()), 0, 1, 0, "d", "align")
                        meta = connector_mod.OscarOffloadMetadata(
                            session="sess",
                            step_id=1,
                            generations={"p": 1},
                            preemptions=(snap,),
                        )
                        connector.handle_preemptions(meta)
                        self.assertNotIn("p", runner._oscar_saved_unscheduled_accepted)
                        self.assertEqual(runner._oscar_saved_unscheduled_accepted["keep"], 3)
                        # handle_preemptions queued wait_event on default_stream, so
                        # draining default_stream finishes the first global_stream postprocess.
                        dev.default_stream.drain_all()
                        self.assertEqual(runner.postprocess_observed_blocks, [10])

                        # 2) start_load_kv on a 0-token step (no _update_states/_prepare_inputs)
                        #    still orders sync / producer_event AFTER global_stream postprocess.
                        runner.postprocess_observed_blocks.clear()
                        runner.sample_tokens(_sched_out({}))
                        plan = NS(request_id="r", generation=1, version=1, epoch=1, committed_tokens=2304, base_key="k")
                        connector._get_connector_metadata = lambda: NS(restores=(plan,))
                        connector.start_load_kv(None)
                        self.assertEqual(runner.postprocess_observed_blocks, [10])
                        self.assertIn("load:r", events_seen)

    def test_async_output_copy_stream_fenced_on_postprocess_with_negative_control(self):
        # Negative control: WITHOUT OSCAR hooks, async_copy_ready_event completes
        # before global_stream finishes postprocess_mamba.
        dev_bad = _FakeDeviceRuntime()
        mod_bad = _make_runner_module(dev_bad)
        runner_bad = mod_bad.NPUModelRunner()
        out_bad = runner_bad.sample_tokens(_sched_out({}))
        out_bad.async_copy_ready_event.synchronize()
        self.assertEqual(runner_bad.postprocess_observed_blocks, [])
        self.assertEqual(runner_bad.mamba_pages[10], "old10")

        # Fixed path: WITH OSCAR hooks, async_copy_ready_event waits on
        # global_stream postprocess before get_output() can release deferred frees.
        dev = _FakeDeviceRuntime()
        mod = _make_runner_module(dev)
        fake_torch = dev.make_torch_module()
        with patch.dict(sys.modules, {"torch": fake_torch, mod.__name__: mod}), \
                patch.dict(os.environ, {"OSCAR_ENABLED": "1"}):
            install_runtime(_Provider())
            plugin.register()
            runner = mod.NPUModelRunner()
            out = runner.sample_tokens(_sched_out({}))
            out.async_copy_ready_event.synchronize()
            self.assertEqual(runner.postprocess_observed_blocks, [10])
            self.assertEqual(runner.mamba_pages[10], "postprocessed_mamba_state")

    def test_sample_tokens_fence_composes_with_observer_mode(self):
        dev = _FakeDeviceRuntime()
        mod = _make_runner_module(dev)
        cls = mod.NPUModelRunner
        cls.execute_model = lambda self, so: None
        cls._model_forward = lambda self: None
        cls.propose_draft_token_ids = lambda self: None
        fake_torch = dev.make_torch_module()
        observer_events: list[str] = []

        class _FakeTimer:
            @contextmanager
            def phase(self, name, **kwargs):
                observer_events.append(f"enter:{name}")
                yield
                observer_events.append(f"exit:{name}")

            def end_step(self, error=None):
                observer_events.append(f"end:{error}")

        with patch.dict(sys.modules, {"torch": fake_torch, mod.__name__: mod}), \
                patch.dict(os.environ, {"OSCAR_ENABLED": "1", "OSCAR_PASSIVE_TIMING_CONTROL": "/tmp/fake.json"}), \
                patch.object(plugin, "_observer_timer", return_value=_FakeTimer()):
            install_runtime(_Provider())
            plugin.register()
            runner = cls()
            out = runner.sample_tokens(_sched_out({}))
            out.async_copy_ready_event.synchronize()
            self.assertEqual(runner.postprocess_observed_blocks, [10])
            self.assertEqual(observer_events, ["enter:sample_tokens", "exit:sample_tokens", "end:None"])

    def test_unscheduled_running_request_recovers_accepted_count_with_negative_control(self):
        def run_sequence(patched: bool) -> tuple[int, int]:
            dev = _FakeDeviceRuntime()
            mod = _make_runner_module(dev)
            fake_torch = dev.make_torch_module()
            with patch.dict(sys.modules, {"torch": fake_torch, mod.__name__: mod}), \
                    patch.dict(os.environ, {"OSCAR_ENABLED": "1"}):
                if patched:
                    install_runtime(_Provider())
                    plugin.register()
                runner = mod.NPUModelRunner()
                # End of Step T-2: [A, Q, P] with post-T-2 accepted counts [2, 3, 4].
                for rid in ("A", "Q", "P"):
                    runner.requests[rid] = NS(num_computed_tokens=200, prev_num_draft_len=3)
                    runner.mamba_state_idx[rid] = 0
                runner.input_batch.req_ids = ["A", "Q", "P"]
                runner.input_batch.req_id_to_index = {"A": 0, "Q": 1, "P": 2}
                runner.input_batch.prev_req_id_to_index = {"A": 0, "Q": 1, "P": 2}
                runner.num_accepted_tokens.np[:3] = [2, 3, 4]

                # Step T-1: Q is temporarily unscheduled (defer_block_free stall).
                so_t1 = _sched_out({"A": 4, "P": 4}, cached_ids=["A", "P"], cached_computed=[202, 204])
                runner._update_states(so_t1)
                self.assertEqual(runner.input_batch.req_ids, ["A", "P"])
                self.assertNotIn("Q", runner.input_batch.prev_req_id_to_index)
                runner.prev_positions.np[:2] = [0, 2]
                runner._sync_num_accepted_tokens(2, True)
                self.assertEqual(runner.num_accepted_tokens.np[:2], [2, 4])
                # End of Step T-1 overwrites prev_req_id_to_index and accepted counts.
                runner.input_batch.prev_req_id_to_index = {"A": 0, "P": 1}
                runner.num_accepted_tokens.np[:2] = [1, 2]

                # Step T: P is preempted, Q returns at tail row 1 (prev_positions=-1).
                so_t = _sched_out(
                    {"A": 4, "Q": 4},
                    preempted={"P"},
                    cached_ids=["A", "Q"],
                    cached_computed=[203, 203],
                )
                runner._update_states(so_t)
                self.assertEqual(runner.input_batch.req_ids, ["A", "Q"])
                runner.prev_positions.np[:2] = [0, -1]
                runner._sync_num_accepted_tokens(2, True)
                return runner.num_accepted_tokens.np[1], runner.input_batch.num_accepted_tokens_cpu[1]

        # Negative control: without hooks, Q's accepted count is silently reset to 1.
        self.assertEqual(run_sequence(patched=False), (1, 1))
        # Fixed: Q recovers its exact post-T-2 accepted count (3).
        self.assertEqual(run_sequence(patched=True), (3, 3))

    def test_unscheduled_accepted_count_survives_zero_token_and_multi_step_gaps_and_invalidates(self):
        dev = _FakeDeviceRuntime()
        mod = _make_runner_module(dev)
        fake_torch = dev.make_torch_module()
        with patch.dict(sys.modules, {"torch": fake_torch, mod.__name__: mod}), \
                patch.dict(os.environ, {"OSCAR_ENABLED": "1"}):
            install_runtime(_Provider())
            plugin.register()
            runner = mod.NPUModelRunner()
            for rid in ("A", "Q", "R", "W"):
                runner.requests[rid] = NS(num_computed_tokens=200, prev_num_draft_len=3)
                runner.mamba_state_idx[rid] = 0
            runner.input_batch.req_ids = ["A", "Q", "R", "W"]
            runner.input_batch.req_id_to_index = {"A": 0, "Q": 1, "R": 2, "W": 3}
            runner.input_batch.prev_req_id_to_index = {"A": 0, "Q": 1, "R": 2, "W": 3}
            runner.num_accepted_tokens.np[:4] = [2, 3, 4, 4]

            # Step T-1: 0-token kv_connector_no_forward step (_sync_num_accepted_tokens does NOT run!).
            runner._update_states(_sched_out({}))
            self.assertEqual(runner.input_batch.prev_req_id_to_index, {})

            # Step T: Only A runs; Q remains unscheduled; R is resumed from preemption; W rewinds.
            so_t = _sched_out(
                {"A": 4, "R": 4, "W": 4},
                cached_ids=["A", "R", "W"],
                cached_computed=[202, 200, 150],
                resumed={"R"},
            )
            runner._update_states(so_t)
            runner.prev_positions.np[:3] = [-1, -1, -1]
            runner._sync_num_accepted_tokens(3, False)
            # A recovered 2 across the 0-token step; R (resumed) and W (rewound) must stay 1.
            self.assertEqual(runner.num_accepted_tokens.np[:3], [2, 1, 1])
            self.assertEqual(runner.input_batch.num_accepted_tokens_cpu[:3], [2, 1, 1])

            # Step T+1: Q finally returns after a 2-step gap (0-token + skip).
            runner.input_batch.prev_req_id_to_index = {"A": 0, "R": 1, "W": 2}
            runner.num_accepted_tokens.np[:3] = [1, 1, 1]
            so_t1 = _sched_out({"A": 4, "Q": 4}, cached_ids=["A", "Q"], cached_computed=[203, 203])
            runner._update_states(so_t1)
            runner.prev_positions.np[:2] = [0, -1]
            runner._sync_num_accepted_tokens(2, True)
            self.assertEqual(runner.num_accepted_tokens.np[:2], [1, 3])
            self.assertEqual(runner.input_batch.num_accepted_tokens_cpu[:2], [1, 3])

            # If mamba_state_idx is absent in align mode, never restore a stale count.
            runner._oscar_saved_unscheduled_accepted = {"Q": 4}
            runner.mamba_state_idx.pop("Q", None)
            runner.prev_positions.np[:2] = [0, -1]
            runner._sync_num_accepted_tokens(2, True)
            self.assertEqual(runner.num_accepted_tokens.np[1], 1)

    def test_reset_restored_cursor_does_not_clobber_active_request_in_async_mode(self):
        dev = _FakeDeviceRuntime()
        mod = _make_runner_module(dev)
        runner = mod.NPUModelRunner(use_async=True)
        # Step T-1 had active request X at row 0 with accepted count 4.
        runner.requests["X"] = NS(num_computed_tokens=300, prev_num_draft_len=3)
        runner.requests["R"] = NS(num_computed_tokens=2304, prev_num_draft_len=3)
        runner.mamba_state_idx["X"] = 1
        runner.mamba_state_idx["R"] = 0
        runner.input_batch.req_ids = ["R", "X"]
        runner.input_batch.req_id_to_index = {"R": 0, "X": 1}
        runner.input_batch.prev_req_id_to_index = {"X": 0, "R": 1}
        runner.num_accepted_tokens.np[:2] = [4, 3]
        runner._oscar_saved_unscheduled_accepted = {"R": 3}

        # Restored request R occupies row 0 on Step T; resetting R must NOT clobber
        # runner.num_accepted_tokens.np[0] (which still holds X's Step T-1 count=4!).
        reset_restored_cursor(runner, "R")
        self.assertEqual(runner.num_accepted_tokens.np[0], 4)
        self.assertNotIn("R", runner.input_batch.prev_req_id_to_index)
        self.assertNotIn("R", runner._oscar_saved_unscheduled_accepted)
        self.assertNotIn("R", runner.mamba_state_idx)
        self.assertEqual(runner.requests["R"].prev_num_draft_len, 0)

        # Now _sync_num_accepted_tokens remaps both rows cleanly: R->1, X->4.
        runner.prev_positions.np[:2] = [-1, 0]
        runner._sync_num_accepted_tokens(2, True)
        self.assertEqual(runner.num_accepted_tokens.np[:2], [1, 4])
        self.assertEqual(runner.input_batch.num_accepted_tokens_cpu[:2], [1, 4])

        # Sync mode retains direct np write for backwards compatibility.
        sync_runner = mod.NPUModelRunner(use_async=False)
        sync_runner.requests["R"] = NS(num_computed_tokens=2304, prev_num_draft_len=2)
        sync_runner.input_batch.req_ids = ["R"]
        sync_runner.input_batch.req_id_to_index = {"R": 0}
        sync_runner.num_accepted_tokens.np[0] = 4
        reset_restored_cursor(sync_runner, "R")
        self.assertEqual(sync_runner.num_accepted_tokens.np[0], 1)
        self.assertEqual(sync_runner.input_batch.num_accepted_tokens_cpu[0], 1)

    def test_worker_initialize_from_config_enables_oscar_mtp_zeroer_and_restores_cleanly(self):
        dev = _FakeDeviceRuntime()
        runner_mod = _make_runner_module(dev)
        worker_mod = types.ModuleType("vllm_ascend.worker.worker")

        class NPUWorker:
            def __init__(self, runner, *, call_native_zero=False):
                self.model_runner = runner
                self._call_native_zero = call_native_zero

            def initialize_from_config(self, kv_cache_config):
                if self._call_native_zero:
                    self.model_runner._init_kv_zero_meta()
                return "ok"

        worker_mod.NPUWorker = NPUWorker
        orig_worker_init = NPUWorker.__dict__["initialize_from_config"]
        orig_runner_methods = {
            name: runner_mod.NPUModelRunner.__dict__[name]
            for name in (
                "_update_states",
                "_update_states_after_model_execute",
                "_sync_num_accepted_tokens",
                "sample_tokens",
                "_init_kv_zero_meta",
                "_zero_block_ids",
            )
        }

        # Backing pool: 4 physical pages, 16-word stride, with untouchable GDN holes.
        backing = [7] * 64
        packed = _FakeStridedTensor(backing, num_blocks=4, page_len=2, stride=16, offset=2)
        wkey = _FakeStridedTensor(backing, num_blocks=4, page_len=2, stride=16, offset=6)
        wval = _FakeStridedTensor(backing, num_blocks=4, page_len=2, stride=16, offset=10)
        wtags = _FakeStridedTensor(backing, num_blocks=4, page_len=2, stride=16, offset=14)
        layers = {"mtp": NS(packed=packed, window_key=wkey, window_value=wval, window_tags=wtags)}

        with patch.dict(sys.modules, {runner_mod.__name__: runner_mod, worker_mod.__name__: worker_mod}), \
                patch.dict(os.environ, {"OSCAR_ENABLED": "1"}):
            install_runtime(_Provider(layers=layers, request_windows=False))
            plugin.register()

            # 1) MTP path: native skips _init_kv_zero_meta, OSCAR worker hook initializes it.
            runner = runner_mod.NPUModelRunner()
            worker = NPUWorker(runner, call_native_zero=False)
            self.assertEqual(worker.initialize_from_config(NS(needs_kv_cache_zeroing=True)), "ok")
            self.assertEqual(runner.zero_init_calls, 1)
            self.assertTrue(hasattr(runner, "_oscar_zero_components"))

            # Zeroing pages [1, 3, 1] clears only pages 1 & 3 via contiguous slices (no index_fill_).
            runner._zero_block_ids([1, 3, 1])
            self.assertEqual(runner.native_zero_calls, [[1, 3, 1]])
            for page in range(4):
                exp_zero = [0, 0] if page in (1, 3) else [7, 7]
                exp_tag = [-1, -1] if page in (1, 3) else [7, 7]
                self.assertEqual(packed[page].tolist(), exp_zero)
                self.assertEqual(wkey[page].tolist(), exp_zero)
                self.assertEqual(wval[page].tolist(), exp_zero)
                self.assertEqual(wtags[page].tolist(), exp_tag)
                # GDN hole at offset 0..1 of each 16-word page must remain untouched.
                self.assertEqual(backing[page * 16:page * 16 + 2], [7, 7])

            # 2) Eagle3 path: native already called _init_kv_zero_meta -> no double init.
            runner2 = runner_mod.NPUModelRunner()
            worker2 = NPUWorker(runner2, call_native_zero=True)
            worker2.initialize_from_config(NS(needs_kv_cache_zeroing=True))
            self.assertEqual(runner2.zero_init_calls, 1)

            # 3) Unpatched runner class: hook refuses to invoke unpatched native _init_kv_zero_meta.
            class UnpatchedRunner:
                def __init__(self):
                    self.calls = 0

                def _init_kv_zero_meta(self):
                    self.calls += 1

            unpatched = UnpatchedRunner()
            NPUWorker(unpatched, call_native_zero=False).initialize_from_config(
                NS(needs_kv_cache_zeroing=True)
            )
            self.assertEqual(unpatched.calls, 0)

            # 4) Request-windows mode: hook skips physical-page zeroer init.
            clear_runtime()
            install_runtime(_Provider(layers=layers, request_windows=True))
            runner3 = runner_mod.NPUModelRunner()
            NPUWorker(runner3, call_native_zero=False).initialize_from_config(
                NS(needs_kv_cache_zeroing=True)
            )
            self.assertEqual(runner3.zero_init_calls, 0)

            # 4b) Non-offload mode: skips forced MTP zeroer and async stream fences.
            clear_runtime()
            install_runtime(_Provider(layers=layers, request_windows=False))
            runner4 = runner_mod.NPUModelRunner(offload=False)
            NPUWorker(runner4, call_native_zero=False).initialize_from_config(
                NS(needs_kv_cache_zeroing=True)
            )
            self.assertEqual(runner4.zero_init_calls, 0)
            self.assertFalse(hasattr(runner4, "_oscar_zero_components"))
            with patch.dict(sys.modules, {"torch": dev.make_torch_module()}):
                so = NS(
                    new_block_ids_to_zero=[],
                    kv_cache_block_copies=None,
                    finished_req_ids=set(),
                    num_scheduled_tokens={},
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
                )
                runner4.sample_tokens(so)
                self.assertFalse(hasattr(runner4, "_oscar_postprocess_done_event"))
                runner4._update_states(so)
                self.assertFalse(any("@global" in label for _, label, _ in dev.copy_stream._ops))
                self.assertFalse(any("@global" in label for _, label, _ in dev.default_stream._ops))

            # 5) Clean unregister restores every patched descriptor.
            plugin.unregister()
            self.assertIs(NPUWorker.__dict__["initialize_from_config"], orig_worker_init)
            for name, original in orig_runner_methods.items():
                self.assertIs(runner_mod.NPUModelRunner.__dict__[name], original)

    def test_reset_restored_cursor_preserves_current_step_pad_spec_decode_draft_len(self):
        dev = _FakeDeviceRuntime()
        mod = _make_runner_module(dev)
        runner = mod.NPUModelRunner(use_async=True)
        runner.requests["R"] = NS(num_computed_tokens=33810, prev_num_draft_len=3)
        runner.mamba_state_idx["R"] = 14
        runner.input_batch.req_ids = ["R"]
        runner.input_batch.req_id_to_index = {"R": 0}
        runner.input_batch.prev_req_id_to_index = {"R": 0}

        # Explicit scheduled_spec_tokens with pad_spec_decode placeholders keeps K=3.
        reset_restored_cursor(runner, "R", scheduled_spec_tokens={"R": [-1, -1, -1]})
        self.assertEqual(runner.requests["R"].prev_num_draft_len, 3)
        self.assertNotIn("R", runner.mamba_state_idx)
        self.assertNotIn("R", runner.input_batch.prev_req_id_to_index)

        # Prefill / non-padded restore with no scheduled spec tokens resets stale count to 0.
        runner.requests["R"].prev_num_draft_len = 3
        reset_restored_cursor(runner, "R", scheduled_spec_tokens={})
        self.assertEqual(runner.requests["R"].prev_num_draft_len, 0)

        # Without scheduled_spec_tokens arg, fall back to input_batch.spec_token_ids[index].
        runner.input_batch.spec_token_ids = [[-1, -1, -1]]
        runner.requests["R"].prev_num_draft_len = 0
        reset_restored_cursor(runner, "R")
        self.assertEqual(runner.requests["R"].prev_num_draft_len, 3)

        runner.input_batch.spec_token_ids = [[]]
        reset_restored_cursor(runner, "R")
        self.assertEqual(runner.requests["R"].prev_num_draft_len, 0)

        # Verify connector.after_native_update_states forwards scheduled_spec_decode_tokens
        # in both sync (load_async=False) and async (load_async=True) modes.
        with _connector_module() as connector_mod:
            for load_async in (False, True):
                for spec_tokens, expected_len in (({"R": [-1, -1, -1]}, 3), ({}, 0)):
                    with self.subTest(load_async=load_async, expected_len=expected_len):
                        runner.requests["R"].prev_num_draft_len = 3
                        runner.mamba_state_idx["R"] = 14
                        connector = object.__new__(connector_mod.OscarAscendStoreConnector)
                        connector.load_async = load_async
                        connector._loading_request_ids = set()
                        plan = NS(request_id="R", generation=94)
                        connector._restored_cursors = {"R": plan} if load_async else {}
                        meta = NS(
                            restores=() if load_async else (plan,),
                            generations={"R": 94},
                        )
                        so = NS(
                            kv_connector_metadata=meta,
                            num_scheduled_tokens={"R": 1 + expected_len},
                            scheduled_spec_decode_tokens=spec_tokens,
                            finished_req_ids=set(),
                        )
                        connector.after_native_update_states(runner, so)
                        self.assertEqual(runner.requests["R"].prev_num_draft_len, expected_len)
                        self.assertNotIn("R", runner.mamba_state_idx)

    def test_pad_spec_decode_swap_restore_avoids_permanent_gpu_drift_with_negative_control(self):
        """Reproduce Issue #1 Comment 1/3/4: zeroing prev_num_draft_len after
        _update_states on a pad_spec_decode=True swap restore causes permanent
        +3 GPU drift and an out-of-allocation null-block access at the next
        2304-token physical page boundary.
        """
        from oscar_ascend.offload.state import committed_position

        block_size = 2304
        num_spec = 3
        restore_pos = 29926  # 13 * 2304 - 26 (exact Issue #1 Comment 1 restore position)
        # Step T rejects all 3 placeholder drafts (valid=1); later decode steps accept 1..4 tokens.
        step_valid_counts = [1, 2, 3, 2, 1, 3, 2, 4, 2, 3, 2, 3, 2, 2]

        def simulate(*, clobber_prev_draft_len: bool):
            with _connector_module() as connector_mod:
                dev = _FakeDeviceRuntime()
                mod = _make_runner_module(dev)
                runner = mod.NPUModelRunner(use_async=True)
                connector = object.__new__(connector_mod.OscarAscendStoreConnector)
                connector.load_async = True
                connector._loading_request_ids = set()
                connector._restored_cursors = {"R": NS(request_id="R", generation=39)}

                # Scheduler state right after WAITING_FOR_REMOTE_KVS completes.
                sched_real_computed = restore_pos
                sched_optimistic_computed = restore_pos
                sched_pending_rejected = 0  # async 1-step pipeline lag

                # Worker state prior to Step T: R was preempted earlier and is not in input_batch.
                runner.requests["R"] = NS(num_computed_tokens=0, prev_num_draft_len=3)
                runner.input_batch.req_ids = []
                runner.input_batch.req_id_to_index = {}
                runner.input_batch.prev_req_id_to_index = {}
                gpu_num_computed = 0
                prev_valid_count = None
                prev_num_draft_tokens = 0
                gpu_drifts: list[int] = []
                unallocated_block_overflows: list[tuple[int, int, int]] = []
                swap_committed_drifts: list[int] = []

                for step, valid_count in enumerate(step_valid_counts):
                    # 1) Scheduler allocates blocks for sched_optimistic_computed + 4 tokens.
                    if step == 0:
                        req_in_batch = False
                        scheduled_num_computed = restore_pos
                        scheduled_spec = {"R": [-1] * num_spec}  # pad_spec_decode=True
                        sched_optimistic_computed = restore_pos + 1 + num_spec
                        alloc_blocks = (restore_pos + 1 + num_spec + block_size - 1) // block_size
                    else:
                        req_in_batch = True
                        scheduled_num_computed = sched_optimistic_computed
                        scheduled_spec = {"R": [-1] * num_spec}
                        alloc_blocks = (scheduled_num_computed + 1 + num_spec + block_size - 1) // block_size
                        sched_optimistic_computed += 1 + num_spec

                    # 2) Worker _update_states (mirrors gpu_model_runner.py:1371-1584).
                    prev_num_draft_tokens = 0
                    deferred_correction_opt = None
                    req_state = runner.requests["R"]
                    if req_state.prev_num_draft_len and runner.use_async_scheduling:
                        if not req_in_batch:
                            req_state.prev_num_draft_len = 0
                        else:
                            deferred_correction_opt = req_state.prev_num_draft_len
                            if "R" in runner.input_batch.prev_req_id_to_index:
                                prev_num_draft_tokens = req_state.prev_num_draft_len
                    req_state.num_computed_tokens = scheduled_num_computed
                    if not req_in_batch:
                        runner.input_batch.req_ids = ["R"]
                        runner.input_batch.req_id_to_index = {"R": 0}
                    # input_batch.update_req_spec_token_ids sets prev_num_draft_len = len(spec).
                    req_state.prev_num_draft_len = len(scheduled_spec.get("R", ()))

                    # 3) Connector after_native_update_states -> reset_restored_cursor.
                    if step == 0:
                        if clobber_prev_draft_len:
                            # Old bug: unconditional request.prev_num_draft_len = 0.
                            req_state.prev_num_draft_len = 0
                        else:
                            so = NS(
                                kv_connector_metadata=NS(restores=(), generations={"R": 39}),
                                num_scheduled_tokens={"R": 1 + num_spec},
                                scheduled_spec_decode_tokens=scheduled_spec,
                                finished_req_ids=set(),
                            )
                            connector.after_native_update_states(runner, so)

                    # 4) _prepare_inputs: mirrors update_num_computed_tokens_for_batch_change
                    #    and correct_optimistic_seq_lens_cpu (vllm_ascend/spec_decode/utils.py).
                    prev_pos = runner.input_batch.prev_req_id_to_index.get("R", -1)
                    participating = (prev_pos >= 0) and (prev_num_draft_tokens > 0)
                    if participating and prev_valid_count is not None:
                        gpu_num_computed = gpu_num_computed + prev_valid_count
                        cpu_seq_len = (scheduled_num_computed + 1 + num_spec) - (
                            prev_num_draft_tokens + 1 - prev_valid_count
                        )
                    else:
                        gpu_num_computed = scheduled_num_computed
                        cpu_seq_len = scheduled_num_computed + 1 + num_spec

                    # Deferred CPU correction runs before preprocess_mamba (model_runner_v1.py:2421).
                    if deferred_correction_opt is not None and prev_valid_count is not None:
                        req_state.num_computed_tokens -= deferred_correction_opt - (prev_valid_count - 1)

                    gpu_drifts.append(gpu_num_computed - sched_real_computed)
                    max_gpu_pos = gpu_num_computed + num_spec
                    if max_gpu_pos // block_size >= alloc_blocks:
                        unallocated_block_overflows.append((step, max_gpu_pos, alloc_blocks * block_size))

                    # Verify WorkerCheckpointTracker committed_position if swapped right after this step.
                    worker_committed = committed_position(gpu_num_computed, 1 + num_spec, num_spec, valid_count)
                    real_after_step = sched_real_computed + valid_count
                    swap_committed_drifts.append(worker_committed - real_after_step)

                    # If fixed, CPU optimistic_seq_lens_cpu and req_state.num_computed_tokens match GPU.
                    if not clobber_prev_draft_len:
                        self.assertEqual(cpu_seq_len, gpu_num_computed + 1 + num_spec)
                        self.assertEqual(req_state.num_computed_tokens, sched_real_computed)

                    # 5) End of step: publish prev_req_id_to_index and previous async output to scheduler.
                    runner.input_batch.prev_req_id_to_index = {"R": 0}
                    if step >= 1:
                        # Scheduler now receives step-1's output and subtracts rejected placeholders.
                        sched_optimistic_computed -= sched_pending_rejected
                    sched_pending_rejected = (1 + num_spec) - valid_count
                    sched_real_computed = real_after_step
                    prev_valid_count = valid_count

                return gpu_drifts, unallocated_block_overflows, swap_committed_drifts

        # Negative control: clobbering prev_num_draft_len=0 causes permanent +3 GPU drift
        # from Step T+1 onward, overflows into unallocated block 13 (>= 29952) before the
        # scheduler allocates block 13, and inflates swap committed_tokens by +3.
        bad_drifts, bad_overflows, bad_swap_drifts = simulate(clobber_prev_draft_len=True)
        self.assertEqual(bad_drifts[0], 0)
        self.assertTrue(all(d == 3 for d in bad_drifts[1:]), f"expected permanent +3 drift, got {bad_drifts}")
        self.assertTrue(len(bad_overflows) > 0, "negative control must overflow unallocated block 13")
        self.assertTrue(all(d == 3 for d in bad_swap_drifts[1:]))

        # Fixed path: zero GPU drift on every step, zero unallocated block overflows across
        # the 29952 physical page boundary, and exact swap committed_tokens on every step.
        good_drifts, good_overflows, good_swap_drifts = simulate(clobber_prev_draft_len=False)
        self.assertEqual(good_drifts, [0] * len(step_valid_counts))
        self.assertEqual(good_overflows, [])
        self.assertEqual(good_swap_drifts, [0] * len(step_valid_counts))


if __name__ == "__main__":
    unittest.main()
