"""Async hybrid/MTP stream fences and unscheduled-request accepted-count preservation.

Fixes four interacting concurrency and state-loss defects in vLLM-Ascend v0.30
MRV1 async scheduling + hybrid GDN/Mamba + MTP + OSCAR offload:

1. Device-side stream fence (`global_stream` -> `default_stream`):
   Native `_update_states_after_model_execute` launches
   `postprocess_mamba_fused_kernel` (and OSCAR's `worker_step_completed`) on
   `global_stream()`, reading `block_table.gpu` and mutating physical Mamba
   pages. On the next step, `handle_preemptions`, `_update_states`
   (`_zero_block_ids` / `copy_kv_cache_blocks_inplace`), `commit_block_table`,
   and `start_load_kv` run on `default_stream` BEFORE
   `num_accepted_tokens_event.synchronize()`. Recording a dedicated device event
   on `global_stream()` after postprocessing and queueing a device-side
   `current_stream().wait_event(event)` eliminates those races without adding a
   host synchronization stall.

2. Async output stream fence (`global_stream` -> `async_output_copy_stream`):
   `AsyncGPUModelRunnerOutput` waits `async_output_copy_stream` only on
   `default_stream`, so `get_output()` can advance `processed_step_seq` and
   drain `deferred_frees` while `global_stream()` is still writing physical
   pages. Waiting `async_output_copy_stream` on the postprocess event and
   re-recording `async_copy_ready_event` guarantees deferred frees cannot
   reallocate pages until `global_stream()` completes.

3. Preserving `num_accepted_tokens` for temporarily unscheduled running requests:
   Under `use_async_scheduling=True` + `defer_block_free=True`, a running
   request left unscheduled for one or more steps (or across a 0-token
   `kv_connector_no_forward` step) is removed from `input_batch` and popped
   from `prev_req_id_to_index` while retaining its `requests` entry and
   `mamba_state_idx`. When it returns in a later step, native
   `_sync_num_accepted_tokens` sees `prev_positions < 0` and resets its
   accepted count to 1, corrupting `preprocess_mamba`. Snapshotting its old row
   before `_update_states`, harvesting the synchronized D2H count before
   remapping, and restoring it on return preserves the exact GDN state slot.

No heavy modules (`torch`, `torch_npu`, `vllm`, `vllm_ascend`) are imported at
module load time so `plugin.register()` stays stdlib-only.
"""

from __future__ import annotations

from typing import Any


def _device_type(runner) -> str | None:
    device = getattr(runner, "device", None)
    if device is None:
        return None
    device_type = getattr(device, "type", None)
    if device_type is None and isinstance(device, str):
        device_type = device.split(":", 1)[0]
    if not device_type or device_type == "cpu":
        return None
    return device_type


def _device_module(runner):
    device_type = _device_type(runner)
    if device_type is None:
        return None
    import torch
    mod = getattr(torch, device_type, None)
    if mod is None or not hasattr(mod, "Event") or not hasattr(mod, "current_stream"):
        return None
    return mod


def _is_async_hybrid_spec(runner) -> bool:
    if not getattr(runner, "use_async_scheduling", False):
        return False
    if not getattr(runner, "speculative_config", None):
        return False
    model_config = getattr(runner, "model_config", None)
    if model_config is not None and not getattr(model_config, "is_hybrid", False):
        return False
    return True


def record_postprocess_done_event(runner) -> Any:
    """Record a device event on the current stream (global_stream) after postprocess."""
    if not _is_async_hybrid_spec(runner):
        return None
    if getattr(runner, "num_accepted_tokens_event", None) is None:
        return None
    device_mod = _device_module(runner)
    if device_mod is None:
        return None
    event = device_mod.Event()
    event.record()
    runner._oscar_postprocess_done_event = event
    return event


def wait_postprocess_done_on_current_stream(runner) -> bool:
    """Queue a device-side wait on the latest global_stream postprocess event."""
    if runner is None:
        return False
    event = getattr(runner, "_oscar_postprocess_done_event", None)
    if event is None:
        return False
    device_mod = _device_module(runner)
    if device_mod is None:
        return False
    device_mod.current_stream().wait_event(event)
    return True


def fence_async_output_on_postprocess(runner, output) -> bool:
    """Ensure AsyncGPUModelRunnerOutput waits for global_stream postprocessing."""
    if runner is None or output is None:
        return False
    event = getattr(runner, "_oscar_postprocess_done_event", None)
    ready_event = getattr(output, "async_copy_ready_event", None)
    copy_stream = getattr(runner, "async_output_copy_stream", None)
    if event is None or ready_event is None or copy_stream is None:
        return False
    device_mod = _device_module(runner)
    if device_mod is None or not hasattr(device_mod, "stream"):
        return False
    with device_mod.stream(copy_stream):
        copy_stream.wait_event(event)
        ready_event.record()
    return True


def _unscheduled_maps(runner) -> tuple[dict[str, int], dict[str, int]]:
    pending = getattr(runner, "_oscar_pending_unscheduled_accepted", None)
    if pending is None:
        pending = {}
        runner._oscar_pending_unscheduled_accepted = pending
    saved = getattr(runner, "_oscar_saved_unscheduled_accepted", None)
    if saved is None:
        saved = {}
        runner._oscar_saved_unscheduled_accepted = saved
    return pending, saved


def clear_unscheduled_accepted(runner, request_id: str) -> None:
    """Discard any saved unscheduled accepted count for a reset/preempted request."""
    if runner is None:
        return
    pending = getattr(runner, "_oscar_pending_unscheduled_accepted", None)
    if pending is not None:
        pending.pop(request_id, None)
    saved = getattr(runner, "_oscar_saved_unscheduled_accepted", None)
    if saved is not None:
        saved.pop(request_id, None)


def note_unscheduled_before_update_states(runner, scheduler_output) -> None:
    """Snapshot previous row indices of running requests omitted from this step."""
    if not _is_async_hybrid_spec(runner):
        return
    input_batch = getattr(runner, "input_batch", None)
    if input_batch is None:
        return
    pending, saved = _unscheduled_maps(runner)
    requests = getattr(runner, "requests", None) or {}

    invalidate: set[str] = set()
    finished = getattr(scheduler_output, "finished_req_ids", None)
    if finished:
        invalidate.update(finished)
    preempted = getattr(scheduler_output, "preempted_req_ids", None)
    if preempted:
        invalidate.update(preempted)
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
    if new_reqs:
        for req in new_reqs:
            rid = getattr(req, "req_id", None)
            if rid is not None:
                invalidate.add(rid)
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is not None:
        resumed = getattr(cached, "resumed_req_ids", None)
        if resumed:
            invalidate.update(resumed)
        cached_ids = getattr(cached, "req_ids", None) or ()
        cached_computed = getattr(cached, "num_computed_tokens", None) or ()
        for rid, num_computed in zip(cached_ids, cached_computed):
            req_state = requests.get(rid)
            if req_state is not None and num_computed < getattr(req_state, "num_computed_tokens", 0):
                invalidate.add(rid)
    for rid in tuple(pending):
        if rid not in requests:
            invalidate.add(rid)
    for rid in tuple(saved):
        if rid not in requests:
            invalidate.add(rid)
    for rid in invalidate:
        pending.pop(rid, None)
        saved.pop(rid, None)

    prev_map = getattr(input_batch, "prev_req_id_to_index", None)
    if not prev_map:
        return
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    for rid, prev_idx in prev_map.items():
        if rid in invalidate or rid not in requests:
            continue
        if rid in scheduled:
            pending.pop(rid, None)
            saved.pop(rid, None)
        else:
            pending[rid] = int(prev_idx)
            saved.pop(rid, None)


def sync_unscheduled_accepted_tokens(runner, original, num_reqs: int, has_prev_mapping: bool):
    """Harvest pending unscheduled accepted counts before remapping and restore on return."""
    if not _is_async_hybrid_spec(runner):
        return original(runner, num_reqs, has_prev_mapping)

    pending = getattr(runner, "_oscar_pending_unscheduled_accepted", None)
    saved = getattr(runner, "_oscar_saved_unscheduled_accepted", None)
    accepted_buf = getattr(runner, "num_accepted_tokens", None)
    accepted = getattr(accepted_buf, "np", None)

    if pending and accepted is not None:
        if saved is None:
            saved = {}
            runner._oscar_saved_unscheduled_accepted = saved
        capacity = len(accepted)
        for rid, old_idx in list(pending.items()):
            if 0 <= old_idx < capacity:
                value = int(accepted[old_idx])
                if value >= 1:
                    saved[rid] = value
        pending.clear()

    result = original(runner, num_reqs, has_prev_mapping)

    if not saved or accepted is None or num_reqs <= 0:
        return result

    input_batch = getattr(runner, "input_batch", None)
    req_ids = getattr(input_batch, "req_ids", None)
    cpu_accepted = getattr(input_batch, "num_accepted_tokens_cpu", None)
    if req_ids is None or cpu_accepted is None:
        return result

    prev_positions_buf = getattr(runner, "prev_positions", None)
    prev_positions = getattr(prev_positions_buf, "np", None)
    mode = getattr(getattr(runner, "cache_config", None), "mamba_cache_mode", None)
    mamba_state_idx = getattr(runner, "mamba_state_idx", None)

    limit = min(num_reqs, len(req_ids))
    for cur_idx in range(limit):
        rid = req_ids[cur_idx]
        if rid not in saved:
            continue
        value = saved.pop(rid)
        if has_prev_mapping and prev_positions is not None and int(prev_positions[cur_idx]) >= 0:
            continue
        if mode == "align" and isinstance(mamba_state_idx, dict) and rid not in mamba_state_idx:
            continue
        accepted[cur_idx] = value
        cpu_accepted[cur_idx] = value

    return result
