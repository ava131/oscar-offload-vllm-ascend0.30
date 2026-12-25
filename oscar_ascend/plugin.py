"""vllm.general_plugins entry point, stdlib-only and reversible.

Archive #28/#77/#78: register must not initialize torch/NPU/native modules.
Archive #27/#31–33: enabled routing requires an external ready runtime;
never attach undeclared fields to VllmConfig or silently keep native FULL.
Archive #34/#36: native dummy warmup must not masquerade as eager prefill.
Archive #37-49/#127-129/#142/#155: request-window lease notifications wrap
native lifecycle methods without changing scheduler selection or token budget.
Archive #157-160: greedy sampling hooks keep masked rows outside the writer
without changing random probabilities or the frozen device kernels.
Archive #26/#127/#128: prefix checkpoints follow actual FULL/GDN alignment,
without changing state layouts, scheduler class, token budget or native files.
"""

import functools
import importlib.abc
import inspect
import json
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any
from weakref import WeakSet

from .integration.runtime_api import require_runtime


class OscarHookConflictError(RuntimeError):
    """Another integration changed a descriptor owned by this plugin."""


@dataclass
class _Patch:
    owner: type | ModuleType
    name: str
    original: Any
    replacement: Any
    had_own_attribute: bool


_patches: list[_Patch] = []
_cli_patches: list[_Patch] = []
_finder = None
_enabled = False
_passive_only = False
_stats_only = False
_prefix_checkpoint_leases = WeakSet()


def _clear_loaded_selector_cache() -> None:
    # _cached_get_attn_backend memoizes platform decisions. An existing native
    # result must not outlive hook installation, or an OSCAR result restoration.
    module = sys.modules.get("vllm.v1.attention.selector")
    if module is None:
        return
    selector = getattr(module, "_cached_get_attn_backend", None)
    clear = getattr(selector, "cache_clear", None)
    if clear is not None:
        clear()


def _patch_into(registry: list[_Patch], owner: type, name: str, builder) -> None:
    for existing in registry:
        if existing.owner is owner and existing.name == name:
            if owner.__dict__.get(name) is not existing.replacement:
                raise OscarHookConflictError(f"{owner.__name__}.{name} changed after OSCAR installation")
            return
    had_own = name in owner.__dict__
    descriptor = next((base.__dict__[name] for base in getattr(owner, "__mro__", (owner,)) if name in base.__dict__), None)
    if descriptor is None:
        raise OscarHookConflictError(f"required native seam missing: {owner.__name__}.{name}")
    if isinstance(descriptor, classmethod):
        function = descriptor.__func__
        replacement = classmethod(functools.wraps(function)(builder(function)))
    elif isinstance(descriptor, staticmethod):
        function = descriptor.__func__
        replacement = staticmethod(functools.wraps(function)(builder(function)))
    else:
        function = descriptor
        replacement = functools.wraps(function)(builder(function))
    setattr(owner, name, replacement)
    registry.append(_Patch(owner, name, descriptor, replacement, had_own))


def _patch(owner: type, name: str, builder) -> None:
    _patch_into(_patches, owner, name, builder)


def _patch_platform(module: ModuleType) -> None:
    cls = module.NPUPlatform

    def route(original):
        def wrapped(platform_cls, selected_backend, attn_selector_config, num_heads=None):
            native = original(platform_cls, selected_backend, attn_selector_config, num_heads)
            # GDN has its own get_mamba_attn_backend and never enters this seam.
            # MLA/sparse/encoder attention are outside the dense FULL target.
            # Route by selector semantics, not one backend path string: choosing
            # native FA3 must not silently bypass an explicitly enabled OSCAR.
            if (getattr(attn_selector_config, "use_mla", False)
                    or getattr(attn_selector_config, "use_sparse", False)
                    or getattr(attn_selector_config, "use_compress", False)
                    or getattr(attn_selector_config, "attn_type", "decoder") != "decoder"):
                return native
            require_runtime()
            return "oscar_ascend.integration.backend.OscarAttentionBackend"
        return wrapped

    def register_specs(original):
        def wrapped(platform_cls, vllm_config):
            if getattr(vllm_config, "use_v2_model_runner", False):
                raise OscarHookConflictError("OSCAR's cache allocator requires the Ascend V1 model runner")
            original(platform_cls, vllm_config)
            from .integration.specs import register_oscar_spec
            register_oscar_spec()
        return wrapped

    _patch(cls, "get_attn_backend_cls", route)
    _patch(cls, "register_custom_kv_cache_specs", register_specs)
    if hasattr(cls, "_align_hybrid_block_size"):
        def align(original):
            def wrapped(platform_cls, vllm_config, backend_cls):
                from .integration.cache_release import align_hybrid_cache
                return align_hybrid_cache(platform_cls, vllm_config, backend_cls, original)
            return wrapped
        _patch(cls, "_align_hybrid_block_size", align)
    _clear_loaded_selector_cache()


def _offload_active(runner, provider=None, worker=None) -> bool:
    """True only when OSCAR KV offload is actually configured on this runner/worker."""
    if provider is not None and getattr(provider, "_offload_runner", None) is runner:
        return True
    for obj in (runner, worker):
        vllm_config = getattr(obj, "vllm_config", None)
        if getattr(vllm_config, "kv_transfer_config", None) is not None:
            return True
    return False


def _patch_runner(module: ModuleType) -> None:
    cls = module.NPUModelRunner
    release_runner = "kernel_block_sizes" in inspect.signature(cls._reshape_kv_cache_tensors).parameters

    def specs(original):
        def wrapped(runner):
            provider = require_runtime()
            return provider.transform_kv_cache_specs(runner, original(runner))
        return wrapped

    def allocate(original):
        def wrapped(runner, kv_cache_config):
            provider = require_runtime()
            if release_runner:
                from .integration.cache_release import allocate_release_cache
                result = allocate_release_cache(runner, kv_cache_config, provider)
            else:
                result = provider.allocate_kv_cache_tensors(
                    runner, kv_cache_config, lambda config: original(runner, config))
            return result
        return wrapped

    def completed(original):
        def wrapped(runner, output_token_ids, scheduler_output):
            result = original(runner, output_token_ids, scheduler_output)
            provider = require_runtime()
            if _offload_active(runner, provider):
                if getattr(provider, "_offload_runner", None) is runner:
                    from .offload.hooks import worker_step_completed
                    worker_step_completed(runner, output_token_ids, scheduler_output)
                from .integration.async_state_fence import record_postprocess_done_event
                record_postprocess_done_event(runner)
            return result
        return wrapped

    def reshape(original):
        def wrapped(runner, kv_cache_config, kv_cache_raw_tensors, *args, **kwargs):
            provider = require_runtime()
            def native_reshape(config, raw):
                if release_runner:
                    from .integration.cache_release import reshape_release_states
                    return reshape_release_states(runner, original, config, raw, *args, **kwargs)
                return original(runner, config, raw, *args, **kwargs)
            return provider.reshape_kv_cache_tensors(
                runner, kv_cache_config, kv_cache_raw_tensors, native_reshape)
        return wrapped

    def dummy_run(original):
        def wrapped(runner, *args, **kwargs):
            # Native model_runner_v1.py warmup may use ordinary builder.build
            # with ChunkedPrefill even though every dummy slot is -1. Keep an
            # exact, nested scope around the original call; the builder marks
            # dummy_origin without reading slots back from NPU. Import only
            # when this deferred native seam actually executes (#77/#78).
            from .integration.dummy_context import native_dummy_run
            with native_dummy_run():
                return original(runner, *args, **kwargs)
        return wrapped

    _patch(cls, "get_kv_cache_spec", specs)
    _patch(cls, "_allocate_kv_cache_tensors", allocate)
    _patch(cls, "_reshape_kv_cache_tensors", reshape)
    _patch(cls, "_dummy_run", dummy_run)
    if _read_target_config().get("mixed_length"):
        from .integration.mixed_attention import capture_routes
        _patch(cls, "_warmup_and_capture", capture_routes)

        def graph_mode(original):
            def wrapped(runner, *args, **kwargs):
                provider = require_runtime()
                mode = kwargs.get("cudagraph_runtime_mode")
                provider.in_full_graph = getattr(mode, "name", None) == "FULL"
                try:
                    return original(runner, *args, **kwargs)
                finally:
                    provider.in_full_graph = False
            return wrapped
        _patch(cls, "_build_attention_metadata", graph_mode)
    if release_runner and hasattr(cls, "_init_kv_zero_meta") and hasattr(cls, "_zero_block_ids"):
        # #127/#128: native zeroer expands virtual128 blocks, whereas OSCAR
        # packed/window tensors already use physical pages. Do not expand twice.
        def zero_meta(original):
            def wrapped(runner):
                from .integration.cache_release import init_release_zero_meta
                return init_release_zero_meta(runner, original, require_runtime().layers)
            return wrapped

        def zero_blocks(original):
            def wrapped(runner, block_ids):
                from .integration.cache_release import zero_release_cache_blocks
                return zero_release_cache_blocks(runner, block_ids, original)
            return wrapped

        _patch(cls, "_init_kv_zero_meta", zero_meta)
        _patch(cls, "_zero_block_ids", zero_blocks)

    def classified_dispatch(original):
        signature = inspect.signature(original)

        def wrapped(runner, *args, **kwargs):
            from .integration.prefill_state_contract import force_prefill_eager
            bound = signature.bind(runner, *args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            if force_prefill_eager(
                    runner, values["num_reqs"], values["num_scheduled_tokens_np"],
                    values["max_num_scheduled_tokens"], values.get("force_uniform_decode")):
                values["force_eager"] = True
                if not getattr(runner, "_oscar_prefill_state_logged", False):
                    cache = getattr(runner, "cache_config", None)
                    if cache is None:
                        cache = runner.vllm_config.cache_config
                    print(f"[oscar] PREFILL_STATE_FIX cache_mode={cache.mamba_cache_mode} "
                          "route=native_prefill mtp=enabled decode_graph=retained", flush=True)
                    runner._oscar_prefill_state_logged = True
            return original(*bound.args, **bound.kwargs)
        return wrapped

    # The v0.30 runner checks the real hybrid prompt boundary itself before
    # graph dispatch. Leave that path native, including dummy/capture selection.
    if not release_runner and hasattr(cls, "_determine_batch_execution_and_padding"):
        _patch(cls, "_determine_batch_execution_and_padding", classified_dispatch)

    # Validate target identity before Attention constructors select rotations;
    # request-window sidecars are sealed after native loading. Registration is light.
    def loaded(original):
        def wrapped(runner, *args, **kwargs):
            provider = require_runtime()
            # #86/#97: raw `vllm serve` can differ from OSCAR_TARGET_CONFIG.
            # Attention constructors load rotations inside original(), so the
            # model identity must agree before entering native model loading.
            from .integration.model_identity import validate_runner_model_identity
            validate_runner_model_identity(provider.config, runner)
            if release_runner and not getattr(runner, "_oscar_topology_logged", False):
                # Dense v0.30 replicas reset data_parallel_rank to zero. The
                # index survives and tp_rank is local to this runner's group.
                parallel = runner.vllm_config.parallel_config
                offload = runner.vllm_config.kv_transfer_config is not None
                print(f"[oscar] WORKER_TOPOLOGY dp_index={parallel.data_parallel_index} "
                      f"dp_size={provider.config.get('data_parallel_size', 1)} "
                      f"tp_rank={runner.tp_rank} tp_size={parallel.tensor_parallel_size} "
                      f"device={runner.device} offload={'on' if offload else 'off'}", flush=True)
                from .integration.mixed_length import log_worker_config
                log_worker_config(runner, provider)
                runner._oscar_topology_logged = True
            result = original(runner, *args, **kwargs)
            if getattr(provider, "request_windows_enabled", False):
                provider.seal_request_windows(runner)
            return result
        return wrapped

    def prepared(original):
        @contextmanager
        def wrapped(runner, *args, **kwargs):
            provider = require_runtime()
            enabled = getattr(provider, "request_windows_enabled", False)
            with original(runner, *args, **kwargs):
                if enabled:
                    provider.begin_request_window_input_prep(runner)
                try:
                    yield
                finally:
                    if enabled:
                        provider.end_request_window_input_prep(runner)
        return wrapped

    def updated(original):
        def wrapped(runner, scheduler_output):
            provider = require_runtime()
            offload = _offload_active(runner, provider)
            if offload:
                from .integration.async_state_fence import (
                    note_unscheduled_before_update_states,
                    wait_postprocess_done_on_current_stream,
                )
                wait_postprocess_done_on_current_stream(runner)
                note_unscheduled_before_update_states(runner, scheduler_output)
            if getattr(provider, "mixed_length", False):
                from .integration.mixed_length import prepare_worker
                prepare_worker(runner, provider, scheduler_output)
            if release_runner and getattr(scheduler_output, "kv_cache_block_copies", None):
                from .integration.cache_release import prepare_cache_block_copies
                scheduler_output = prepare_cache_block_copies(runner, scheduler_output)
            if os.environ.get("OSCAR_TIMER_CONTROL"):
                with _observer_timer().phase("host_update_states"):
                    result = original(runner, scheduler_output)
            else:
                result = original(runner, scheduler_output)
            if getattr(provider, "request_windows_enabled", False):
                provider.publish_request_window_map(runner, scheduler_output)
            if getattr(provider, "_offload_runner", None) is runner:
                from vllm.distributed.kv_transfer import get_kv_transfer_group
                get_kv_transfer_group().after_native_update_states(runner, scheduler_output)
            return result  # native deferred MTP corrections must survive
        return wrapped

    def synced_accepted(original):
        def wrapped(runner, num_reqs, has_prev_mapping):
            if not _offload_active(runner, require_runtime()):
                return original(runner, num_reqs, has_prev_mapping)
            from .integration.async_state_fence import sync_unscheduled_accepted_tokens
            return sync_unscheduled_accepted_tokens(runner, original, num_reqs, has_prev_mapping)
        return wrapped

    def sampled(original):
        def fenced(runner, *args, **kwargs):
            result = original(runner, *args, **kwargs)
            if _offload_active(runner, require_runtime()):
                from .integration.async_state_fence import fence_async_output_on_postprocess
                fence_async_output_on_postprocess(runner, result)
            return result
        if _observer_requested():
            return _wrap_observer_sample(fenced)
        return fenced

    for name, wrapper in (("load_model", loaded), ("synchronize_input_prep", prepared),
                          ("_update_states", updated),
                          ("_update_states_after_model_execute", completed),
                          ("_sync_num_accepted_tokens", synced_accepted),
                          ("sample_tokens", sampled)):
        if hasattr(cls, name):
            _patch(cls, name, wrapper)
    _patch_passive_runner(module)


def request_window_runner_hooks_present(runner):
    names = {patch.name for patch in _patches if patch.owner in type(runner).__mro__}
    return {"load_model", "synchronize_input_prep", "_update_states"} <= names


def _read_target_config():
    # Cache planning and scheduler hooks can run before NPU workers start.
    path = Path(os.environ.get("OSCAR_TARGET_CONFIG",
                Path(__file__).resolve().parents[1] / "configs/target.json"))
    from .integration.mixed_length import mixed_length_threshold
    config = json.loads(path.read_text())
    config["mixed_length_threshold"] = mixed_length_threshold(config)
    config["mixed_length"] = config["mixed_length_threshold"] is not None
    return config


def _request_windows_configured():
    enabled = _read_target_config().get("experimental_request_windows", False)
    if type(enabled) is not bool:
        raise OscarHookConflictError("experimental_request_windows must be an explicit boolean")
    return enabled


def _patch_request_window_scheduler(module):
    """Keep native schedule/preempt bodies; add missing forced-reset notices."""
    if not _request_windows_configured():
        return

    def preempt(original):
        def wrapped(scheduler, request, timestamp, *args, **kwargs):
            result = original(scheduler, request, timestamp, *args, **kwargs)
            from .request_windows import note_preemption
            note_preemption(scheduler, request.request_id)
            return result
        return wrapped

    def schedule(original):
        def wrapped(scheduler, *args, **kwargs):
            result = original(scheduler, *args, **kwargs)
            from .request_windows import publish_preemptions
            return publish_preemptions(scheduler, result)
        return wrapped

    _patch(module.Scheduler, "_preempt_request", preempt)
    _patch(module.Scheduler, "schedule", schedule)


def request_window_scheduler_hooks_present(scheduler_cls):
    names = {patch.name for patch in _patches
             if patch.owner in scheduler_cls.__mro__ and
             getattr(scheduler_cls, patch.name) is patch.replacement}
    return {"_preempt_request", "schedule"} <= names


def _patch_scheduler_constructor(module, *, prefix, defer_release_hooks):
    """Ascend installs its v0.30 scheduler overrides after the vLLM import."""
    def initialized(original):
        def wrapped(scheduler, *args, **kwargs):
            if defer_release_hooks:
                with _atomic_hook_install():
                    if prefix:
                        _patch_prefix_checkpoint_split(module)
                    _install_stats_scheduler(module)
            result = original(scheduler, *args, **kwargs)
            if not prefix:
                return result
            connector = getattr(scheduler, "connector", None)
            if getattr(connector, "_oscar_offload", False):
                with _atomic_hook_install():
                    _patch_offload_scheduler(module)
                connector.bind_scheduler(scheduler)
                coordinator = getattr(getattr(scheduler, "kv_cache_manager", None), "coordinator", None)
                if coordinator is not None and hasattr(coordinator, "skips_eagle_block_drop"):
                    # Co-located OSCAR store caches only verified prompt checkpoints
                    # strictly before prompt end (never remote draft/verifier windows).
                    # Match standalone OSCAR lookup/terminal boundaries so prompts
                    # <= 2*block_size (<= 4608 on TP4) are not zeroed out.
                    coordinator.skips_eagle_block_drop = True
            if _read_target_config().get("mixed_length"):
                from .integration.mixed_length import install_scheduler
                install_scheduler(scheduler)
            from .integration.prefix_checkpoint import policy_for_scheduler
            policy = policy_for_scheduler(scheduler)
            scheduler._oscar_prefix_checkpoint_policy = policy
            if policy is not None:
                from .integration.prefix_checkpoint import PrefixCheckpointLeases
                coordinator = scheduler.kv_cache_manager.coordinator
                _patch_prefix_checkpoint_coordinator(type(coordinator))
                coordinator._oscar_prefix_checkpoint_leases = PrefixCheckpointLeases(coordinator, policy)
                _prefix_checkpoint_leases.add(coordinator._oscar_prefix_checkpoint_leases)
                print("[oscar] PREFIX_CHECKPOINT_FIX "
                      f"joint_tokens={policy.alignment_tokens} "
                      f"gdn_tokens={policy.state_block_tokens} "
                      "terminal=native_full_lookup low_budget=native_state_blocks "
                      "retention=active_prompt_checkpoint_v1",
                      flush=True)
            return result
        return wrapped

    _patch(module.Scheduler, "__init__", initialized)


def _patch_prefix_checkpoint_split(module):
    def aligned(original):
        def wrapped(scheduler, request, num_new_tokens,
                    num_new_local_computed_tokens=0, num_external_computed_tokens=0):
            local_store = getattr(getattr(scheduler, "connector", None), "_oscar_offload", False)
            if scheduler._oscar_prefix_checkpoint_policy is not None:
                from .integration.prefix_checkpoint import split_prefix_checkpoint
                transfer = getattr(getattr(scheduler, "vllm_config", None), "kv_transfer_config", None)
                # A co-located store also performs cold/chunked prefills. Make
                # its terminal joint checkpoint reachable even for kv_both.
                if transfer is None or not transfer.is_kv_consumer or local_store:
                    planned = split_prefix_checkpoint(scheduler, request, num_new_tokens,
                                                      num_new_local_computed_tokens,
                                                      num_external_computed_tokens)
                    if planned is not None:
                        num_new_tokens = planned
            # The release splitter must still enforce its own shared-prefix,
            # partial-tail and state boundaries inside our proposed chunk.
            # For a co-located OSCAR store whose coordinator suppresses the
            # EAGLE last-block drop, suppress the matching split backoff too.
            if local_store:
                coordinator = getattr(getattr(scheduler, "kv_cache_manager", None), "coordinator", None)
                if getattr(coordinator, "skips_eagle_block_drop", False):
                    drop_attrs = tuple(
                        name for name in ("use_eagle", "use_eagle_block_drop")
                        if hasattr(scheduler, name)
                    )
                    saved = {name: getattr(scheduler, name) for name in drop_attrs}
                    for name in drop_attrs:
                        setattr(scheduler, name, False)
                    try:
                        return original(scheduler, request, num_new_tokens,
                                        num_new_local_computed_tokens, num_external_computed_tokens)
                    finally:
                        for name, value in saved.items():
                            setattr(scheduler, name, value)
            return original(scheduler, request, num_new_tokens,
                            num_new_local_computed_tokens, num_external_computed_tokens)
        return wrapped

    _patch(module.Scheduler, "_mamba_block_aligned_split", aligned)


def _patch_prefix_checkpoint_scheduler(module):
    _patch_scheduler_constructor(module, prefix=True, defer_release_hooks=False)
    _patch_prefix_checkpoint_split(module)


def _patch_prefix_checkpoint_coordinator(cls):
    """Archive #37-49/#171: pair native checkpoint ownership and native free."""
    def cached(original):
        def wrapped(coordinator, request, num_computed_tokens):
            result = original(coordinator, request, num_computed_tokens)
            leases = getattr(coordinator, "_oscar_prefix_checkpoint_leases", None)
            if leases is not None:
                leases.observe(request, num_computed_tokens)
            return result
        return wrapped

    def freed(original):
        def wrapped(coordinator, request_id):
            result = original(coordinator, request_id)
            leases = getattr(coordinator, "_oscar_prefix_checkpoint_leases", None)
            if leases is not None:
                # Rejoin native LRU after the corresponding FULL pages. A state
                # still in the request table has already lost its native owner.
                leases.release(request_id)
            return result
        return wrapped

    _patch(cls, "cache_blocks", cached)
    _patch(cls, "free", freed)
    if hasattr(cls, "pop_blocks_for_free"):
        def deferred(original):
            def wrapped(coordinator, request_id):
                blocks = original(coordinator, request_id)
                leases = getattr(coordinator, "_oscar_prefix_checkpoint_leases", None)
                if leases is not None:
                    held = leases.take(request_id)
                    if held:
                        # The scheduler releases in reverse order after its fence.
                        blocks[:0] = reversed(held)
                return blocks
            return wrapped
        _patch(cls, "pop_blocks_for_free", deferred)


def _patch_scheduler(module):
    _patch_request_window_scheduler(module)
    if hasattr(module.Scheduler, "_drain_deferred_frees"):
        _patch_scheduler_constructor(module, prefix=True, defer_release_hooks=True)
    else:
        _patch_prefix_checkpoint_scheduler(module)
        _patch_stats_scheduler(module)


def _patch_offload_scheduler(module):
    from .offload.hooks import before_preempt, resetting_cache, request_branched

    def preempt(original):
        def wrapped(scheduler, request, *args, **kwargs):
            before_preempt(scheduler, request)
            return original(scheduler, request, *args, **kwargs)
        return wrapped

    def reset(original):
        def wrapped(scheduler, reset_running_requests=False, reset_connector=False):
            with resetting_cache(scheduler, reset_running_requests=reset_running_requests) as complete:
                result = original(scheduler, reset_running_requests, reset_connector)
                complete(result)
                return result
        return wrapped

    def branch(original):
        def wrapped(scheduler, session, update):
            request_branched(scheduler, session)
            return original(scheduler, session, update)
        return wrapped

    _patch(module.Scheduler, "_preempt_request", preempt)
    _patch(module.Scheduler, "reset_prefix_cache", reset)
    _patch(module.Scheduler, "_update_request_as_session", branch)


def _patch_stats_scheduler(module):
    if hasattr(getattr(module, "Scheduler", None), "_drain_deferred_frees"):
        _patch_scheduler_constructor(module, prefix=False, defer_release_hooks=True)
    else:
        _install_stats_scheduler(module)


def _install_stats_scheduler(module):
    from .integration.serving_stats import install
    install(module, _patch)


def _patch_attention_registration(module: ModuleType) -> None:
    """Allocate sidecars while native load_model still measures persistent bytes."""
    def registered(original):
        def wrapped(layer, *args, **kwargs):
            result = original(layer, *args, **kwargs)
            provider = getattr(getattr(layer, "impl", None), "provider", None)
            if provider is not None and getattr(provider, "request_windows_enabled", False):
                provider.register_request_window_layer(layer)
            return result
        return wrapped
    _patch(module.Attention, "__init__", registered)


def _wrap_observer_sample(original):
    def wrapped(runner, *args, **kwargs):
        timer = _observer_timer()
        try:
            with timer.phase("sample_tokens"):
                result = original(runner, *args, **kwargs)
        except BaseException as error:
            timer.end_step(error)
            raise
        timer.end_step()
        return result
    return wrapped


def _zero_meta_hook_present(runner) -> bool:
    cls = type(runner)
    return any(
        patch.name == "_init_kv_zero_meta"
        and patch.owner in cls.__mro__
        and getattr(cls, "_init_kv_zero_meta", None) is patch.replacement
        for patch in _patches
    )


def _patch_passive_runner(module: ModuleType) -> None:
    """Observe native runner boundaries without touching their arguments."""
    if os.environ.get("OSCAR_INTERNAL_BREAKDOWN_DIR"):
        def internal_execute(original):
            def wrapped(runner, scheduler_output, *args, **kwargs):
                from .internal_breakdown import observer
                diagnostic = observer()
                diagnostic.begin_step(scheduler_output)
                try:
                    result = original(runner, scheduler_output, *args, **kwargs)
                except BaseException as error:
                    diagnostic.end_step(error)
                    raise
                diagnostic.end_step()
                return result
            return wrapped
        _patch(module.NPUModelRunner, "execute_model", internal_execute)
    if os.environ.get("OSCAR_FLIGHT_LOG_DIR"):
        def flight_execute(original):
            def wrapped(runner, scheduler_output, *args, **kwargs):
                from .integration.flight_recorder import record
                counts = getattr(scheduler_output, "num_scheduled_tokens", {})
                metadata = getattr(scheduler_output, "kv_connector_metadata", None)
                record("batch_begin", tokens=getattr(scheduler_output, "total_num_scheduled_tokens", None),
                       batch_id=getattr(metadata, "batch_id", None),
                       transfers=[job.event_id for job in getattr(metadata, "jobs", ())],
                       requests=list(counts.items())[:128])
                try:
                    result = original(runner, scheduler_output, *args, **kwargs)
                except BaseException as error:
                    record("exception", site="execute_model", error=str(error)[:4096])
                    raise
                record("batch_return", device_completion=False)
                return result
            return wrapped
        if not _observer_requested():
            _patch(module.NPUModelRunner, "execute_model", flight_execute)
    if not _observer_requested():
        return
    cls = module.NPUModelRunner

    def execute(original):
        def wrapped(runner, scheduler_output, *args, **kwargs):
            timer = _observer_timer()
            timer.begin_step(scheduler_output)
            if os.environ.get("OSCAR_PROFILE_CONTROL"):
                from .serving_profile import ProfileMetadata
                if isinstance(scheduler_output.kv_connector_metadata, ProfileMetadata):
                    scheduler_output.kv_connector_metadata = None
            try:
                result = original(runner, scheduler_output, *args, **kwargs)
            except BaseException as error:
                timer.end_step(error)
                raise
            if result is not None:
                timer.end_step()
            return result
        return wrapped

    def forward(original):
        def wrapped(runner, *args, **kwargs):
            with _observer_timer().phase("target_forward"):
                return original(runner, *args, **kwargs)
        return wrapped

    def draft(original):
        def wrapped(runner, *args, **kwargs):
            with _observer_timer().phase("draft_proposal"):
                return original(runner, *args, **kwargs)
        return wrapped

    _patch(cls, "execute_model", (lambda original: flight_execute(execute(original)))
           if os.environ.get("OSCAR_FLIGHT_LOG_DIR") else execute)
    _patch(cls, "sample_tokens", _wrap_observer_sample)
    _patch(cls, "_model_forward", forward)
    _patch(cls, "propose_draft_token_ids", draft)
    # These CPU preparation seams exist in the pinned native runner. Observe
    # availability without requiring optional seams in old host fixtures.
    if _diagnostic_requested():
        def host_scope(name):
            def decorate(original):
                def wrapped(runner, *args, **kwargs):
                    with _observer_timer().phase(name):
                        return original(runner, *args, **kwargs)
                return wrapped
            return decorate
        for name in ("_update_states", "_prepare_inputs", "_build_attention_metadata", "_bookkeeping_sync",
                     "_update_full_graph_params_if_needed"):
            if hasattr(cls, name):
                _patch(cls, name, host_scope("host" + name))


def _diagnostic_requested():
    path = os.environ.get("OSCAR_PROFILE_CONTROL") or os.environ.get("OSCAR_TIMER_CONTROL")
    return bool(path and Path(path).is_file())


def _observer_requested():
    return bool(os.environ.get("OSCAR_PASSIVE_TIMING_CONTROL")) or _diagnostic_requested()


def _observer_timer():
    # Installation checked the file once; hot scopes must not stat a file.
    if os.environ.get("OSCAR_PROFILE_CONTROL"):
        from . import serving_profile
        return serving_profile
    if os.environ.get("OSCAR_TIMER_CONTROL"):
        from . import diagnostic_timer
        return diagnostic_timer
    from . import passive_timing
    return passive_timing


def _patch_mtp_forward(module: ModuleType) -> None:
    """Observe MTP and optionally compact explicitly enabled later eager calls.

    #140/#142/#148/#155: __call__ must wrap the compile decorator so its
    documented skip_compiled branch is reached before any compiled graph.
    """
    cls = getattr(module, "Qwen3_5MTP", None)
    if cls is None:
        return
    def draft_model(original):
        def wrapped(model, *args, **kwargs):
            with _observer_timer().phase("draft_forward"):
                return original(model, *args, **kwargs)
        return wrapped
    if _observer_requested():
        _patch(cls, "forward", draft_model)
    if not _passive_only:
        def compact(original):
            def wrapped(model, *args, **kwargs):
                provider = require_runtime()
                enabled = getattr(provider, "config", {}).get("experimental_compact_later_mtp", False)
                if type(enabled) is not bool:
                    raise OscarHookConflictError("experimental_compact_later_mtp must be an explicit boolean")
                if not enabled:
                    return original(model, *args, **kwargs)
                from .integration.compact_later_mtp import compact_later_mtp_call
                return compact_later_mtp_call(original, model, args, kwargs, provider)
            return wrapped
        _patch(cls, "__call__", compact)


def _patch_gdn_prefill_classification(module: ModuleType) -> None:
    """#163/#174: preserve prompt state in none/align; GDN kernels stay native."""
    if not hasattr(module.AscendGDNAttentionMetadataBuilder, "_fold_spec_sized_prefill_chunks_into_spec"):
        # v0.30 removed the fold. Its GDN builder already sorts boolean masks
        # stably in float32 and uses actual draft membership for spec rows.
        return
    def boolean_sort(original):
        def wrapped(tensor):
            import torch
            if tensor.dtype == torch.bool:
                return torch.argsort(tensor.to(torch.float32), stable=True)
            return original(tensor)
        return wrapped
    if hasattr(module, "_stable_argsort_for_npu"):
        before = len(_patches)
        _patch(module, "_stable_argsort_for_npu", boolean_sort)
        if len(_patches) > before:
            print("[oscar] GDN_BOOLEAN_SORT dtype=float32 stable=true non_boolean=native", flush=True)

    def retain_prefill(original):
        def wrapped(builder, common_attn_metadata, spec_sequence_masks_cpu, num_accepted_tokens):
            from .integration.prefill_state_contract import keep_prefill_state
            return keep_prefill_state(builder, original, common_attn_metadata,
                                      spec_sequence_masks_cpu, num_accepted_tokens)
        return wrapped
    _patch(module.AscendGDNAttentionMetadataBuilder,
           "_fold_spec_sized_prefill_chunks_into_spec", retain_prefill)


def _patch_mtp_proposer(module: ModuleType) -> None:
    """Archive #157: bind explicit native discard rows without altering GDN.

    Both construction paths run before the native model/graph call. The
    context is reset on exceptions and never persists a prior batch's mask.
    """
    cls = module.AscendSpecDecodeBaseProposer

    def scoped(dummy):
        def decorate(original):
            parameters = tuple(inspect.signature(original).parameters)[1:]  # exclude self
            common_index = parameters.index("common_attn_metadata") if "common_attn_metadata" in parameters else None
            rejected_index = parameters.index("num_rejected_tokens_gpu") if "num_rejected_tokens_gpu" in parameters else None
            native_corrects_lengths = "num_speculative_tokens" in parameters

            def wrapped(proposer, *args, **kwargs):
                if proposer.method != "mtp":
                    return original(proposer, *args, **kwargs)
                from .integration.draft_discard import native_draft_scope
                common = None if dummy else kwargs.get(
                    "common_attn_metadata", args[common_index] if common_index is not None and common_index < len(args) else None)
                rejected = None if dummy else kwargs.get(
                    "num_rejected_tokens_gpu", args[rejected_index] if rejected_index is not None and rejected_index < len(args) else None)
                with native_draft_scope(proposer, dummy=dummy, common=common, rejected_tokens=rejected,
                                        native_corrects_lengths=native_corrects_lengths):
                    return original(proposer, *args, **kwargs)
            return wrapped
        return decorate

    _patch(cls, "_propose", scoped(False))
    _patch(cls, "dummy_run", scoped(True))


def _patch_native_attention(module: ModuleType) -> None:
    """Record native attention, including CP inheritance and C8 override."""
    if not _observer_requested():
        return
    def observe(original):
        def wrapped(impl, *args, **kwargs):
            with _observer_timer().phase("native_attention", backend=type(impl).__name__):
                return original(impl, *args, **kwargs)
        return wrapped
    _patch(module.AscendAttentionBackendImpl, "forward", observe)
    _patch(module.AscendC8AttentionBackendImpl, "forward", observe)


def _patch_native_gdn(module: ModuleType) -> None:
    """#140/#143: observe native GDN separately from FULL; no data changes."""
    if not _diagnostic_requested():
        return
    def observe(original):
        def wrapped(layer, *args, **kwargs):
            with _observer_timer().phase("native_gdn", backend=type(layer).__name__):
                return original(layer, *args, **kwargs)
        return wrapped
    _patch(module.AscendGatedDeltaNetAttention, "forward", observe)


def _patch_module_sampling_function(module: ModuleType, name: str, builder) -> None:
    """Track a module function in the same reversible registry as class seams."""
    for existing in _patches:
        if existing.owner is module and existing.name == name:
            if module.__dict__.get(name) is not existing.replacement:
                raise OscarHookConflictError(f"{module.__name__}.{name} changed after OSCAR installation")
            return
    current = module.__dict__.get(name)
    if not callable(current):
        raise OscarHookConflictError(f"required native seam missing: {module.__name__}.{name}")
    # A deferred sampler import may already have imported our defining-module
    # wrapper. Restore the true native function in both modules on unregister.
    original = getattr(current, "_oscar_native_sampling_original", current)
    replacement = functools.wraps(original)(builder(original))
    replacement._oscar_native_sampling_original = original
    setattr(module, name, replacement)
    _patches.append(_Patch(module, name, original, replacement, True))


def _patch_native_greedy_sampling(module: ModuleType) -> None:
    """Patch both greedy aliases and guard native first-row cumulative reads."""
    if _passive_only or os.environ.get("OSCAR_ENABLED") != "1":
        return
    if module.__name__ == "vllm_ascend.sample.rejection_sampler" and getattr(module, "HAS_TRITON", None) is False:
        # The native PyTorch writer does not execute either unsafe Triton load.
        # Respect that native capability choice; no numerical failure fallback.
        return
    native_greedy = getattr(module, "rejection_greedy_sample_with_triton", None)
    if native_greedy is not None and "synthetic_mode" in inspect.signature(native_greedy).parameters:
        # The v0.30 writer masks the first cumulative read with offset > 0,
        # zeroes inactive row counts, and supports synthetic sampling. Keep
        # both module aliases and the random/greedy outer sampler native.
        return

    def greedy_writer(original):
        def replacement(*args, **kwargs):
            from .integration.greedy_sampling import rejection_greedy_sample_with_triton
            return rejection_greedy_sample_with_triton(*args, **kwargs)
        return replacement

    _patch_module_sampling_function(module, "rejection_greedy_sample_with_triton", greedy_writer)
    if module.__name__ == "vllm_ascend.sample.rejection_sampler":
        already_installed = any(p.owner is module and p.name == "rejection_sample" for p in _patches)
        def guarded_sampling(original):
            def replacement(draft_token_ids, num_draft_tokens, max_spec_len, cu_num_draft_tokens,
                            draft_probs, target_logits_or_tuple, bonus_token_ids, sampling_metadata,
                            synthetic_mode=False, synthetic_conditional_rates=None, ori_target_logits=None):
                from .integration.greedy_sampling import rejection_sample_with_guarded_cu
                return rejection_sample_with_guarded_cu(
                    original, draft_token_ids, num_draft_tokens, max_spec_len, cu_num_draft_tokens,
                    draft_probs, target_logits_or_tuple, bonus_token_ids, sampling_metadata,
                    synthetic_mode, synthetic_conditional_rates, ori_target_logits)
            return replacement
        _patch_module_sampling_function(module, "rejection_sample", guarded_sampling)
        if not already_installed:
            print("[oscar] PERF_SAMPLER_FIX greedy_rows=isolated cumulative_prefix_bytes=32", flush=True)


def _patch_compiler_cache(module):
    # Archive #169: native cache load must not call inner AOT code with the
    # outer graph's argument list. Installed only for active OSCAR routing.
    def checked_load(original):
        def wrapped(compiler, handle, graph, example_inputs, graph_index, compile_range):
            from .integration.compile_cache import load_compatible
            return load_compatible(original, compiler, handle, graph,
                                   example_inputs, graph_index, compile_range)
        return wrapped

    _patch(module.AscendCompiler, "load", checked_load)


def _patch_request(module):
    config = _read_target_config()
    if not config.get("mixed_length"):
        return
    from .integration.mixed_length import pin_request
    threshold = config["mixed_length_threshold"]

    def hashing(original):
        def wrapped(request, *args, **kwargs):
            pin_request(request, threshold)
            return original(request, *args, **kwargs)
        return wrapped

    _patch(module.Request, "update_block_hashes", hashing)


def _patch_new_request_data(module):
    if not _read_target_config().get("mixed_length"):
        return

    def transport(original):
        def wrapped(cls, request, *args, **kwargs):
            item = original(cls, request, *args, **kwargs)
            item._oscar_native = request._oscar_native
            return item
        return wrapped

    _patch(module.NewRequestData, "from_request", transport)


_callbacks = {
    "vllm.v1.request": _patch_request,
    "vllm.v1.core.sched.output": _patch_new_request_data,
    "vllm_ascend.compilation.compiler_interface": _patch_compiler_cache,
    "vllm_ascend.platform": _patch_platform,
    "vllm_ascend.worker.model_runner_v1": _patch_runner,
    "vllm_ascend.attention.attention_v1": _patch_native_attention,
    "vllm.model_executor.models.qwen3_5_mtp": _patch_mtp_forward,
    "vllm_ascend.spec_decode.llm_base_proposer": _patch_mtp_proposer,
    "vllm.model_executor.layers.attention.attention": _patch_attention_registration,
    "vllm.v1.core.sched.scheduler": _patch_scheduler,
    "vllm_ascend.ops.triton.reject_sample": _patch_native_greedy_sampling,
    "vllm_ascend.sample.rejection_sampler": _patch_native_greedy_sampling,
    "vllm_ascend.ops.gdn_attn_builder": _patch_gdn_prefill_classification,
    "vllm_ascend.ops.gdn": _patch_native_gdn,
}


def _patch_graph_evidence(module):
    mixed = not _passive_only and _read_target_config().get("mixed_length", False)
    monitoring = bool(os.environ.get("OSCAR_ATTENTION_RUN_ID"))

    def patch_graph(builder):
        def build(original):
            inner = builder(original)
            if mixed:
                from .integration.mixed_attention import graph_call
                inner = graph_call(inner, module)
            if not monitoring:
                return inner
            from .attention_observation import worker_observation
            def observed(wrapper, *args, **kwargs):
                if worker_observation.layer is None:
                    return inner(wrapper, *args, **kwargs)
                return worker_observation.graph_call(inner, wrapper, module.get_forward_context(), args, kwargs)
            return observed
        _patch(module.ACLGraphWrapper, "__call__", build)

    if os.environ.get("OSCAR_INTERNAL_BREAKDOWN_DIR"):
        def internal_graph(original):
            def wrapped(wrapper, *args, **kwargs):
                from .internal_breakdown import observer
                context = module.get_forward_context()
                active = context.cudagraph_runtime_mode == wrapper.runtime_mode
                with observer().graph_scope(active, context.batch_descriptor):
                    return original(wrapper, *args, **kwargs)
            return wrapped
        patch_graph(internal_graph)
    if os.environ.get("OSCAR_FLIGHT_LOG_DIR"):
        def flight_graph(original):
            def wrapped(wrapper, *args, **kwargs):
                from .integration.flight_recorder import record
                context = module.get_forward_context()
                descriptor = context.batch_descriptor
                active = context.cudagraph_runtime_mode == wrapper.runtime_mode
                entry = wrapper.concrete_aclgraph_entries.get(descriptor) if active else None
                replay = entry is not None and entry.aclgraph is not None
                record("graph_submit", wrapper=id(wrapper), descriptor=str(descriptor)[:1024],
                       active=active, replay=replay, device_completion=False)
                try:
                    result = original(wrapper, *args, **kwargs)
                except BaseException as error:
                    record("exception", site="acl_graph", error=str(error)[:4096])
                    raise
                if active:
                    record("graph_replay_return" if replay else "graph_capture_return",
                           wrapper=id(wrapper), descriptor=str(descriptor)[:1024],
                           device_completion=False)
                return result
            return wrapped
        if not os.environ.get("OSCAR_TRACE_DIR") and not _diagnostic_requested():
            patch_graph(flight_graph)
    # Native acl_graph.py:138-257 owns the capture/replay branch. Hook only
    # when explicitly collecting probe evidence, not in performance runs.
    if not os.environ.get("OSCAR_TRACE_DIR") and not _diagnostic_requested():
        if monitoring or mixed:
            patch_graph(lambda original: original)
        return
    def observe(original):
        def wrapped(wrapper,*args,**kwargs):
            context=module.get_forward_context()
            active=context.cudagraph_runtime_mode==wrapper.runtime_mode
            descriptor=context.batch_descriptor
            entry=wrapper.concrete_aclgraph_entries.get(descriptor) if active else None
            replay=entry is not None and entry.aclgraph is not None
            # #133/#142-143: arm only at the model boundary after the primary
            # batch. Captured kernels stay unchanged; time whole replay from
            # outside its graph. Eager attention has its own phase events.
            from . import device_timing
            observer = _observer_timer()
            from .integration.dummy_context import is_native_dummy_run
            if not is_native_dummy_run():
                device_timing.refresh()
            if active and not replay and (os.environ.get("OSCAR_TIMER_CONTROL") or os.environ.get("OSCAR_PROFILE_CONTROL")) and observer.active():
                observer.note_graph_capture()
            if replay and observer.active():
                with observer.phase("graph_replay", tokens=getattr(descriptor, "num_tokens", None),
                                          requests=getattr(descriptor, "num_reqs", None),
                                          graph_scope="whole_model_graph"):
                    result=original(wrapper,*args,**kwargs)
            elif replay and device_timing.active():
                from .timing import phase
                with phase("graph_replay", tokens=getattr(descriptor, "num_tokens", None),
                           requests=getattr(descriptor, "num_reqs", None),
                           graph_scope="whole_model_graph"):
                    result=original(wrapper,*args,**kwargs)
            else:
                result=original(wrapper,*args,**kwargs)
            if active:
                entry=wrapper.concrete_aclgraph_entries.get(descriptor)
                if entry is not None and entry.aclgraph is not None:
                    from .telemetry import emit_once, emit_throttled
                    emit_once("graph_replay_launch_return" if replay else "graph_capture_return",
                              key=(id(wrapper),str(descriptor),replay),
                              descriptor=str(descriptor),mode=str(wrapper.runtime_mode),
                              device_completion="not_established_by_launch")
                    if replay:
                        # FULL_DECODE_ONLY replay bypasses the Python attention
                        # path, so this is the only decode-phase liveness record.
                        emit_throttled("graph_replay_progress", key=id(wrapper),
                                       descriptor=str(descriptor),mode=str(wrapper.runtime_mode),
                                       device_completion="not_established_by_launch")
            return result
        return wrapped
    patch_graph((lambda original: flight_graph(observe(original)))
                if os.environ.get("OSCAR_FLIGHT_LOG_DIR") else observe)


_callbacks["vllm_ascend.compilation.acl_graph"]=_patch_graph_evidence


def _patch_internal_profile_rpc(module):
    """Flush on serialized native worker RPC, including when inference is idle."""
    worker_cls = getattr(module, "NPUWorker", None)
    if (worker_cls is not None
            and hasattr(worker_cls, "init_device")
            and hasattr(worker_cls, "shutdown")):
        from .integration.current_fia_stats import install_worker_hooks
        install_worker_hooks(module, _patch)
    if (not _passive_only and not _stats_only
            and worker_cls is not None and hasattr(worker_cls, "initialize_from_config")):
        # Native MRV1 worker.py only initializes the KV zeroer for Eagle3/Mamba,
        # skipping method=mtp. Enable OSCAR's physical-page zeroer ONLY when KV
        # offload is active (where recycled pages can be asynchronously restored
        # across preemptions); pure local OSCAR matches vllm-v0.30-release with
        # zero per-page Python zeroing overhead.
        def init_from_config(original):
            def wrapped(worker, kv_cache_config, *args, **kwargs):
                result = original(worker, kv_cache_config, *args, **kwargs)
                runner = getattr(worker, "model_runner", None)
                if (runner is not None
                        and getattr(kv_cache_config, "needs_kv_cache_zeroing", False)
                        and hasattr(runner, "_init_kv_zero_meta")
                        and _zero_meta_hook_present(runner)
                        and not hasattr(runner, "_oscar_zero_components")):
                    provider = require_runtime()
                    if (_offload_active(runner, provider, worker)
                            and getattr(provider, "layers", None)
                            and not getattr(provider, "request_windows_enabled", False)):
                        runner._init_kv_zero_meta()
                return result
            return wrapped
        _patch(worker_cls, "initialize_from_config", init_from_config)
    if os.environ.get("OSCAR_ATTENTION_RUN_ID"):
        from .attention_observation import worker_control
        cls = module.NPUWorker
        name = "oscar_attention_observation"
        if not hasattr(cls, name):
            setattr(cls, name, worker_control)
            _patches.append(_Patch(cls, name, None, worker_control, False))
        elif getattr(cls, name) is not worker_control:
            raise OscarHookConflictError(f"native worker already owns {name}")
    if not os.environ.get("OSCAR_INTERNAL_BREAKDOWN_DIR"):
        return
    cls = getattr(module, "NPUWorker", None) or getattr(module, "Worker", None)
    if cls is None:
        raise OscarHookConflictError("native profiler worker class missing")

    def start(original, rollback):
        def wrapped(worker, *args, **kwargs):
            result = original(worker, *args, **kwargs)
            try:
                from .internal_breakdown import observer
                diagnostic = observer()
                command = json.loads((diagnostic.directory / "control.json").read_text())
                if command.get("command") != "start":
                    raise RuntimeError("internal profiler start RPC requires matching start control")
                diagnostic.control("start", command["session_id"], command["capture_id"])
                diagnostic.control_key = ("start", command["session_id"], command["capture_id"])
            except BaseException:
                # Native profiling must not remain RECORD after a failed RPC.
                try:
                    rollback(worker, *args, **kwargs)
                except BaseException:
                    import logging
                    logging.getLogger(__name__).exception("native profiler rollback failed")
                raise
            return result
        return wrapped

    def stop(original):
        def wrapped(worker, *args, **kwargs):
            # Complete and flush while the native profiler still owns the
            # worker thread; no extra request or background NPU thread.
            try:
                from .internal_breakdown import observer
                diagnostic = observer()
                command = json.loads((diagnostic.directory / "control.json").read_text())
                if command.get("command") != "stop":
                    raise RuntimeError("internal profiler stop RPC requires matching stop control")
                diagnostic.control("stop", command["session_id"], command["capture_id"])
                diagnostic.control_key = ("stop", command["session_id"], command["capture_id"])
            finally:
                result = original(worker, *args, **kwargs)
            return result
        return wrapped
    if hasattr(cls, "profile"):
        def profile(original):
            def wrapped(worker, is_start=True, *args, **kwargs):
                call = lambda owner, *a, **kw: original(owner, is_start, *a, **kw)
                rollback = lambda owner, *a, **kw: original(owner, False, *a, **kw)
                return (start(call, rollback) if is_start else stop(call))(worker, *args, **kwargs)
            return wrapped
        _patch(cls, "profile", profile)
    elif hasattr(cls, "start_profile") and hasattr(cls, "stop_profile"):
        native_stop = cls.stop_profile
        _patch(cls, "start_profile", lambda original: start(original, native_stop))
        _patch(cls, "stop_profile", stop)
    else:
        raise OscarHookConflictError("native worker exposes neither profile(bool) nor start/stop_profile")


_callbacks["vllm_ascend.worker.worker"] = _patch_internal_profile_rpc


def _patch_attention_frontend(module):
    if not os.environ.get("OSCAR_ATTENTION_RUN_ID"):
        return
    from .attention_receipt import start_watcher, stop_watcher
    def start(original):
        def wrapped(engine, *args, **kwargs):
            result = original(engine, *args, **kwargs)
            start_watcher(engine)
            return result
        return wrapped
    def stop(original):
        def wrapped(engine, *args, **kwargs):
            stop_watcher(engine)
            return original(engine, *args, **kwargs)
        return wrapped
    def admit(original):
        async def wrapped(engine, *args, **kwargs):
            result = await original(engine, *args, **kwargs)
            engine._oscar_num_admitted = getattr(engine, "_oscar_num_admitted", 0) + 1
            return result
        return wrapped
    _patch(module.AsyncLLM, "_run_output_handler", start)
    _patch(module.AsyncLLM, "shutdown", stop)
    _patch(module.AsyncLLM, "add_request", admit)


_callbacks["vllm.v1.engine.async_llm"] = _patch_attention_frontend


def _apply_callback(callback, module: ModuleType) -> None:
    if _stats_only:
        if callback is not _patch_scheduler:
            return
        callback = _patch_stats_scheduler
    if _passive_only:
        if callback is _patch_scheduler and os.environ.get("OSCAR_PROFILE_CONTROL"):
            callback = _patch_stats_scheduler
        elif callback is _patch_runner:
            callback = _patch_passive_runner
        elif callback not in {_patch_stats_scheduler, _patch_graph_evidence, _patch_mtp_forward,
                              _patch_native_attention, _patch_native_gdn}:
            return
    with _atomic_hook_install():
        callback(module)


@contextmanager
def _atomic_hook_install():
    first = len(_patches)
    try:
        yield
    except BaseException:
        # A future import can fail after one descriptor was patched. Restore
        # only this callback's changes before propagating that import failure.
        for patch in reversed(_patches[first:]):
            if patch.owner.__dict__.get(patch.name) is not patch.replacement:
                raise OscarHookConflictError(f"partial install changed externally: {patch.name}")
            if patch.had_own_attribute:
                setattr(patch.owner, patch.name, patch.original)
            else:
                delattr(patch.owner, patch.name)
        del _patches[first:]
        raise


class _AfterExecLoader(importlib.abc.Loader):
    def __init__(self, loader, callback):
        self.loader = loader
        self.callback = callback

    def create_module(self, spec):
        creator = getattr(self.loader, "create_module", None)
        return creator(spec) if creator is not None else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        if _enabled:
            _apply_callback(self.callback, module)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class _NativeSeamFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        callback = _callbacks.get(fullname)
        if callback is None or not _enabled:
            return None
        # Preserve the host's loader choice, including editable install hooks.
        # Only finders after us are considered to avoid re-entering ourselves.
        following = False
        for finder in tuple(sys.meta_path):
            if finder is self:
                following = True
                continue
            if not following:
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            spec = find(fullname, path, target)
            if spec is not None:
                if spec.loader is None or not hasattr(spec.loader, "exec_module"):
                    raise OscarHookConflictError(f"native seam has unsupported loader: {fullname}")
                spec.loader = _AfterExecLoader(spec.loader, callback)
                return spec
        return None


def _install_cli_hooks() -> None:
    """Attach lightweight stdlib-only CLI hooks if vLLM CLI modules are loaded.

    Never imports vllm, torch, torch_npu, or vllm_ascend. Leaves OSCAR
    disabled by default until ``--enable-oscar`` is passed to ``vllm serve``.
    """
    arg_utils = sys.modules.get("vllm.engine.arg_utils")
    engine_args_cls = getattr(arg_utils, "EngineArgs", None) if arg_utils is not None else None
    if engine_args_cls is not None:
        if hasattr(engine_args_cls, "add_cli_args"):
            def add_args(original):
                def wrapped(parser, *args, **kwargs):
                    parser = original(parser, *args, **kwargs)
                    from .cli_bootstrap import add_oscar_cli_args
                    return add_oscar_cli_args(parser)
                return wrapped
            _patch_into(_cli_patches, engine_args_cls, "add_cli_args", add_args)

        if hasattr(engine_args_cls, "from_cli_args"):
            def from_args(original):
                def wrapped(cls, args, *rest, **kwargs):
                    if getattr(args, "enable_oscar", False) or getattr(args, "kv_transfer_config", None) is not None:
                        from .cli_bootstrap import bootstrap_from_cli_args
                        bootstrap_from_cli_args(args)
                    return original(cls, args, *rest, **kwargs)
                return wrapped
            _patch_into(_cli_patches, engine_args_cls, "from_cli_args", from_args)

    serve_mod = sys.modules.get("vllm.entrypoints.cli.serve")
    serve_cls = getattr(serve_mod, "ServeSubcommand", None) if serve_mod is not None else None
    if serve_cls is not None:
        if hasattr(serve_cls, "validate"):
            def validate_serve(original):
                def wrapped(self, args, *rest, **kwargs):
                    result = original(self, args, *rest, **kwargs)
                    from .cli_bootstrap import validate_oscar_cli_args
                    validate_oscar_cli_args(args)
                    return result
                return wrapped
            _patch_into(_cli_patches, serve_cls, "validate", validate_serve)

        if hasattr(serve_cls, "cmd"):
            def run_serve(original):
                def wrapped(args, *rest, **kwargs):
                    if hasattr(args, "model_tag") and getattr(args, "model_tag", None) is not None:
                        args.model = args.model_tag
                    from .cli_bootstrap import bootstrap_from_cli_args
                    bootstrap_from_cli_args(args)
                    return original(args, *rest, **kwargs)
                return wrapped
            _patch_into(_cli_patches, serve_cls, "cmd", run_serve)


def activate_oscar() -> None:
    """Activate OSCAR native hooks and default runtime factory in this process."""
    global _enabled, _finder
    if _enabled:
        return
    from .integration.runtime_api import ensure_default_runtime_factory
    ensure_default_runtime_factory()
    _enabled = True
    _finder = _NativeSeamFinder()
    sys.meta_path.insert(0, _finder)
    try:
        for name, callback in _callbacks.items():
            module = sys.modules.get(name)
            # Never patch an in-flight module: our loader wraps future imports,
            # and fully initialized existing modules can be patched immediately.
            if module is not None:
                spec = getattr(module, "__spec__", None)
                if getattr(spec, "_initializing", False):
                    raise OscarHookConflictError(f"register called while native seam is importing: {name}")
                _apply_callback(callback, module)
    except BaseException:
        unregister()
        raise


def register() -> None:
    """Install CLI argument hooks and, when enabled, deferred runtime hooks.

    This function imports no torch, torch_npu, vllm, or vllm_ascend module.
    It also performs no operator loading or device initialization.
    """
    global _enabled, _finder, _stats_only
    _install_cli_hooks()
    if os.environ.get("OSCAR_ENABLED") != "1":
        # Spawned native TP workers invoke this general-plugin entry point.
        # They must install only observation, never the OSCAR runtime factory.
        if os.environ.get("OSCAR_PROFILE_CONTROL"):
            register_passive_observer()
        elif os.environ.get("OSCAR_SERVING_STATS") == "1" and not _enabled:
            _stats_only = True
            _enabled = True
            _finder = _NativeSeamFinder()
            sys.meta_path.insert(0, _finder)
            try:
                for name, callback in _callbacks.items():
                    if name in sys.modules:
                        _apply_callback(callback, sys.modules[name])
            except BaseException:
                unregister()
                raise
        elif _diagnostic_requested():
            register_passive_observer()
        return
    activate_oscar()


def register_passive_observer() -> None:
    """Instrument an explicitly native service without routing OSCAR FULL."""
    global _enabled, _finder, _passive_only
    if not _observer_requested() or _enabled:
        return
    _passive_only = True
    _enabled = True
    _finder = _NativeSeamFinder()
    sys.meta_path.insert(0, _finder)
    try:
        for name, callback in _callbacks.items():
            module = sys.modules.get(name)
            if module is not None:
                _apply_callback(callback, module)
    except BaseException:
        unregister()
        raise


def unregister() -> None:
    """Restore exact original descriptors; refuse to erase another plugin."""
    global _enabled, _finder, _passive_only, _stats_only
    for patch in (*_patches, *_cli_patches):
        if patch.owner.__dict__.get(patch.name) is not patch.replacement:
            raise OscarHookConflictError(f"cannot restore externally changed {patch.owner.__name__}.{patch.name}")
    for leases in _prefix_checkpoint_leases:
        leases.release_all()
    _prefix_checkpoint_leases.clear()
    for patch in reversed(_patches):
        if patch.had_own_attribute:
            setattr(patch.owner, patch.name, patch.original)
        else:
            delattr(patch.owner, patch.name)
    _patches.clear()
    for patch in reversed(_cli_patches):
        if patch.had_own_attribute:
            setattr(patch.owner, patch.name, patch.original)
        else:
            delattr(patch.owner, patch.name)
    _cli_patches.clear()
    if _finder in sys.meta_path:
        sys.meta_path.remove(_finder)
    _finder = None
    _enabled = False
    _passive_only = False
    _stats_only = False
    _clear_loaded_selector_cache()


def hook_status() -> dict:
    return {"enabled": _enabled, "patched": [f"{p.owner.__name__}.{p.name}" for p in _patches]}
