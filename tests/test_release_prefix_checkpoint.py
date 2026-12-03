"""Exercise native v0.30 scheduling and deferred free with OSCAR leases."""
from collections import deque
import functools
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration import prefix_checkpoint, serving_stats
from oscar_ascend.integration.prefix_checkpoint import (
    PrefixCheckpointLeases, PrefixCheckpointPolicy, policy_for_scheduler)
from test_runtime_native import definitions

SCHEDULER = "references/vllm-v0.30.0/vllm/v1/core/sched/scheduler.py"
ASCEND_PATCHES = "references/vllm-ascend-v0.30.0/vllm_ascend/patch/platform"


@pytest.mark.parametrize("stats_only", [False, True])
@pytest.mark.parametrize("ascend_first", [False, True])
def test_scheduler_restores_final_ascend_descriptors(monkeypatch, stats_only, ascend_first):
    calls = []

    class Scheduler:
        def __init__(self):
            self.vllm_config = NS(kv_transfer_config=None, model_config=NS())
            self.use_eagle_block_drop = True
            self.requests = {"r": NS(is_prefill_chunk=False)}

        def _mamba_block_aligned_split(self, request, num_new_tokens, local=0, external=0):
            calls.append(("native_split", num_new_tokens, self.use_eagle_block_drop))
            return min(3, num_new_tokens)

        def _update_after_schedule(self, output):
            calls.append("native_schedule")

        def update_from_output(self, output, model_output):
            calls.append("native_output")
            return model_output

        def _drain_deferred_frees(self):
            pass

        add_request = _free_request = shutdown = make_spec_decoding_stats = _drain_deferred_frees

    module = ModuleType("vllm.v1.core.sched.scheduler")
    module.Scheduler = Scheduler
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(plugin, "_stats_only", stats_only)
    monkeypatch.setattr(plugin, "_request_windows_configured", lambda: False)
    monkeypatch.setattr(prefix_checkpoint, "policy_for_scheduler", lambda scheduler: None)

    def planned(scheduler, request, budget, local, external):
        calls.append(("oscar_split", budget))
        return 6

    monkeypatch.setattr(prefix_checkpoint, "split_prefix_checkpoint", planned)
    observer = NS(clock=lambda: 0, batches={},
                  scheduled=lambda *args: calls.append("stats_schedule"),
                  completed=lambda *args: calls.append("stats_output"))
    monkeypatch.setattr(serving_stats, "observer", lambda scheduler: observer)

    def install_ascend():
        split = definitions(
            f"{ASCEND_PATCHES}/patch_mamba_block_aligned_split.py", "release_ascend_split",
            {"_mamba_block_aligned_split"},
            {"functools": functools, "_original_mamba_block_aligned_split": Scheduler._mamba_block_aligned_split,
             "_get_sparse_index_kpool": lambda config: None, "_skips_eagle_block_drop": lambda config: True},
            monkeypatch)
        Scheduler._mamba_block_aligned_split = split._mamba_block_aligned_split
        pp = definitions(
            f"{ASCEND_PATCHES}/patch_pp_mtp.py", "release_ascend_pp",
            {"_patch_scheduler_update_after_schedule", "_patch_scheduler_update_from_output"},
            {"wraps": functools.wraps, "_use_pp_ipc_runtime_patch": lambda *args: True,
             "_PP_IN_FLIGHT_STEP": 100}, monkeypatch)
        pp._patch_scheduler_update_after_schedule()
        pp._patch_scheduler_update_from_output()

    def descriptors():
        return (Scheduler._mamba_block_aligned_split, Scheduler._update_after_schedule,
                Scheduler.update_from_output)

    original_init = Scheduler.__init__
    try:
        if ascend_first:
            install_ascend()
        plugin._apply_callback(plugin._patch_scheduler, module)
        if not ascend_first:
            install_ascend()
        native = descriptors()
        scheduler = Scheduler()
        installed = descriptors()
        assert all(wrapper.__wrapped__ is ascend for wrapper, ascend in zip(installed[1:], native[1:]))
        if stats_only:
            assert installed[0] is native[0]
            assert not hasattr(scheduler, "_oscar_prefix_checkpoint_policy")
        else:
            assert installed[0].__wrapped__ is native[0]
            scheduler._oscar_prefix_checkpoint_policy = object()
        Scheduler()
        assert descriptors() == installed
        assert scheduler._mamba_block_aligned_split(NS(num_computed_tokens=0), 8) == 3
        assert scheduler.use_eagle_block_drop
        output = NS(num_scheduled_tokens={"r": 1})
        scheduler._update_after_schedule(output)
        assert scheduler.requests["r"].next_decode_eligible_step == 100
        assert scheduler.update_from_output(output, "result") == "result"
        assert scheduler.requests["r"].next_decode_eligible_step == 0
        split_calls = [("native_split", 8, False)] if stats_only else [
            ("oscar_split", 8), ("native_split", 6, False)]
        assert calls == split_calls + ["stats_schedule", "native_schedule", "native_output", "stats_output"]
    finally:
        plugin.unregister()
    assert descriptors() == native
    assert Scheduler.__init__ is original_init


def test_standalone_uses_release_lookup_boundary(monkeypatch):
    specs = ModuleType("oscar_ascend.integration.specs")
    specs.OscarFullAttentionSpec = type("OscarFullAttentionSpec", (NS,), {})
    api = ModuleType("vllm.v1.kv_cache_interface")
    api.MambaSpec = type("MambaSpec", (NS,), {})
    monkeypatch.setitem(sys.modules, specs.__name__, specs)
    monkeypatch.setitem(sys.modules, api.__name__, api)
    full = specs.OscarFullAttentionSpec(metadata_block_view=False, block_size=2304, storage_block_size=2304)
    state = api.MambaSpec(block_size=768, mamba_cache_mode="align")
    managers = [NS(kv_cache_spec=full, use_eagle=True), NS(kv_cache_spec=state, use_eagle=False)]
    coord = NS(single_type_managers=managers, lcm_block_size=full.block_size,
               skips_eagle_block_drop=True)
    scheduler = NS(kv_cache_manager=NS(coordinator=coord), block_size=full.block_size,
                   cache_config=NS(enable_prefix_caching=True, mamba_cache_mode="align"))
    length = full.block_size * 4 + 1
    assert policy_for_scheduler(scheduler).terminal_position(length) == length - 1
    coord.skips_eagle_block_drop = False
    assert policy_for_scheduler(scheduler).terminal_position(length) == length - 1 - full.block_size


def test_joint_checkpoint_respects_native_shared_prefix_stop(monkeypatch):
    checkpoint = definitions(
        "references/vllm-v0.30.0/vllm/v1/kv_cache_interface.py", "release_position",
        {"get_mamba_prefill_checkpoint_position"}, {}, monkeypatch)
    native = definitions(
        SCHEDULER, "release_scheduler_split", set(),
        {"get_mamba_prefill_checkpoint_position": checkpoint.get_mamba_prefill_checkpoint_position},
        monkeypatch, methods=[("Scheduler", "_mamba_block_aligned_split")])

    class Scheduler:
        _mamba_block_aligned_split = native._mamba_block_aligned_split

    scheduler = Scheduler()
    scheduler.cache_config = NS(block_size=768)
    scheduler._oscar_prefix_checkpoint_policy = PrefixCheckpointPolicy(2304, 768, ((2304, False),))
    scheduler.mamba_has_prefill_checkpoint_blocks = False
    scheduler.mamba_partial_cache_hit = scheduler.mamba_fine_grained_prefix_cache = False
    scheduler.use_eagle_block_drop = False
    scheduler.hash_block_size = 768
    scheduler.max_num_scheduled_tokens = 16384
    scheduler.scheduler_config = NS(long_prefill_token_threshold=0)
    request = NS(num_computed_tokens=0, num_prompt_tokens=5000, num_tokens=5000,
                 shared_prefix_boundary=1536)
    plugin._patch_prefix_checkpoint_scheduler(NS(Scheduler=Scheduler))
    try:
        assert scheduler._mamba_block_aligned_split(request, 5000) == 1536
        request.num_computed_tokens = 1536
        assert scheduler._mamba_block_aligned_split(request, 3464) == 3072
    finally:
        plugin.unregister()


def test_checkpoint_references_released_at_native_fence(monkeypatch):
    native = definitions(SCHEDULER, "release_deferred_free", set(), {}, monkeypatch,
                         methods=[("Scheduler", "_drain_deferred_frees")])
    freed = []
    pool = NS(free_blocks=lambda blocks: freed.extend(blocks))

    class Coordinator:
        def cache_blocks(self, request, num_computed_tokens):
            pass

        def free(self, request_id):
            pass

        def pop_blocks_for_free(self, request_id):
            return [10, 20]

    leases = object.__new__(PrefixCheckpointLeases)
    leases.blocks_by_request = {"A": (30,)}
    coordinator = Coordinator()
    coordinator._oscar_prefix_checkpoint_leases = leases
    plugin._patch_prefix_checkpoint_coordinator(Coordinator)
    try:
        blocks = coordinator.pop_blocks_for_free("A")
        scheduler = NS(deferred_frees=deque([(3, blocks)]), processed_step_seq=2,
                       kv_cache_manager=NS(block_pool=pool))
        native._drain_deferred_frees(scheduler)
        assert freed == [] and not leases.blocks_by_request
        scheduler.processed_step_seq = 3
        native._drain_deferred_frees(scheduler)
        assert freed == [20, 10, 30]
        assert not scheduler.deferred_frees
    finally:
        plugin.unregister()
