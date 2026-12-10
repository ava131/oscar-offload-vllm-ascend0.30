"""Archive #37-49/#127/#128/#163/#171/#179: restored state/hash identity.

Execute v0.30 native allocation and hash publication unchanged. State-token
markers stand for the native prefill contract (only the final running state
is written); this tests CPU ownership/hash behavior, not NPU arithmetic.
"""
from abc import ABC, abstractmethod
import functools
from math import ceil
from types import SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy, split_prefix_checkpoint
from test_runtime_native import definitions


VLLM = "references/vllm-v0.30.0/vllm/"
ASCEND = "references/vllm-ascend-v0.30.0/vllm_ascend/"


@pytest.fixture
def consumer_split(monkeypatch):
    calls = []

    def upstream(scheduler, request, count, local=0, external=0):
        calls.append(count)
        return count

    native = definitions(ASCEND + "patch/platform/patch_mamba_block_aligned_split.py",
        "partial_restore_consumer_split", {"_mamba_block_aligned_split"},
        {"functools": functools, "_original_mamba_block_aligned_split": upstream}, monkeypatch)

    class Scheduler:
        _mamba_block_aligned_split = native._mamba_block_aligned_split

    scheduler = Scheduler()
    scheduler.vllm_config = NS(kv_transfer_config=NS(is_kv_consumer=True))
    scheduler.connector = NS(_oscar_offload=True)
    scheduler._oscar_prefix_checkpoint_policy = PrefixCheckpointPolicy(2304, 768, ((2304, True),))
    monkeypatch.setattr(plugin, "_patches", [])
    plugin._patch_prefix_checkpoint_split(NS(Scheduler=Scheduler))
    return scheduler, native._mamba_block_aligned_split, calls


@pytest.mark.parametrize("source", ["worker_resume", "external", "local"])
def test_partial_restore_materializes_next_native_state_boundary(consumer_split, source):
    scheduler, native, calls = consumer_split
    request = NS(num_computed_tokens=25278 if source == "worker_resume" else 0,
                 num_prompt_tokens=32768, num_tokens=32768)
    local, external = (25278, 0) if source == "local" else (0, 25278) if source == "external" else (0, 0)
    # Negative control: the release consumer bypasses upstream alignment.
    assert native(scheduler, request, 3339, local, external) == 3339
    assert scheduler._mamba_block_aligned_split(request, 3339, local, external) == 66
    assert not calls


@pytest.mark.parametrize("count, expected", [(1, 1), (32, 32), (66, 66), (3339, 66)])
def test_alignment_never_increases_available_budget(consumer_split, count, expected):
    scheduler, _, _ = consumer_split
    request = NS(num_computed_tokens=25278, num_prompt_tokens=32768, num_tokens=32768)
    assert scheduler._mamba_block_aligned_split(request, count) == expected


def test_padded_single_tail_and_genuine_decode_keep_native_verifier(consumer_split):
    scheduler, _, _ = consumer_split
    # The next GDN boundary is only three rows away. Cutting a native q4
    # verifier here would lose its last speculative placeholder.
    request = NS(num_computed_tokens=25341, num_prompt_tokens=25342, num_tokens=25342)
    assert scheduler._mamba_block_aligned_split(request, 4) == 4
    request.num_computed_tokens = 25342
    assert scheduler._mamba_block_aligned_split(request, 4) == 4
    request.num_computed_tokens = 25278
    request.num_prompt_tokens = request.num_tokens = 32768
    request.has_encoder_inputs = True
    assert split_prefix_checkpoint(scheduler, request, 3339) is None


def test_restored_prefix_reaches_the_same_boundary_as_upstream_split(monkeypatch, consumer_split):
    checkpoint = definitions(VLLM + "v1/kv_cache_interface.py", "partial_restore_position",
        {"get_mamba_prefill_checkpoint_position"}, {}, monkeypatch)
    native = definitions(VLLM + "v1/core/sched/scheduler.py", "partial_restore_upstream_split", set(),
        {"get_mamba_prefill_checkpoint_position": checkpoint.get_mamba_prefill_checkpoint_position},
        monkeypatch, methods=[("Scheduler", "_mamba_block_aligned_split")])
    scheduler, _, _ = consumer_split
    scheduler.cache_config = NS(block_size=768)
    scheduler.mamba_has_prefill_checkpoint_blocks = False
    scheduler.mamba_partial_cache_hit = scheduler.mamba_fine_grained_prefix_cache = False
    scheduler.use_eagle_block_drop = True
    scheduler.hash_block_size = 768
    scheduler.max_num_scheduled_tokens = 16384
    scheduler.scheduler_config = NS(long_prefill_token_threshold=0)
    request = NS(num_computed_tokens=25278, num_prompt_tokens=32768, num_tokens=32768,
                 shared_prefix_boundary=0)
    assert native._mamba_block_aligned_split(scheduler, request, 3339) == 66
    assert scheduler._mamba_block_aligned_split(request, 3339) == 66


def _native_hash_after_resume(monkeypatch, end):
    class MambaSpec(NS):
        pass

    native = definitions(VLLM + "v1/core/single_type_kv_cache_manager.py",
        f"partial_restore_native_manager_{end}", {"SingleTypeKVCacheManager", "MambaManager"},
        {"ABC": ABC, "abstractmethod": abstractmethod, "MambaSpec": MambaSpec,
         "cdiv": lambda a, b: (a + b - 1) // b}, monkeypatch)
    pool_api = definitions(VLLM + "v1/core/block_pool.py", f"partial_restore_native_pool_{end}", set(),
        {"resolve_block_hashes": lambda hashes, *args: hashes,
         "make_block_hash_with_group_id": lambda digest, group: (digest, group)}, monkeypatch,
        methods=[("BlockPool", "cache_full_blocks")])
    null = NS(is_null=True)
    blocks = [null] * 32 + [NS(is_null=False, block_hash=None, state_tokens=25278, block_id=32)]
    blocks += [NS(is_null=False, block_hash=None, state_tokens=0, block_id=i) for i in range(33, 36)]
    registered = []

    class Pool:
        hash_block_size = 768
        enable_kv_cache_events = False
        cache_full_blocks = pool_api.cache_full_blocks

        def get_new_blocks(self, count):
            return [NS(is_null=False, block_hash=None, state_tokens=0, block_id=100+i)
                    for i in range(count)]

        def is_block_writable(self, block):
            return True

        def _insert_block_hash(self, digest, block, num_tokens):
            block.block_hash = digest
            block.block_hash_num_tokens = num_tokens
            registered.append((block.state_tokens, num_tokens))

    manager = object.__new__(native.MambaManager)
    for name, value in dict(kv_cache_spec=MambaSpec(), mamba_cache_mode="align", block_size=768,
            num_speculative_blocks=3, req_to_blocks={"r": blocks}, _checkpoints={},
            _partial_hit_reqs={}, _allocated_block_reqs={"r"}, last_state_block_idx={},
            block_pool=Pool(), _null_block=null, num_cached_block={"r": 32},
            cache_hit_alignment_tokens=2304, use_eagle=False, dcp_world_size=1,
            kv_cache_group_id=1, cached_blocks_this_step=set(),
            _pending_boundary_state_offloads=[]).items():
        setattr(manager, name, value)
    manager.allocate_new_blocks("r", end, end)
    # Native prefill publishes its final state in the last running block;
    # intermediate skipped token boundaries have no independent state write.
    blocks[ceil(end / 768) - 1].state_tokens = end
    request = NS(request_id="r", shared_prefix_boundary=0, block_hashes=list(range(100)))
    manager.cache_blocks(request, end // 2304 * 2304, replay_boundaries=())
    return registered


def test_native_manager_does_not_hash_partial_state_as_full_checkpoint(monkeypatch, consumer_split):
    scheduler, native, _ = consumer_split
    request = NS(num_computed_tokens=25278, num_prompt_tokens=32768, num_tokens=32768)
    old_end = request.num_computed_tokens + native(scheduler, request, 3339)
    assert _native_hash_after_resume(monkeypatch, old_end) == [(25278, 25344)]
    fixed_end = request.num_computed_tokens + scheduler._mamba_block_aligned_split(request, 3339)
    assert fixed_end == 25344
    assert _native_hash_after_resume(monkeypatch, fixed_end) == [(25344, 25344)]
