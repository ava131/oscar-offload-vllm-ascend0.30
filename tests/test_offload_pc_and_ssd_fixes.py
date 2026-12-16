"""Stdlib regression tests for OSCAR offload SSD keys, PC publishing, and alignment.

Runs without torch/pytest/zmq on host machines while exercising the real
connector, prefix_checkpoint, and plugin scheduler hooks.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest


def _load_connector_module():
    """Import oscar_ascend.offload.connector with a minimal vLLM base stub if absent."""
    base_name = "vllm.distributed.kv_transfer.kv_connector.v1.base"
    if base_name not in sys.modules:
        for pkg in (
            "vllm",
            "vllm.distributed",
            "vllm.distributed.kv_transfer",
            "vllm.distributed.kv_transfer.kv_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1",
        ):
            if pkg not in sys.modules:
                mod = ModuleType(pkg)
                mod.__path__ = []
                sys.modules[pkg] = mod
        base = ModuleType(base_name)

        class KVConnectorBase_V1:
            def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
                self._vllm_config = vllm_config
                self._role = role

            def _get_connector_metadata(self):
                return getattr(self, "metadata", None)

        base.KVConnectorBase_V1 = KVConnectorBase_V1
        for name in (
            "KVConnectorMetadata",
            "KVConnectorWorkerMetadata",
            "KVConnectorHandshakeMetadata",
            "SupportsHMA",
        ):
            setattr(base, name, type(name, (), {}))
        base.KVConnectorRole = NS(SCHEDULER="scheduler", WORKER="worker")
        sys.modules[base_name] = base
    return importlib.import_module("oscar_ascend.offload.connector")


def _make_geometry(full_block=2304, gdn_block=768):
    return (
        {
            "layer_name": "model.layers.3.self_attn.attn",
            "cache_family": "oscar_full",
            "storage_block_size": full_block,
            "components": [{"name": "packed"}, {"name": "window_k"}, {"name": "window_v"}, {"name": "tags"}],
        },
        {
            "layer_name": "model.layers.0.linear_attn",
            "cache_family": "gdn",
            "storage_block_size": gdn_block,
            "components": [{"name": "conv"}, {"name": "ssm"}],
        },
    )


def _make_block_hashes(seed: bytes, num_blocks: int) -> list[bytes]:
    hashes = []
    running = seed
    for i in range(num_blocks):
        running = hashlib.sha256(running + i.to_bytes(4, "little")).digest()
        hashes.append(running)
    return hashes


def _make_request(
    rid: str,
    prompt_len: int,
    block_hashes: list[bytes],
    *,
    num_computed_tokens: int = 0,
    shared_prefix_boundary: int = 0,
    skip_reading_prefix_cache: bool = False,
):
    return NS(
        request_id=rid,
        num_prompt_tokens=prompt_len,
        num_tokens=prompt_len,
        num_computed_tokens=num_computed_tokens,
        all_token_ids=list(range(prompt_len)),
        block_hashes=block_hashes,
        shared_prefix_boundary=shared_prefix_boundary,
        skip_reading_prefix_cache=skip_reading_prefix_cache,
        has_encoder_inputs=False,
    )


class _DirStoreBackedMemory:
    """Simulates MemCache DRAM + SSD dir_store filename constraints (no '/')."""

    def __init__(self, root: Path):
        self.root = root
        self.objects: set[str] = set()
        self.manifests: dict[str, dict] = {}

    def _assert_dir_store_safe(self, key: str) -> None:
        # Mirror MMC dir_store_impl.cpp:1126 Put creating <shard>/<key>.tmp
        shard = self.root / "85a" / "6c34"
        shard.mkdir(parents=True, exist_ok=True)
        tmp_path = shard / f"{key}.tmp"
        with tmp_path.open("wb") as handle:
            handle.write(b"ok")
        tmp_path.unlink()

    def put_manifest(self, key: str, manifest: dict) -> None:
        self._assert_dir_store_safe(key)
        self.manifests[key] = manifest

    def get_manifest(self, key: str) -> dict | None:
        return self.manifests.get(key)

    def exists_manifests(self, keys) -> tuple[bool, ...]:
        for key in keys:
            self._assert_dir_store_safe(key)
        return tuple(key in self.manifests for key in keys)

    def put_payloads(self, keys) -> None:
        for key in keys:
            self._assert_dir_store_safe(key)
            self.objects.add(key)

    def exists_payloads(self, keys) -> tuple[bool, ...]:
        return tuple(key in self.objects for key in keys)


class TestOffloadPCAndSSDFixes(unittest.TestCase):
    def _build_scheduler_connector(
        self,
        store: _DirStoreBackedMemory,
        *,
        world_size: int = 4,
        alignment: int = 2304,
        state_block: int = 768,
        hash_block_size: int = 768,
        max_num_scheduled_tokens: int = 16384,
        drop_eagle: bool = False,
    ):
        from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy
        from oscar_ascend.offload.plans import expected_keys

        conn_mod = _load_connector_module()
        connector = object.__new__(conn_mod.OscarAscendStoreConnector)
        connector.world_size = world_size
        connector.rank = 0
        connector.dp_index = 0
        connector.session = "sess-ssd-pc"
        connector.namespace = "944d7721f38ff2a1125266da4fc337dfe3738cb0b8708d67b0b7547e09b785a7"
        connector.geometry = _make_geometry(alignment, state_block)
        connector.scheduler_state = None
        connector._restores = []
        connector._prefix_matches = {}
        connector._prefix_publications = {}
        connector._prefix_view = "shared"
        connector._swap_payloads = {}
        connector._init_load_state(True)
        connector.metadata_client = NS(
            get=store.get_manifest,
            exists=store.exists_manifests,
            put=store.put_manifest,
        )
        connector.transport = NS(exists=store.exists_payloads)

        requests = {}
        blocks = {}
        scheduler = NS(
            requests=requests,
            parallel_config=NS(tensor_parallel_size=world_size, pipeline_parallel_size=1),
            cache_config=NS(mamba_cache_mode="align"),
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            connector=connector,
            kv_cache_manager=NS(
                get_blocks=lambda rid: blocks[rid],
                coordinator=NS(hash_block_size=hash_block_size),
            ),
            _oscar_prefix_checkpoint_policy=PrefixCheckpointPolicy(
                alignment, state_block, ((alignment, drop_eagle),)
            ),
        )
        connector.bind_scheduler(scheduler)

        def simulate_worker_publish(meta):
            receipts = []
            for plan in meta.prefixes:
                index_key = connector._prefix_index_key(plan.base_key, meta.prefix_view)
                data_plan = replace(
                    plan,
                    base_key=f"prefix/data/gen{plan.generation}/step{meta.step_id}",
                    page_hashes=(),
                )
                keys = expected_keys(connector.namespace, world_size, data_plan, connector.geometry)
                store.put_payloads(keys)
                for rank in range(world_size):
                    receipts.append(
                        conn_mod.PrefixReceipt(
                            index_key, replace(data_plan, block_ids=()), rank, meta.prefix_view
                        )
                    )
            worker_meta = conn_mod.OscarOffloadWorkerMetadata(prefixes=tuple(receipts))
            connector.update_connector_output(NS(kv_connector_worker_meta=worker_meta, finished_recving=()))

        return conn_mod, connector, scheduler, requests, blocks, simulate_worker_publish

    def test_prefix_index_key_is_slash_free_and_ssd_dir_store_safe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = _DirStoreBackedMemory(Path(tmpdir))
            _, connector, _, _, _, _ = self._build_scheduler_connector(store)
            key = connector._prefix_index_key("prefix/state/" + "a" * 64)
            self.assertNotIn("/", key)
            self.assertLess(len(key.encode("utf-8")), 256)
            self.assertTrue(key.startswith("oscar-kv-index-v3:"))
            # Deterministic across replicas sharing namespace/view/base_key
            self.assertEqual(key, connector._prefix_index_key("prefix/state/" + "a" * 64))
            # Distinct across views
            self.assertNotEqual(key, connector._prefix_index_key("prefix/state/" + "a" * 64, view="other"))
            # Actually opens a real temp file under dir_store layout without ENOENT
            store.put_manifest(key, {"ok": True})

    def test_intermediate_chunk_publish_enables_partial_prefix_hit_50pct_32k(self):
        """32K Req A publishes Chunk 1 (16,128) and Chunk 2 (32,256); Req B sharing 16K hits 16,128."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = _DirStoreBackedMemory(Path(tmpdir))
            _, connector, scheduler, requests, blocks, publish = self._build_scheduler_connector(store)
            shared_hashes = _make_block_hashes(b"shared-16k", 22)  # 22 * 768 = 16,896 tokens
            hashes_a = shared_hashes + _make_block_hashes(b"tail-a", 25)
            hashes_b = shared_hashes + _make_block_hashes(b"tail-b", 25)

            req_a = _make_request("req-a", 32768, hashes_a, num_computed_tokens=0)
            requests["req-a"] = req_a
            blocks["req-a"] = (tuple(range(15)), tuple(range(45)))

            # Chunk 1: [0, 16128) — intermediate joint boundary (7 * 2304)
            out1 = NS(num_scheduled_tokens={"req-a": 16128}, scheduled_spec_decode_tokens={})
            meta1 = connector.build_connector_meta(out1)
            self.assertEqual([p.committed_tokens for p in meta1.prefixes], [16128])
            publish(meta1)

            # Chunk 2: [16128, 32256) — terminal joint boundary (14 * 2304)
            req_a.num_computed_tokens = 16128
            out2 = NS(num_scheduled_tokens={"req-a": 16128}, scheduled_spec_decode_tokens={})
            meta2 = connector.build_connector_meta(out2)
            self.assertEqual([p.committed_tokens for p in meta2.prefixes], [32256])
            publish(meta2)

            # Req B shares first 16,896 tokens (covers 16,128) and diverges afterwards
            req_b = _make_request("req-b", 32768, hashes_b, num_computed_tokens=0)
            requests["req-b"] = req_b
            matched, load_async = connector.get_num_new_matched_tokens(req_b, 0)
            self.assertEqual(matched, 16128)
            self.assertTrue(load_async)

            # Req C shares full 32K prompt with Req A -> hits full 32,256
            req_c = _make_request("req-c", 32768, hashes_a, num_computed_tokens=0)
            requests["req-c"] = req_c
            matched_c, _ = connector.get_num_new_matched_tokens(req_c, 0)
            self.assertEqual(matched_c, 32256)

            stats = connector._get_pc_stats()
            self.assertEqual(stats["prefixes_published"], 2)
            self.assertEqual(stats["external_hits"], 2)
            self.assertEqual(stats["external_hit_tokens"], 16128 + 32256)

    def test_squeezed_small_chunks_respect_intermediate_stride_and_always_publish_junction_and_terminal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = _DirStoreBackedMemory(Path(tmpdir))
            _, connector, _, requests, blocks, publish = self._build_scheduler_connector(
                store, max_num_scheduled_tokens=16384
            )
            hashes = _make_block_hashes(b"squeezed", 50)
            # Alignment=2304, max_num_scheduled_tokens=16384 -> stride = (8192//2304)*2304 = 6912.
            # Set Marconi shared_prefix_boundary=2304 to verify junction always publishes.
            req = _make_request("req-s", 16000, hashes, num_computed_tokens=0, shared_prefix_boundary=2304)
            requests["req-s"] = req
            blocks["req-s"] = (tuple(range(10)), tuple(range(25)))

            published_positions = []
            # Advance in 2304-token steps up to terminal (13824)
            for start in range(0, 13824, 2304):
                req.num_computed_tokens = start
                out = NS(num_scheduled_tokens={"req-s": 2304}, scheduled_spec_decode_tokens={})
                meta = connector.build_connector_meta(out)
                if meta.prefixes:
                    published_positions.extend(p.committed_tokens for p in meta.prefixes)
                    publish(meta)

            # 2304 (junction), 9216 (2304 + 6912), 13824 (terminal) — bounded, no O(N^2) blowup
            self.assertEqual(published_positions, [2304, 9216, 13824])

    def test_lookup_diagnostics_distinguish_local_covered_index_miss_payload_missing_and_terminal_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = _DirStoreBackedMemory(Path(tmpdir))
            _, connector, _, requests, blocks, publish = self._build_scheduler_connector(store)
            hashes = _make_block_hashes(b"diag", 20)

            # 1. Prompt shorter than one page -> terminal_zero
            req_short = _make_request("short", 1500, hashes[:2])
            requests["short"] = req_short
            self.assertEqual(connector.get_num_new_matched_tokens(req_short, 0), (0, False))

            # 2. Cold 4096 prompt (terminal=2304) -> index_miss
            req_cold = _make_request("cold", 4096, hashes[:6])
            requests["cold"] = req_cold
            blocks["cold"] = (tuple(range(3)), tuple(range(8)))
            self.assertEqual(connector.get_num_new_matched_tokens(req_cold, 0), (0, False))

            # Publish 2304
            out = NS(num_scheduled_tokens={"cold": 2304}, scheduled_spec_decode_tokens={})
            meta = connector.build_connector_meta(out)
            self.assertEqual([p.committed_tokens for p in meta.prefixes], [2304])
            publish(meta)

            # 3. Local HBM already covers 2304 -> local_covered
            req_local = _make_request("local", 4096, hashes[:6])
            requests["local"] = req_local
            self.assertEqual(connector.get_num_new_matched_tokens(req_local, 2304), (0, False))

            # 4. Evict one payload object while keeping manifest -> payload_missing
            store.objects.pop()
            req_evicted = _make_request("evicted", 4096, hashes[:6])
            requests["evicted"] = req_evicted
            self.assertEqual(connector.get_num_new_matched_tokens(req_evicted, 0), (0, False))

            stats = connector._get_pc_stats()
            self.assertEqual(stats["terminal_zero"], 1)
            self.assertEqual(stats["index_miss"], 1)
            self.assertEqual(stats["local_covered"], 1)
            self.assertEqual(stats["payload_missing"], 1)

    def test_kv_both_colocated_oscar_suppresses_eagle_last_block_drop(self):
        from oscar_ascend import plugin
        from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy

        class FakeScheduler:
            def __init__(self, coordinator, connector):
                self.kv_cache_manager = NS(coordinator=coordinator)
                self.connector = connector
                self.parallel_config = NS(tensor_parallel_size=4, pipeline_parallel_size=1)
                self.cache_config = NS(enable_prefix_caching=False, mamba_cache_mode="align")
                self.vllm_config = NS(kv_transfer_config=NS(is_kv_consumer=True))
                self.use_eagle = True
                self.use_eagle_block_drop = True

            def _preempt_request(self, request, *args, **kwargs):
                return None

            def reset_prefix_cache(self, *args, **kwargs):
                return True

            def _update_request_as_session(self, *args, **kwargs):
                return None

            def _mamba_block_aligned_split(self, request, num_new_tokens, local=0, external=0):
                # Verify EAGLE drop flags are temporarily cleared for co-located OSCAR store
                self.seen_flags = (self.use_eagle, self.use_eagle_block_drop)
                return num_new_tokens

        mod = ModuleType("fake_sched_mod")
        mod.Scheduler = FakeScheduler
        connector = NS(_oscar_offload=True, bind_scheduler=lambda s: None)
        coordinator = NS(skips_eagle_block_drop=False)
        saved_patches = list(plugin._patches)
        try:
            plugin._patches = []
            plugin._patch_prefix_checkpoint_scheduler(mod)
            sched = mod.Scheduler(coordinator, connector)
            self.assertTrue(coordinator.skips_eagle_block_drop)
            # With drop=False, prompts <= 4608 (e.g. 2500, 4096, 4608) reach 2304 (not 0!)
            policy = PrefixCheckpointPolicy(2304, 768, ((2304, not coordinator.skips_eagle_block_drop),))
            self.assertEqual(policy.terminal_position(2500), 2304)
            self.assertEqual(policy.terminal_position(4096), 2304)
            self.assertEqual(policy.terminal_position(4608), 2304)
            self.assertEqual(policy.terminal_position(5000), 4608)
            self.assertEqual(policy.terminal_position(32768), 32256)

            sched._oscar_prefix_checkpoint_policy = policy
            req = _make_request("r1", 2500, [])
            self.assertEqual(sched._mamba_block_aligned_split(req, 2500), 2304)
            self.assertEqual(sched.seen_flags, (False, False))
            # Flags must be restored after call
            self.assertTrue(sched.use_eagle)
            self.assertTrue(sched.use_eagle_block_drop)
        finally:
            plugin.unregister()
            plugin._patches = saved_patches

    def test_unaligned_preemption_resume_aligns_to_next_gdn_state_block_and_keeps_verifier_window(self):
        from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy, split_prefix_checkpoint

        policy = PrefixCheckpointPolicy(2304, 768, ((2304, False),))
        scheduler = NS(_oscar_prefix_checkpoint_policy=policy)

        # P0-2 counterexample: 32,768 prompt preempted at 25,278 with budget 3,339
        req = _make_request("preempted", 32768, [], num_computed_tokens=25278)
        self.assertEqual(split_prefix_checkpoint(scheduler, req, 3339), 66)  # lands cleanly on 25,344 (33 * 768)

        # Warm verifier window (7,599 computed on 7,600 prompt, 1+3=4 tokens) must stay untouched (None)
        req_verify = _make_request("verify", 7600, [], num_computed_tokens=7599)
        self.assertIsNone(split_prefix_checkpoint(scheduler, req_verify, 4))

        # Exact-fit to boundary (2,300 computed, 4 tokens -> 2,304) stays untouched (None)
        req_exact = _make_request("exact", 2304, [], num_computed_tokens=2300)
        self.assertIsNone(split_prefix_checkpoint(scheduler, req_exact, 4))

        # Aligned shared_prefix_boundary on Chunk 2+ is honored
        req_junction = _make_request(
            "junction", 32768, [], num_computed_tokens=2304, shared_prefix_boundary=9216
        )
        self.assertEqual(split_prefix_checkpoint(scheduler, req_junction, 16384), 9216 - 2304)


if __name__ == "__main__":
    unittest.main()
