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
                    base_key=f"prefix/data/{plan.base_key}",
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
            self.assertTrue(key.startswith("oscar-kv-index-v4:"))
            # Deterministic across replicas sharing namespace/view/base_key
            self.assertEqual(key, connector._prefix_index_key("prefix/state/" + "a" * 64))
            # Distinct across views
            self.assertNotEqual(key, connector._prefix_index_key("prefix/state/" + "a" * 64, view="other"))
            # Actually opens a real temp file under dir_store layout without ENOENT
            store.put_manifest(key, {"ok": True})

    def test_terminal_and_junction_publish_enables_shared_boundary_and_full_hit(self):
        """Req A publishes explicit shared_prefix_boundary (16,128) and terminal (32,256);
        Req B sharing 16K hits 16,128, and Req C sharing full 32K hits 32,256."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = _DirStoreBackedMemory(Path(tmpdir))
            _, connector, scheduler, requests, blocks, publish = self._build_scheduler_connector(store)
            shared_hashes = _make_block_hashes(b"shared-16k", 22)  # 22 * 768 = 16,896 tokens
            hashes_a = shared_hashes + _make_block_hashes(b"tail-a", 25)
            hashes_b = shared_hashes + _make_block_hashes(b"tail-b", 25)

            req_a = _make_request(
                "req-a", 32768, hashes_a, num_computed_tokens=0, shared_prefix_boundary=16128
            )
            requests["req-a"] = req_a
            blocks["req-a"] = (tuple(range(15)), tuple(range(45)))

            # Chunk 1: [0, 16128) — explicit shared_prefix_boundary publishes
            out1 = NS(num_scheduled_tokens={"req-a": 16128}, scheduled_spec_decode_tokens={})
            meta1 = connector.build_connector_meta(out1)
            self.assertEqual([p.committed_tokens for p in meta1.prefixes], [16128])
            publish(meta1)

            # Chunk 2: [16128, 32256) — terminal joint boundary publishes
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

    def test_squeezed_small_chunks_publish_only_junction_and_terminal_no_intermediate_spam(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = _DirStoreBackedMemory(Path(tmpdir))
            _, connector, _, requests, blocks, publish = self._build_scheduler_connector(
                store, max_num_scheduled_tokens=16384
            )
            hashes = _make_block_hashes(b"squeezed-64k", 90)
            # 64K prompt with explicit shared_prefix_boundary=2304, stepped in small 2304-token
            # squeezed chunks: ONLY junction (2304) and terminal (59904) should publish!
            req = _make_request("req-s", 61786, hashes, num_computed_tokens=0, shared_prefix_boundary=2304)
            requests["req-s"] = req
            blocks["req-s"] = (tuple(range(30)), tuple(range(90)))

            published_positions = []
            for start in range(0, 59904, 2304):
                req.num_computed_tokens = start
                out = NS(num_scheduled_tokens={"req-s": 2304}, scheduled_spec_decode_tokens={})
                meta = connector.build_connector_meta(out)
                if meta.prefixes:
                    published_positions.extend(p.committed_tokens for p in meta.prefixes)
                    publish(meta)

            self.assertEqual(published_positions, [2304, 59904])

            # Without explicit shared_prefix_boundary, 64K publishes ONLY terminal (1 checkpoint).
            req2 = _make_request("req-plain-64k", 61786, _make_block_hashes(b"plain-64k", 90))
            requests["req-plain-64k"] = req2
            blocks["req-plain-64k"] = (tuple(range(30)), tuple(range(90)))
            plain_published = []
            for start in range(0, 59904, 6912):
                step = min(6912, 59904 - start)
                req2.num_computed_tokens = start
                out = NS(num_scheduled_tokens={"req-plain-64k": step}, scheduled_spec_decode_tokens={})
                meta = connector.build_connector_meta(out)
                if meta.prefixes:
                    plain_published.extend(p.committed_tokens for p in meta.prefixes)
                    publish(meta)
            self.assertEqual(plain_published, [59904])

    def test_partial_hbm_hit_requires_only_remote_suffix_and_endpoint_on_every_rank(self):
        from oscar_ascend.offload.plans import expected_keys, packed_gdn_key

        for native in (False, True):
            with self.subTest(native=native), tempfile.TemporaryDirectory() as tmpdir:
                store = _DirStoreBackedMemory(Path(tmpdir))
                _, connector, _, requests, blocks, publish = self._build_scheduler_connector(store)
                connector.geometry[0].update(native_block_size=768, format={"sink_tokens": 64})
                req = requests["a"] = _make_request("a", 5000, _make_block_hashes(b"partial", 6))
                req._oscar_native = native
                blocks["a"] = (tuple(range(6)), tuple(range(6)))
                meta = connector.build_connector_meta(NS(
                    num_scheduled_tokens={"a": 4608}, scheduled_spec_decode_tokens={}))
                publish(meta)
                plan = meta.prefixes[0]
                data = replace(plan, base_key=f"prefix/data/{plan.base_key}")
                rank0 = expected_keys(connector.namespace, 1, data, connector.geometry)
                # HBM owns [0,2304) including the sink. Evict its remote copy.
                for key in (rank0[:3] if native else (rank0[0], rank0[2])):
                    store.objects.remove(key)
                self.assertEqual(connector.get_num_new_matched_tokens(req, 0), (0, False))
                self.assertEqual(connector.get_num_new_matched_tokens(req, 2304), (2304, True))
                # The second half and recurrent endpoint are mandatory on every rank.
                for key in (rank0[-2], packed_gdn_key(connector.namespace, 3, data, 0)):
                    store.objects.remove(key)
                    self.assertEqual(connector.get_num_new_matched_tokens(req, 2304), (0, False))
                    store.objects.add(key)

    def test_prefix_rejects_another_checkpoints_gdn_with_matching_full_pages(self):
        from oscar_ascend.offload.plans import expected_keys
        from oscar_ascend.offload.transport import TransferError

        with tempfile.TemporaryDirectory() as tmpdir:
            store = _DirStoreBackedMemory(Path(tmpdir))
            _, connector, _, requests, blocks, publish = self._build_scheduler_connector(store)
            req = requests["a"] = _make_request("a", 2500, _make_block_hashes(b"gdn", 3))
            blocks["a"] = ((1,), (2, 3, 4))
            meta = connector.build_connector_meta(NS(
                num_scheduled_tokens={"a": 2304}, scheduled_spec_decode_tokens={}))
            publish(meta)
            manifest = next(iter(store.manifests.values()))
            foreign = replace(meta.prefixes[0], base_key=manifest["base_key"] + "/bf16")
            keys = expected_keys(connector.namespace, connector.world_size, foreign, connector.geometry)
            store.put_payloads(keys)
            manifest.update(base_key=foreign.base_key, keys=list(keys))
            with self.assertRaises(TransferError):
                connector.get_num_new_matched_tokens(req, 0)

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

    def test_qwen27b_packed_v2_key_count_and_storage_budget(self):
        """Verify exact Qwen3.8-27B TP4 packed v2 key count & byte budget for 64K (26 pages)."""
        from oscar_ascend.offload.plans import PayloadPlan, expected_keys

        # 17 FULL (16 main + 1 MTP) + 48 GDN layers
        geometry = []
        for idx in range(64):
            if idx % 4 == 3:
                geometry.append({
                    "layer_name": f"model.layers.{idx}.self_attn",
                    "cache_family": "oscar_full",
                    "storage_block_size": 2304,
                    "components": [{}] * 4,
                    "format": {"sink_tokens": 64, "recent_tokens": 256, "speculative_tokens": 3},
                })
            else:
                geometry.append({
                    "layer_name": f"model.layers.{idx}.linear_attn",
                    "cache_family": "gdn",
                    "storage_block_size": 768,
                    "components": [{}, {}],
                    "format": {"mamba_cache_mode": "align"},
                })
        geometry.append({
            "layer_name": "mtp.layers.0.self_attn",
            "cache_family": "oscar_full",
            "storage_block_size": 2304,
            "components": [{}] * 4,
            "format": {"sink_tokens": 64, "recent_tokens": 256, "speculative_tokens": 3},
        })

        hashes = tuple(f"h{i:04d}" for i in range(26))
        plan = PayloadPlan(
            "req-64k", 1, 0, 0, 26 * 2304, (), "prefix/data/prefix/state/root",
            page_hashes=(("block:2304", hashes),),
        )
        keys = expected_keys("ns-qwen27b", 4, plan, geometry)
        # Per rank: 26 full_packed + 1 full_sink + 1 full_recent + 3 GDN chunks = 31 keys
        self.assertEqual(len(keys), 4 * 31)
        self.assertEqual(len(set(keys)), 4 * 31)
        self.assertTrue(all(k.startswith("oscar-kv-v2:") and "/" not in k for k in keys))

        # A 4608-token BF16 prefix spans six pages in each of the two
        # FULL objects per page (16 target layers and the MTP layer).
        for layer in geometry:
            if layer["cache_family"] == "oscar_full":
                layer["native_block_size"] = 768
        partial = replace(plan, native=True, committed_tokens=4608, local_tokens=2304,
                          base_key=plan.base_key + "/bf16", page_hashes=(("block:768", hashes[:6]),))
        full = expected_keys("ns-qwen27b", 4, partial, geometry)
        reads = expected_keys("ns-qwen27b", 4, partial, geometry, loading=True)
        self.assertEqual(len(full), 4 * 15)
        self.assertEqual(len(set(full)), 4 * 15)
        self.assertEqual(len(reads), 4 * 9)
        for rank in range(4):
            shard = full[rank * 15:(rank + 1) * 15]
            # Last three target pages, last three MTP pages, all GDN chunks.
            self.assertEqual(reads[rank * 9:(rank + 1) * 9], shard[3:6] + shard[9:])

    def test_packed_v2_real_byte_roundtrip_endpoint_windows_dedup_and_duplicate_tolerance(self):
        """End-to-end ctypes DMA verification of packed v2 save/load, endpoint-only windows,
        local_tokens partial restore, FULL page dedup, -3006 duplicate tolerance, and logs."""
        import ctypes
        import io
        from contextlib import redirect_stdout
        from oscar_ascend.offload.layout import CacheComponent, LayerCacheExport
        from oscar_ascend.offload.plans import PayloadPlan, expected_keys
        from oscar_ascend.offload.transport import ByteSegment, StrictMemcacheTransport, TransferError

        class _CtypesMemStore:
            def __init__(self, *, reject_duplicates=False):
                self.objects = {}
                self.reject_duplicates = reject_duplicates
                self.put_key_batches = []
                self.get_key_batches = []

            def register_buffer(self, addr, length):
                return 0

            def unregister_buffer(self, addr, length):
                return 0

            def close(self):
                pass

            def batch_is_exist(self, keys):
                return [int(k in self.objects) for k in keys]

            def batch_get_key_info(self, keys):
                return [
                    None if k not in self.objects else NS(size=lambda k=k: len(self.objects[k]))
                    for k in keys
                ]

            def batch_put_from_layers(self, keys, addresses, lengths, direction):
                assert direction == 0
                self.put_key_batches.append(tuple(keys))
                statuses = []
                for k, addrs, sizes in zip(keys, addresses, lengths):
                    if self.reject_duplicates and k in self.objects:
                        statuses.append(-3006)
                        continue
                    self.objects[k] = b"".join(ctypes.string_at(a, s) for a, s in zip(addrs, sizes))
                    statuses.append(0)
                return statuses

            def batch_get_into_layers(self, keys, addresses, lengths, direction):
                assert direction == 1
                self.get_key_batches.append(tuple(keys))
                for k, addrs, sizes in zip(keys, addresses, lengths):
                    data = self.objects[k]
                    pos = 0
                    for a, s in zip(addrs, sizes):
                        ctypes.memmove(a, data[pos:pos + s], s)
                        pos += s
                return [0] * len(keys)

            def remove_batch(self, keys):
                return [0 if self.objects.pop(k, None) is not None else -3007 for k in keys]

        def make_buf(num_bytes, fill_fn=None):
            buf = (ctypes.c_ubyte * num_bytes)()
            if fill_fn is not None:
                for i in range(num_bytes):
                    buf[i] = fill_fn(i)
            return buf

        def make_component(name, buf, shape, dtype, itemsize):
            total_pages = shape[0]
            page_bytes = len(buf) // total_pages
            return CacheComponent(
                name=name,
                tensor=buf,
                shape=shape,
                dtype=dtype,
                storage_ptr=ctypes.addressof(buf),
                storage_nbytes=len(buf),
                storage_offset=0,
                page_stride_bytes=page_bytes,
                page_bytes=page_bytes,
            )

        # Build 2 FULL layers (num_pages=6, block_size=4, sink=2, rows=5) + 2 GDN layers
        # packed: (6, 4, 1, 8) uint8 -> 32 B/page
        # wk/wv:  (6, 5, 1, 4) bf16 (2B) -> 40 B/page (8 B/row: sink=16 B, recent=24 B)
        # tags:   (6, 5) int64 (8B) -> 40 B/page (8 B/row: sink=16 B, recent=24 B)
        # conv:   (6, 4, 2) bf16 (2B) -> 16 B/page (canonical=8 B + 8 B zero tail)
        # ssm:    (6, 2, 4) bf16 (2B) -> 16 B/page
        num_pages = 6
        exports = {}
        bufs = {}
        reg_regions = []
        for lidx in range(2):
            lname = f"full_{lidx}"
            p_buf = make_buf(num_pages * 32, lambda i, li=lidx: (i + 1 + li * 37) % 251)
            wk_buf = make_buf(num_pages * 40, lambda i, li=lidx: (i + 11 + li * 41) % 251)
            wv_buf = make_buf(num_pages * 40, lambda i, li=lidx: (i + 23 + li * 43) % 251)
            tg_buf = make_buf(num_pages * 40, lambda i, li=lidx: (i + 31 + li * 47) % 251)
            comps = (
                make_component("packed", p_buf, (num_pages, 4, 1, 8), "uint8", 1),
                make_component("window_k", wk_buf, (num_pages, 5, 1, 4), "bfloat16", 2),
                make_component("window_v", wv_buf, (num_pages, 5, 1, 4), "bfloat16", 2),
                make_component("tags", tg_buf, (num_pages, 5), "int64", 8),
            )
            exports[lname] = LayerCacheExport(
                lname, "oscar_full", 4, comps, p_buf,
                {"sink_tokens": 2, "recent_tokens": 2, "speculative_tokens": 1},
            )
            bufs[lname] = (p_buf, wk_buf, wv_buf, tg_buf)
            for b in (p_buf, wk_buf, wv_buf, tg_buf):
                reg_regions.append(ByteSegment(ctypes.addressof(b), len(b)))

        for lidx in range(2):
            lname = f"gdn_{lidx}"
            c_buf = make_buf(num_pages * 16, lambda i, li=lidx: (i + 53 + li * 59) % 251)
            s_buf = make_buf(num_pages * 16, lambda i, li=lidx: (i + 67 + li * 71) % 251)
            comps = (
                make_component("conv", c_buf, (num_pages, 4, 2), "bfloat16", 2),
                make_component("ssm", s_buf, (num_pages, 2, 4), "bfloat16", 2),
            )
            exports[lname] = LayerCacheExport(
                lname, "gdn", 2, comps, (c_buf, s_buf), {"mamba_cache_mode": "align"}
            )
            bufs[lname] = (c_buf, s_buf)
            for b in (c_buf, s_buf):
                reg_regions.append(ByteSegment(ctypes.addressof(b), len(b)))

        zero_tail = make_buf(64)
        reg_regions.append(ByteSegment(ctypes.addressof(zero_tail), len(zero_tail)))

        store = _CtypesMemStore(reject_duplicates=True)
        conn_mod = _load_connector_module()
        worker = object.__new__(conn_mod.OscarAscendStoreConnector)
        worker.world_size = 1
        worker.rank = 0
        worker.dp_index = 0
        worker.namespace = "ns-roundtrip"
        worker.exports = exports
        worker.geometry = tuple(exports[n].geometry() for n in sorted(exports))
        worker._group_for_layer = {"full_0": 0, "full_1": 0, "gdn_0": 1, "gdn_1": 1}
        worker._zero_tail = NS(data_ptr=lambda: ctypes.addressof(zero_tail))
        worker._synchronize = lambda: None
        worker.load_async = True
        worker.transport = StrictMemcacheTransport(
            store, scheduler=False, registration_alignment=1,
            _watchdog=NS(run=lambda op, fn: fn(), close=lambda: None),
        )
        worker.transport.register_buffers(reg_regions)

        def make_canonical(page_id):
            entries = []
            for lname in ("gdn_0", "gdn_1"):
                c_buf, s_buf = bufs[lname]
                c_addr = ctypes.addressof(c_buf) + page_id * 16
                s_addr = ctypes.addressof(s_buf) + page_id * 16
                # Canonical conv = first 8 bytes (half of 16B); ssm = full 16 bytes
                entries.append(NS(
                    layer_name=lname, state_index=0,
                    values=NS(numel=lambda: 4, element_size=lambda: 2, data_ptr=lambda a=c_addr: a),
                ))
                entries.append(NS(
                    layer_name=lname, state_index=1,
                    values=NS(numel=lambda: 8, element_size=lambda: 2, data_ptr=lambda a=s_addr: a),
                ))
            return tuple(entries)

        # Save 3-page shared prefix (pages 0, 1, 2 -> 12 tokens) from source blocks (0, 1, 2)
        src_blocks = ((0, 1, 2), (0, 1, 2, 3, 4, 5))
        plan_a = PayloadPlan(
            "req-a", 1, 0, 0, 12, src_blocks, "prefix/data/prefix/state/aaa",
            page_hashes=(("block:4", ("h0", "h1", "h2")),),
        )
        resolved_a = NS(committed_tokens=12, block_ids=src_blocks, mamba=make_canonical(5))

        # Capture original source bytes for verification
        orig_full = {
            lname: [bytes(b) for b in bufs[lname]] for lname in ("full_0", "full_1")
        }
        orig_gdn = {
            lname: (
                bytes(bufs[lname][0][5 * 16 : 5 * 16 + 8]) + bytes(8),
                bytes(bufs[lname][1][5 * 16 : 6 * 16]),
            )
            for lname in ("gdn_0", "gdn_1")
        }

        stats_a = worker._save_resolved(plan_a, resolved_a, skip_existing=True, allow_duplicate=True)
        # 3 full_packed + 1 full_sink + 1 full_recent + 1 gdn chunk = 6 keys
        self.assertEqual(stats_a["keys_total"], 6)
        self.assertEqual(stats_a["keys_written"], 6)
        self.assertEqual(stats_a["keys_skipped"], 0)
        self.assertEqual(stats_a["packed_bytes"], 3 * 2 * 32)
        # window_bytes = sink(2 rows * 3 comps * 8B * 2 layers = 96B) + recent(3 rows * 3 comps * 8B * 2 layers = 144B) = 240B
        self.assertEqual(stats_a["window_bytes"], 96 + 144)
        self.assertEqual(stats_a["gdn_bytes"], 2 * (16 + 16))
        self.assertEqual(set(store.objects.keys()), set(expected_keys("ns-roundtrip", 1, plan_a, worker.geometry)))

        # Re-saving Req B sharing pages 0..1 (h0, h1) and differing on page 2 (h2b)
        # MUST skip page 0 packed, page 1 packed, and page 0 sink (= 3 keys skipped!)
        plan_b = PayloadPlan(
            "req-b", 1, 0, 0, 12, src_blocks, "prefix/data/prefix/state/bbb",
            page_hashes=(("block:4", ("h0", "h1", "h2b")),),
        )
        stats_b = worker._save_resolved(plan_b, resolved_a, skip_existing=True, allow_duplicate=True)
        self.assertEqual(stats_b["keys_total"], 6)
        self.assertEqual(stats_b["keys_skipped"], 3)
        self.assertEqual(stats_b["keys_written"], 3)

        # Concurrent race test: calling put(allow_duplicate=True) on ALREADY existing keys
        # returns -3006 from store and MUST NOT fail or poison transport!
        existing_objs = worker._objects(plan_a, canonical=resolved_a.mamba)
        worker.transport.put(existing_objs, allow_duplicate=True)
        self.assertFalse(worker.transport.failed)

        # Now zero destination pages (3, 4, 5) and restore plan_a into (3, 4, 5)
        for lname in ("full_0", "full_1"):
            for comp_buf in bufs[lname]:
                stride = len(comp_buf) // num_pages
                for p in (3, 4, 5):
                    for off in range(p * stride, (p + 1) * stride):
                        comp_buf[off] = 0
        for lname in ("gdn_0", "gdn_1"):
            for comp_buf in bufs[lname]:
                for off in range(0, 16):
                    comp_buf[off] = 0

        dst_blocks = ((3, 4, 5), (4, 3, 2, 1, 0, 0))
        load_plan = replace(plan_a, block_ids=dst_blocks, local_tokens=0)
        buf_out = io.StringIO()
        with redirect_stdout(buf_out):
            worker._load_payload(load_plan)
        load_log = buf_out.getvalue()
        self.assertIn("[oscar-offload] PREFIX_LOAD", load_log)
        self.assertIn("keys_loaded=6", load_log)
        self.assertIn("window_bytes=240", load_log)

        for lname in ("full_0", "full_1"):
            p_buf, wk_buf, wv_buf, tg_buf = bufs[lname]
            op, owk, owv, otg = orig_full[lname]
            # All 3 pages' packed restored bit-exact
            for src_p, dst_p in ((0, 3), (1, 4), (2, 5)):
                self.assertEqual(bytes(p_buf[dst_p * 32:(dst_p + 1) * 32]), op[src_p * 32:(src_p + 1) * 32])
            # Page 0 (dst 3): sink [0:16] restored bit-exact, recent [16:40] stayed zero
            for dst_b, orig_b in ((wk_buf, owk), (wv_buf, owv), (tg_buf, otg)):
                self.assertEqual(bytes(dst_b[3 * 40:3 * 40 + 16]), orig_b[0:16])
                self.assertEqual(bytes(dst_b[3 * 40 + 16:4 * 40]), bytes(24))
                # Interior Page 1 (dst 4): ENTIRE window stayed zero (not transferred)
                self.assertEqual(bytes(dst_b[4 * 40:5 * 40]), bytes(40))
                # Tail Page 2 (dst 5): dead sink [0:16] stayed zero, recent [16:40] restored bit-exact!
                self.assertEqual(bytes(dst_b[5 * 40:5 * 40 + 16]), bytes(16))
                self.assertEqual(bytes(dst_b[5 * 40 + 16:6 * 40]), orig_b[2 * 40 + 16:3 * 40])

        for lname in ("gdn_0", "gdn_1"):
            c_buf, s_buf = bufs[lname]
            self.assertEqual(bytes(c_buf[0:16]), orig_gdn[lname][0])
            self.assertEqual(bytes(s_buf[0:16]), orig_gdn[lname][1])

        # Partial local+external restore: local_tokens=4 (Page 0 already local!)
        # Must skip Page 0 packed AND Page 0 sink -> only loads Page 1..2 packed + Page 2 recent + GDN = 4 keys!
        partial_plan = replace(plan_a, block_ids=dst_blocks, local_tokens=4)
        partial_objs, partial_stats = worker._objects_with_stats(partial_plan, loading=True)
        self.assertEqual(len(partial_objs), 4)
        self.assertEqual(partial_stats["packed_bytes"], 2 * 2 * 32)
        self.assertEqual(partial_stats["window_bytes"], 144)  # recent only, no sink

        self.assertEqual(expected_keys(worker.namespace, 1, partial_plan, worker.geometry, loading=True),
                         tuple(obj.key for obj in partial_objs))
        # Evict only what HBM already owns. Sentinels expose a write to the
        # local packed page or sink even if the original bytes were identical.
        local_objects = {existing_objs[i].key: store.objects.pop(existing_objs[i].key) for i in (0, 3)}
        for buf in bufs["full_0"]:
            stride = len(buf) // num_pages
            ctypes.memset(ctypes.addressof(buf) + 3 * stride, 77, stride)
        for obj in partial_objs:
            for segment in obj.segments:
                ctypes.memset(segment.address, 0, segment.length)
        worker.load_async = False
        worker._load_payload(partial_plan)
        for buf in bufs["full_0"]:
            stride = len(buf) // num_pages
            self.assertEqual(bytes(buf[3 * stride:4 * stride]), bytes([77]) * stride)
        for obj in partial_objs:
            restored = b"".join(ctypes.string_at(s.address, s.length) for s in obj.segments)
            self.assertEqual(restored, store.objects[obj.key])
        with self.assertRaisesRegex(ValueError, "aligned local prefix"):
            worker._load_payload(replace(partial_plan, local_tokens=3))

        # Single-page shared prefix (count == 1): Page 0 gets BOTH sink and recent!
        plan_1p = PayloadPlan(
            "req-1p", 1, 0, 0, 4, ((0,), (0, 1)), "prefix/data/prefix/state/one",
            page_hashes=(("block:4", ("h0",)),),
        )
        objs_1p, stats_1p = worker._objects_with_stats(plan_1p, canonical=make_canonical(1))
        self.assertEqual(len(objs_1p), 4)  # 1 packed + 1 sink + 1 recent + 1 gdn
        self.assertEqual(stats_1p["window_bytes"], 96 + 144)  # full 5 rows across 2 layers!

        # Private swap (allow_duplicate=False) MUST still reject -3006 and fail!
        store.objects.update(local_objects)
        with self.assertRaises(TransferError):
            worker.transport.put(existing_objs, allow_duplicate=False)


if __name__ == "__main__":
    unittest.main()
