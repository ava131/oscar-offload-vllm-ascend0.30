"""Unit tests for oscar-optimize-gemini optimizations and server.log verification."""
from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from oscar_ascend import opt_log, telemetry, timing
from tools import check_oscar_opt_logs

ROOT = Path(__file__).resolve().parents[1]


class _FakeStorage:
    def __init__(self, buf: bytearray, base_ptr: int) -> None:
        self.buf = buf
        self.base_ptr = base_ptr

    def data_ptr(self) -> int:
        return self.base_ptr

    def nbytes(self) -> int:
        return len(self.buf)


class _FakePageTensor:
    """Minimal byte-accurate strided tensor double for host verification without torch."""

    def __init__(
        self,
        storage: _FakeStorage,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        offset_elems: int = 0,
        elem_size: int = 1,
        dtype: str = "uint8",
        device_type: str = "cpu",
    ) -> None:
        self._storage = storage
        self.shape = shape
        self._strides = strides
        self._offset = offset_elems
        self._elem_size = elem_size
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)
        self.ndim = len(shape)
        self._version = 0

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def element_size(self) -> int:
        return self._elem_size

    def stride(self, dim: int | None = None):
        return self._strides if dim is None else self._strides[dim]

    def data_ptr(self) -> int:
        return self._storage.base_ptr + self._offset * self._elem_size

    def numel(self) -> int:
        total = 1
        for s in self.shape:
            total *= s
        return total

    def is_contiguous(self) -> bool:
        expected = 1
        for size, st in zip(reversed(self.shape), reversed(self._strides)):
            if size > 1 and st != expected:
                return False
            expected *= size
        return True

    def set_(self, storage: _FakeStorage, offset: int, shape: tuple[int, ...], strides: tuple[int, ...]):
        self._storage = storage
        self._offset = offset
        self.shape = shape
        self._strides = strides
        self.ndim = len(shape)
        return self

    def as_strided(self, shape: tuple[int, ...], strides: tuple[int, ...], offset: int = 0):
        return _FakePageTensor(
            self._storage,
            shape,
            strides,
            offset_elems=offset,
            elem_size=self._elem_size,
            dtype=self.dtype,
            device_type=self.device.type,
        )

    def __getitem__(self, item):
        if isinstance(item, int):
            return _FakePageTensor(
                self._storage,
                self.shape[1:],
                self._strides[1:],
                offset_elems=self._offset + item * self._strides[0],
                elem_size=self._elem_size,
                dtype=self.dtype,
                device_type=self.device.type,
            )
        if isinstance(item, slice):
            start = 0 if item.start is None else item.start
            stop = self.shape[0] if item.stop is None else item.stop
            return _FakePageTensor(
                self._storage,
                (stop - start, *self.shape[1:]),
                self._strides,
                offset_elems=self._offset + start * self._strides[0],
                elem_size=self._elem_size,
                dtype=self.dtype,
                device_type=self.device.type,
            )
        raise TypeError(item)

    def _fill_byte(self, byte_val: int) -> None:
        self._version += 1
        if len(self.shape) == 1:
            start = self._offset * self._elem_size
            end = start + self.shape[0] * self._elem_size
            self._storage.buf[start:end] = bytes([byte_val]) * (end - start)
            return
        for idx in range(self.shape[0]):
            self[idx]._fill_byte(byte_val)

    def zero_(self):
        self._fill_byte(0)
        return self

    def fill_(self, val: int):
        self._fill_byte(0xFF if val == -1 else (val & 0xFF))
        return self

    def copy_(self, _other, non_blocking: bool = False):
        self._version += 1
        return self


class TestOptLogAndVerificationScript(unittest.TestCase):
    def setUp(self) -> None:
        opt_log.reset_opt_logs()

    def tearDown(self) -> None:
        opt_log.reset_opt_logs()

    def test_emit_opt_once_deduplicates_per_process_and_formats_cleanly(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            first = opt_log.emit_opt_once(
                "OPT_SUITE_ACTIVE",
                branch=opt_log.BRANCH_TAG,
                guard_copy_elim=True,
                mtp_identity_bypass=True,
            )
            second = opt_log.emit_opt_once(
                "OPT_SUITE_ACTIVE",
                branch=opt_log.BRANCH_TAG,
                guard_copy_elim=True,
                mtp_identity_bypass=True,
            )
            keyed_a = opt_log.emit_opt_once("OPT_BATCH_PAGE_ZERO_EXEC", key="a", pages=29, launches=2)
            keyed_a_dup = opt_log.emit_opt_once("OPT_BATCH_PAGE_ZERO_EXEC", key="a", pages=29, launches=2)
            keyed_b = opt_log.emit_opt_once("OPT_BATCH_PAGE_ZERO_EXEC", key="b", pages=4, launches=2)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertTrue(keyed_a)
        self.assertFalse(keyed_a_dup)
        self.assertTrue(keyed_b)
        lines = [line for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        self.assertIn("[oscar-opt] OPT_SUITE_ACTIVE", lines[0])
        self.assertIn("branch=oscar-optimize-gemini", lines[0])
        self.assertIn("guard_copy_elim=true", lines[0])

    def test_check_oscar_opt_logs_parses_full_multiworker_server_log(self) -> None:
        sample_log = "\n".join([
            "INFO 12-22 16:30:01 [engine.py:120] Starting vLLM engine...",
            "[oscar-opt] OPT_SUITE_ACTIVE pid=1001 branch=oscar-optimize-gemini guard_copy_elim=true mtp_identity_bypass=true batch_page_zero=true mtp_fused_discard=true current_only_prepare_reuse=true host_fastpath=true cpp_kernels_v2=true wv_weight_fusion=true qk_fused_rotation=true",
            "[oscar-opt] OPT_SUITE_ACTIVE pid=1002 branch=oscar-optimize-gemini guard_copy_elim=true mtp_identity_bypass=true batch_page_zero=true mtp_fused_discard=true current_only_prepare_reuse=true host_fastpath=true cpp_kernels_v2=true wv_weight_fusion=true qk_fused_rotation=true",
            "[oscar-opt] OPT_CPP_KERNELS_V2 pid=1001 kernel_opt_level=2 unpack_fast=true task_min_tile_align=true empty_split_shortcircuit=true merge_batched_dma=true quant_recip_mul=true",
            "[oscar-opt] OPT_WV_WEIGHT_FUSION pid=1001 fused_layers=16 target_layers=16 npu_weight_formats=29 saved_cube_gemms_per_step=16",
            "[oscar-opt] OPT_QK_FUSED_ROTATION pid=1001 tokens=4 combined_rows=28 v_pre_rotated=true backend=triton",
            "[oscar-opt] OPT_BATCH_PAGE_ZERO_READY pid=1001 layers=17 raw_components=68 coalesced_zero_segs=34 tag_segs=17 backend=triton",
            "[oscar-opt] OPT_BATCH_PAGE_ZERO_EXEC pid=1001 pages=29 launches=2 legacy_launches=1972 saved_launches=1970 backend=triton",
            "[oscar-opt] OPT_CURRENT_ONLY_PREPARE_REUSE pid=1001 layer=model.layers.7.self_attn.attn fresh_tokens=2048 fresh_requests=1 skipped_prepare_kernel=true",
            "[oscar-opt] OPT_GUARD_COPY_ELIM pid=1001 layer=model.layers.3.self_attn.attn stage=prefill tokens=2048 skipped_query_validate_copy=true skipped_output_validate_copy=true skipped_status_guards=true direct_output_inverse=true",
            "[oscar-opt] OPT_MTP_IDENTITY_BYPASS pid=1001 layer=mtp.layers.0.self_attn.attn tokens=4 draft_index=0 skipped_ops=5 direct_output_write=true",
            "[oscar-opt] OPT_MTP_FUSED_DISCARD pid=1001 proposer=AscendEagleProposer draft_index=1 requests=4 padded_slots=16 backend=triton",
            "[oscar-opt] OPT_MTP_COMPACT pid=1001 draft_index=1 padded_tokens=16 compacted_tokens=4 dp_size=2 skipped_tail_guard=true",
            "INFO 12-22 16:30:10 [metrics.py:88] Avg generation throughput: 512.4 tokens/s",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "server.log"
            log_file.write_text(sample_log, encoding="utf-8")

            old_cwd = Path.cwd()
            out_buf = io.StringIO()
            try:
                os.chdir(tmp)
                with patch("sys.stdout", out_buf):
                    rc = check_oscar_opt_logs.main([])
            finally:
                os.chdir(old_cwd)
            self.assertEqual(rc, 0)
            human_text = out_buf.getvalue()
            self.assertIn("✅ 优化分支已生效", human_text)
            self.assertIn("单次省 1970 次", human_text)
            self.assertIn("kernel_opt_level=2", human_text)
            self.assertIn("每步省 16 次 Cube GEMM", human_text)

            json_buf = io.StringIO()
            with patch("sys.stdout", json_buf):
                rc_json = check_oscar_opt_logs.main([str(log_file), "--json", "--require-exec"])
            self.assertEqual(rc_json, 0)
            parsed = json.loads(json_buf.getvalue())
            self.assertTrue(parsed["effective"])
            self.assertEqual(parsed["worker_pids"], [1001, 1002])
            self.assertEqual(parsed["total_opt_lines"], 12)
            statuses = {item["id"]: item["status"] for item in parsed["items"]}
            for key in (
                "suite_active",
                "guard_copy_elim",
                "batch_page_zero",
                "current_only_prepare_reuse",
                "mtp_identity_bypass",
                "mtp_fused_and_compact",
                "cpp_kernels_v2",
                "wv_weight_fusion",
                "qk_fused_rotation",
            ):
                self.assertEqual(statuses[key], "active_verified")

    def test_check_oscar_opt_logs_detects_missing_or_startup_only_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_log = Path(tmp) / "empty.log"
            empty_log.write_text("INFO native server started without oscar\n", encoding="utf-8")
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = check_oscar_opt_logs.main([str(empty_log), "--json"])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(buf.getvalue())["effective"])

            startup_only = Path(tmp) / "startup.log"
            startup_only.write_text(
                "[oscar-opt] OPT_SUITE_ACTIVE pid=99 branch=oscar-optimize-gemini guard_copy_elim=true\n"
                "[oscar-opt] OPT_CPP_KERNELS_V2 pid=99 kernel_opt_level=2 unpack_fast=true\n"
                "[oscar-opt] OPT_BATCH_PAGE_ZERO_READY pid=99 layers=17 raw_components=68 coalesced_zero_segs=34 tag_segs=17 backend=triton\n",
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with patch("sys.stdout", buf2):
                rc_ready = check_oscar_opt_logs.main([str(startup_only), "--json"])
            self.assertEqual(rc_ready, 0)

            buf3 = io.StringIO()
            with patch("sys.stdout", buf3):
                rc_strict = check_oscar_opt_logs.main([str(startup_only), "--json", "--require-exec"])
            self.assertEqual(rc_strict, 1)


class TestHotPathStaticAndHostContracts(unittest.TestCase):
    def setUp(self) -> None:
        opt_log.reset_opt_logs()

    def tearDown(self) -> None:
        opt_log.reset_opt_logs()

    def test_impl_forward_retains_zero_loop_and_zero_readback_ast_contract(self) -> None:
        source = ast.parse((ROOT / "oscar_ascend/integration/impl.py").read_text(encoding="utf-8"))
        forward = next(
            node for node in ast.walk(source)
            if isinstance(node, ast.FunctionDef) and node.name == "forward"
        )
        self.assertFalse(
            any(isinstance(n, (ast.For, ast.While, ast.ListComp, ast.DictComp)) for n in ast.walk(forward)),
            "OscarAttentionImpl.forward must not contain Python loops or comprehensions",
        )
        for node in ast.walk(forward):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(
                    node.func.attr,
                    {"item", "tolist", "numpy", "cpu", "synchronize"},
                )

    def test_timing_and_telemetry_fastpath_short_circuits_when_disabled(self) -> None:
        clean_env = {
            k: v for k, v in os.environ.items()
            if not k.startswith("OSCAR_TIMING")
            and not k.startswith("OSCAR_PROFILER")
            and not k.startswith("OSCAR_DEBUG")
            and not k.startswith("OSCAR_TRACE")
            and not k.startswith("OSCAR_TIMER")
            and not k.startswith("OSCAR_PASSIVE")
        }
        with patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(timing.enabled())
            self.assertFalse(timing.any_active())
            self.assertFalse(telemetry.trace_active())
        with patch.dict(os.environ, {**clean_env, "OSCAR_TIMING": "1", "OSCAR_TRACE_DIR": "/tmp/oscar_trace"}, clear=True):
            self.assertTrue(timing.enabled())
            self.assertTrue(timing.any_active())
            self.assertTrue(telemetry.trace_active())

    def test_batch_page_zero_coalesces_adjacent_window_kv_and_runs_triton_2_launches(self) -> None:
        fake_torch = ModuleType("torch")
        fake_torch.uint8 = "uint8"
        fake_torch.int64 = "int64"
        fake_torch.uint64 = "uint64"

        def _empty(size, dtype="uint8", device=None, pin_memory=False):
            n = size if isinstance(size, int) else 1
            es = 8 if dtype in ("int64", "uint64") else 1
            dev = "npu" if (device is not None and getattr(device, "type", str(device)) == "npu") else "cpu"
            return _FakePageTensor(_FakeStorage(bytearray(max(1, n * es)), 4096), (n,), (1,), 0, es, dtype, dev)

        fake_torch.empty = _empty
        fake_torch.tensor = lambda seq, dtype="int64", device=None: _empty(len(seq), dtype=dtype, device=device)

        # Build 17 layers with 64B-aligned payloads: adjacent window_key + window_value (64B + 64B) and 16B tags
        blocks = 4
        layers = {}
        for idx in range(17):
            storage = _FakeStorage(bytearray([0x5A] * 4096), 0x100000 + idx * 0x10000)
            # conv: [0..128), packed: [128..896) stride 192 payload 128 (64B aligned -> 32 int32s)
            packed = _FakePageTensor(storage, (blocks, 32, 1, 4), (192, 4, 4, 1), offset_elems=128, elem_size=1, dtype="uint8", device_type="cpu")
            # snapshot base at 896, page stride 160B: key=64B, value=64B (adjacent! merged=128B), tags=16B (2 int64s)
            wk = _FakePageTensor(storage, (blocks, 8, 1, 4), (80, 4, 4, 1), offset_elems=896 // 2, elem_size=2, dtype="bf16", device_type="cpu")
            wv = _FakePageTensor(storage, (blocks, 8, 1, 4), (80, 4, 4, 1), offset_elems=(896 + 64) // 2, elem_size=2, dtype="bf16", device_type="cpu")
            wt = _FakePageTensor(storage, (blocks, 2), (20, 1), offset_elems=(896 + 128) // 8, elem_size=8, dtype="int64", device_type="cpu")
            layers[f"layer_{idx}"] = SimpleNamespace(packed=packed, window_key=wk, window_value=wv, window_tags=wt, storage=storage)

        with patch.dict(sys.modules, {"torch": fake_torch}):
            from oscar_ascend.integration import cache_release

            runner = SimpleNamespace(
                device="cpu",
                runner_only_attn_layers=set(),
                kv_cache_config=SimpleNamespace(num_blocks=blocks),
            )
            log_buf = io.StringIO()
            with patch("sys.stdout", log_buf):
                cache_release.init_release_zero_meta(runner, lambda _r: None, layers)
                plan = runner._oscar_zero_plan
                self.assertIsNotNone(plan)
                # 17 * 4 = 68 raw components -> 34 zero segments (packed + merged wk/wv) + 17 tag segments!
                self.assertEqual(plan.raw_count, 68)
                self.assertEqual(len(plan.zero_segments), 34)
                self.assertEqual(len(plan.tag_segments), 17)

                cache_release.zero_release_cache_blocks(runner, [1, 3], lambda _r, _ids: None)

            # Verify exact byte isolation on CPU coalesced_slice path:
            for layer in layers.values():
                buf = layer.storage.buf
                # conv slab untouched
                self.assertTrue(all(b == 0x5A for b in buf[:128]))
                for p in range(blocks):
                    p_packed = buf[128 + p * 192 : 128 + p * 192 + 128]
                    p_hole = buf[128 + p * 192 + 128 : 128 + p * 192 + 192]
                    p_wkv = buf[896 + p * 160 : 896 + p * 160 + 128]
                    p_tags = buf[896 + p * 160 + 128 : 896 + p * 160 + 144]
                    p_snap_hole = buf[896 + p * 160 + 144 : 896 + p * 160 + 160]
                    self.assertTrue(all(b == 0x5A for b in p_hole))
                    self.assertTrue(all(b == 0x5A for b in p_snap_hole))
                    if p in (1, 3):
                        self.assertTrue(all(b == 0x00 for b in p_packed))
                        self.assertTrue(all(b == 0x00 for b in p_wkv))
                        self.assertTrue(all(b == 0xFF for b in p_tags))
                    else:
                        self.assertTrue(all(b == 0x5A for b in p_packed))
                        self.assertTrue(all(b == 0x5A for b in p_wkv))
                        self.assertTrue(all(b == 0x5A for b in p_tags))

            # Now verify NPU 2-launch Triton path dispatch & end-to-end log verification:
            opt_log.reset_opt_logs()
            kernel_launches = []

            class _FakeKernel:
                def __init__(self, name: str) -> None:
                    self.name = name

                def __getitem__(self, grid):
                    def _launch(*args, **kwargs):
                        kernel_launches.append((self.name, grid, kwargs))
                    return _launch

            for layer in layers.values():
                for comp in (layer.packed, layer.window_key, layer.window_value, layer.window_tags):
                    comp.device.type = "npu"

            fake_math = ModuleType("vllm.utils.math_utils")
            fake_math.largest_power_of_2_divisor = lambda n: n & -n
            fake_triton_utils = ModuleType("vllm_ascend.ops.triton.triton_utils")
            fake_triton_utils.get_vectorcore_num = lambda: 40
            fake_worker_utils = ModuleType("vllm_ascend.worker.utils")
            fake_worker_utils._zero_kv_blocks_kernel = _FakeKernel("zero_kv")

            npu_runner = SimpleNamespace(
                device=SimpleNamespace(type="npu"),
                pin_memory=False,
                runner_only_attn_layers=set(),
                kv_cache_config=SimpleNamespace(num_blocks=blocks),
            )
            npu_log_buf = io.StringIO()
            with patch.dict(
                sys.modules,
                {
                    "vllm": ModuleType("vllm"),
                    "vllm.utils": ModuleType("vllm.utils"),
                    "vllm.utils.math_utils": fake_math,
                    "vllm_ascend": ModuleType("vllm_ascend"),
                    "vllm_ascend.ops": ModuleType("vllm_ascend.ops"),
                    "vllm_ascend.ops.triton": ModuleType("vllm_ascend.ops.triton"),
                    "vllm_ascend.ops.triton.triton_utils": fake_triton_utils,
                    "vllm_ascend.worker": ModuleType("vllm_ascend.worker"),
                    "vllm_ascend.worker.utils": fake_worker_utils,
                },
            ), patch.object(cache_release, "_get_triton_tag_kernel", return_value=_FakeKernel("fill_tags")), patch("sys.stdout", npu_log_buf):
                cache_release.init_release_zero_meta(npu_runner, lambda _r: None, layers)
                self.assertTrue(npu_runner._oscar_zero_plan.triton_enabled)
                cache_release.zero_release_cache_blocks(npu_runner, [0, 1, 2], lambda _r, _ids: None)

            # 68 * 3 = 204 legacy launches reduced to EXACTLY 2 Triton launches!
            self.assertEqual(len(kernel_launches), 2)
            self.assertEqual(kernel_launches[0][0], "zero_kv")
            self.assertEqual(kernel_launches[1][0], "fill_tags")
            emitted_text = npu_log_buf.getvalue()
            self.assertIn("OPT_BATCH_PAGE_ZERO_READY", emitted_text)
            self.assertIn("backend=triton", emitted_text)
            self.assertIn("OPT_BATCH_PAGE_ZERO_EXEC", emitted_text)
            self.assertIn("launches=2 legacy_launches=204 saved_launches=202", emitted_text)

    def test_compact_later_mtp_accepts_matching_dp2_and_rejects_mismatched_dp(self) -> None:
        from oscar_ascend.integration import compact_later_mtp as compact
        from oscar_ascend.integration.runtime_api import OscarReadinessError

        flags = {name: False for name in compact._RELEASE_FALSE_FLAGS}
        scheme = type("AscendW8A8LinearMethod", (), {})()
        linear = SimpleNamespace(quant_method=SimpleNamespace(quant_method=scheme), custom_op=None)
        attn = SimpleNamespace(
            impl=type("OscarAttentionImpl", (), {})(),
            kv_cache_dtype="auto",
            query_quant=None,
        )
        layer = SimpleNamespace(
            layer_type="full_attention",
            use_attn_reduce_scatter_for_moe=False,
            self_attn=SimpleNamespace(qkv_proj=linear, o_proj=linear, attn=attn),
            mlp=SimpleNamespace(gate_up_proj=linear, down_proj=linear),
        )
        predictor = type("Qwen3_5MultiTokenPredictor", (), {})()
        predictor.config = SimpleNamespace(model_type="qwen3_5_text")
        predictor.layers = [layer]
        predictor.fc = linear
        predictor.do_not_compile = False
        model = type("Qwen3_5MTP", (), {})()
        model.model = predictor
        model.do_not_compile = False
        model.vllm_config = SimpleNamespace(
            speculative_config=SimpleNamespace(
                method="mtp",
                enforce_eager=True,
                parallel_drafting=False,
                disable_padded_drafter_batch=False,
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="qwen3_5_mtp", architectures=["Qwen3_5MTP"])
                ),
            ),
            parallel_config=SimpleNamespace(
                data_parallel_size=2,
                pipeline_parallel_size=1,
                tensor_parallel_size=4,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            lora_config=None,
        )
        context = SimpleNamespace(skip_compiled=False)

        # Matching DP=2, PP=1, TP=4 passes cleanly!
        compact._validate_model(model, context, flags, (2, 1, 4))

        # Mismatched native group (1, 1, 4) when config says DP=2 still fails closed!
        with self.assertRaises(OscarReadinessError):
            compact._validate_model(model, context, flags, (1, 1, 4))

    def test_cpp_ascendc_phase2_safety_and_capability_contracts(self) -> None:
        from oscar_ascend.ops.contracts import SOURCE_CAPABILITIES
        import re

        # 1. Verify no production AscendC kernel in csrc/kernels uses MTE2_MTE3.
        for cpp_path in sorted((ROOT / "csrc/kernels").rglob("*")):
            if cpp_path.suffix not in {".h", ".cpp"}:
                continue
            content = cpp_path.read_text(encoding="utf-8")
            self.assertNotIn(
                "MTE2_MTE3",
                content,
                f"{cpp_path.name} must not use HardEvent::MTE2_MTE3 on A2 UB",
            )

        # 2. Verify torch_bindings.cpp exports kernel_opt_level=2 while keeping
        #    SOURCE_CAPABILITIES 100% synced with CMakeLists.txt.
        bindings_src = (ROOT / "csrc/torch_bindings.cpp").read_text(encoding="utf-8")
        self.assertIn('m.def("kernel_opt_level",[]{return 2;});', bindings_src)
        cmake_src = (ROOT / "csrc/CMakeLists.txt").read_text(encoding="utf-8")
        m_cmake = re.search(r'\\"source_capabilities\\":\s*\[([^\]]+)\]', cmake_src)
        self.assertIsNotNone(m_cmake)
        cmake_caps = {s.strip().strip('\\"') for s in m_cmake.group(1).split(",") if s.strip()}
        self.assertEqual(cmake_caps, set(SOURCE_CAPABILITIES))

        # 3. Verify Unpack dropped hot-path ValidateMetadata calls.
        unpack_src = (ROOT / "csrc/kernels/attention_aligned_unpack.h").read_text(encoding="utf-8")
        unpack_body = unpack_src.split("void Unpack(", 1)[1]
        self.assertNotIn("ValidateMetadata", unpack_body)

        # 4. Verify PublishEmptySplit short-circuit exists in all 3 active official CV kernels.
        for fname in (
            "attention_cv_official_decode.cpp",
            "attention_cv_official_resident_cluster4.cpp",
            "attention_cv_official_pipeline_cluster16.cpp",
        ):
            ksrc = (ROOT / "csrc/kernels" / fname).read_text(encoding="utf-8")
            self.assertIn("PublishEmptySplit", ksrc, fname)

        # 5. Verify 256-KV tile-aligned minWidth in prepare_official_attention_tasks,
        #    batched 32-split DMA in merge_lse_bf16, and reciprocal invScale in ClipQuantize.
        tasks_src = (ROOT / "csrc/kernels/attention_official_tasks.cpp").read_text(encoding="utf-8")
        self.assertIn("minWidth=(kind==2)?256:512", tasks_src)
        merge_src = (ROOT / "csrc/kernels/merge_lse_bf16.cpp").read_text(encoding="utf-8")
        self.assertIn("kBatchSplits=32", merge_src)
        quant_src = (ROOT / "csrc/kernels/aligned_writer_quantizer.h").read_text(encoding="utf-8")
        self.assertIn("invScale=1.0F/scale", quant_src)
        self.assertNotIn("Div(work", quant_src)

    def test_workspace_geometry_retains_exact_zero_extra_bytes(self) -> None:
        from oscar_ascend.runtime import WorkspaceGeometry

        g = WorkspaceGeometry(
            16384,
            6,
            1,
            256,
            splits=20,
            cube_cores=20,
            history_cluster_size=16,
            history_token_capacity=512,
            c4_member_pipeline=True,
            c16_l1_reuse=True,
            aligned_math=True,
            official_math=True,
        )
        # Exact byte budget must match the frozen 495,535,360 bytes (0 extra bytes!)
        self.assertEqual(g.total_bytes, 495535360)
        self.assertEqual(
            WorkspaceGeometry(
                66048, 6, 1, 256, cube_cores=20, history_cluster_size=16, history_token_capacity=16896
            ).total_bytes,
            923761920,
        )
        self.assertEqual(g.buffer_bytes["query_input"], 16384 * 6 * 256 * 2)
        self.assertEqual(g.buffer_bytes["key_input"], 16384 * 1 * 256 * 2)
        self.assertEqual(g.buffer_bytes["query_rot_bf16"], 16384 * 6 * 256 * 2)
        self.assertEqual(g.buffer_bytes["key_rot_bf16"], 16384 * 1 * 256 * 2)

    def test_wv_weight_fusion_handles_fractal_nz_roundtrip_and_idempotency(self) -> None:
        from oscar_ascend.runtime import AscendRuntimeProvider
        from oscar_ascend.integration.runtime_api import OscarReadinessError

        class _MiniMat:
            """Minimal 2D/3D matrix double verifying W_v <- R_v.T @ W_v and FRACTAL_NZ roundtrip."""

            def __init__(self, rows, dtype="bf16", device_type="npu", fmt=2, ptr=0x5000):
                self.rows = rows  # list[list[float]]
                self.dtype = dtype
                self.device = SimpleNamespace(type=device_type)
                self.fmt = fmt
                self._ptr = ptr
                self.shape = (len(rows), len(rows[0]))
                self.ndim = 2

            def data_ptr(self):
                return self._ptr

            def numel(self):
                return self.shape[0] * self.shape[1]

            def clone(self):
                return _MiniMat([list(r) for r in self.rows], self.dtype, self.device.type, self.fmt, self._ptr + 0x100)

            def contiguous(self):
                return self

            def to(self, device=None, dtype=None):
                return _MiniMat([list(r) for r in self.rows], dtype or self.dtype, self.device.type, self.fmt, self._ptr)

            @property
            def T(self):
                trans = [[self.rows[r][c] for r in range(self.shape[0])] for c in range(self.shape[1])]
                return _MiniMat(trans, self.dtype, self.device.type, self.fmt, self._ptr)

            def __getitem__(self, item):
                if isinstance(item, tuple) and isinstance(item[0], slice):
                    sub = self.rows[item[0]]
                    return _MiniView(self, len(self.rows) + item[0].start if item[0].start < 0 else item[0].start, len(sub))
                raise TypeError(item)

        class _MiniView:
            def __init__(self, parent: _MiniMat, row_start: int, count: int):
                self.parent = parent
                self.row_start = row_start
                self.count = count

            def view(self, hk: int, hd: int, _hidden: int):
                assert hk * hd == self.count
                return [_MiniHeadSlice(self.parent, self.row_start + h * hd, hd) for h in range(hk)]

        class _MiniHeadSlice:
            def __init__(self, parent: _MiniMat, start: int, count: int):
                self.parent = parent
                self.start = start
                self.count = count

            def to(self, dtype=None):
                return _MiniMat([list(r) for r in self.parent.rows[self.start : self.start + self.count]], dtype or "f32")

            def copy_(self, other: _MiniMat):
                for i in range(self.count):
                    self.parent.rows[self.start + i] = [float(v) for v in other.rows[i]]
                return self

        class _NoGrad:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_torch = ModuleType("torch")
        fake_torch.bfloat16 = "bf16"
        fake_torch.float32 = "f32"
        fake_torch.no_grad = lambda: _NoGrad()
        fake_torch.is_tensor = lambda obj: isinstance(obj, _MiniMat)

        def _matmul(a: _MiniMat, b: _MiniMat) -> _MiniMat:
            m, k = a.shape
            k2, n = b.shape
            assert k == k2
            out = [[sum(a.rows[i][p] * b.rows[p][j] for p in range(k)) for j in range(n)] for i in range(m)]
            return _MiniMat(out, "f32", a.device.type, 2)

        fake_torch.matmul = _matmul

        cast_history = []
        fake_torch_npu = ModuleType("torch_npu")
        fake_torch_npu.get_npu_format = lambda t: t.fmt

        def _npu_format_cast(t: _MiniMat, target_fmt: int) -> _MiniMat:
            cast_history.append((t.fmt, target_fmt))
            return _MiniMat([list(r) for r in t.rows], t.dtype, t.device.type, target_fmt, t._ptr)

        fake_torch_npu.npu_format_cast = _npu_format_cast

        # D=2 synthetic check: Q(2 rows) + K(2 rows) + V(2 rows) = 6 rows, hidden=2
        # R_v = [[0.6, -0.8], [0.8, 0.6]]; W_v = [[1.0, 2.0], [3.0, 4.0]]
        # Expected W_v_new = R_v.T @ W_v = [[0.6*1+0.8*3, 0.6*2+0.8*4], [-0.8*1+0.6*3, -0.8*2+0.6*4]]
        #                                = [[3.0, 4.4], [1.0, 0.8]]
        w_init = _MiniMat(
            [
                [10.0, 11.0],  # Q0 (must remain untouched)
                [12.0, 13.0],  # Q1 (must remain untouched)
                [20.0, 21.0],  # K0 (must remain untouched)
                [22.0, 23.0],  # K1 (must remain untouched)
                [1.0, 2.0],    # V0
                [3.0, 4.0],    # V1
            ],
            dtype="bf16",
            device_type="npu",
            fmt=29,  # ACL_FORMAT_FRACTAL_NZ
        )
        rv_mat = _MiniMat([[0.6, -0.8], [0.8, 0.6]], dtype="f32", device_type="npu", fmt=2, ptr=0x9000)
        AscendUnquantizedLinearMethod = type("AscendUnquantizedLinearMethod", (), {})
        qkv_proj = SimpleNamespace(
            quant_method=AscendUnquantizedLinearMethod(),
            precast_fp32_weight=False,
            weight=SimpleNamespace(data=w_init),
            bias=None,
            num_heads=1,
            num_kv_heads=1,
            head_size=2,
            v_head_size=2,
        )
        layer_name = "model.layers.3.self_attn.attn"
        attn_holder = SimpleNamespace(attn=SimpleNamespace(layer_name=layer_name), qkv_proj=qkv_proj)
        fake_model = SimpleNamespace(named_modules=lambda: [("layers.3.self_attn", attn_holder)])
        fake_runner = SimpleNamespace(model=fake_model)
        full_specs = {layer_name: SimpleNamespace(num_kv_heads=1, head_size=2)}
        rotations = {layer_name: SimpleNamespace(inverse_value_transposed=rv_mat)}

        provider = object.__new__(AscendRuntimeProvider)
        provider.config = {"experimental_official_math": True}

        log_buf = io.StringIO()
        with patch.dict(sys.modules, {"torch": fake_torch, "torch_npu": fake_torch_npu}), patch("sys.stdout", log_buf):
            absorbed = provider._maybe_absorb_wv_rotations(fake_runner, full_specs, rotations)
            self.assertEqual(absorbed, {layer_name: 29})
            # Format cast roundtrip: 29 (FRACTAL_NZ) -> 2 (ND) -> 29 (FRACTAL_NZ)
            self.assertEqual(cast_history, [(29, 2), (2, 29)])
            self.assertEqual(qkv_proj.weight.data.fmt, 29)
            # Q and K rows untouched:
            self.assertEqual(qkv_proj.weight.data.rows[:4], [[10.0, 11.0], [12.0, 13.0], [20.0, 21.0], [22.0, 23.0]])
            # V rows transformed by R_v.T @ W_v:
            self.assertAlmostEqual(qkv_proj.weight.data.rows[4][0], 3.0, places=5)
            self.assertAlmostEqual(qkv_proj.weight.data.rows[4][1], 4.4, places=5)
            self.assertAlmostEqual(qkv_proj.weight.data.rows[5][0], 1.0, places=5)
            self.assertAlmostEqual(qkv_proj.weight.data.rows[5][1], 0.8, places=5)
            self.assertIn("OPT_WV_WEIGHT_FUSION", log_buf.getvalue())

            # Second call with same rotation is idempotent (no double rotation!)
            cast_history.clear()
            absorbed_again = provider._maybe_absorb_wv_rotations(fake_runner, full_specs, rotations)
            self.assertEqual(absorbed_again, {layer_name: 29})
            self.assertEqual(cast_history, [])
            self.assertAlmostEqual(qkv_proj.weight.data.rows[4][0], 3.0, places=5)

            # Different rotation pointer on already-mutated weight fails closed!
            other_rv = _MiniMat([[1.0, 0.0], [0.0, 1.0]], dtype="f32", device_type="npu", fmt=2, ptr=0x9999)
            with self.assertRaises(OscarReadinessError):
                provider._maybe_absorb_wv_rotations(
                    fake_runner,
                    full_specs,
                    {layer_name: SimpleNamespace(inverse_value_transposed=other_rv)},
                )


if __name__ == "__main__":
    unittest.main()
