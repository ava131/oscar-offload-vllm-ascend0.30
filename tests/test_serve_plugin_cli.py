"""Host-only unit tests for vllm serve OSCAR CLI plugin and packaged ops loader."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import tomllib
import types
import unittest
from unittest.mock import patch

from oscar_ascend import cli_bootstrap, plugin
from oscar_ascend.integration.runtime_api import clear_runtime
from oscar_ascend.ops import loader
from oscar_ascend.ops.contracts import ABI_VERSION, SOURCE_CAPABILITIES
from oscar_ascend.rotations import checkpoint_identity

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_model(root: Path) -> Path:
    model_dir = root / "Qwen3.8-27B"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "dtype": "bfloat16",
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "head_dim": 256,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "max_position_embeddings": 262144,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fake-weights-bytes")
    return model_dir


def _make_serve_args(model_dir: Path, **overrides) -> argparse.Namespace:
    base = dict(
        model_tag=str(model_dir),
        model=str(model_dir),
        served_model_name=["qwen3.8"],
        dtype="bfloat16",
        host="0.0.0.0",
        port=1144,
        data_parallel_size=1,
        tensor_parallel_size=4,
        max_model_len=262144,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.9,
        compilation_config={
            "cudagraph_capture_sizes": [1, 4, 8, 512],
            "cudagraph_mode": "FULL_DECODE_ONLY",
        },
        speculative_config={
            "method": "qwen3_5_mtp",
            "num_speculative_tokens": 3,
            "enforce_eager": True,
        },
        additional_config={"enable_cpu_binding": True},
        hf_overrides={},
        revision=None,
        quantization=None,
        mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="bfloat16",
        enable_prefix_caching=True,
        kv_transfer_config=None,
        enforce_eager=False,
        enable_oscar=False,
        oscar_config=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _write_complete_rotation(directory: Path, fingerprint: str, name: str = "calibrated.pt") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for fname in (name, cli_bootstrap.K_FILENAME, cli_bootstrap.V_FILENAME):
        (directory / fname).write_bytes(b"stub-" + fname.encode())
    manifest = {
        "model_fingerprint": fingerprint,
        "files": {
            fname: hashlib.sha256((directory / fname).read_bytes()).hexdigest()
            for fname in (name, cli_bootstrap.K_FILENAME, cli_bootstrap.V_FILENAME)
        },
    }
    (directory / ".oscar.complete.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory / name


def _make_fake_build(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_dir = build_dir / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    ext = build_dir / "_oscar_ascend_ops.cpython-312-aarch64-linux-gnu.so"
    kern = lib_dir / "liboscar_ascend_kernels_0123456789abcdef.so"
    ext.write_bytes(b"fake-ext-elf")
    kern.write_bytes(b"fake-kernel-elf")
    configuration = {"soc": "ascend910b4", "source": "abc123"}
    signature = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    hashes = {
        str(ext.resolve()): hashlib.sha256(ext.read_bytes()).hexdigest(),
        str(kern.resolve()): hashlib.sha256(kern.read_bytes()).hexdigest(),
    }
    sig_payload = {
        "signature": signature,
        "configuration": configuration,
        "extension": str(ext.resolve()),
        "kernel_library": str(kern.resolve()),
        "sha256": hashes,
        "build": "passed",
    }
    manifest_payload = {
        "abi_version": ABI_VERSION,
        "execution_interface": "direct_launch",
        "soc": "ascend910b4",
        "extension": str(ext.resolve()),
        "kernel_library": str(kern.resolve()),
        "source_capabilities": sorted(SOURCE_CAPABILITIES),
        "signature": signature,
        "sha256": hashes,
        "build": "passed",
    }
    (build_dir / "oscar_build_signature.json").write_text(json.dumps(sig_payload), encoding="utf-8")
    manifest_path = build_dir / "build_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
    return manifest_path


class OscarServePluginCLITests(unittest.TestCase):
    def tearDown(self):
        plugin.unregister()
        clear_runtime()

    def test_pyproject_excludes_offload_dependencies(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = " ".join(data["project"]["dependencies"]).lower()
        for forbidden in ("memcache", "memfabric", "pyzmq"):
            self.assertNotIn(forbidden, deps)
        for required in ("cmake", "ninja", "pybind11", "threadpoolctl"):
            self.assertIn(required, deps)
        self.assertEqual(
            data["project"]["entry-points"]["vllm.general_plugins"]["oscar_ascend"],
            "oscar_ascend.plugin:register",
        )
        self.assertEqual(
            data["project"]["scripts"]["oscar-prepare-rotations"],
            "oscar_ascend.cli:prepare_rotations_main",
        )

    def test_parse_oscar_config_defaults_json_and_file(self):
        self.assertEqual(cli_bootstrap.parse_oscar_config(None), cli_bootstrap.DEFAULT_OSCAR_CONFIG)
        self.assertEqual(cli_bootstrap.parse_oscar_config(""), cli_bootstrap.DEFAULT_OSCAR_CONFIG)
        self.assertEqual(cli_bootstrap.parse_oscar_config("{}"), cli_bootstrap.DEFAULT_OSCAR_CONFIG)

        parsed = cli_bootstrap.parse_oscar_config(
            '{"rotation_dir":"/tmp/rot","sink_tokens":32,"recent_tokens":128,"auto_prepare_rotations":false}'
        )
        self.assertEqual(parsed["rotation_dir"], "/tmp/rot")
        self.assertEqual(parsed["sink_tokens"], 32)
        self.assertEqual(parsed["recent_tokens"], 128)
        self.assertFalse(parsed["auto_prepare_rotations"])

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "oscar.json"
            cfg_file.write_text(json.dumps({"rotation_method": "hadamard", "k_clip_ratio": 0.9}), encoding="utf-8")
            from_file = cli_bootstrap.parse_oscar_config(str(cfg_file))
            self.assertEqual(from_file["rotation_method"], "hadamard")
            self.assertEqual(from_file["k_clip_ratio"], 0.9)

        with self.assertRaises(ValueError):
            cli_bootstrap.parse_oscar_config('{"unknown_flag": 1}')
        with self.assertRaises(ValueError):
            cli_bootstrap.parse_oscar_config('{"rotation_dir": "/a", "rotation_artifact": "/b/c.pt"}')
        with self.assertRaises(ValueError):
            cli_bootstrap.parse_oscar_config('{"rotation_k_path": "/a/k.pt"}')
        with self.assertRaises(ValueError):
            cli_bootstrap.parse_oscar_config('{"rotation_method": "hadamard", "rotation_variant": "perhead_center"}')

    def test_kv_transfer_config_rules_for_native_and_oscar(self):
        native_cfg = {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "backend": "memcache",
                "lookup_rpc_port": "0",
                "load_async": "false",
            },
        }
        # Native mode keeps AscendStoreConnector completely untouched.
        self.assertIsNone(cli_bootstrap.canonicalize_kv_transfer_config(native_cfg, enable_oscar=False))
        # Native mode rejects OscarAscendStoreConnector.
        with self.assertRaises(ValueError):
            cli_bootstrap.canonicalize_kv_transfer_config(
                {"kv_connector": "OscarAscendStoreConnector"}, enable_oscar=False
            )
        # OSCAR mode rejects AscendStoreConnector with actionable guidance.
        with self.assertRaises(ValueError) as ctx:
            cli_bootstrap.canonicalize_kv_transfer_config(native_cfg, enable_oscar=True)
        self.assertIn("OscarAscendStoreConnector", str(ctx.exception))

        # OSCAR mode canonicalizes short object-style KVTransferConfig in place.
        short_obj = types.SimpleNamespace(
            kv_connector="OscarAscendStoreConnector",
            kv_connector_module_path=None,
            kv_role=None,
            kv_load_failure_policy=None,
            kv_connector_extra_config={"backend": "memcache", "load_async": "true"},
        )
        offload = cli_bootstrap.canonicalize_kv_transfer_config(short_obj, enable_oscar=True)
        self.assertEqual(short_obj.kv_connector_module_path, "oscar_ascend.offload.connector")
        self.assertEqual(short_obj.kv_role, "kv_both")
        self.assertEqual(short_obj.kv_load_failure_policy, "fail")
        self.assertEqual(
            short_obj.kv_connector_extra_config,
            {
                "enabled": True,
                "backend": "memcache",
                "use_layerwise": False,
                "load_async": True,
                "max_batch_objects": 256,
                "timeout_seconds": 60,
            },
        )
        self.assertEqual(
            offload,
            {
                "enabled": True,
                "backend": "memcache",
                "load_async": True,
                "max_batch_objects": 256,
                "timeout_seconds": 60,
            },
        )

    def test_bootstrap_disabled_leaves_env_and_hooks_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _make_fake_model(Path(tmp))
            args = _make_serve_args(
                model_dir,
                enable_oscar=False,
                kv_transfer_config={
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"backend": "memcache", "load_async": "false"},
                },
            )
            env: dict[str, str] = {}
            result = cli_bootstrap.bootstrap_from_cli_args(args, env=env, validate_ops=False)
            self.assertIsNone(result)
            self.assertEqual(env, {})
            self.assertFalse(plugin.hook_status()["enabled"])

    def test_bootstrap_enabled_synthesizes_candidate_and_auto_prepares_rotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _make_fake_model(root)
            rot_dir = root / "custom-rotations"
            calls: list[tuple[list[str], dict[str, str]]] = []

            def fake_prepare(cmd, *, env):
                calls.append((cmd, env))
                out = Path(cmd[cmd.index("--output") + 1])
                _, _, fp = checkpoint_identity(model_dir)
                _write_complete_rotation(out.parent, fp, name=out.name)

            args = _make_serve_args(
                model_dir,
                enable_oscar=True,
                oscar_config=json.dumps({"rotation_dir": str(rot_dir)}),
                kv_transfer_config={
                    "kv_connector": "OscarAscendStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"backend": "memcache", "load_async": True},
                },
            )
            env = {
                "ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7",
                "XDG_CACHE_HOME": str(root / "xdg-cache"),
            }
            cfg = cli_bootstrap.bootstrap_from_cli_args(
                args, env=env, prepare_runner=fake_prepare, activate_hooks=False, validate_ops=False
            )
            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertEqual(cfg["devices"], [4, 5, 6, 7])
            self.assertEqual(cfg["rotation_variant"], "perhead_center")
            self.assertEqual(cfg["oscar_dequant_policy"], "fp32_metadata")
            self.assertTrue(cfg["experimental_official_math"])
            self.assertEqual(cfg["rotation_artifact"], str((rot_dir / "calibrated.pt").resolve()))
            self.assertEqual(env["OSCAR_ENABLED"], "1")
            self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "4,5,6,7")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5,6,7")
            self.assertEqual(env["PYTHONHASHSEED"], "0")
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertTrue(Path(env["OSCAR_TARGET_CONFIG"]).is_file())
            self.assertIn("oscar-compile-v1", env["VLLM_CACHE_ROOT"])
            # First run triggered calibration once into rot_dir with OSCAR_ENABLED=0.
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["OSCAR_ENABLED"], "0")
            self.assertEqual(calls[0][1]["VLLM_WORKER_MULTIPROC_METHOD"], "spawn")

            # Second run with the same populated rotation_dir reuses directly (0 prepare calls).
            args2 = _make_serve_args(
                model_dir,
                enable_oscar=True,
                oscar_config=json.dumps({"rotation_dir": str(rot_dir)}),
            )
            env2 = {"XDG_CACHE_HOME": str(root / "xdg-cache")}
            cfg2 = cli_bootstrap.bootstrap_from_cli_args(
                args2, env=env2, prepare_runner=fake_prepare, activate_hooks=False, validate_ops=False
            )
            assert cfg2 is not None
            self.assertEqual(len(calls), 1)
            self.assertEqual(cfg2["devices"], [0, 1, 2, 3])
            self.assertEqual(env2["ASCEND_RT_VISIBLE_DEVICES"], "0,1,2,3")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env2)

    def test_cached_rotations_still_validate_actual_tp_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _make_fake_model(root)
            rotations = root / "rotations"
            _write_complete_rotation(rotations, checkpoint_identity(model)[2])
            for tp, visible in ((1, "4"), (2, "7,5"), (4, "0,1,2,3"), (8, "")):
                with self.subTest(tp=tp):
                    args = _make_serve_args(model, enable_oscar=True, tensor_parallel_size=tp,
                                            oscar_config=json.dumps({"rotation_dir": str(rotations)}))
                    env = {"ASCEND_RT_VISIBLE_DEVICES": visible, "XDG_CACHE_HOME": str(root)}
                    config = cli_bootstrap.bootstrap_from_cli_args(
                        args, env=env, prepare_runner=lambda *a, **kw: self.fail("unexpected calibration"),
                        activate_hooks=False, validate_ops=False)
                    expected = list(map(int, visible.split(","))) if visible else list(range(tp))
                    self.assertEqual(config["devices"], expected)
                    self.assertEqual(config["tensor_parallel_size"], tp)
            for tp, visible in ((2, "4"), (8, "0,1,2,3"), (2, "1,1"), (0, ""), (-1, "0")):
                with self.subTest(tp=tp, visible=visible), self.assertRaises(ValueError):
                    args = _make_serve_args(model, enable_oscar=True, tensor_parallel_size=tp,
                                            oscar_config=json.dumps({"rotation_dir": str(rotations)}))
                    cli_bootstrap.bootstrap_from_cli_args(
                        args, env={"ASCEND_RT_VISIBLE_DEVICES": visible, "XDG_CACHE_HOME": str(root)},
                        activate_hooks=False, validate_ops=False)

    def test_rotation_dir_with_raw_pair_imports_to_local_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _make_fake_model(root)
            shared_dir = root / "shared-ro"
            shared_dir.mkdir()
            (shared_dir / cli_bootstrap.K_FILENAME).write_bytes(b"k-pair")
            (shared_dir / cli_bootstrap.V_FILENAME).write_bytes(b"v-pair")
            calls: list[list[str]] = []

            def fake_import(cmd, *, env):
                calls.append(cmd)
                self.assertIn("--import-k", cmd)
                self.assertIn("--import-v", cmd)
                out = Path(cmd[cmd.index("--output") + 1])
                _, _, fp = checkpoint_identity(model_dir)
                _write_complete_rotation(out.parent, fp, name=out.name)

            args = _make_serve_args(
                model_dir,
                enable_oscar=True,
                oscar_config=json.dumps({
                    "rotation_dir": str(shared_dir),
                    "cache_dir": str(root / "local-cache"),
                }),
            )
            env = {"XDG_CACHE_HOME": str(root / "xdg")}
            cfg = cli_bootstrap.bootstrap_from_cli_args(
                args, env=env, prepare_runner=fake_import, activate_hooks=False, validate_ops=False
            )
            assert cfg is not None
            self.assertEqual(len(calls), 1)
            self.assertTrue(Path(cfg["rotation_artifact"]).is_relative_to((root / "local-cache").resolve()))
            self.assertFalse((shared_dir / "calibrated.pt").exists())

    def test_auto_prepare_disabled_raises_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _make_fake_model(root)
            args = _make_serve_args(
                model_dir,
                enable_oscar=True,
                oscar_config=json.dumps({
                    "rotation_dir": str(root / "missing-rot"),
                    "auto_prepare_rotations": False,
                }),
            )
            with self.assertRaises(RuntimeError) as ctx:
                cli_bootstrap.bootstrap_from_cli_args(
                    args, env={}, activate_hooks=False, validate_ops=False
                )
            self.assertIn("oscar-prepare-rotations", str(ctx.exception))

    def test_vllm_serve_cli_hooks_inject_flags_and_dispatch(self):
        arg_utils = types.ModuleType("vllm.engine.arg_utils")

        class FakeEngineArgs:
            @staticmethod
            def add_cli_args(parser):
                parser.add_argument("--model", default="default-model")
                return parser

            @classmethod
            def from_cli_args(cls, args):
                return args

        arg_utils.EngineArgs = FakeEngineArgs

        serve_mod = types.ModuleType("vllm.entrypoints.cli.serve")
        dispatched = []

        class FakeServeSubcommand:
            def validate(self, args):
                return None

            @staticmethod
            def cmd(args):
                dispatched.append(args)

        serve_mod.ServeSubcommand = FakeServeSubcommand

        with patch.dict(
            sys.modules,
            {
                "vllm.engine.arg_utils": arg_utils,
                "vllm.entrypoints.cli.serve": serve_mod,
            },
        ), patch.dict(os.environ, {"OSCAR_ENABLED": "0"}):
            plugin.register()
            # Disabled by default: runtime hooks must NOT be active yet.
            self.assertFalse(plugin.hook_status()["enabled"])

            parser = argparse.ArgumentParser()
            parser.add_argument("model_tag", nargs="?")
            FakeEngineArgs.add_cli_args(parser)

            # Default invocation: --enable-oscar defaults to False.
            parsed_default = parser.parse_args(["/tmp/m"])
            self.assertFalse(parsed_default.enable_oscar)
            self.assertIsNone(parsed_default.oscar_config)

            # Explicit --enable-oscar + --oscar-config.
            parsed_enabled = parser.parse_args([
                "/tmp/m",
                "--enable-oscar",
                "--oscar-config",
                '{"sink_tokens":16}',
            ])
            self.assertTrue(parsed_enabled.enable_oscar)
            self.assertEqual(parsed_enabled.oscar_config, '{"sink_tokens":16}')

            # Explicit --no-enable-oscar.
            parsed_disabled = parser.parse_args(["/tmp/m", "--no-enable-oscar"])
            self.assertFalse(parsed_disabled.enable_oscar)

            # Dispatch with disabled OSCAR leaves OSCAR inactive.
            sub = FakeServeSubcommand()
            sub.validate(parsed_default)
            FakeServeSubcommand.cmd(parsed_default)
            self.assertEqual(len(dispatched), 1)
            self.assertEqual(dispatched[0].model, "/tmp/m")
            self.assertFalse(plugin.hook_status()["enabled"])

            plugin.unregister()
            # Original methods restored cleanly.
            self.assertEqual(len(plugin._cli_patches), 0)

    def test_vllm_serve_cli_hooks_enable_oscar_activates_platform_seam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _make_fake_model(root)
            rot_dir = root / "rot"
            _, _, fp = checkpoint_identity(model_dir)
            _write_complete_rotation(rot_dir, fp)

            arg_utils = types.ModuleType("vllm.engine.arg_utils")

            class FakeEngineArgs:
                @staticmethod
                def add_cli_args(parser):
                    parser.add_argument("--model", default="default-model")
                    parser.add_argument("--tensor-parallel-size", type=int, default=4)
                    parser.add_argument("--data-parallel-size", type=int, default=1)
                    parser.add_argument("--dtype", default="bfloat16")
                    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
                    return parser

                @classmethod
                def from_cli_args(cls, args):
                    return args

            arg_utils.EngineArgs = FakeEngineArgs

            serve_mod = types.ModuleType("vllm.entrypoints.cli.serve")
            dispatched = []

            class FakeServeSubcommand:
                def validate(self, args):
                    return None

                @staticmethod
                def cmd(args):
                    dispatched.append(args)

            serve_mod.ServeSubcommand = FakeServeSubcommand

            platform_mod = types.ModuleType("vllm_ascend.platform")

            class FakeNPUPlatform:
                @classmethod
                def get_attn_backend_cls(cls, selected, cfg, num_heads=None):
                    return "vllm_ascend.attention.attention_v1.AscendAttentionBackend"

                @classmethod
                def register_custom_kv_cache_specs(cls, vllm_config):
                    return None

            platform_mod.NPUPlatform = FakeNPUPlatform

            saved_env = {
                k: os.environ.get(k)
                for k in (
                    "OSCAR_ENABLED",
                    "OSCAR_TARGET_CONFIG",
                    "OSCAR_ROTATION_ARTIFACT",
                    "ASCEND_RT_VISIBLE_DEVICES",
                    "VLLM_CACHE_ROOT",
                    "OSCAR_COMPILE_CACHE_BASE",
                    "OSCAR_COMPILE_CACHE_ROOT",
                    "OSCAR_COMPILE_CACHE_KEY",
                    "OMP_NUM_THREADS",
                )
            }
            try:
                os.environ["OSCAR_ENABLED"] = "0"
                os.environ["XDG_CACHE_HOME"] = str(root / "xdg")
                with patch.dict(
                    sys.modules,
                    {
                        "vllm.engine.arg_utils": arg_utils,
                        "vllm.entrypoints.cli.serve": serve_mod,
                        "vllm_ascend.platform": platform_mod,
                    },
                ), patch.object(loader, "validate_build_artifacts", return_value={"build": "passed"}):
                    plugin.register()
                    parser = argparse.ArgumentParser()
                    parser.add_argument("model_tag", nargs="?")
                    FakeEngineArgs.add_cli_args(parser)
                    args = parser.parse_args([
                        str(model_dir),
                        "--enable-oscar",
                        "--oscar-config",
                        json.dumps({"rotation_dir": str(rot_dir)}),
                    ])
                    FakeServeSubcommand().validate(args)
                    FakeServeSubcommand.cmd(args)

                    self.assertEqual(len(dispatched), 1)
                    self.assertTrue(plugin.hook_status()["enabled"])
                    self.assertEqual(os.environ["OSCAR_ENABLED"], "1")
                    self.assertTrue(args._oscar_effective_config["use_native_token_budget"])
                    self.assertNotIn("max_num_batched_tokens", args._oscar_effective_config)
                    self.assertIn("FakeNPUPlatform.get_attn_backend_cls", plugin.hook_status()["patched"])
            finally:
                plugin.unregister()
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_packaged_ops_staging_and_loader_without_csrc(self):
        fake_setuptools = types.ModuleType("setuptools")
        fake_setuptools.Distribution = type("Distribution", (), {})
        fake_setuptools.setup = lambda **kwargs: None
        fake_cmd = types.ModuleType("setuptools.command")
        fake_build_py = types.ModuleType("setuptools.command.build_py")
        fake_build_py.build_py = type("build_py", (), {})
        fake_develop = types.ModuleType("setuptools.command.develop")
        fake_develop.develop = type("develop", (), {})
        fake_editable = types.ModuleType("setuptools.command.editable_wheel")
        fake_editable.editable_wheel = type("editable_wheel", (), {})

        source = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        ns: dict = {"__file__": str(REPO_ROOT / "setup.py"), "__name__": "_oscar_setup_helper"}
        with patch.dict(
            sys.modules,
            {
                "setuptools": fake_setuptools,
                "setuptools.command": fake_cmd,
                "setuptools.command.build_py": fake_build_py,
                "setuptools.command.develop": fake_develop,
                "setuptools.command.editable_wheel": fake_editable,
            },
        ):
            exec(compile(source, str(REPO_ROOT / "setup.py"), "exec"), ns)
        stage_packaged_ops = ns["stage_packaged_ops"]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_dir = root / "build" / "ascendc"
            _make_fake_build(build_dir)
            stage_dir = root / "site-packages" / "oscar_ascend" / "_ops_artifacts"
            packaged_manifest = stage_packaged_ops(build_dir, stage_dir)

            # Validate staged artifacts succeed after original build_dir is deleted!
            import shutil

            shutil.rmtree(build_dir)
            manifest = loader.validate_build_artifacts(packaged_manifest)
            self.assertTrue(manifest["packaged"])
            self.assertFalse(Path(manifest["extension"]).is_absolute())
            self.assertTrue((stage_dir / manifest["extension"]).is_file())
            self.assertTrue((stage_dir / manifest["kernel_library"]).is_file())

            # Compile cache identity resolves packaged manifest too.
            from tools.compile_cache import _build_identity

            identity = _build_identity(stage_dir.parent, {})
            self.assertEqual(identity["status"], "passed")
            self.assertEqual(identity["signature"], manifest["signature"])
            self.assertEqual(
                identity["artifacts"]["extension"],
                manifest["sha256"][manifest["extension"]],
            )

            # Path traversal in packaged manifest is rejected.
            bad = dict(manifest, extension="../evil.so")
            bad_path = stage_dir / "bad_manifest.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(loader.OperatorUnavailable):
                loader.validate_build_artifacts(bad_path)

            # Tampering with staged .so is rejected.
            (stage_dir / manifest["extension"]).write_bytes(b"corrupted")
            with self.assertRaises(loader.OperatorUnavailable):
                loader.validate_build_artifacts(packaged_manifest)

    def test_soc_normalization_and_cmake_accept_concrete_ascend_socs(self):
        from tools.build_ops import normalize_soc

        self.assertEqual(normalize_soc("Ascend910B1"), "ascend910b1")
        self.assertEqual(normalize_soc("Ascend910B4"), "ascend910b4")
        self.assertEqual(normalize_soc("Ascend910_9391"), "ascend910_9391")
        with self.assertRaises(ValueError):
            normalize_soc("ascend910b")
        with self.assertRaises(ValueError):
            normalize_soc("invalid_gpu")
        cmake_text = (REPO_ROOT / "csrc" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn('NOT SOC_VERSION STREQUAL "ascend910b4"', cmake_text)
        self.assertIn('SOC_VERSION STREQUAL "ascend910b"', cmake_text)

    def test_setup_detect_soc_prefers_live_npu_over_container_soc_version(self):
        fake_setuptools = types.ModuleType("setuptools")
        fake_setuptools.Distribution = type("Distribution", (), {})
        fake_setuptools.setup = lambda **kwargs: None
        fake_cmd = types.ModuleType("setuptools.command")
        fake_build_py = types.ModuleType("setuptools.command.build_py")
        fake_build_py.build_py = type("build_py", (), {})
        fake_develop = types.ModuleType("setuptools.command.develop")
        fake_develop.develop = type("develop", (), {})
        fake_editable = types.ModuleType("setuptools.command.editable_wheel")
        fake_editable.editable_wheel = type("editable_wheel", (), {})
        source = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        ns: dict = {"__file__": str(REPO_ROOT / "setup.py"), "__name__": "_oscar_setup_soc"}
        with patch.dict(
            sys.modules,
            {
                "setuptools": fake_setuptools,
                "setuptools.command": fake_cmd,
                "setuptools.command.build_py": fake_build_py,
                "setuptools.command.develop": fake_develop,
                "setuptools.command.editable_wheel": fake_editable,
            },
        ):
            exec(compile(source, str(REPO_ROOT / "setup.py"), "exec"), ns)
        detect_soc = ns["_detect_soc"]

        # Container-baked SOC_VERSION=ascend910b1 should not override live 910B4 hardware.
        ok_probe = types.SimpleNamespace(returncode=0, stdout="Ascend910B4\n")
        fail_probe = types.SimpleNamespace(returncode=1, stdout="")
        with patch.dict(os.environ, {"SOC_VERSION": "ascend910b1"}, clear=False):
            os.environ.pop("OSCAR_SOC_VERSION", None)
            with patch("subprocess.run", return_value=ok_probe):
                self.assertEqual(detect_soc(), "Ascend910B4")
            with patch("subprocess.run", return_value=fail_probe):
                self.assertEqual(detect_soc(), "ascend910b1")
        # Explicit OSCAR_SOC_VERSION overrides everything.
        with patch.dict(os.environ, {"OSCAR_SOC_VERSION": "ascend910b2", "SOC_VERSION": "ascend910b1"}, clear=False):
            with patch("subprocess.run", return_value=ok_probe):
                self.assertEqual(detect_soc(), "ascend910b2")

    def test_current_fia_mode_defaults_to_c_and_accepts_override(self):
        with tempfile.TemporaryDirectory() as td:
            model_dir = _make_fake_model(Path(td) / "Qwen3.8-27B")
            args = _make_serve_args(model_dir, enable_oscar=True)
            cfg_default = cli_bootstrap.synthesize_oscar_config(
                args, cli_bootstrap.parse_oscar_config(None), env={}, kv_offload=None, require_model=True
            )
            self.assertEqual(cfg_default["current_fia_mode"], "c")
            cfg_v1 = cli_bootstrap.synthesize_oscar_config(
                args, cli_bootstrap.parse_oscar_config('{"current_fia_mode":"v1"}'), env={}, kv_offload=None, require_model=True
            )
            self.assertEqual(cfg_v1["current_fia_mode"], "v1")
            with self.assertRaises(ValueError):
                cli_bootstrap.parse_oscar_config('{"current_fia_mode":"invalid"}')


if __name__ == "__main__":
    unittest.main()
