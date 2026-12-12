"""Host coverage for the installed vllm serve plugin's single-node DP path."""
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys

import pytest

from oscar_ascend import cli_bootstrap as cli
from oscar_ascend.integration.runtime_api import OscarReadinessError
from oscar_ascend.ops import loader
from oscar_ascend.rotations import checkpoint_identity
from oscar_ascend.runtime import AscendRuntimeProvider
from test_serve_plugin_cli import _make_fake_model, _make_serve_args, _write_complete_rotation


@pytest.mark.parametrize("dp", [1, 2, 4, 8])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("offload", [False, True])
def test_plugin_bootstrap_preserves_native_parallel_and_mtp_args(tmp_path, dp, tp, offload):
    model = _make_fake_model(tmp_path)
    rotations = tmp_path / "rotations"
    _write_complete_rotation(rotations, checkpoint_identity(model)[2])
    args = _make_serve_args(
        model, enable_oscar=True, tensor_parallel_size=tp, data_parallel_size=dp,
        oscar_config={"rotation_dir": str(rotations)},
        kv_transfer_config={"kv_connector": cli.OSCAR_CONNECTOR, "kv_role": "kv_both"} if offload else None,
    )
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    config = cli.bootstrap_from_cli_args(
        args, env=env, activate_hooks=False, validate_ops=False,
        prepare_runner=lambda *a, **kw: pytest.fail("unexpected calibration"),
    )
    # The CLI and AsyncEngineArgs can both call bootstrap on the same namespace.
    assert cli.bootstrap_from_cli_args(args, env=env) is config
    assert (args.data_parallel_size, args.tensor_parallel_size) == (dp, tp)
    session = json.loads(Path(env["OSCAR_TARGET_CONFIG"]).read_text())
    assert (session["data_parallel_size"], session["tensor_parallel_size"]) == (dp, tp)
    assert session["devices"] == list(range(dp * tp))
    assert session["speculative_config"] == args.speculative_config
    assert session["speculative_config"]["num_speculative_tokens"] == 3
    assert session.get("kv_offload", {}).get("enabled", False) is offload
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == ",".join(map(str, range(dp * tp)))
    if offload:
        assert env["CUDA_VISIBLE_DEVICES"] == env["ASCEND_RT_VISIBLE_DEVICES"]


@pytest.mark.parametrize("mask,ids,expected", [
    (None, [4, 5, 6, 7], [4, 5, 6, 7]),
    ("6,7,4,5,2,3,0,1", [5, 4, 1, 0], [3, 2, 7, 6]),
    ("7,6,5,4,3,2,1,0", None, [7, 6, 5, 4, 3, 2, 1, 0]),
])
def test_native_device_selection_applied_once_to_calibration_and_workers(
        tmp_path, monkeypatch, mask, ids, expected):
    model = _make_fake_model(tmp_path)
    args = _make_serve_args(model, enable_oscar=True, tensor_parallel_size=2, data_parallel_size=2,
                            device_ids=ids)
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    if mask is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = mask
    seen = []

    def prepare(cmd, *, env):
        seen.append(env["ASCEND_RT_VISIBLE_DEVICES"])
        out = Path(cmd[cmd.index("--output") + 1])
        _write_complete_rotation(out.parent, checkpoint_identity(model)[2], name=out.name)

    config = cli.bootstrap_from_cli_args(args, env=env, prepare_runner=prepare,
                                         activate_hooks=False, validate_ops=False)
    assert seen == [",".join(map(str, expected))]
    assert config["devices"] == expected
    assert env.get("ASCEND_RT_VISIBLE_DEVICES") == mask
    assert args.device_ids == ids
    if mask is None:
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", mask)
    provider = AscendRuntimeProvider(config)

    # Stop at the device boundary, after the worker validates its own mask.
    def stop():
        raise loader.OperatorUnavailable("device boundary")

    monkeypatch.setattr(loader, "require_production_ops", stop)
    with pytest.raises(loader.OperatorUnavailable, match="device boundary"):
        provider.assert_ready()
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    with pytest.raises(OscarReadinessError, match="device selection|visible NPU"):
        provider.assert_ready()


@pytest.mark.parametrize("dp,tp,visible,ids", [
    (2, 4, "0,1,2,3", None), (4, 2, "", [0, 1, 2, 3]), (8, 1, "0,1,2,3,4,5,6,6", None),
    (2, 1, "4,5", [0, 2]), (2, 1, "", [0, 0]), (2, 1, "", [-1, 0]),
    (0, 1, "", None), (1, -1, "", None), (True, 1, "", None),
])
def test_plugin_rejects_invalid_local_placement(dp, tp, visible, ids):
    with pytest.raises(ValueError):
        cli.resolve_visible_devices(tp, dp, {"ASCEND_RT_VISIBLE_DEVICES": visible}, ids)


def test_installed_v030_serve_dispatch(tmp_path):
    """Run outside the checkout with the installed entry point and real parser."""
    try:
        version("oscar-ascend-external")
        if version("vllm").split("+")[0] != "0.30.0":
            pytest.skip("requires vLLM 0.30")
    except PackageNotFoundError:
        pytest.skip("requires both installed packages")
    model = _make_fake_model(tmp_path)
    _write_complete_rotation(tmp_path / "rotations", checkpoint_identity(model)[2])
    # Replace the AscendC build gate and actual server startup only. Leave
    # plugin discovery, dispatch, session creation and engine args intact.
    script = """
import json, os
from pathlib import Path
from unittest.mock import patch
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.cli import serve
from vllm.utils.argparse_utils import FlexibleArgumentParser
from oscar_ascend.ops import loader

cmd = serve.ServeSubcommand()
parser = FlexibleArgumentParser()
cmd.subparser_init(parser.add_subparsers())
spec = dict(method="qwen3_5_mtp", num_speculative_tokens=3, enforce_eager=True)
calls = []

def check(args):
    engine = AsyncEngineArgs.from_cli_args(args)
    cfg = json.loads(Path(os.environ["OSCAR_TARGET_CONFIG"]).read_text())
    assert engine.data_parallel_size == cfg["data_parallel_size"] == dp
    assert engine.tensor_parallel_size == cfg["tensor_parallel_size"] == tp
    assert engine.speculative_config == cfg["speculative_config"] == spec
    assert cfg["devices"] == list(range(7, -1, -1))
    assert cfg["kv_offload"]["enabled"] and engine.kv_transfer_config.kv_role == "kv_both"
    calls.append(dp)

async def single(args):
    check(args)

with patch.object(loader, "validate_build_artifacts", return_value=None), \\
     patch.object(serve, "run_server", single), patch.object(serve, "run_multi_api_server", check):
    for dp in (1, 2, 4, 8):
        tp = 8 // dp
        args = parser.parse_args(["serve", "Qwen3.8-27B", "--enable-oscar",
            "-dp", str(dp), "-tp", str(tp), "--device-ids", "7,6,5,4,3,2,1,0",
            "--oscar-config", json.dumps({"rotation_dir": "rotations"}),
            "--speculative-config", json.dumps(spec),
            "--kv-transfer-config", json.dumps({"kv_connector":"OscarAscendStoreConnector","kv_role":"kv_both"})])
        cmd.validate(args)
        cmd.cmd(args)
assert calls == [1, 2, 4, 8]
"""
    env = {**os.environ, "VLLM_PLUGINS": "oscar_ascend", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
           "VLLM_TARGET_DEVICE": "cpu", "VLLM_CACHE_ROOT": str(tmp_path / "cache"),
           "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "HF_HUB_OFFLINE": "1"}
    env.pop("PYTHONPATH", None)
    env.pop("OSCAR_ENABLED", None)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True, timeout=120)
