"""Archive #27/#77/#94/#125/#148/#182/#183: explicit deploy configuration and fail-closed gates."""
import json
from pathlib import Path
import subprocess

import pytest

from tools import deploy, install_serve, memcache_config, observe_serve


@pytest.mark.parametrize("capacity", [1, 2, 4, 8])
def test_memcache_can_size_pool_for_local_tp(tmp_path, capacity):
    options = dict(meta="tcp://meta.example:5000", config_store="tcp://config.example:6000", dram_gib=8)
    with pytest.raises(ValueError, match="world_size"):
        memcache_config.generate(tmp_path / "config", world_size=0, **options)
    result = memcache_config.generate(tmp_path / "config", world_size=capacity, **options)
    assert result["maximum_local_services"] == capacity
    assert result["tp4_dram_gib"] == (32 if capacity >= 4 else None)
    assert f"ock.mmc.local_service.world_size = {capacity}\n" in Path(result["local_config"]).read_text()


def test_memcache_generation_uses_supplied_addresses_and_per_rank_capacity(tmp_path):
    result = memcache_config.generate(tmp_path / "config with spaces", meta="tcp://meta.example:5000",
        config_store="tcp://config.example:6000", dram_gib=8, world_size=16,
        local_ip="192.0.2.5", interface="eth0")
    assert result["tp4_dram_gib"] == 32 and result["service_started"] is False
    local = Path(result["local_config"]).read_text()
    assert "ock.mmc.local_service.dram.size = 8GB" in local
    assert "ock.mmc.local_service.protocol = device_rdma" in local
    assert "tcp://config.example:6000" in local
    assert "tcp://meta.example:5000" in Path(result["meta_config"]).read_text()
    sourced = subprocess.run(["bash", "-c", 'source "$1"; printf "%s" "$MMC_LOCAL_CONFIG_PATH"',
        "test", result["environment"]], check=True, text=True, capture_output=True)
    assert sourced.stdout == result["local_config"]
    with pytest.raises(FileExistsError):
        memcache_config.generate(Path(result["environment"]).parent,
            meta="tcp://meta.example:5000", config_store="tcp://config.example:6000", dram_gib=8, world_size=16)


@pytest.mark.parametrize("address", ["http://example:1", "tcp://example", "tcp://example:65536",
    "tcp://user:password@example:10", "tcp://example:10/path", "tcp://example:10\nother = bad"])
def test_invalid_memcache_endpoints_do_not_create_configuration(tmp_path, address):
    with pytest.raises(ValueError):
        memcache_config.generate(tmp_path / "unused", meta=address,
                                config_store="tcp://example:6000", dram_gib=8, world_size=4)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_install_dependencies_follow_effective_override(tmp_path, capsys, monkeypatch, enabled):
    monkeypatch.setenv("OSCAR_OFFLOAD_SDK_SOURCE", "pip")
    config = json.loads((deploy.ROOT / "configs/target.json").read_text())
    config["kv_offload"]["enabled"] = not enabled
    path = tmp_path / "target.json"
    path.write_text(json.dumps(config))
    assert install_serve.main(["--config", str(path), "--plan", "--variant", "candidate",
        "--kv-offload" if enabled else "--no-kv-offload", "--log-dir", str(tmp_path / "unused")]) == 0
    plan = json.loads(capsys.readouterr().out)
    install = dict(plan["stages"])["build-dependencies"]
    for dependency in ("memfabric-hybrid", "memcache-hybrid", "pyzmq"):
        assert (dependency in install) is enabled
    assert ("--kv-transfer-config" in plan["vllm_argv"]) is enabled
    assert not (tmp_path / "unused").exists()


def test_disabled_probe_plan_keeps_existing_correctness_stages(tmp_path):
    plan = deploy._bf16_plan(tmp_path / "not-created.json", tmp_path, {"kv_offload": {"enabled": False}})
    assert [name for name, _ in plan] == ["bf16-correctness-gates", "service-probe"]


def test_sourced_sdk_launch_preserves_full_service_argv(tmp_path, monkeypatch, capsys):
    # User's installed SDKs must not be replaced; this selection must not
    # change token budget, prefix cache, RoPE, MTP, graph, placement or port.
    plans = []
    for source in ("pip", "installed"):
        monkeypatch.setenv("OSCAR_OFFLOAD_SDK_SOURCE", source)
        assert install_serve.main(["--plan", "--variant", "candidate", "--kv-offload",
                                   "--log-dir", str(tmp_path / "unused")]) == 0
        plans.append(json.loads(capsys.readouterr().out))
    assert plans[0]["vllm_argv"] == plans[1]["vllm_argv"]
    argv = plans[1]["vllm_argv"]
    transfer = json.loads(argv[argv.index("--kv-transfer-config") + 1])
    assert transfer["kv_connector_extra_config"]["load_async"] is True
    for index, source in enumerate(("pip", "installed")):
        command = dict(plans[index]["stages"])["build-dependencies"]
        assert "pyzmq" in command
        for sdk in ("memfabric-hybrid", "memcache-hybrid"):
            assert (sdk in command) is (source == "pip")
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("entry", [install_serve.main, observe_serve.main], ids=["direct", "observe"])
@pytest.mark.parametrize("prefix", [False, True], ids=["no-prefix-cache", "prefix-cache"])
def test_async_default_and_explicit_sync_change_only_transfer_mode(tmp_path, capsys, entry, prefix):
    # Previously generated targets lack this field. Both entrypoints must
    # still activate async loads, while an explicit false remains usable.
    config = json.loads((deploy.ROOT / "configs/target.json").read_text())
    assert config["kv_offload"]["load_async"] is True
    config["kv_offload"].pop("load_async")
    path = tmp_path / "target.json"
    options = ["--config", str(path), "--variant", "candidate", "--plan",
               "--log-dir", str(tmp_path / "unused")]
    if entry is install_serve.main:
        options.append("--kv-offload")
    options.append("--enable-prefix-caching" if prefix else "--no-enable-prefix-caching")
    results = []
    for expected in (True, False):
        if not expected:
            config["kv_offload"]["load_async"] = False
        original = json.dumps(config)
        path.write_text(original)
        assert entry(options) == 0
        report = json.loads(capsys.readouterr().out)
        argv = report["vllm_argv"]
        index = argv.index("--kv-transfer-config")
        transfer = json.loads(argv[index + 1])
        assert transfer["kv_connector_extra_config"].pop("load_async") is expected
        assert ("--enable-prefix-caching" in argv) is prefix
        results.append((argv[:index] + argv[index + 2:], transfer,
                        report.get("target_devices", report.get("devices"))))
        assert path.read_text() == original
    assert results[0] == results[1]
    assert not (tmp_path / "unused").exists()


def test_offload_sdk_selection_rejects_unknown_source():
    from tools.offload_dependencies import offload_install_dependencies
    with pytest.raises(ValueError, match="OSCAR_OFFLOAD_SDK_SOURCE"):
        offload_install_dependencies({"kv_offload": {"enabled": True}},
                                     {"OSCAR_OFFLOAD_SDK_SOURCE": "typo"})
    assert offload_install_dependencies({"kv_offload": {"enabled": False}},
                                        {"OSCAR_OFFLOAD_SDK_SOURCE": "installed"}) == []


@pytest.mark.parametrize("found", [False, True])
def test_automatically_respects_sourced_memcache_sdk(monkeypatch, found):
    from tools import offload_dependencies
    monkeypatch.setattr(offload_dependencies, "find_spec", lambda name: object() if found else None)
    requirements = offload_dependencies.offload_install_dependencies({"kv_offload": {"enabled": True}}, {})
    assert requirements == (["pyzmq"] if found else ["memfabric-hybrid", "memcache-hybrid", "pyzmq"])


def test_offload_keeps_both_device_masks_equal_for_explicit_placement():
    from tools.target_cli import target_env
    for devices in ([0, 1, 2, 3], [4, 5, 6, 7]):
        env = target_env({"devices": devices, "kv_offload": {"enabled": True}},
                         {"CUDA_VISIBLE_DEVICES": "stale"})
        assert env["CUDA_VISIBLE_DEVICES"] == env["ASCEND_RT_VISIBLE_DEVICES"] == ",".join(map(str, devices))


def test_native_and_baseline_ignore_candidate_offload(capsys):
    from tools import target_cli
    assert target_cli.main(["--native", "--print-command"]) == 0
    assert "--kv-transfer-config" not in capsys.readouterr().out
    for name in ("baseline", "native"):
        assert observe_serve.main(["--variant", name, "--plan"]) == 0
        assert "--kv-transfer-config" not in json.loads(capsys.readouterr().out)["vllm_argv"]


def test_native_service_reports_actual_transfer_selection(monkeypatch, tmp_path):
    from tools import service_probe
    cfg = deploy.ROOT / "configs/target.json"
    config = json.loads(cfg.read_text())
    lifecycle = {}
    def fail_launch(*args, **kwargs):
        raise OSError("injected before native startup")
    monkeypatch.setattr(service_probe, "_assert_port_free", lambda *args: None)
    monkeypatch.setattr(service_probe.subprocess, "Popen", fail_launch)
    with pytest.raises(OSError, match="injected before native startup"):
        with service_probe.managed_server(config, cfg, log_dir=tmp_path, native=True, lifecycle=lifecycle):
            pytest.fail("injected native launch must exit before serving")
    assert "--kv-transfer-config" not in lifecycle["target_argv"]
    assert "--native" in lifecycle["command"]
    assert config["kv_offload"]["enabled"] is True


@pytest.mark.parametrize("tool", ["profile_serve", "profile_kernel_breakdown"])
def test_specialized_profiler_launches_with_local_kv(tool, monkeypatch, tmp_path, capsys):
    from importlib import import_module
    from tools.target_cli import serve_argv
    entry = import_module(f"tools.{tool}")
    if tool == "profile_kernel_breakdown":
        monkeypatch.setattr(entry, "installed_profiler_fields", set)
    assert entry.main(["--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    if tool == "profile_serve":
        assert "--kv-transfer-config" not in plan["vllm_argv"]
        assert "memcache-hybrid" not in dict(plan["stages"])["build-dependencies"]
    else:
        assert plan["kv_offload"]["enabled"] is False
    with pytest.raises(SystemExit):
        entry.main(["--plan", "--kv-offload"])
    seen = []
    def capture_install(argv, **_kwargs):
        effective = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
        seen.append(serve_argv(effective))
        return 0
    monkeypatch.setattr(install_serve, "main", capture_install)
    assert entry.main(["--log-dir", str(tmp_path / "run")]) == 0
    assert len(seen) == 1 and "--kv-transfer-config" not in seen[0]
    assert "--enable-prefix-caching" in seen[0]


def test_managed_profiler_rejects_transfer_before_engine_import(monkeypatch):
    from tools import target_cli
    path = deploy.ROOT / "configs/target.json"
    config = json.loads(path.read_text())
    monkeypatch.setenv("OSCAR_PROFILE_CONTROL", "explicit-controller")
    with pytest.raises(ValueError, match="requires --no-kv-offload"):
        target_cli._run_service(config, path, target_cli.serve_argv(config), native=False)


@pytest.mark.parametrize("enabled", [False, True])
def test_probe_entry_installs_sdk_before_device_gates(tmp_path, monkeypatch, enabled):
    calls = []
    class Installed(Exception):
        pass
    def phase(name, command, **kwargs):
        calls.append((name, command))
        if name == "install-plugin":
            raise Installed
    monkeypatch.setattr(observe_serve, "_phase", phase)
    with pytest.raises(Installed):
        observe_serve._preflight(tmp_path / "unused.json", {"kv_offload": {"enabled": enabled}},
                                 {"OSCAR_OFFLOAD_SDK_SOURCE": "pip"}, tmp_path, {}, "candidate")
    for dependency in ("memfabric-hybrid", "memcache-hybrid", "pyzmq"):
        assert (dependency in calls[0][1]) is enabled
    assert [name for name, _ in calls] == ["install-dependencies", "install-plugin"]
