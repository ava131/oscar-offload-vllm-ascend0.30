# 档案 #75/#94/#95/#116/#117/#120/#125：相位输出实时到终端、完整日志落盘、保留真实退出码；本入口按用户要求只编译安装并直接启动，不含任何测试或probe。
# #148/#150：安装最新产物不等于启用优化；显式candidate将同一有效配置传给所有相位和服务。
"""Install, compile and prepare rotations, then exec the formal service; no tests, no probes."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from .deploy import plan as deploy_plan
from .phase import atomic_json, run_phase, terminal_line
from .target_cli import target_env, serve_argv, diagnose_guard_enabled
from .serving_variants import add_attention_options, variant_config, variant_features, runtime_feature_summary
from .model_config import add_model_arguments, apply_model_options

ROOT = Path(__file__).resolve().parents[1]

# The probe-free prefix of the deploy plan. probe-ops, native-synthetic and
# service-probe belong to scripts/install_probe_serve.sh only.
BUILD_PHASES = ("build-dependencies", "install-plugin", "build-ops", "prepare-rotations")


def main(argv=None, *, serve=None, native=False) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/target.json")
    parser.add_argument("--plan", action="store_true", help="print commands without installing or touching an NPU")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--variant", choices=("baseline", "candidate"), default="candidate",
                        help="default candidate enables current BF16 alignment; explicit baseline selects the historical FP32 route")
    parser.add_argument("--rear-cards", action="store_true",
                        help="use physical Ascend devices 4,5,6,7 and port 7878 for this launch only")
    parser.add_argument("--native-token-budget", action="store_true",
                        help="omit the stable branch explicit budget for this launch only")
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=None,
                        help="pass the native prefix-cache switch; disabled by default on aisbench-stable")
    parser.add_argument("--diagnose-trap", action="store_true",
                        help="attribute guard site/family/code with host sync and eager service; timings are invalid for performance")
    parser.add_argument("--build-jobs", default="auto")
    parser.add_argument("--rotation-workers", default="auto")
    add_model_arguments(parser)
    add_attention_options(parser)
    args = parser.parse_args(argv)
    from .startup_threads import resolve_workers, serving_env
    build_jobs = resolve_workers(args.build_jobs)
    rotation_workers = resolve_workers(args.rotation_workers)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    log_dir = (args.log_dir or ROOT / "logs" / stamp).resolve()
    status = {"status": "running", "phases": [], "probes": "none"}
    if not args.plan:
        atomic_json(log_dir / "status.json", status)
        print(f"[oscar] install → build → rotations → serve (no tests, no probes); logs={log_dir}", flush=True)
    try:
        config = json.loads(args.config.read_text())
        original_config = dict(config)
        config = apply_model_options(config, args, require_model=not args.plan)
        if args.enable_prefix_caching is not None:
            config["enable_prefix_caching"] = args.enable_prefix_caching
        if args.native_token_budget:
            config["use_native_token_budget"] = True
        if args.diagnose_trap:
            config["diagnose_guard"] = True
        config = variant_config(config, "native" if native else args.variant, attention_opts=args.attention_opts)
        if args.rear_cards:
            # Explicit user-selected placement, never inherited from a prior
            # task's environment. Validate the supplied device config first.
            target_env(config, base={})
            config.update(devices=[4, 5, 6, 7], port=7878,
                          device_policy="Explicit install_serve --rear-cards: physical NPU 4-7, port 7878")
    except (OSError, ValueError) as exc:
        if not args.plan:
            (log_dir / "config.log").write_text(f"FAILED phase=config: {exc}\n")
            status.update(status="failed", failed_phase="config", error=str(exc))
            atomic_json(log_dir / "status.json", status)
        raise
    enabled = config.get("experimental_history_reuse", False)
    variant = "native" if native else "candidate" if enabled else "baseline"
    # #128/#151/#155: explicit config flags can normalize scheduler/capacity
    # even without --variant. The command must read the same config we report.
    write_effective = (args.variant is not None or args.rear_cards or
                       args.native_token_budget or config != original_config)
    effective_path = (log_dir / "effective-target.json" if write_effective
                      else args.config.resolve())
    stages = []
    for name, command in deploy_plan(args.config, log_dir):
        if name not in BUILD_PHASES:
            continue
        # Plan mode remains read-only: derive commands from the original
        # config and bind config-taking phases to the future effective file.
        if "--config" in command:
            command[command.index("--config") + 1] = str(effective_path)
        if name == "build-ops":
            command += ["--jobs", str(build_jobs)]
        if name == "prepare-rotations":
            command[3:3] = ["--workers", str(rotation_workers)]
        stages.append((name, command))
    if [name for name, _ in stages] != list(BUILD_PHASES):
        raise RuntimeError(f"deploy plan no longer provides the expected build phases {BUILD_PHASES}; refusing to improvise")
    if native:
        stages = [(name, command) for name, command in stages if name == "install-plugin"]
    serve_command = [sys.executable, "-m", "tools.target_cli", "--config", str(effective_path)] + (["--native"] if native else [])
    status.update(variant=variant, original_config=str(args.config.resolve()),
                  effective_config=str(effective_path),
                  placement="rear" if args.rear_cards else "configured",
                  target_devices=config["devices"], port=config["port"],
                  model_resolution=config["model_resolution"],
                  optimizations=variant_features(config))
    if diagnose_guard_enabled(config):
        status.update(measurement="guard_diagnostic", performance_acceptance="invalid_diagnostic")
    if args.plan:
        print(json.dumps({"stages": stages, "serve": serve_command, "probes": "none",
                          "vllm_argv": serve_argv(config),
                          "variant": variant, "optimizations": status["optimizations"],
                          "runtime_selection": runtime_feature_summary(config, variant),
                          "target_devices": config["devices"], "port": config["port"],
                          "model_resolution": config["model_resolution"],
                          "diagnose_trap": diagnose_guard_enabled(config),
                          "placement": status["placement"]}, indent=2))
        return 0
    try:
        env = serving_env(target_env(config))
    except (ValueError, KeyError) as exc:
        (log_dir / "config.log").write_text(f"FAILED phase=config: {exc}\n")
        status.update(status="failed", failed_phase="config", error=str(exc))
        atomic_json(log_dir / "status.json", status)
        raise
    if write_effective:
        atomic_json(effective_path, config)
    env["OSCAR_TARGET_CONFIG"] = str(effective_path)
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("OSCAR_ATTENTION_RUN_DIR", None)
    env.pop("OSCAR_ATTENTION_RUN_ID", None)
    env["OSCAR_SERVING_STATS_DIR"] = str(log_dir / "statistics")
    print("[oscar] MTP_CONFIG " + json.dumps(config["speculative_config"], sort_keys=True), flush=True)
    print(f"[oscar] statistics_dir={env['OSCAR_SERVING_STATS_DIR']}", flush=True)
    print(f"[oscar] SERVE_MODE variant={variant} C4={'on' if enabled else 'off'} "
          f"Q1={'on' if enabled else 'off'} FAST_UNPACK={'on' if config.get('experimental_fast_unpack', False) else 'off'} "
          f"STRIPED={'on' if config.get('experimental_striped_cache', False) else 'off'} "
          f"placement={status['placement']} config={effective_path}", flush=True)
    print(f"[oscar] devices={env.get('ASCEND_RT_VISIBLE_DEVICES', 'diagnostic')} port={config['port']}", flush=True)
    print("[oscar] MODEL_SELECTION " + json.dumps(config["model_resolution"],
          sort_keys=True, separators=(",", ":")), flush=True)
    print("[oscar] PERF_RUNTIME_CONFIG "+json.dumps(runtime_feature_summary(config,variant),
          sort_keys=True,separators=(",",":")),flush=True)
    rc = 0
    try:
        for name, command in stages:
            if native and name in ("build-ops", "prepare-rotations"):
                continue
            result = run_phase(name, command, cwd=ROOT, log_dir=log_dir,
                               timeout=config["phase_timeout_seconds"], env=env,
                               grace=config["shutdown_timeout_seconds"], heartbeat=60)
            status["phases"].append(asdict(result))
            atomic_json(log_dir / "status.json", status)
            if result.returncode:
                status.update(status="failed", failed_phase=name)
                rc = result.returncode
                break
        if rc == 0:
            status["status"] = "build_passed"
    finally:
        atomic_json(log_dir / "status.json", status)
    if rc != 0:
        terminal_line(f"[oscar] build phase failed rc={rc}; formal serve prohibited; logs={log_dir}", stderr=True)
        return rc
    status["status"] = "serving"
    atomic_json(log_dir / "status.json", status)
    if variant == "candidate":
        from oscar_ascend.attention_receipt import prepare_run
        prepare_run(log_dir, env, config)
    terminal_line("[oscar] build complete; starting formal service in the foreground (no probes)")
    if serve is not None:
        try:
            rc = serve(config, effective_path, env, log_dir)
            status.update(status="stopped" if rc == 0 else "failed", service_returncode=rc)
            return rc
        except BaseException as error:
            status.update(status="failed", error=str(error))
            raise
        finally:
            atomic_json(log_dir / "status.json", status)
    result = run_phase("serve", serve_command, cwd=ROOT, log_dir=log_dir,
                       timeout=float("inf"), env=env,
                       grace=config["shutdown_timeout_seconds"], heartbeat=60)
    status.update(status="stopped" if result.returncode == 0 else "failed",
                  service_returncode=result.returncode)
    atomic_json(log_dir / "status.json", status)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
