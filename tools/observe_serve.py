# 档案 #70-73/#94/#95/#125/#133/#140-145/#148/#155：只伴随用户外部负载采证；
# 不发送推理请求、不启HTTP profiler、不把同步诊断或四rank和冒充速度。
"""One-command signed service and passive AISBench phase observation."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import traceback

from .deploy import _temporary_process_context
from .npu_resources import DEFAULT_RELEASE_TOLERANCE, read_npu_resources, wait_for_release
from .phase import atomic_json, live_log, run_phase, terminal_line
from .service_probe import managed_server
from .target_cli import target_env, serve_argv, diagnose_guard_enabled
from .serving_variants import add_offload_option, select_offload, add_attention_options, variant_config, variant_features, runtime_feature_summary
from .model_config import add_model_arguments, apply_model_options

ROOT = Path(__file__).resolve().parents[1]
FE0_KERNEL_SHA256 = {
    "attention_cv.cpp": "febd753f3bc1bb67639e3ab24cf7f4742608eaada3e835e52d04b92b235c0ec4",
    "attention_tasks.cpp": "1e6c7c4e4d5f71d8c8679573bcc3c4d523361f93ae4e16b2fa3606acb7bc3952",
    "store_int2.cpp": "5a6fa9619e399bb80bc0455c4426396d98510326bb899900b4b96c65d2b58506",
    "rotate_clip_store.cpp": "e18bfc08673b3f5a49d24029c9ad34797e0d5b9114e79639ac01310658982748",
    "merge_lse.cpp": "8b32602f0efa94e5e1ec23ec03471e17b53c94fb4b45b867aca7e4f1c9af1723",
    "status_guard.cpp": "01cbbcfdf99d41daf0ac1372e2ebaa8549380d543bc7c29b426814c96eb593ab",
    "oscar_common.h": "20574a83f919df5bd6450cd581d1dba5a5a6f169768e7e237ba62f51b7499964",
}
_DEBUG_ENV = ("OSCAR_DEBUG_SYNC", "OSCAR_TIMING", "OSCAR_PROFILER",
              "OSCAR_DEVICE_TIMING_CONTROL", "OSCAR_PROFILE_DIR")


def _terminal(line: str, *, error: bool = False) -> None:
    # redirect_stdout is active while supervising the service. These few
    # evidence lines still go to the foreground terminal, not a filtered log.
    descriptor = 2 if error else 1
    data = memoryview((line + "\n").encode(errors="replace"))
    while data:
        count = os.write(descriptor, data)
        if count <= 0:
            raise OSError("foreground write returned no bytes")
        data = data[count:]


def _source_identity(variant: str, config: dict) -> dict:
    actual = {name: hashlib.sha256((ROOT / "csrc/kernels" / name).read_bytes()).hexdigest()
              for name in FE0_KERNEL_SHA256}
    flag = config.get("experimental_history_reuse", False)
    fast = config.get("experimental_fast_unpack", False)
    mixed = config.get("experimental_mixed_cv", False)
    striped = config.get("experimental_striped_cache", False)
    if type(flag) is not bool:
        raise ValueError("experimental_history_reuse must be an explicit boolean")
    if type(fast) is not bool or (fast and not flag):
        raise ValueError("experimental_fast_unpack requires explicit candidate history configuration")
    if type(mixed) is not bool or (mixed and not fast):
        raise ValueError("experimental_mixed_cv requires explicit fast candidate configuration")
    if type(striped) is not bool or (striped and not mixed):
        raise ValueError("experimental_striped_cache requires explicit mixed candidate configuration")
    if variant in {"baseline", "candidate"} and actual != FE0_KERNEL_SHA256:
        raise RuntimeError("OSCAR observation requires byte-identical fe0 production kernels")
    if variant == "baseline" and flag:
        raise RuntimeError("baseline requires experimental_history_reuse=false")
    elif variant == "candidate" and not flag:
        raise RuntimeError("candidate requires experimental_history_reuse=true")
    cluster = ROOT / "csrc/kernels/attention_cv_cluster.cpp"
    q1 = ROOT / "csrc/kernels/attention_cv_q1.cpp"
    if variant == "candidate" and (not cluster.is_file() or not q1.is_file()):
        raise RuntimeError("candidate AscendC source is missing")
    fast_sources = {}
    if fast:
        for name in ("attention_cv_fast.cpp", "attention_cv_fast_q1.cpp",
                     "attention_cv_fast_cluster4.cpp", "attention_fast_unpack.h"):
            fast_sources[name] = hashlib.sha256((ROOT / "csrc/kernels" / name).read_bytes()).hexdigest()
    if mixed:
        for name in ("attention_cv_fast_balanced.cpp", "attention_cv_fast_cluster16.cpp"):
            fast_sources[name] = hashlib.sha256((ROOT / "csrc/kernels" / name).read_bytes()).hexdigest()
    striped_sources = {}
    if striped:
        for name in ("attention_striped_unpack.h", "attention_striped_unpack_simd.h",
                     "attention_cv_striped_decode.cpp", "attention_cv_striped_decode_simd.cpp",
                     "attention_cv_striped.cpp", "attention_cv_striped_balanced.cpp",
                     "attention_cv_striped_cluster4.cpp", "attention_cv_striped_cluster16.cpp",
                     "rotate_clip_store_striped.cpp"):
            striped_sources[name] = hashlib.sha256((ROOT / "csrc/kernels" / name).read_bytes()).hexdigest()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                              capture_output=True, check=True).stdout.strip()
    return {"variant": variant, "fe0_production_kernels_match": actual == FE0_KERNEL_SHA256,
            "kernel_sha256": actual, "experimental_history_reuse": flag,
            "experimental_fast_unpack": fast, "experimental_mixed_cv": mixed,
            "experimental_striped_cache": striped,
            "attention_compute_contract":"oscar_bf16_attention_v4" if config.get("experimental_official_math",False) else "oscar_bf16_attention_v3" if config.get("experimental_aligned_math",False) else "oscar_bf16_attention_v2" if config.get("experimental_bf16_attention",False) else "legacy_fp32",
            "cache_format": "striped_rotated_fp32_v3" if config.get("experimental_official_math",False) else "striped_fp32_v2" if config.get("experimental_aligned_math",False) else "striped_v1" if striped else "canonical_v1",
            "striped_source_sha256": striped_sources,
            "fast_source_sha256": fast_sources,
            "candidate_kernel_sha256": hashlib.sha256(cluster.read_bytes()).hexdigest()
                if variant == "candidate" else None,
            "candidate_q1_kernel_sha256": hashlib.sha256(q1.read_bytes()).hexdigest()
                if variant == "candidate" else None,
            "checkout_revision": revision,
            "reference_commit": "fe0e925e7ef78bfb64217a300031502fc4a7b7bc"}


def _step_summary(trace_dir: Path, output: Path, variant: str) -> dict:
    latest: dict[str, dict] = {}
    paths = sorted(trace_dir.glob("passive-step-*.jsonl"))
    for path in paths:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("t") == "oscar-passive-step" and isinstance(record.get("step_id"), str):
                latest[record["step_id"]] = record
    grouped: dict[str, dict[str, list[dict]]] = {}
    for record in latest.values():
        rank = str(record.get("rank"))
        bucket = record.get("bucket", "unknown")
        grouped.setdefault(rank, {}).setdefault(bucket, []).append(record)
    buckets = {}
    for rank, by_bucket in grouped.items():
        buckets[rank] = {}
        for bucket, rows in by_bucket.items():
            measured = [row for row in rows if row.get("status") == "measured"]
            graph_opaque = [row for row in rows
                if row.get("missing_reason") == "graph_replay_has_no_python_oscar_phase_breakdown"
                and type(row.get("step_device_ms")) in (int, float)
                and isinstance(row.get("scopes"), list)]
            timed = measured + graph_opaque
            def p50(field, source=measured):
                values = [row[field] for row in source if type(row.get(field)) in (int, float)]
                return statistics.median(values) if values else None
            scopes = {}
            for name in ("target_forward", "draft_forward", "draft_proposal",
                         "native_attention",
                         "graph_replay", "fia", "phase1_stores"):
                values = [scope["duration_ms"] for row in timed for scope in row.get("scopes", ())
                          if scope.get("phase") == name]
                scopes[name] = {"count": len(values), "p50_ms": statistics.median(values) if values else None}
            partial = {}
            for name in ("target_forward", "draft_proposal"):
                envelopes = [item for row in rows for item in row.get("partial_envelopes", ())
                             if item.get("phase") == name and item.get("residual_ms") is not None]
                partial[name] = {"count": len(envelopes),
                    "duration_p50_ms": statistics.median(item["duration_ms"] for item in envelopes)
                        if envelopes else None,
                    "attention_union_p50_ms": statistics.median(
                        item["attention_union_ms"] for item in envelopes)
                        if envelopes else None,
                    "residual_p50_ms": statistics.median(item["residual_ms"] for item in envelopes)
                        if envelopes else None,
                    "scope": "same_stream_partial_envelope"}
            buckets[rank][bucket] = {"sampled": len(rows), "measured": len(measured),
                "graph_opaque": len(graph_opaque), "timed_steps": len(timed),
                "coverage": ("partial" if measured and graph_opaque else
                             "graph_opaque" if graph_opaque else
                             "measured" if measured else "missing"),
                "missing": len(rows)-len(timed), "step_p50_ms": p50("step_device_ms", timed),
                "attention_union_p50_ms": p50("attention_union_ms"),
                "attention_backend": "native" if variant == "native" else "oscar",
                "oscar_union_p50_ms": p50("oscar_union_ms"),
                "residual_p50_ms": p50("residual_ms"), "scopes": scopes,
                "partial_envelopes": partial,
                "scheduled_prompt_tokens": sum(row.get("scheduled_prompt_tokens") or 0 for row in measured),
                "scheduled_decode_tokens": sum(row.get("scheduled_decode_tokens") or 0 for row in measured),
                "preempted_requests": sum(row.get("preempted_requests") or 0 for row in measured)}
    any_measured = any(row.get("status") == "measured" for row in latest.values())
    any_graph = any(row.get("missing_reason") == "graph_replay_has_no_python_oscar_phase_breakdown"
                    and type(row.get("step_device_ms")) in (int, float) for row in latest.values())
    report = {"status": "partial" if any_measured and any_graph else
              "observed" if any_measured else "graph_opaque" if any_graph else "missing",
              "variant": variant, "scope": "per_rank_same_step_async_npu_events",
              "event_files": [str(p) for p in paths], "samples": list(latest.values()),
              "by_rank_bucket": buckets,
              "rules": ["no four-rank duration sums", "graph replay OSCAR residual is missing",
                        "Running/Waiting/KV are independent one-second gauge samples",
                        "pending last steps remain missing without a later safe query"]}
    atomic_json(output, report)
    return report


def _headline(summary: dict) -> str:
    """Select one observed critical rank per bucket; never sum TP clocks."""
    def chosen(bucket):
        rows = [(rank, data[bucket]) for rank, data in summary["by_rank_bucket"].items()
                if bucket in data and data[bucket]["step_p50_ms"] is not None]
        return max(rows, key=lambda item: item[1]["step_p50_ms"]) if rows else None
    parts = []
    for bucket in ("prefill", "decode", "mixed"):
        item = chosen(bucket)
        if item is None:
            partial = [(rank, value) for rank, data in summary["by_rank_bucket"].items()
                       if bucket in data for value in data[bucket]["partial_envelopes"].values()
                       if value["duration_p50_ms"] is not None]
            if partial:
                rank, value = max(partial, key=lambda item: item[1]["duration_p50_ms"])
                parts.append(f"{bucket}=partial_rank{rank}:envelope{value['duration_p50_ms']:.2f}ms/"
                             f"residual{value['residual_p50_ms']:.2f}")
            else:
                parts.append(f"{bucket}=missing")
            continue
        rank, row = item
        graph = row["scopes"]["graph_replay"]["p50_ms"]
        parts.append(f"{bucket}=rank{rank}:step{row['step_p50_ms']:.2f}ms/"
                     f"attention{row['attention_union_p50_ms'] if row['attention_union_p50_ms'] is not None else 'missing'}/"
                     f"residual{row['residual_p50_ms'] if row['residual_p50_ms'] is not None else 'missing'}/"
                     f"graph{graph if graph is not None else 'missing'}")
    return " ".join(parts)


def _phase(name: str, command: list[str], *, config: dict, env: dict,
           log_dir: Path, status: dict) -> None:
    result = run_phase(name, command, cwd=ROOT, log_dir=log_dir, env=env,
                       timeout=float(config["phase_timeout_seconds"]),
                       grace=float(config["shutdown_timeout_seconds"]), heartbeat=60)
    status["phases"].append(asdict(result))
    atomic_json(log_dir / "status.json", status)
    if result.returncode != 0 or result.timed_out or not result.cleanup_complete:
        error = RuntimeError(f"{name} failed rc={result.returncode} log={result.log}")
        error.phase = name
        error.returncode = result.returncode or 1
        raise error


def _preflight(config_path: Path, config: dict, env: dict, log_dir: Path,
               status: dict, variant: str) -> None:
    from .offload_dependencies import offload_install_dependencies
    python = sys.executable
    for name, command in (
        ("install-dependencies", [python, "-m", "pip", "install", "setuptools>=69", "wheel",
                                   "pybind11>=3", "cmake>=3.26", "ninja", "pytest", *offload_install_dependencies(config, env)]),
        ("install-plugin", [python, "-m", "pip", "install", "--no-deps", "--no-build-isolation",
                            "-e", str(ROOT)]),
    ):
        _phase(name, command, config=config, env=env, log_dir=log_dir, status=status)
    if variant == "native":
        return
    from .paired_concurrency_probe import ensure_current_operators, ensure_native_current_attention
    acceptance = json.loads((ROOT / "configs/acceptance.json").read_text())
    if acceptance.get("frozen_before_measurement") is not True:
        raise RuntimeError("frozen operator acceptance policy is missing")
    if config.get("experimental_aligned_math", False):
        # v3 changes the codec and BF16 rotation rounding. The old FP32 CV
        # oracle cannot certify it or veto the authorized contract. This
        # verifies only the build; run() must execute the v3 gate afterward.
        from oscar_ascend.ops.loader import validate_build_artifacts
        from .environment import file_fingerprint
        build_report = ROOT / "reports/build.json"
        build_report.unlink(missing_ok=True)
        _phase("operator-build", [python, "-m", "tools.build_ops", "--soc", config['soc_version'],
            "--log-dir", str(log_dir / 'build')], config=config, env=env, log_dir=log_dir, status=status)
        built = json.loads(build_report.read_text())
        manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
        if (built.get('build') != 'passed' or built.get('signature') != manifest.get('signature') or
                built.get('sha256') != manifest.get('sha256') or
                built.get('configuration', {}).get('soc') != config['soc_version'] or
                built.get('configuration', {}).get('source') != file_fingerprint(ROOT / 'csrc')):
            raise RuntimeError('aligned current-source build identity incomplete')
        evidence = {'status': 'passed', 'build': 'verified', 'accuracy': 'pending_aligned_v3_gate',
                    'artifact_signature': manifest['signature'], 'artifact_sha256': manifest['sha256']}
    else:
        evidence = ensure_current_operators(config_path, config, acceptance, log_dir / "accuracy")
    if evidence.get("status") != "passed":
        raise RuntimeError("signed build and real NPU CV/rotation evidence incomplete")
    status["operator_gate"] = evidence
    atomic_json(log_dir / "status.json", status)
    current = ensure_native_current_attention(config_path, config,
                ROOT / "configs/acceptance.json", log_dir / "accuracy")
    if current.get("status") != "passed" or current.get("resource_release") != "passed":
        raise RuntimeError("native-current partial/LSE gate incomplete")
    status["current_gate"] = current
    for name, command in (
        ("probe-ops", [python, "-m", "tools.probe_ops", "--output", str(log_dir / "operators.json")]),
        ("prepare-rotations", [python, "-m", "tools.prepare_rotations", "--config", str(config_path)]),
    ):
        if name == "probe-ops":
            (log_dir / "operators.json").unlink(missing_ok=True)
        _phase(name, command, config=config, env=env, log_dir=log_dir, status=status)
    primitive = json.loads((log_dir / "operators.json").read_text())
    if primitive.get("status") != "primitive_probe_passed":
        raise RuntimeError("real NPU store/merge primitive gate incomplete")


def _candidate_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                    status: dict) -> None:
    """Fail closed before routing experimental history reuse in a service."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "history-reuse.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "candidate-resources-before", timeout=30)
    result = None
    try:
        result = run_phase("history-reuse-npu",
            [sys.executable, "-m", "tools.probe_history_reuse", "--config", str(config_path),
             "--acceptance", str(ROOT / "configs/acceptance.json"), "--output", str(output)],
            cwd=ROOT, log_dir=log_dir, env=env,
            timeout=float(config["phase_timeout_seconds"]),
            grace=float(config["shutdown_timeout_seconds"]), heartbeat=60)
    finally:
        release = wait_for_release(config, before, log_dir=log_dir / "candidate-resources-after",
            timeout=float(config.get("resource_release_timeout_seconds", 30)),
            tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        status["candidate_resource_release"] = release
        atomic_json(log_dir / "status.json", status)
    if result is not None:
        status["phases"].append(asdict(result))
        atomic_json(log_dir / "status.json", status)
    if result is None or result.returncode != 0 or result.timed_out or not result.cleanup_complete:
        code = (result.returncode if result is not None and result.returncode != 0
                else 124 if result is not None and result.timed_out
                else 125 if result is not None and not result.cleanup_complete else 1)
        failure = RuntimeError("candidate NPU/graph gate failed before service; "
                               f"rc={code} report={output}")
        failure.phase = "history-reuse-npu"
        failure.returncode = code
        raise failure
    if release.get("status") != "passed":
        raise RuntimeError("candidate NPU resources did not release after gate")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    if (report.get("status") != "passed" or report.get("candidate_evaluation_allowed") is not True
            or report.get("default_route") != "fe0"
            or report.get("reference_commit") != "fe0e925e7ef78bfb64217a300031502fc4a7b7bc"
            or report.get("production_promotion") !=
                "blocked_pending_full_model_quality_and_service_performance"
            or report.get("graph_capture") != "passed" or report.get("graph_replay") != "passed"
            or any(report.get(key) != "passed" for key in (
                "q1_schedule_gate", "q1_precision", "q1_performance", "q1_graph_capture", "q1_graph_replay"))
            or report.get("artifact_signature") != manifest.get("signature")
            or report.get("artifact_sha256") != manifest.get("sha256")
            or report.get("fe0_source_sha256") != {
                "csrc/kernels/attention_cv.cpp": FE0_KERNEL_SHA256["attention_cv.cpp"],
                "csrc/kernels/oscar_common.h": FE0_KERNEL_SHA256["oscar_common.h"]}):
        raise RuntimeError("candidate report lacks exact signed artifact, fe0 source, graph or precision evidence")
    status["candidate_gate"] = {"status": "passed", "report": str(output),
                                "artifact_signature": manifest["signature"],
                                "candidate_evaluation_allowed": True,
                                "production_promotion": "blocked"}
    atomic_json(log_dir / "status.json", status)


def _q4_diagnostic(config_path: Path, config: dict, env: dict, log_dir: Path,
                   status: dict) -> None:
    """#150 continuation: diagnose remaining q4 cost without a model/AISBench.

    Native-vs-INT2 differences are observations, not a performance pass. The
    diagnostic still must complete its own oracle, profile parity and cleanup.
    """
    from oscar_ascend.ops.loader import validate_build_artifacts
    # #151: run_phase owns <phase>.json; never let it overwrite probe data.
    output = log_dir / "q4-hotpath-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "q4-resources-before", timeout=30)
    phase_error = None
    release = None
    try:
        _phase("q4-hotpath", [sys.executable, "-m", "tools.probe_decode_hotpath",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "q4-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["q4_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("q4 diagnostic NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {"status": "observed", "native_oracle": "passed", "oscar_oracle": "passed",
                "profile_parity": "bitwise_passed", "profile_observed": True,
                "artifact_signature": manifest.get("signature"), "artifact_sha256": manifest.get("sha256")}
    mismatches = [key for key, value in expected.items()
                  if report.get(key) != value or (key == "profile_observed" and report.get(key) is not True)]
    if mismatches:
        error = RuntimeError("q4 diagnostic lacks signed native/OSCAR oracle or profile evidence; "
                             f"mismatched_fields={','.join(mismatches)} report={output}")
        error.phase = "q4-evidence"
        raise error
    status["q4_diagnostic"] = {"status": "observed", "report": str(output),
                               "performance_acceptance": "not_established"}
    atomic_json(log_dir / "status.json", status)


def _fast_unpack_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                      status: dict) -> None:
    """#151: a new unpack implementation needs its own signed real-NPU gate."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "fast-unpack-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "fast-unpack-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        _phase("fast-unpack", [sys.executable, "-m", "tools.probe_fast_unpack",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "fast-unpack-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["fast_unpack_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("fast unpack NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {key: "passed" for key in ("status", "precision", "graph_capture", "graph_replay", "performance")}
    expected.update(artifact_signature=manifest.get("signature"), artifact_sha256=manifest.get("sha256"))
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    if mismatches:
        error = RuntimeError(f"fast unpack gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "fast-unpack-evidence"
        raise error
    status["fast_unpack_gate"] = {"status": "passed", "report": str(output),
                                   "artifact_signature": manifest["signature"],
                                   "full_service_performance": "not_established"}
    atomic_json(log_dir / "status.json", status)


def _mixed_optimization_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                      status: dict) -> None:
    """#151 and 2026-09-29: balanced ownership/C16 require exact new NPU evidence."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "mixed-optimization-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "mixed-optimization-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        _phase("mixed-optimization", [sys.executable, "-m", "tools.probe_mixed_optimization",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "mixed-optimization-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["mixed_optimization_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("mixed CV NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {key: "passed" for key in ("status", "precision", "graph_capture", "graph_replay", "performance")}
    expected.update(artifact_signature=manifest.get("signature"), artifact_sha256=manifest.get("sha256"))
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    if mismatches:
        error = RuntimeError(f"mixed CV gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "mixed-optimization-evidence"
        raise error
    status["mixed_optimization_gate"] = {"status": "passed", "report": str(output),
                                   "artifact_signature": manifest["signature"],
                                   "full_service_performance": "not_established"}
    atomic_json(log_dir / "status.json", status)


def _striped_cache_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                      status: dict) -> None:
    """#151/#153/#154: signed paired cache writer/readers, graph and latency."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "striped-cache-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "striped-cache-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        command = [sys.executable, "-m", "tools.probe_striped_cache",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)]
        if config.get("experimental_bf16_attention", False):
            command.append("--storage-only")
        _phase("striped-cache", command, config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "striped-cache-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["striped_cache_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("striped cache NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {key: "passed" for key in ("status", "precision", "graph_capture", "graph_replay", "performance")}
    from .striped_fixture import FORMAT
    expected["format"] = FORMAT
    expected.update(artifact_signature=manifest.get("signature"), artifact_sha256=manifest.get("sha256"))
    if config.get("experimental_bf16_attention", False):
        expected.update(performance="not_run_user_requested", scope="storage_rotation_only")
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    if report.get("writer", {}).get("status") != "passed":
        mismatches.append("writer")
    if config.get("experimental_quantization_bundle", False):
        from .probe_vector_init_rotation import validate_evidence
        mismatches.extend("vector_init_rotation."+key for key in
                          validate_evidence(report.get("vector_init_rotation")))
    if mismatches:
        error = RuntimeError(f"striped cache gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "striped-cache-evidence"
        raise error
    status["striped_cache_gate"] = {"status": "passed", "report": str(output),
                                   "artifact_signature": manifest["signature"],
                                   "full_service_performance": "not_established"}
    atomic_json(log_dir / "status.json", status)



def _c4_member_pipeline_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                             status: dict) -> None:
    """#148/#150/#153/#154: mature C4 pipeline must qualify before serving."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    from .probe_c4_member_pipeline import validate_evidence
    output=log_dir/"c4-member-pipeline-report.json"
    output.unlink(missing_ok=True)
    before=read_npu_resources(config,log_dir=log_dir/"c4-pipeline-resources-before",timeout=30)
    phase_error=None;release=None
    try:
        _phase("c4-member-pipeline",[sys.executable,"-m","tools.probe_c4_member_pipeline",
            "--config",str(config_path),"--acceptance",str(ROOT/"configs/acceptance.json"),
            "--output",str(output)],config=config,env=env,log_dir=log_dir,status=status)
    except BaseException as error:
        phase_error=error
        raise
    finally:
        try:
            release=wait_for_release(config,before,log_dir=log_dir/"c4-pipeline-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds",30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes",DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release={"status":"failed","reason":f"{type(error).__name__}: {error}"}
            if phase_error is None:raise
        finally:
            if release is not None:
                status["c4_member_pipeline_resource_release"]=release
                atomic_json(log_dir/"status.json",status)
    if release.get("status")!="passed":raise RuntimeError("C4 pipeline NPU resources did not release")
    report=json.loads(output.read_text())
    manifest=validate_build_artifacts(ROOT/"build/ascendc/build_manifest.json")
    mismatches=validate_evidence(report)
    mismatches += [key for key,expected in (("artifact_signature",manifest.get("signature")),
                   ("artifact_sha256",manifest.get("sha256"))) if report.get(key)!=expected]
    if mismatches:
        error=RuntimeError(f"C4 pipeline gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase="c4-member-pipeline-evidence"
        raise error
    status["c4_member_pipeline_gate"]={"status":"passed","report":str(output),
        "artifact_signature":manifest["signature"],"full_service_performance":"not_established"}
    atomic_json(log_dir/"status.json",status)


def _stable_cv_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                    status: dict, *, family: str) -> None:
    """#125/#148/#151/#154: complete bounded gates, unique reports, real rc.

    The stable native launch is frozen. These are bounded synthetic operator
    and changed-input graph gates, never a replacement for model acceptance.
    """
    import importlib
    from oscar_ascend.ops.loader import validate_build_artifacts
    if family not in {"c16_member_pipeline", "hybrid_l1_decode", "c16_l1_reuse", "mixed_prepare_reuse", "bf16_attention", "aligned_attention", "official_attention"}:
        raise ValueError("unknown stable operator gate")
    probe = importlib.import_module(f"tools.probe_{family}")
    phase_name = family.replace("_", "-")
    output = log_dir / f"{phase_name}-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir/f"{phase_name}-resources-before", timeout=30)
    phase_error = None
    release = None
    try:
        command = [sys.executable, "-m", f"tools.probe_{family}"]
        if family in {"bf16_attention", "aligned_attention", "official_attention"}:
            command += ["npu", "--config", str(config_path), "--output", str(output)]
        else:
            command += ["--config", str(config_path), "--acceptance", str(ROOT/"configs/acceptance.json"),
                        "--output", str(output)]
        _phase(phase_name, command, config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir/f"{phase_name}-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status[f"{family}_resource_release"] = release
                atomic_json(log_dir/"status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError(f"{family} NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT/"build/ascendc/build_manifest.json")
    mismatches = (probe.validate_evidence(report, config) if family == "official_attention"
                  else probe.validate_evidence(report))
    expected = {"artifact_signature": manifest.get("signature"),
                "artifact_sha256": manifest.get("sha256"), "source_binding": probe.source_binding()}
    if family == "bf16_attention":
        expected.update(contract="oscar_bf16_attention_v2", performance="not_run_user_requested",
            effective_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    if family == "aligned_attention":
        expected.update(contract="oscar_bf16_attention_v3", cache_format="striped_fp32_v2",
            performance="not_run_user_requested", slot_bytes=144,
            effective_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    if family == "official_attention":
        expected.update(contract="oscar_bf16_attention_v4", cache_format="striped_rotated_fp32_v3",
            performance="not_run_user_requested", slot_bytes=144,
            runtime_precision=probe.runtime_precision(config),
            effective_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    if family == "mixed_prepare_reuse":
        if config.get("experimental_bf16_attention", False):
            expected.update(validation_mode="correctness_only_user_requested", performance="not_run_user_requested")
        else:
            expected.update(validation_mode="metadata_latency", performance="passed")

    mismatches += [key for key, value in expected.items() if report.get(key) != value]
    if mismatches:
        error = RuntimeError(f"{family} gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = f"{phase_name}-evidence"
        raise error
    status[f"{family}_gate"] = {"status": "passed", "report": str(output),
        "artifact_signature": manifest["signature"], "full_service_performance": "not_established"}
    if family in {"bf16_attention", "aligned_attention", "official_attention"} or (family == "mixed_prepare_reuse" and config.get("experimental_bf16_attention",False)):
        status[f"{family}_gate"].update(validation_mode="correctness_only_user_requested",
                                        performance="not_run_user_requested")
    atomic_json(log_dir/"status.json", status)


def _c16_member_pipeline_gate(config_path, config, env, log_dir, status):
    return _stable_cv_gate(config_path, config, env, log_dir, status, family="c16_member_pipeline")


def _hybrid_l1_decode_gate(config_path, config, env, log_dir, status):
    return _stable_cv_gate(config_path, config, env, log_dir, status, family="hybrid_l1_decode")


def _bf16_attention_gate(config_path, config, env, log_dir, status):
    return _stable_cv_gate(config_path, config, env, log_dir, status, family="bf16_attention")


def _aligned_attention_gate(config_path, config, env, log_dir, status):
    return _stable_cv_gate(config_path, config, env, log_dir, status, family="aligned_attention")


def _official_attention_gate(config_path, config, env, log_dir, status):
    return _stable_cv_gate(config_path, config, env, log_dir, status, family="official_attention")


def _c16_l1_reuse_gate(config_path, config, env, log_dir, status):
    return _stable_cv_gate(config_path, config, env, log_dir, status, family="c16_l1_reuse")


def _mixed_prepare_reuse_gate(config_path, config, env, log_dir, status):
    return _stable_cv_gate(config_path, config, env, log_dir, status, family="mixed_prepare_reuse")


def _mdl_decode_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                     status: dict) -> None:
    """#126/#145/#150/#154-156: complete q4 MDL device/graph and 1.15x gate."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    from .probe_mdl_decode import validate_evidence, source_binding
    output = log_dir / "mdl-decode-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir/"mdl-resources-before", timeout=30)
    phase_error = None
    release = None
    try:
        _phase("mdl-decode-npu", [sys.executable, "-m", "tools.probe_mdl_decode",
               "--config", str(config_path), "--acceptance", str(ROOT/"configs/acceptance.json"),
               "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir/"mdl-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["mdl_decode_resource_release"] = release
                atomic_json(log_dir/"status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("MDL NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT/"build/ascendc/build_manifest.json")
    mismatches = validate_evidence(report)
    expected = {"artifact_signature": manifest.get("signature"),
                "artifact_sha256": manifest.get("sha256"), "source_binding": source_binding()}
    mismatches += [key for key, value in expected.items() if report.get(key) != value]
    if mismatches:
        error = RuntimeError(f"MDL gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "mdl-decode-evidence"
        raise error
    status["mdl_decode_gate"] = {"status": "passed", "report": str(output),
        "artifact_signature": manifest["signature"], "minimum_speedup": 1.15,
        "full_service_performance": "not_established"}
    atomic_json(log_dir/"status.json", status)


def _lifecycle_precision_mismatches(report: dict, config: dict) -> list[str]:
    """#148: bind the child math/measurement mode to the effective config.

    A BF16 receipt cannot bypass the legacy FP32 case/performance validators,
    nor can a legacy receipt certify the new BF16 reader. Correctness-only is
    the user's explicit BF16 scope, never a fabricated speed pass.
    """
    enabled=config.get("experimental_bf16_attention",False)
    if type(enabled) is not bool:raise ValueError("experimental_bf16_attention must be an explicit boolean")
    reported=report.get("bf16_attention",False)
    bad=[]
    tp = config.get("tensor_parallel_size", 4)
    if tp != 4 or "head_geometry" in report:
        from .probe_native_current_fia import qwen27b_geometry
        query, kv, dim = qwen27b_geometry(tp)
        if report.get("head_geometry") != {"query": query, "kv": kv, "dim": dim}:
            bad.append("head_geometry")
    if type(reported) is not bool or reported!=enabled:bad.append("bf16_attention")
    if enabled:
        aligned=config.get("experimental_aligned_math",False)
        if type(aligned) is not bool:raise ValueError("experimental_aligned_math must be an explicit boolean")
        if report.get("aligned_math",False) is not aligned:bad.append("aligned_math")
        official=config.get("experimental_official_math",False)
        if type(official) is not bool:raise ValueError("experimental_official_math must be an explicit boolean")
        if report.get("official_math",False) is not official:bad.append("official_math")
        contract="oscar_bf16_attention_v4" if official else "oscar_bf16_attention_v3" if aligned else "oscar_bf16_attention_v2"
        if report.get("math_contract")!=contract:bad.append("math_contract")
        if aligned and report.get("cache_format")!=("striped_rotated_fp32_v3" if official else "striped_fp32_v2"):bad.append("cache_format")
        if aligned:
            if official:
                from .probe_official_attention import source_binding
                from oscar_ascend.attention_options import writer_flags
                bundle = report.get("attention_bundle", {})
                if not isinstance(bundle, dict) or writer_flags(bundle) != writer_flags(config):
                    bad.append("writer_flags")
            else:
                from .probe_aligned_attention import source_binding
            if report.get('aligned_source_binding')!=source_binding():bad.append('aligned_source_binding')
            if report.get('aligned_clip')!={'k':config.get('k_clip_ratio',.96),'v':config.get('v_clip_ratio',.92)}:
                bad.append('aligned_clip')
        if report.get("performance")!="not_run_user_requested":bad.append("performance")
    elif report.get("performance")=="not_run_user_requested" or report.get("math_contract") in {"oscar_bf16_attention_v2","oscar_bf16_attention_v3","oscar_bf16_attention_v4"}:
        bad.append("legacy_fp32_scope")
    return bad


def _prefix_cache_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                     status: dict) -> None:
    """#126/#145/#150/#154-156: APC physical shared pages, forks and changed-input graph gate."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    from .probe_prefix_cache import validate_evidence, source_binding, selected_reader
    output = log_dir / "prefix-cache-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir/"prefix-resources-before", timeout=30)
    phase_error = None
    release = None
    try:
        _phase("prefix-cache-npu", [sys.executable, "-m", "tools.probe_prefix_cache",
               "--config", str(config_path), "--acceptance", str(ROOT/"configs/acceptance.json"),
               "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir/"prefix-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["prefix_cache_resource_release"] = release
                atomic_json(log_dir/"status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("Prefix cache NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT/"build/ascendc/build_manifest.json")
    mismatches = validate_evidence(report) + _lifecycle_precision_mismatches(report, config)
    expected = {"artifact_signature": manifest.get("signature"),
                "artifact_sha256": manifest.get("sha256"), "source_binding": source_binding(), "reader": selected_reader(config)}
    mismatches += [key for key, value in expected.items() if report.get(key) != value]
    if mismatches:
        error = RuntimeError(f"Prefix cache gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "prefix-cache-evidence"
        raise error
    status["prefix_cache_gate"] = {"status": "passed", "report": str(output),
        "artifact_signature": manifest["signature"], "device_scope": "synthetic_page_owned_prefix",
        "full_service_performance": "not_established"}
    if config.get("experimental_bf16_attention",False):
        status["prefix_cache_gate"].update(math_contract="oscar_bf16_attention_v4" if config.get("experimental_official_math",False) else "oscar_bf16_attention_v3" if config.get("experimental_aligned_math",False) else "oscar_bf16_attention_v2",performance="not_run_user_requested")
    atomic_json(log_dir/"status.json", status)


def _current_only_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                       status: dict) -> None:
    """Optional eager current-only gate; never claims graph/model acceptance."""
    if type(config.get("experimental_current_only", False)) is not bool:
        raise ValueError("experimental_current_only must be an explicit boolean")
    if config.get("experimental_current_only", False) is not True:
        return
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "current-only-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "current-only-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        _phase("current-only-npu", [sys.executable, "-m", "tools.probe_current_only",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "current-only-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["current_only_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("current-only NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {key: "passed" for key in (
        "status", "precision", "store_bitwise", "decode_after_store", "device_completion")}
    expected.update(artifact_signature=manifest.get("signature"), artifact_sha256=manifest.get("sha256"))
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    mismatches += _lifecycle_precision_mismatches(report, config)
    if mismatches:
        error = RuntimeError(f"current-only gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "current-only-evidence"
        raise error
    from .probe_current_only import validate_case_evidence
    try:
        validate_case_evidence(report, config, json.loads((ROOT / "configs/acceptance.json").read_text()))
    except RuntimeError as error:
        error.phase = "current-only-evidence"
        raise
    status["current_only_gate"] = {"status": "passed", "report": str(output),
        "artifact_signature": manifest["signature"], "graph_acceptance": "not_established_eager_gate",
        "model_quality": "not_established", "full_service_performance": "not_established"}
    if config.get("experimental_bf16_attention",False):
        status["current_only_gate"].update(math_contract="oscar_bf16_attention_v4" if config.get("experimental_official_math",False) else "oscar_bf16_attention_v3" if config.get("experimental_aligned_math",False) else "oscar_bf16_attention_v2",performance="not_run_user_requested")
    atomic_json(log_dir / "status.json", status)


def _first_mtp_current_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                       status: dict) -> None:
    """Optional eager first-MTP partial gate; no graph/model acceptance."""
    if type(config.get("experimental_first_mtp_current_fia", False)) is not bool:
        raise ValueError("experimental_first_mtp_current_fia must be an explicit boolean")
    if config.get("experimental_first_mtp_current_fia", False) is not True:
        return
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "first-mtp-current-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "first-mtp-current-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        _phase("first-mtp-current-npu", [sys.executable, "-m", "tools.probe_first_mtp_current",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "first-mtp-current-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["first_mtp_current_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("first-mtp-current NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {key: "passed" for key in (
        "status", "precision", "store_bitwise", "decode_after_store", "device_completion")}
    expected.update(artifact_signature=manifest.get("signature"), artifact_sha256=manifest.get("sha256"))
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    mismatches += _lifecycle_precision_mismatches(report, config)
    if mismatches:
        error = RuntimeError(f"first-mtp-current gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "first-mtp-current-evidence"
        raise error
    from .probe_first_mtp_current import validate_case_evidence
    try:
        validate_case_evidence(report, json.loads((ROOT / "configs/acceptance.json").read_text()))
    except RuntimeError as error:
        error.phase = "first-mtp-current-evidence"
        raise
    status["first_mtp_current_gate"] = {"status": "passed", "report": str(output),
        "artifact_signature": manifest["signature"], "graph_acceptance": "not_established_eager_gate",
        "model_quality": "not_established", "full_service_performance": "not_established"}
    if config.get("experimental_bf16_attention",False):
        status["first_mtp_current_gate"].update(math_contract="oscar_bf16_attention_v4" if config.get("experimental_official_math",False) else "oscar_bf16_attention_v3" if config.get("experimental_aligned_math",False) else "oscar_bf16_attention_v2",performance="not_run_user_requested")
    atomic_json(log_dir / "status.json", status)


def _decode_bundle_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                       status: dict) -> None:
    """Integrated q4/q1/C4/C16 NPU gate; no whole-model acceptance."""
    if type(config.get("experimental_decode_bundle", False)) is not bool:
        raise ValueError("experimental_decode_bundle must be an explicit boolean")
    if config.get("experimental_decode_bundle", False) is not True:
        return
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "decode-bundle-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "decode-bundle-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        _phase("decode-bundle-npu", [sys.executable, "-m", "tools.probe_decode_bundle",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "decode-bundle-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["decode_bundle_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("decode-bundle NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {key: "passed" for key in (
        "status", "precision", "performance", "graph_capture", "graph_replay", "device_completion")}
    expected.update(artifact_signature=manifest.get("signature"), artifact_sha256=manifest.get("sha256"))
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    if mismatches:
        error = RuntimeError(f"decode-bundle gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "decode-bundle-evidence"
        raise error
    from .probe_decode_bundle import validate_case_evidence
    try:
        validate_case_evidence(report, json.loads((ROOT / "configs/acceptance.json").read_text()))
    except RuntimeError as error:
        error.phase = "decode-bundle-evidence"
        raise
    status["decode_bundle_gate"] = {"status": "passed", "report": str(output),
        "artifact_signature": manifest["signature"], "graph_acceptance": "q4_q1_changed_inputs_passed",
        "model_quality": "not_established", "full_service_performance": "not_established"}
    atomic_json(log_dir / "status.json", status)


def _request_window_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                         status: dict) -> None:
    """Archive #125/#128/#145/#151/#153/#155: new storage must prove its own gates."""
    if type(config.get("experimental_request_windows",False)) is not bool:
        raise ValueError("experimental_request_windows must be an explicit boolean")
    if not config.get("experimental_request_windows",False):return
    from oscar_ascend.ops.loader import validate_build_artifacts
    from .probe_request_windows import final_status
    from .request_window_reader_gate import validate_evidence
    output=log_dir/"request-window-report.json"
    output.unlink(missing_ok=True)
    before=read_npu_resources(config,log_dir=log_dir/"request-window-resources-before",timeout=30)
    phase_error=release=None
    try:
        _phase("request-window-npu",[sys.executable,"-m","tools.probe_request_windows",
            "--config",str(config_path),"--acceptance",str(ROOT/"configs/acceptance.json"),
            "--output",str(output)],config=config,env=env,log_dir=log_dir,status=status)
    except BaseException as error:
        phase_error=error
        raise
    finally:
        try:
            release=wait_for_release(config,before,log_dir=log_dir/"request-window-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds",30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes",DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release={"status":"failed","reason":f"{type(error).__name__}: {error}"}
            if phase_error is None:raise
        finally:
            if release is not None:
                status["request_window_resource_release"]=release
                atomic_json(log_dir/"status.json",status)
    if release.get("status")!="passed":
        raise RuntimeError("request-window NPU resources did not release")
    report=json.loads(output.read_text())
    manifest=validate_build_artifacts(ROOT/"build/ascendc/build_manifest.json")
    device=report.get("device",{})
    reader_cores=device.get("cube_cores")
    acceptance_sha=hashlib.sha256((ROOT/"configs/acceptance.json").read_bytes()).hexdigest()
    if (report.get("status")!="passed" or final_status(report)!="passed" or
            report.get("artifact_signature")!=manifest.get("signature") or
            report.get("artifact_sha256")!=manifest.get("sha256") or
            report.get("acceptance_sha256")!=acceptance_sha or
            device.get("physical_selection")!=config.get("devices") or
            type(reader_cores) is not int or not 1<=reader_cores<=32 or
            (config.get("cube_cores") is not None and reader_cores!=config["cube_cores"])):
        raise RuntimeError(f"request-window gate lacks complete matching evidence: {output}")
    validate_evidence({"accuracy":report["accuracy"]["reader"],"graph":report["graph"]["reader"]},
                      expected_cores=reader_cores,
                      c4_member_pipeline=config.get("experimental_c4_member_pipeline",False))
    status["request_window_gate"]={"status":"passed","report":str(output),
        "artifact_signature":manifest["signature"],"device_accuracy":"passed",
        "graph_acceptance":"changed_identity_and_inputs_passed",
        "model_quality":"not_established","full_service_performance":"not_established"}
    atomic_json(log_dir/"status.json",status)


def _mixed_decode_split_gate(config_path: Path, config: dict, env: dict, log_dir: Path,
                       status: dict) -> None:
    """Real eager mixed request partition gate; no whole-model acceptance."""
    if type(config.get("experimental_mixed_decode_split", False)) is not bool:
        raise ValueError("experimental_mixed_decode_split must be an explicit boolean")
    if config.get("experimental_mixed_decode_split", False) is not True:
        return
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "mixed-decode-split-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "mixed-decode-split-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        _phase("mixed-decode-split-npu", [sys.executable, "-m", "tools.probe_mixed_decode_split",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "mixed-decode-split-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["mixed_decode_split_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("mixed-decode-split NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {key: "passed" for key in (
        "status", "precision", "performance", "store_bitwise", "device_completion")}
    if config.get("experimental_bf16_attention",False):expected["performance"]="not_run_user_requested"
    expected.update(artifact_signature=manifest.get("signature"), artifact_sha256=manifest.get("sha256"))
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    mismatches += _lifecycle_precision_mismatches(report, config)
    if mismatches:
        error = RuntimeError(f"mixed-decode-split gate lacks matching evidence: {','.join(mismatches)} report={output}")
        error.phase = "mixed-decode-split-evidence"
        raise error
    from .probe_mixed_decode_split import validate_case_evidence
    try:
        validate_case_evidence(report, json.loads((ROOT / "configs/acceptance.json").read_text()))
    except RuntimeError as error:
        error.phase = "mixed-decode-split-evidence"
        raise
    status["mixed_decode_split_gate"] = {"status": "passed", "report": str(output),
        "artifact_signature": manifest["signature"], "graph_acceptance": "not_established_eager_gate",
        "model_quality": "not_established", "full_service_performance": "not_established"}
    if config.get("experimental_bf16_attention",False):
        status["mixed_decode_split_gate"].update(math_contract="oscar_bf16_attention_v4" if config.get("experimental_official_math",False) else "oscar_bf16_attention_v3" if config.get("experimental_aligned_math",False) else "oscar_bf16_attention_v2",performance="not_run_user_requested")
    atomic_json(log_dir / "status.json", status)


def _mixed_diagnostic(config_path: Path, config: dict, env: dict, log_dir: Path,
                      status: dict) -> None:
    """Measure the actual CV + current-FIA composition without loading a model."""
    from oscar_ascend.ops.loader import validate_build_artifacts
    output = log_dir / "mixed-attention-report.json"
    output.unlink(missing_ok=True)
    before = read_npu_resources(config, log_dir=log_dir / "mixed-resources-before", timeout=30)
    phase_error, release = None, None
    try:
        _phase("mixed-attention", [sys.executable, "-m", "tools.probe_mixed_attention",
            "--config", str(config_path), "--acceptance", str(ROOT / "configs/acceptance.json"),
            "--output", str(output)], config=config, env=env, log_dir=log_dir, status=status)
    except BaseException as error:
        phase_error = error
        raise
    finally:
        try:
            release = wait_for_release(config, before, log_dir=log_dir / "mixed-resources-after",
                timeout=float(config.get("resource_release_timeout_seconds", 30)),
                tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
        except BaseException as error:
            release = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            if phase_error is None:
                raise
        finally:
            if release is not None:
                status["mixed_resource_release"] = release
                atomic_json(log_dir / "status.json", status)
    if release.get("status") != "passed":
        raise RuntimeError("mixed diagnostic NPU resources did not release")
    report = json.loads(output.read_text())
    manifest = validate_build_artifacts(ROOT / "build/ascendc/build_manifest.json")
    expected = {"status": "observed", "accuracy": "passed",
                "artifact_signature": manifest.get("signature"), "artifact_sha256": manifest.get("sha256")}
    mismatches = [key for key, value in expected.items() if report.get(key) != value]
    if mismatches:
        error = RuntimeError(f"mixed diagnostic lacks signed oracle evidence: {','.join(mismatches)} report={output}")
        error.phase = "mixed-evidence"
        raise error
    status["mixed_diagnostic"] = {"status": "observed", "report": str(output),
                                  "performance_acceptance": "not_established"}
    atomic_json(log_dir / "status.json", status)


def run(config_path: Path, log_dir: Path, variant: str, *, probe_only: bool = False,
        diagnose_q4: bool = False, diagnose_mixed: bool = False,
        enable_prefix_caching: bool | None = None, diagnose_trap: bool = False,
        model_options: argparse.Namespace | None = None) -> int:
    config_path, log_dir = config_path.resolve(), log_dir.resolve()
    status = {"status": "preparing", "variant": variant,
              "measurement": "operator_microprobe" if probe_only else "passive_external_only",
              "performance_acceptance": "not_run", "phases": []}
    atomic_json(log_dir / "status.json", status)
    current_phase = "config"
    try:
        if probe_only and variant != "candidate":
            raise ValueError("--probe-only requires --variant candidate")
        if diagnose_q4 and variant != "candidate":
            raise ValueError("--diagnose-q4 requires --variant candidate")
        if diagnose_mixed and variant != "candidate":
            raise ValueError("--diagnose-mixed requires --variant candidate")
        original = config_path.read_bytes()
        selected = json.loads(original)
        selected = apply_model_options(selected, model_options, require_model=not probe_only)
        if enable_prefix_caching is not None:
            selected["enable_prefix_caching"] = enable_prefix_caching
        if diagnose_trap:
            selected["diagnose_guard"] = True
        selected = select_offload(selected, getattr(model_options, "kv_offload", None))
        config = variant_config(selected, variant, attention_opts=getattr(model_options, "attention_opts", None))
        timing_disabled = config.get('experimental_bf16_attention',False) and not (diagnose_trap or diagnose_q4 or diagnose_mixed)
        if timing_disabled:
            status.update(measurement='operator_correctness_probe' if probe_only else 'service_correctness_and_passive_counters',
                          performance_acceptance='not_run_user_requested')
        if diagnose_guard_enabled(config):
            if variant == "native" or probe_only:
                raise ValueError("--diagnose-trap requires an OSCAR service, not native or probe-only")
            status.update(measurement="guard_diagnostic", performance_acceptance="invalid_diagnostic")
        if type(config.get("experimental_current_only", False)) is not bool:
            raise ValueError("experimental_current_only must be an explicit boolean")
        status["optimizations"] = variant_features(config)
        status["model_resolution"] = config["model_resolution"]
        effective_path = log_dir / "effective-target.json"
        atomic_json(effective_path, config)
        status["target_config"] = {"original": str(config_path),
            "original_sha256": hashlib.sha256(original).hexdigest(),
            "effective": str(effective_path),
            "effective_sha256": hashlib.sha256(effective_path.read_bytes()).hexdigest()}
        if config.get("diagnostic_device_timing") is True or config.get("profiler_config") is not None:
            raise ValueError("passive observation requires unarmed debug/profiler configuration")
        identity = _source_identity(variant, config)
        status["source_identity"] = identity
        env = target_env(config)
        for key in _DEBUG_ENV:
            env.pop(key, None)
        env.update(OSCAR_TARGET_CONFIG=str(effective_path), OSCAR_TERMINAL_LOG_MODE="compact",
                   PYTHONUNBUFFERED="1", OSCAR_PASSIVE_VARIANT=variant)
        if variant == "native":
            env["OSCAR_ENABLED"] = "0"
        control = log_dir / "passive-control.json"
        control.unlink(missing_ok=True)
        if timing_disabled:
            env.pop('OSCAR_PASSIVE_TIMING_CONTROL',None)
        else:
            env["OSCAR_PASSIVE_TIMING_CONTROL"] = str(control)
        _terminal(f"[oscar] OBSERVE_START variant={variant} devices={','.join(map(str,config['devices']))} "
                  f"port={config['port']} log={log_dir} user_load_only=true")
        _terminal("[oscar] PERF_RUNTIME_CONFIG "+json.dumps(runtime_feature_summary(config,variant),
                  sort_keys=True,separators=(",",":")))
        _terminal("[oscar] MODEL_SELECTION " + json.dumps(config["model_resolution"],
                  sort_keys=True, separators=(",", ":")))
        with _temporary_process_context(env, sys.argv):
            for key in _DEBUG_ENV:
                os.environ.pop(key, None)
            if timing_disabled:
                os.environ.pop('OSCAR_PASSIVE_TIMING_CONTROL',None)
            current_phase = "preflight"
            with live_log(log_dir / "preflight-console.log", mode="compact") as preflight:
                with redirect_stdout(preflight), redirect_stderr(preflight):
                    _preflight(effective_path, config, env, log_dir, status, variant)
                    if variant == "candidate":
                        if config.get("experimental_official_math", False):
                            _official_attention_gate(effective_path, config, env, log_dir, status)
                        elif config.get("experimental_aligned_math", False):
                            _aligned_attention_gate(effective_path, config, env, log_dir, status)
                        elif config.get("experimental_bf16_attention", False):
                            _bf16_attention_gate(effective_path, config, env, log_dir, status)
                        else:
                            _candidate_gate(effective_path, config, env, log_dir, status)
                            _fast_unpack_gate(effective_path, config, env, log_dir, status)
                            if config.get("experimental_mixed_cv", False):
                                _mixed_optimization_gate(effective_path, config, env, log_dir, status)
                        if config.get("experimental_striped_cache", False) and not config.get("experimental_aligned_math", False):
                            _striped_cache_gate(effective_path, config, env, log_dir, status)
                        if diagnose_q4:
                            _q4_diagnostic(effective_path, config, env, log_dir, status)
                        if diagnose_mixed and not config.get("experimental_mixed_cv", False):
                            _mixed_diagnostic(effective_path, config, env, log_dir, status)
                    if config.get("experimental_prepare_reuse", False):
                        _mixed_prepare_reuse_gate(effective_path, config, env, log_dir, status)
                    if not config.get("experimental_bf16_attention", False):
                        if config.get("experimental_c4_member_pipeline", False):
                            _c4_member_pipeline_gate(effective_path, config, env, log_dir, status)
                        if config.get("experimental_c16_member_pipeline", False):
                            _c16_member_pipeline_gate(effective_path, config, env, log_dir, status)
                        if config.get("experimental_c16_l1_reuse", False):
                            _c16_l1_reuse_gate(effective_path, config, env, log_dir, status)
                        if config.get("experimental_decode_bundle", False):
                            _decode_bundle_gate(effective_path, config, env, log_dir, status)
                        if config.get("experimental_mdl_decode", False):
                            _mdl_decode_gate(effective_path, config, env, log_dir, status)
                        if config.get("experimental_hybrid_l1_decode", False):
                            _hybrid_l1_decode_gate(effective_path, config, env, log_dir, status)
                    if (config.get("enable_prefix_caching", True)
                            and config.get("experimental_striped_cache", False)):
                        _prefix_cache_gate(effective_path, config, env, log_dir, status)
                    if config.get("experimental_current_only", False):
                        _current_only_gate(effective_path, config, env, log_dir, status)
                    if config.get("experimental_first_mtp_current_fia", False):
                        _first_mtp_current_gate(effective_path, config, env, log_dir, status)
                    if config.get("experimental_mixed_decode_split", False):
                        _mixed_decode_split_gate(effective_path, config, env, log_dir, status)
                    if config.get("experimental_request_windows", False):
                        _request_window_gate(effective_path, config, env, log_dir, status)
            if probe_only:
                status.update(status="operator_probes_passed", service_started=False,
                              performance_acceptance="not_run_user_requested" if config.get("experimental_bf16_attention",False) else "operator_only_not_end_to_end")
                atomic_json(log_dir / "status.json", status)
                _terminal(f"[oscar] OBSERVE_PROBE_DONE variant={variant} service_started=false "
                          f"report={log_dir / 'status.json'}")
                return 0
            current_phase = "serve"
            before = read_npu_resources(config, log_dir=log_dir / "resources-before", timeout=30)
            try:
                with live_log(log_dir / "console.log", mode="compact") as console:
                    with redirect_stdout(console), redirect_stderr(console):
                        with managed_server(config, effective_path, log_dir=log_dir / "serve",
                                            lifecycle=status.setdefault("server", {}),
                                            native=variant == "native") as server:
                            if not timing_disabled:
                                atomic_json(control, {"enabled": True, "run_id": log_dir.name,
                                                      "variant": variant})
                            status["status"] = "observer_starting"
                            atomic_json(log_dir / "status.json", status)
                            from benchmarks.passive import observe
                            stop, observer_ready = threading.Event(), threading.Event()
                            observer_report: dict = {}
                            summary_path = log_dir / "summary.json"
                            def window_done(_index, window):
                                if timing_disabled:
                                    observer_report['latest_step_status']='not_run_user_requested'
                                    _terminal(f"[oscar] OBSERVE_COUNTERS running={window.get('peak_observed_running')} "
                                              f"waiting={window.get('peak_observed_waiting')} performance=not_run_user_requested")
                                    return
                                evidence = _step_summary(server.trace_dir, summary_path, variant)
                                observer_report["latest_step_status"] = evidence["status"]
                                mtp = window.get("mtp_delta", {})
                                if _index == 0:
                                    _terminal(f"[oscar] OBSERVE_WINDOW_DONE variant={variant} "
                                              f"running={window.get('peak_observed_running')} "
                                              f"waiting={window.get('peak_observed_waiting')} "
                                              f"kv_metric={window.get('peak_observed_kv_cache_usage_perc')} "
                                              f"preemptions={window.get('preemptions_delta')} "
                                              f"accepted={mtp.get('vllm:spec_decode_num_accepted_tokens')} "
                                              f"drafted={mtp.get('vllm:spec_decode_num_draft_tokens')} "
                                              f"step_status={evidence['status']} {_headline(evidence)} "
                                              f"summary={summary_path}")
                            def worker():
                                observer_report["metrics"] = observe(server.base_url,
                                    output=log_dir / "external-load.json", stop=stop,
                                    ready=observer_ready,
                                    sample_interval=1.0, idle_seconds=15.0,
                                    variant="native" if variant == "native" else "oscar",
                                    on_window_end=window_done, announce_ready=False)
                            thread = threading.Thread(target=worker, daemon=True,
                                                      name="oscar-passive-observer")
                            thread.start()
                            try:
                                if not observer_ready.wait(10) or not thread.is_alive():
                                    raise RuntimeError("passive /metrics observer did not establish an idle baseline")
                                status["status"] = "serving"
                                atomic_json(log_dir / "status.json", status)
                                _terminal(f"[oscar] OBSERVE_READY variant={variant} "
                                          f"url={server.base_url}/v1/chat/completions "
                                          f"model={config['served_model_name']} "
                                          f"observer={log_dir / 'external-load.json'}")
                                while True:
                                    server.check_alive()
                                    if not thread.is_alive():
                                        raise RuntimeError(f"passive observer exited: {observer_report}")
                                    time.sleep(0.25)
                            except KeyboardInterrupt:
                                status["status"] = "stopping"
                            finally:
                                stop.set(); thread.join(timeout=8)
                                if not timing_disabled:
                                    atomic_json(control, {"enabled": False, "run_id": log_dir.name,
                                                          "variant": variant})
                                status["external_observation"] = observer_report.get("metrics", {
                                    "status": "missing", "reason": "observer did not finish"})
                                status["step_evidence"] = {"status": "cleanup_pending",
                                    "report": str(summary_path)}
                                atomic_json(log_dir / "status.json", status)
            finally:
                try:
                    release = wait_for_release(config, before, log_dir=log_dir / "resources-after",
                        timeout=float(config.get("resource_release_timeout_seconds", 30)),
                        tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE))
                except BaseException as resource_error:
                    # Do not replace a server failure/exit code with a second
                    # observer exception raised during cleanup.
                    release = {"status": "failed", "reason":
                        f"{type(resource_error).__name__}: {resource_error}"}
                status["resource_release"] = release
                trace_path = status.get("server", {}).get("trace_dir")
                if timing_disabled:
                    status['step_evidence']={'status':'not_run_user_requested','scope':'NPU_event_timing_disabled'}
                elif isinstance(trace_path, str):
                    try:
                        status["step_evidence"] = _step_summary(
                            Path(trace_path), log_dir / "summary.json", variant)
                    except BaseException as summary_error:
                        status["step_evidence"] = {"status": "missing", "reason":
                            f"{type(summary_error).__name__}: {summary_error}",
                            "report": str(log_dir / "summary.json")}
                else:
                    status["step_evidence"] = {"status": "missing", "reason":
                        "server_trace_dir_missing"}
                atomic_json(log_dir / "status.json", status)
            if status["server"].get("cleanup_complete") is not True or release.get("status") != "passed":
                raise RuntimeError("owned server cleanup or NPU resource release failed")
            status["status"] = "stopped"
            atomic_json(log_dir / "status.json", status)
            _terminal(f"[oscar] OBSERVE_STOPPED variant={variant} cleanup=passed report={log_dir / 'status.json'}")
            return 0
    except BaseException as error:
        rc = getattr(error, "returncode", 130 if isinstance(error, KeyboardInterrupt) else 1)
        status.update(status="failed", failed_phase=getattr(error, "phase", current_phase),
                      error=f"{type(error).__name__}: {error}", returncode=rc)
        atomic_json(log_dir / "status.json", status)
        with (log_dir / "failure.log").open("w") as stream:
            traceback.print_exception(error, file=stream)
        traceback.print_exception(error, file=sys.stderr)
        _terminal(f"[oscar] OBSERVE_FAILED phase={status['failed_phase']} rc={rc} "
                  f"report={log_dir / 'status.json'}", error=True)
        return rc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/target.json")
    parser.add_argument("--variant", choices=("baseline", "candidate", "native"), default="candidate")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=None,
                        help="pass the native prefix-cache switch; disabled by default on aisbench-stable")
    parser.add_argument("--probe-only", action="store_true",
                        help="finish after candidate operator/graph/latency gates; do not start a model")
    parser.add_argument("--diagnose-q4", action="store_true",
                        help="also rerun the established native q4/profile diagnostic; normally reuse prior evidence")
    parser.add_argument("--diagnose-mixed", action="store_true",
                        help="mixed shapes are included in the candidate optimization gate; retains the legacy diagnostic for older presets")
    parser.add_argument("--diagnose-trap", action="store_true",
                        help="attribute guard site/family/code with host sync and eager service; timings are invalid for performance")
    add_offload_option(parser)
    add_model_arguments(parser)
    add_attention_options(parser)
    args = parser.parse_args(argv)
    log_dir = (args.log_dir or ROOT / "logs" / ("observe-" + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S.%fZ"))).resolve()
    if args.plan:
        selected = json.loads(args.config.read_text())
        selected = apply_model_options(selected, args)
        if args.enable_prefix_caching is not None:
            selected["enable_prefix_caching"] = args.enable_prefix_caching
        if args.diagnose_trap:
            selected["diagnose_guard"] = True
        selected = select_offload(selected, args.kv_offload)
        config = variant_config(selected, args.variant, attention_opts=args.attention_opts)
        from .device_config import validate_placement
        validate_placement(config)
        diagnostic = diagnose_guard_enabled(config)
        if diagnostic and (args.variant == "native" or args.probe_only):
            parser.error("--diagnose-trap requires an OSCAR service, not native or probe-only")
        phases = ["install", "signed_operator_gate" if args.variant != "native" else "native_start"]
        if args.variant == "candidate":
            if config.get("experimental_official_math", False):
                phases.append("official_rotation_merge_precision_error_graph_gate")
            elif config.get("experimental_aligned_math", False):
                phases.append("aligned_codec_rotation_attention_precision_error_graph_gate")
            elif config.get("experimental_bf16_attention", False):
                phases.append("bf16_attention_precision_error_graph_gate")
            else:
                phases += ["candidate_operator_graph_latency_gates", "fast_unpack_gate"]
                if config.get("experimental_mixed_cv", False):
                    phases.append("mixed_optimization_gate")
            if config.get("experimental_striped_cache", False) and not config.get("experimental_aligned_math", False):
                phases.append("striped_cache_gate")
            if args.diagnose_q4:
                phases.append("q4_native_comparison_and_profile")
            if args.diagnose_mixed and not config.get("experimental_mixed_cv", False):
                phases.append("mixed_cv_current_fia_merge_diagnostic")
        for flag,phase_name in (
            ("experimental_prepare_reuse","mixed_prepare_reuse_gate"),
            ("experimental_c4_member_pipeline","c4_member_pipeline_gate"),
            ("experimental_c16_member_pipeline","c16_member_pipeline_gate"),
            ("experimental_c16_l1_reuse","c16_l1_reuse_gate"),
            ("experimental_decode_bundle","decode_bundle_gate"),
            ("experimental_mdl_decode","mdl_decode_gate"),
            ("experimental_hybrid_l1_decode","hybrid_l1_decode_gate"),
            ("experimental_current_only","current_only_gate"),
            ("experimental_first_mtp_current_fia","first_mtp_current_gate"),
            ("experimental_mixed_decode_split","mixed_decode_split_gate"),
            ("experimental_request_windows","request_window_gate")):
            old_math = flag in {"experimental_c4_member_pipeline", "experimental_c16_member_pipeline",
                "experimental_c16_l1_reuse", "experimental_decode_bundle", "experimental_mdl_decode", "experimental_hybrid_l1_decode"}
            if config.get(flag,False) and not (old_math and config.get("experimental_bf16_attention",False)):
                phases.append(phase_name)
        if config.get("enable_prefix_caching", True) and config.get("experimental_striped_cache", False):
            phases.append("prefix_cache_gate")
        if not args.probe_only:
            phases += ["managed_service_health", "external_metrics_and_bounded_async_events"]
        print(json.dumps({"variant": args.variant, "devices": config["devices"],
            "model_resolution": config["model_resolution"],
            "optimizations": variant_features(config),
            "runtime_selection": runtime_feature_summary(config,args.variant),
            "diagnose_trap": diagnostic, "vllm_argv": serve_argv(config),
            "inference_requests_generated": 0,
            "measurement": "guard_diagnostic" if diagnostic else (
                ("operator_correctness_probe" if config.get("experimental_bf16_attention",False) else "operator_microprobe") if args.probe_only else
                "service_correctness_and_passive_counters" if config.get("experimental_bf16_attention",False) else "passive_external_only"),
            "probe_only": args.probe_only, "model_will_start": not args.probe_only,
            "phases": phases}, indent=2))
        return 0
    return run(args.config, log_dir, args.variant, probe_only=args.probe_only,
               diagnose_q4=args.diagnose_q4, diagnose_mixed=args.diagnose_mixed,
               enable_prefix_caching=args.enable_prefix_caching, diagnose_trap=args.diagnose_trap,
               model_options=args)


if __name__ == "__main__":
    raise SystemExit(main())
