"""Join one completed AISBench client receipt to a bounded worker observation."""
import asyncio
import json
import math
import os
from pathlib import Path
from uuid import uuid4

from tools.phase import atomic_json
from .attention_options import FLAGS


def prepare_run(directory, env, config):
    run_id = uuid4().hex
    env["OSCAR_ATTENTION_RUN_DIR"] = str(directory)
    env["OSCAR_ATTENTION_RUN_ID"] = run_id
    manifest = {"schema": 1, "run_id": run_id,
                "options": {str(i): bool(config.get(name)) for i, name in FLAGS.items()}}
    atomic_json(directory / "attention-observation.json", manifest)
    print(f"[oscar] ATTENTION_RUN run_id={run_id} run_dir={directory} scope=target_full_layer_tp0", flush=True)


def read_message(path, run_id):
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if (isinstance(data, dict) and data.get("run_id") == run_id
            and isinstance(data.get("benchmark_id"), str) and data["benchmark_id"]):
        return data
    return None


def make_summary(receipt, sample, admitted, options):
    errors = set(sample.get("coverage_errors", []))
    if sample.get("error"):
        errors.add(sample["error"])
    success = receipt.get("success")
    requests = receipt.get("requests")
    failed = receipt.get("failed")
    duration = receipt.get("duration_s")
    generated = receipt.get("generated_tokens")
    valid = (receipt.get("status") == "complete" and type(duration) in (int, float)
             and math.isfinite(duration) and duration > 0 and type(generated) is int and generated >= 0
             and type(requests) is int and requests > 0 and type(failed) is int and failed >= 0
             and type(success) is int and success > 0 and success + failed == requests)
    if not valid:
        errors.add("invalid_or_failed_client_receipt")
    elif failed or success != admitted:
        errors.add("request_coverage_mismatch")
    if not sample.get("error"):
        routes = sample.get("opt2") or {}
        if not any(routes.get(f"q_{r}", 0) for r in ("contiguous", "bypass", "copied")):
            errors.add("no_target_projection_observed")
        if (options["3"] or options["4"]) and not sample.get("visited_writer_records"):
            errors.add("no_target_writer_observed")
    projection_errors = {"no_target_projection_observed", "unobserved_projection_graph"}
    writer_errors = {"invalid_writer_counters", "no_target_writer_observed"}
    common_errors = errors - projection_errors - writer_errors
    summary = {
        "schema": 1, "run_id": receipt["run_id"], "benchmark_id": receipt["benchmark_id"],
        "coverage_errors": sorted(errors), "enabled": options,
        "scope": "target_full_layer_tp0", "layer": sample.get("layer"),
        "admitted_requests": admitted, "per_opt_e2e_saved_s": "unmeasured",
        "benchmark": {k: receipt.get(k) for k in ("requests", "success", "failed", "duration_s",
                                                   "input_tokens", "generated_tokens", "output_tok_s")} if valid else None,
    }
    coverage = {}
    for option in ("2", "3", "4"):
        writer_absent = option in ("3", "4") and not (options["3"] or options["4"])
        option_errors = errors & (projection_errors if option == "2" else writer_errors)
        coverage[option] = ("unavailable" if common_errors or option_errors
                            else "disabled" if writer_absent else "complete")
        summary["opt" + option] = sample["opt" + option] if coverage[option] == "complete" else None
    summary["coverage"] = coverage
    summary["status"] = ("complete" if "unavailable" not in coverage.values()
                         else "partial" if "complete" in coverage.values() else "unavailable")
    if not common_errors:
        for key in ("visited_writer_records", "graph_replays", "eager_projection_calls"):
            summary[key] = sample.get(key)
    return summary


def print_summary(summary):
    identity = f"run_id={summary['run_id']} benchmark_id={summary['benchmark_id']}"
    for option in ("2", "3", "4"):
        values = summary["opt" + option]
        metrics = (" ".join(f"{k}={v}" for k, v in values.items()) if values is not None
                   else f"coverage={summary['coverage'][option]}")
        print(f"[oscar] attention_opt={option} {identity} enabled={int(summary['enabled'][option])} "
              f"layer={summary['layer']} tp_rank=0 {metrics}", flush=True)
    metrics = summary["benchmark"] or {}
    print(f"[oscar] attention_aisbench {identity} status={summary['status']} "
          f"duration_s={metrics.get('duration_s', 'unavailable')} "
          f"output_tok_s={metrics.get('output_tok_s', 'unavailable')} "
          f"requests={metrics.get('requests', 'unavailable')} failed={metrics.get('failed', 'unavailable')} "
          f"per_opt_e2e_saved_s=unmeasured coverage_errors={','.join(summary['coverage_errors']) or 'none'}",
          flush=True)


async def worker_sample(engine, action, run_id, trial):
    outputs = await engine.collective_rpc("oscar_attention_observation", timeout=90,
                                          args=(action, run_id, trial))
    samples = [row for row in outputs if row is not None]
    if len(samples) != 1 or not isinstance(samples[0], dict):
        return {"error": "missing_or_multiple_tp0_workers"}
    return samples[0]


async def watch(engine, directory, run_id):
    options = json.loads((directory / "attention-observation.json").read_text())["options"]
    last_trial = None
    while True:
        await asyncio.sleep(0.5)
        begin = await asyncio.to_thread(read_message, directory / "attention-begin.json", run_id)
        if not begin or begin["benchmark_id"] == last_trial:
            continue
        last_trial = begin["benchmark_id"]
        identity = {"run_id": run_id, "benchmark_id": last_trial}
        try:
            if engine._client_count != 1 or engine.get_num_unfinished_requests():
                raise ValueError("requires_one_idle_api_frontend")
            before = getattr(engine, "_oscar_num_admitted", 0)
            try:
                started = await worker_sample(engine, "begin", run_id, last_trial)
            except Exception as exc:
                started = {"error": str(exc)}
            if engine.get_num_unfinished_requests() or getattr(engine, "_oscar_num_admitted", 0) != before:
                raise ValueError("service_received_traffic_during_start")
        except Exception as exc:
            atomic_json(directory / "attention-ready.json", {**identity, "status": "error", "error": str(exc)})
            print(f"[oscar] attention_aisbench run_id={run_id} benchmark_id={last_trial} "
                  f"status=unavailable start_error={exc}", flush=True)
            continue
        fields = {"observation_error": started["error"]} if started.get("error") else started
        atomic_json(directory / "attention-ready.json", {**identity, "status": "ready", **fields})
        while True:
            await asyncio.sleep(0.5)
            receipt = await asyncio.to_thread(read_message, directory / "attention-end.json", run_id)
            if receipt and receipt["benchmark_id"] == last_trial:
                break
            # An interrupted client may leave BEGIN with no matching END.
            # Its replacement owns the client lock and has a fresh trial ID.
            newer = await asyncio.to_thread(read_message, directory / "attention-begin.json", run_id)
            if newer and newer["benchmark_id"] != last_trial:
                break
        if not receipt or receipt["benchmark_id"] != last_trial:
            continue
        try:
            sample = started if started.get("error") else await worker_sample(engine, "end", run_id, last_trial)
            if engine.get_num_unfinished_requests():
                sample["error"] = "requests_still_active_at_end"
        except Exception as exc:
            sample = {"error": str(exc)}
        admitted = getattr(engine, "_oscar_num_admitted", 0) - before
        summary = make_summary(receipt, sample, admitted, options)
        atomic_json(directory / "attention-summary.json", summary)
        print_summary(summary)


def start_watcher(engine):
    if getattr(engine, "_oscar_attention_watcher", None) is None:
        task = asyncio.get_running_loop().create_task(watch(
            engine, Path(os.environ["OSCAR_ATTENTION_RUN_DIR"]), os.environ["OSCAR_ATTENTION_RUN_ID"]))
        engine._oscar_attention_watcher = task


def stop_watcher(engine):
    task = getattr(engine, "_oscar_attention_watcher", None)
    if task is not None and not task.done() and not task.get_loop().is_closed():
        task.get_loop().call_soon_threadsafe(task.cancel)
