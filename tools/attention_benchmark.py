"""Run one existing AISBench command within a candidate's observation window."""
import argparse
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .phase import atomic_json


COUNTS = {
    "Total Requests": "requests", "Success Requests": "success", "Failed Requests": "failed",
    "Total Input Tokens": "input_tokens", "Total Generated Tokens": "generated_tokens",
}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def benchmark_metrics(lines):
    result = {}
    for line in lines:
        cells = [s.strip() for s in ANSI.sub("", line).split("│")[1:-1]]
        if len(cells) != 3 or cells[1] != "total":
            continue
        label, _, value = cells
        if label == "Benchmark Duration":
            amount, unit = value.split()
            if unit not in {"ms", "s"}:
                raise ValueError(f"unsupported Benchmark Duration unit: {unit}")
            field, number = "duration_s", float(amount) / (1000 if unit == "ms" else 1)
            if not math.isfinite(number) or number <= 0:
                raise ValueError("invalid Benchmark Duration")
        elif label in COUNTS:
            field, number = COUNTS[label], int(value)
            if number < 0:
                raise ValueError(f"negative {label}")
        else:
            continue
        if field in result:
            raise ValueError(f"duplicate {label}: supply a single AISBench task")
        result[field] = number
    missing = (set(COUNTS.values()) | {"duration_s"}) - result.keys()
    if missing:
        raise ValueError(f"incomplete AISBench Common Metric table: {sorted(missing)}")
    if result["requests"] <= 0 or result["requests"] != result["failed"] + result["success"]:
        raise ValueError("inconsistent AISBench request counts")
    result["output_tok_s"] = result["generated_tokens"] / result["duration_s"]
    return result


def wait_for(path, identity, timeout):
    deadline = time.monotonic() + timeout
    while True:
        if path.is_file():
            message = json.loads(path.read_text())
            if all(message.get(k) == v for k, v in identity.items()):
                return message
        if time.monotonic() >= deadline:
            raise TimeoutError(f"no matching {path.name} after {timeout:g}s")
        time.sleep(.2)


def run(directory, command, timeout):
    directory = directory.resolve()
    manifest = json.loads((directory / "attention-observation.json").read_text())
    run_id = manifest["run_id"]
    if manifest.get("schema") != 1 or not isinstance(run_id, str) or not run_id:
        raise ValueError("invalid attention-observation.json")
    identity = dict(run_id=run_id, benchmark_id=str(uuid.uuid4()))
    with (directory / "attention-client.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another AISBench client already owns this observation window") from exc
        client_log = directory / f"aisbench-{identity['benchmark_id']}.log"
        print(f"[oscar] AISBENCH_BEGIN run_id={run_id} benchmark_id={identity['benchmark_id']} log={client_log}", flush=True)
        atomic_json(directory / "attention-begin.json", identity)
        receipt = {**identity, "status": "error"}
        rc = 1
        try:
            ready = wait_for(directory / "attention-ready.json", identity, timeout)
            if ready.get("status") != "ready":
                raise RuntimeError(f"service could not open observation window: {ready}")
            layer = ready.get("layer")
            if layer:
                detail = f"layer={layer} tp_rank={ready.get('tp_rank')}"
            else:
                reason = ready.get("observation_error", "sample_layer_unavailable")
                detail = f"coverage=unavailable reason={reason}"
            print(f"[oscar] AISBENCH_OBSERVATION run_id={run_id} benchmark_id={identity['benchmark_id']} "
                  f"{detail} serve_log={directory / 'serve.log'}", flush=True)
            with client_log.open("x", encoding="utf-8") as log:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace", start_new_session=True) as child:
                    try:
                        for line in child.stdout:
                            print(line, end="", flush=True)
                            log.write(line)
                        rc = child.wait()
                    except BaseException:
                        if child.poll() is None:
                            os.killpg(child.pid, signal.SIGTERM)
                            try:
                                child.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                        raise
            if rc == 0:
                with client_log.open(encoding="utf-8") as log:
                    receipt.update(benchmark_metrics(log), status="complete")
            else:
                receipt["error"] = f"AISBench exited with {rc}"
        except BaseException as exc:
            receipt["error"] = str(exc)
            raise
        finally:
            atomic_json(directory / "attention-end.json", receipt)
        try:
            summary = wait_for(directory / "attention-summary.json", identity, timeout)
        except TimeoutError:
            if rc:
                return rc if rc >= 0 else 128 - rc
            raise
        print("[oscar] AISBENCH_END " + json.dumps({**identity, "observation": summary.get("status"),
              "aisbench": receipt, "summary_path": str(directory / "attention-summary.json")},
              ensure_ascii=False), flush=True)
        return rc if rc >= 0 else 128 - rc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120, help="seconds per service handshake")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("supply a positive timeout and -- followed by the existing AISBench command")
    try:
        return run(args.run_dir, command, args.timeout)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"[oscar] AISBENCH_OBSERVATION_FAILED {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
