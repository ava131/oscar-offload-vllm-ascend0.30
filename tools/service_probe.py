# Archive G21/G22/G31/#27/#50-52/#68/#72-78/#84/#94-95/#117: owned server
# lifecycle, bounded real requests, per-rank route/graph evidence, always-final
# logs and release accounting. #118/#122: only current owned-PID CANN plog evidence.
# #129: per-request wall deadlines, active progress and visible cleanup stages.
# #34/#36/#132: an unobserved native scheduler budget has no inferred step floor.
# #137-#139: synthetic 20-30K concurrency diagnostics preserve workload
# identity and distinguish client timing from NPU device time; the retired
# 16K concurrency ladder is not a performance acceptance result.
# #139: 64-token synthetic output separates decode SSE events while the
# mandatory 16-token functional service gates remain intact.
# #133/#140-#142: a separately marked same-server NPU-event diagnostic may
# follow the uninstrumented K4 batch; the native HTTP profiler is excluded.
# #94/#95/#125/#133: quiet startup still exposes worker failures immediately;
# a living API-server parent does not prove its workers initialized correctly.
"""Exercise the configured tensor-parallel MTP service and preserve per-rank evidence."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

from .npu_resources import DEFAULT_RELEASE_TOLERANCE, read_npu_resources, wait_for_release
from .phase import atomic_json, cleanup_group, live_log, terminal_line
from .plog import OwnedProcessGroup, attach_plog
from .prepare_rotations import model_geometry
from .target_cli import ROOT, serve_argv, target_env, diagnose_guard_enabled

PROMPT_SENTENCE = (
    "A small research team records river levels each morning. "
    "They compare the measurements carefully, explain changes, and preserve the original observations. "
)
PROBE_LENGTHS = (128, 16384, 32768, 50000)
MIN_OUTPUT_TOKENS = 16
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
REQUEST_HEARTBEAT_SECONDS = 15.0
QUIET_STARTUP_HEARTBEAT_SECONDS = 60.0

# Native worker_busy_loop logs this and continues after a failed startup RPC:
# references/vllm/vllm/v1/executor/multiproc_executor.py:978-993.  Generic ERROR,
# WARNING and Traceback lines alone are not proof of a fatal startup failure.
_STARTUP_FATAL = re.compile(
    r"WorkerProc hit an exception\.|"
    r"Worker proc .+ died unexpectedly, shutting down executor\.|"
    r"EngineCore failed to start\.|Engine core initialization failed|"
    r"EngineDeadError:|!!!!!!! Segfault encountered !!!!!!!"
)
_STARTUP_EXCEPTION = re.compile(r"\b[A-Za-z_][\w.]*(?:Error|Exception): .+")
_STARTUP_TRACE_DRAIN_SECONDS = 0.5


class _QuietStartupLog:
    """Incremental, bounded log observation; no device access or child pipes.

    Keep all bytes in the existing regular log file.  Observe explicit native
    worker/engine failure markers even when the parent remains alive; briefly
    collect their traceback before the usual owned-process cleanup.  Do not
    treat recoverable logger ERRORs or background-thread tracebacks as fatal.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.pending = b""
        self.lines = deque(maxlen=96)
        self.latest = "no child output yet"
        self.failure = None
        self.failure_at = None
        self.cause = None

    def refresh(self):
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            block = stream.read(1024 * 1024)
            self.offset = stream.tell()
        data = self.pending + block
        lines = data.split(b"\n")
        self.pending = lines.pop()[-8192:]
        for raw in lines:
            line = raw.decode("utf-8", errors="replace").replace("\r", " ").strip()
            if not line or line.startswith(("START owned_service", "STARTUP_WAIT ",
                                             "SERVICE_ERROR ", "SERVICE_RESULT ")):
                continue
            self.lines.append(line[:1024])
            self.latest = line[:400]
            marker = _STARTUP_FATAL.search(line)
            if marker and self.failure is None:
                self.failure = marker.group(0)
                self.failure_at = time.monotonic()
            if self.failure is not None:
                exception = _STARTUP_EXCEPTION.search(line)
                if exception:
                    self.cause = exception.group(0)[:1024]

    def check(self, lifecycle):
        self.refresh()
        if self.failure is None or time.monotonic() - self.failure_at < _STARTUP_TRACE_DRAIN_SECONDS:
            return
        # Bound the immediate display independently of the durable full log.
        excerpt = []
        size = 0
        for line in reversed(self.lines):
            encoded = len(line.encode("utf-8")) + 1
            if size + encoded > 16 * 1024 or len(excerpt) >= 64:
                break
            excerpt.append(line)
            size += encoded
        excerpt.reverse()
        lifecycle["startup_failure"] = {
            "marker": self.failure, "cause": self.cause,
            "log": str(self.path), "excerpt": excerpt,
        }
        _terminal(f"[oscar] STARTUP_FAILED {self.failure} cause={self.cause or 'see traceback'} log={self.path}", stderr=True)
        _terminal("[oscar] STARTUP_ERROR_EXCERPT_BEGIN", stderr=True)
        for line in excerpt:
            _terminal(line, stderr=True)
        _terminal("[oscar] STARTUP_ERROR_EXCERPT_END", stderr=True)
        raise ServiceProbeError(
            f"owned vLLM worker failed during startup: {self.failure} "
            f"cause={self.cause or 'see traceback'}; log={self.path}"
        )


def _quiet_startup_progress(server, observer, started, last_health_error):
    """At most two bounded lines per minute; host progress is not NPU completion."""
    progress = worker_progress(server)
    server.lifecycle["startup_worker_progress"] = progress
    server.lifecycle["startup_latest_log"] = observer.latest
    display = [{**entry, "event": entry.get("event") or entry.get("phase") or entry.get("state")}
               for entry in progress]
    _terminal(f"[oscar] waiting for service health elapsed={time.monotonic()-started:.0f}s "
              f"workers={compact_workers(display)[:1200]} log={server.log}")
    _terminal(f"[oscar] startup latest={observer.latest} health={str(last_health_error)[:200]}")

_PRINT_LOCK = threading.Lock()


def _terminal(line, *, stderr=False):
    # Mixed-phase request threads print concurrently; keep each line whole.
    with _PRINT_LOCK:
        terminal_line(line, stderr=stderr)


class ServiceProbeError(RuntimeError):
    pass


def _positive_time(config, name, default):
    value = float(config.get(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _remaining(deadline, maximum):
    seconds = min(maximum, deadline - time.monotonic())
    if seconds <= 0:
        raise TimeoutError("whole-service probe exceeded its configured phase bound")
    return seconds


def _http(url, *, payload=None, timeout=5.0):
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    request = urllib.request.Request(url, data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    # A localhost service must not be routed through an inherited HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            status = response.status
    except urllib.error.HTTPError as error:
        body = error.read(65536).decode("utf-8", errors="replace")
        raise ServiceProbeError(f"HTTP {error.code} from {url}: {body}") from error
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ServiceProbeError(f"response from {url} exceeded {MAX_RESPONSE_BYTES} bytes")
    if status != 200:
        raise ServiceProbeError(f"HTTP {status} from {url}")
    return raw.decode("utf-8")


def exact_prompt(tokenizer, length):
    if type(length) is not int or length < 1:
        raise ValueError("prompt length must be a positive integer")
    piece = tokenizer.encode(PROMPT_SENTENCE, add_special_tokens=False)
    if not isinstance(piece, list) or not piece or any(type(x) is not int or x < 0 for x in piece):
        raise ServiceProbeError("local tokenizer did not produce a nonempty token ID sequence")
    return (piece * ((length + len(piece) - 1) // len(piece)))[:length]


def load_tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model), trust_remote_code=True, local_files_only=True)


def _bind_host(host):
    return "127.0.0.1" if host in {"0.0.0.0", ""} else "::1" if host == "::" else host


def _assert_port_free(host, port):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as error:
            raise ServiceProbeError(f"configured address {host}:{port} is already in use; no existing process was touched") from error


@dataclass
class Server:
    process: subprocess.Popen
    base_url: str
    log: Path
    trace_dir: Path
    lifecycle: dict
    ownership: OwnedProcessGroup | None = None

    def check_alive(self):
        if self.ownership is not None:
            self.ownership.refresh()
            self.lifecycle["owned_pids"] = sorted(self.ownership.pids)
            if self.ownership.error is not None:
                self.lifecycle["pid_observation_error"] = self.ownership.error
        code = self.process.poll()
        if code is not None:
            raise ServiceProbeError(f"owned vLLM server exited rc={code}; log={self.log}")


@contextmanager
def managed_server(config, config_path, *, log_dir, lifecycle=None, command=None, native=False,
                   quiet=False):
    """Launch one owned process group; cleanup also runs before failed startup.

    ``command`` is dependency injection for subprocess fault tests; the CLI
    never accepts an alternate command or a replacement inference backend.
    ``quiet`` is opt-in for the bounded timer diagnostic: preserve every child
    byte in server.log, show bounded progress and fail on explicit worker errors.
    Existing deployment callers retain their live terminal stream.
    """
    log_dir = Path(log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    lifecycle = {} if lifecycle is None else lifecycle
    trace_dir = log_dir / f"trace-{uuid.uuid4().hex}"
    trace_dir.mkdir()
    if native:
        config = dict(config)
        config.pop("kv_offload", None)
    environment = target_env(config)
    environment["OSCAR_TRACE_DIR"] = str(trace_dir)
    environment["OSCAR_TARGET_CONFIG"] = str(Path(config_path).resolve())
    if not native and config.get("diagnostic_device_timing") is True:
        environment["OSCAR_DEVICE_TIMING_CONTROL"] = str(trace_dir / "device-timing-control.json")
    else:
        environment.pop("OSCAR_DEVICE_TIMING_CONTROL", None)
    environment["PYTHONUNBUFFERED"] = "1"
    command = list(command) if command is not None else [sys.executable, "-m", "tools.target_cli",
        "--config", str(Path(config_path).resolve()), *(["--native"] if native else [])]
    host, port = str(config["host"]), int(config["port"])
    if not 0 < port < 65536:
        raise ValueError("configured service port is outside 1..65535")
    _assert_port_free(host, port)
    health_host = _bind_host(host)
    base_url = f"http://{'[' + health_host + ']' if ':' in health_host else health_host}:{port}"
    log = log_dir / "server.log"
    started = time.monotonic()
    startup_timeout = _positive_time(config, "service_startup_timeout_seconds", config.get("phase_timeout_seconds", 1800))
    grace = _positive_time(config, "shutdown_timeout_seconds", 30)
    process = None
    ownership = None
    lifecycle.update(status="starting", command=command, variant="native" if native else "oscar",
                     target_argv=serve_argv(config),
                     log=str(log), trace_dir=str(trace_dir), cleanup_complete=False,
                     debug_sync=environment.get("OSCAR_DEBUG_SYNC", "0").lower() in {"1", "true"})
    print(f"[oscar] worker checkpoints debug_sync={lifecycle['debug_sync']} trace={trace_dir}", flush=True)
    atomic_json(log_dir / "server_lifecycle.json", lifecycle)
    with (log.open("w", buffering=1, encoding="utf-8") if quiet else live_log(log)) as stream:
        stream.write(f"START owned_service cwd={ROOT} command={json.dumps(command)}\n")
        try:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            lifecycle["pid"] = process.pid
            ownership = OwnedProcessGroup(process.pid)
            server = Server(process, base_url, log, trace_dir, lifecycle, ownership)
            startup_log = _QuietStartupLog(log) if quiet else None
            deadline = started + startup_timeout
            heartbeat = started + (QUIET_STARTUP_HEARTBEAT_SECONDS if quiet else 15)
            last_health_error = None
            while True:
                if startup_log is not None:
                    startup_log.check(lifecycle)
                server.check_alive()
                remaining = _remaining(deadline, 2)
                try:
                    _http(base_url + "/health", timeout=remaining)
                    server.check_alive()
                except (OSError, urllib.error.URLError, ServiceProbeError, TimeoutError) as error:
                    last_health_error = str(error)
                    lifecycle["last_health_error"] = f"{type(error).__name__}: {error}"
                else:
                    if startup_log is not None:
                        startup_log.check(lifecycle)
                        # An HTTP 200 cannot erase a worker exception already
                        # observed while collecting its bounded traceback.
                        if startup_log.failure is not None:
                            time.sleep(0.05)
                            continue
                    break
                if time.monotonic() >= heartbeat:
                    stream.write(f"STARTUP_WAIT elapsed={time.monotonic()-started:.1f} health={last_health_error}\n")
                    if startup_log is not None:
                        _quiet_startup_progress(server, startup_log, started, last_health_error)
                        atomic_json(log_dir / "server_lifecycle.json", lifecycle)
                    else:
                        print(f"[oscar] waiting for service health log={log}", flush=True)
                    heartbeat = time.monotonic() + (QUIET_STARTUP_HEARTBEAT_SECONDS if quiet else 15)
                time.sleep(min(0.2, max(0, deadline - time.monotonic())))
            lifecycle.update(status="healthy", startup_seconds=round(time.monotonic() - started, 6))
            atomic_json(log_dir / "server_lifecycle.json", lifecycle)
            yield server
            lifecycle["status"] = "finished"
        except BaseException as error:
            lifecycle.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                             error=f"{type(error).__name__}: {error}")
            stream.write("SERVICE_ERROR " + lifecycle["error"] + "\n")
            raise
        finally:
            print(f"[oscar] CLEANUP_START owned_server pid={None if process is None else process.pid} log={log}", flush=True)
            if ownership is not None:
                ownership.refresh(force=True)
                lifecycle["owned_pids"] = sorted(ownership.pids)
                if ownership.error is not None:
                    lifecycle["pid_observation_error"] = ownership.error
            try:
                lifecycle["cleanup_complete"] = process is None or cleanup_group(process, grace)
            except BaseException as error:
                lifecycle["cleanup_complete"] = False
                lifecycle["cleanup_error"] = f"{type(error).__name__}: {error}"
            lifecycle["exit_code"] = None if process is None else process.poll()
            lifecycle["elapsed_seconds"] = round(time.monotonic() - started, 6)
            if not lifecycle["cleanup_complete"]:
                lifecycle["status"] = "failed"
                lifecycle.setdefault("cleanup_error", "owned process group remains after bounded SIGTERM/SIGKILL")
            stream.write("SERVICE_RESULT " + json.dumps(lifecycle, allow_nan=False) + "\n")
            atomic_json(log_dir / "server_lifecycle.json", lifecycle)
            print(f"[oscar] CLEANUP_END owned_server complete={lifecycle['cleanup_complete']} exit={lifecycle['exit_code']}", flush=True)


def worker_progress(server):
    """Read bounded host-side progress files, never query a blocked NPU."""
    result = []
    for path in sorted(server.trace_dir.glob("phase-*.json"))[:16]:
        try:
            if path.stat().st_size > 65536:
                continue
            record = json.loads(path.read_text())
            result.append({key: record.get(key) for key in
                           ("pid", "rank", "state", "phase", "layer", "tokens", "wall_time")})
        except (OSError, ValueError) as error:
            result.append({"path": str(path), "read_error": str(error)})
    if not result:
        # Normal serving does not force synchronization. Show the latest host
        # event instead of an ambiguous empty list; it is NOT device completion.
        for path in sorted(server.trace_dir.glob("worker-*.jsonl"))[:16]:
            try:
                with path.open("rb") as stream:
                    stream.seek(0, 2);stream.seek(max(0, stream.tell()-16384))
                    lines = stream.read(16384).decode("utf-8", errors="replace").splitlines()
                for line in reversed(lines):
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    result.append({"state": "last_host_event_only", "event": record.get("event"),
                                   **{k: record.get(k) for k in ("pid", "rank", "layer", "tokens", "max_seq_len", "wall_time")},
                                   "device_completion": "not_established"})
                    break
            except OSError as error:
                result.append({"path": str(path), "read_error": str(error)})
    if not result:
        result.append({"state": "no_worker_progress_yet", "debug_sync": server.lifecycle.get("debug_sync", False),
                       "device_completion": "not_established"})
    return result


def compact_workers(progress):
    """One short chunk per rank for terminal lines; full records stay in state files."""
    parts = []
    for entry in progress:
        if entry.get("rank") is None:
            parts.append(json.dumps(entry, ensure_ascii=False, sort_keys=True))
            continue
        layer = str(entry.get("layer") or "-")
        layer = layer.removeprefix("language_model.model.").removesuffix(".self_attn.attn")
        fields = [str(entry.get("event") or entry.get("state") or "?"), layer]
        if entry.get("tokens") is not None:
            fields.append(f"n={entry['tokens']}")
        if entry.get("max_seq_len") is not None:
            fields.append(f"kv={entry['max_seq_len']}")
        wall = entry.get("wall_time")
        if isinstance(wall, (int, float)) and math.isfinite(wall):
            fields.append(f"age={max(0.0, time.time() - wall):.0f}s")
        parts.append(f"r{entry['rank']}:" + " ".join(fields))
    return "; ".join(parts)


def request_with_deadline(server, payload, *, label, timeout, quiet=False):
    """One child per HTTP request: socket progress cannot extend the deadline.

    The client inherits the supervisor's group (no detached subprocess). It
    imports no NPU backend. This also works in the mixed-request worker threads.
    """
    if not math.isfinite(timeout) or timeout <= 0 or Path(label).name != label:
        raise ValueError("request needs a positive finite timeout and a simple label")
    directory = server.log.parent / "requests" / f"{label}-{uuid.uuid4().hex}"
    directory.mkdir(parents=True)
    state_path, response_path = directory / "status.json", directory / "response.json"
    started = time.monotonic()
    deadline = started + timeout
    state = {"label": label, "status": "running", "prompt_tokens": len(payload["prompt"]),
             "timeout_seconds": timeout, "started_unix": time.time()}
    atomic_json(state_path, state)
    atomic_json(directory / "request.json", {"url": server.base_url + "/v1/completions",
                                             "payload": payload, "timeout": timeout})
    _terminal(f"[oscar] REQUEST_START {label} prompt={state['prompt_tokens']} timeout={timeout:.1f}s status={state_path}")
    process = None
    environment = dict(os.environ, PYTHONUNBUFFERED="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    try:
        with (directory / "client.log").open("w") as log:
            process = subprocess.Popen([sys.executable, "-m", "tools.http_request",
                str(directory / "request.json"), str(response_path)], cwd=ROOT, env=environment,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            state["client_pid"] = process.pid
            heartbeat = started + REQUEST_HEARTBEAT_SECONDS
            while process.poll() is None:
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError(f"{label}: wall deadline {timeout:.1f}s exceeded")
                server.check_alive()
                if now >= heartbeat:
                    client_state_path = directory / "client-state.json"
                    client_state = json.loads(client_state_path.read_text()) if client_state_path.is_file() else {"state": "client_starting"}
                    state.update(elapsed_seconds=now-started, remaining_seconds=deadline-now,
                                 worker_progress=worker_progress(server), client_state=client_state)
                    atomic_json(state_path, state)
                    if not quiet:
                        _terminal(f"[oscar] REQUEST_WAIT {label} elapsed={now-started:.1f}s remaining={deadline-now:.1f}s "
                                  f"client={client_state.get('state')} workers={compact_workers(state['worker_progress'])}")
                    heartbeat = now + REQUEST_HEARTBEAT_SECONDS
                time.sleep(min(.1, max(0, deadline-now)))
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{label}: wall deadline {timeout:.1f}s exceeded")
        response = json.loads(response_path.read_text()) if response_path.is_file() else {}
        if process.returncode or response.get("status") != "passed":
            raise ServiceProbeError(f"{label}: HTTP client rc={process.returncode}: "
                                    f"{response.get('error', 'missing response')} log={directory/'client.log'}")
        state["status"] = "received"
        return response["body"]
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}",
                     worker_progress=worker_progress(server))
        atomic_json(state_path, state)  # visible before any potentially slow cleanup
        _terminal(f"[oscar] REQUEST_ERROR {label}: {state['error']}; workers={compact_workers(state['worker_progress'])}",
                  stderr=True)
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
        state["elapsed_seconds"] = time.monotonic() - started
        state["client_returncode"] = None if process is None else process.returncode
        atomic_json(state_path, state)


def completion(server, config, tokenizer, length, *, label, timeout, prompt_ids=None, quiet=False):
    server.check_alive()
    ids = exact_prompt(tokenizer, length) if prompt_ids is None else prompt_ids
    if len(ids) != length or any(type(x) is not int or x < 0 for x in ids):
        raise ServiceProbeError("prepared prompt IDs do not match the exact requested length")
    payload = {"model": config["served_model_name"], "prompt": ids,
               "max_tokens": MIN_OUTPUT_TOKENS, "min_tokens": MIN_OUTPUT_TOKENS,
               "ignore_eos": True, "temperature": 0, "seed": 46774,
               "stream": False, "add_special_tokens": False}
    started = time.monotonic()
    response = request_with_deadline(server, payload, label=label, timeout=timeout, quiet=quiet)
    if not isinstance(response, dict) or response.get("error"):
        raise ServiceProbeError(f"{label}: completion returned an error: {response}")
    usage, choices = response.get("usage", {}), response.get("choices")
    if usage.get("prompt_tokens") != length:
        raise ServiceProbeError(f"{label}: requested exactly {length} prompt IDs but server reported {usage}")
    if type(usage.get("completion_tokens")) is not int or usage["completion_tokens"] < MIN_OUTPUT_TOKENS:
        raise ServiceProbeError(f"{label}: fewer than {MIN_OUTPUT_TOKENS} generated tokens: {usage}")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0].get("text"), str) or not choices[0]["text"]:
        raise ServiceProbeError(f"{label}: invalid or empty completion choice")
    if choices[0].get("finish_reason") not in {"length", "stop"}:
        raise ServiceProbeError(f"{label}: unexpected finish_reason {choices[0].get('finish_reason')!r}")
    server.check_alive()
    return {"label": label, "status": "passed", "prompt_tokens": length,
            "completion_tokens": usage["completion_tokens"], "elapsed_seconds": time.monotonic() - started,
            "prompt_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
            "response": response}


def read_telemetry(directory):
    records = []
    for path in sorted(Path(directory).glob("worker-*.jsonl")):
        data = path.read_text()
        for line_no, line in enumerate(data.splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ServiceProbeError(f"malformed telemetry {path}:{line_no}") from error
            if not isinstance(record, dict):
                raise ServiceProbeError(f"non-object telemetry {path}:{line_no}")
            records.append(record)
    return records


def evaluate_telemetry(records, *, tensor_parallel_size, expected_layers, require_mtp=True):
    expected_ranks = set(range(tensor_parallel_size))
    errors, details = [], {}
    observed_ranks = {r["rank"] for r in records if type(r.get("rank")) is int}
    if observed_ranks - expected_ranks:
        errors.append(f"unexpected TP ranks in service trace: {sorted(observed_ranks - expected_ranks)}")
    coverage = {}
    canonical = re.compile(r"(?:^|\.)model\.layers\.(\d+)\.self_attn\.attn$")
    for rank in sorted(expected_ranks):
        local = [record for record in records if type(record.get("rank")) is int and record["rank"] == rank]
        layouts = {r.get("layer"): r for r in local if r.get("event") == "cache_layout" and isinstance(r.get("layer"), str)}
        routed = {r.get("layer") for r in local if r.get("event") == "attention_dispatched" and r.get("route") == "ascendc_int2_cv"}
        target = {f"model.layers.{match.group(1)}.self_attn.attn" for name in layouts
                  if "mtp" not in name and (match := canonical.search(name))}
        mtp = {name for name in layouts if "mtp" in name}
        if target != set(expected_layers):
            errors.append(f"rank {rank} target FULL layer coverage differs from the actual model config")
        if require_mtp and not mtp:
            errors.append(f"rank {rank} has no MTP FULL layer cache evidence")
        if not layouts or set(layouts) - routed:
            errors.append(f"rank {rank} has unexecuted FULL routes: {sorted(set(layouts)-routed)}")
        for name, layout in layouts.items():
            if (layout.get("gdn_reshape") != "native" or type(layout.get("physical_blocks")) is not int
                    or layout["physical_blocks"] <= 0 or type(layout.get("physical_block_tokens")) is not int
                    or layout["physical_block_tokens"] <= 0 or type(layout.get("snapshot_bytes_per_page")) is not int
                    or type(layout.get("page_bytes")) is not int
                    or not 0 < layout["snapshot_bytes_per_page"] <= layout["page_bytes"]):
                errors.append(f"rank {rank} has invalid native cache layout: {name}")
        capture = [r for r in local if r.get("event") == "graph_capture_return"
                   and "FULL" in str(r.get("mode")) and r.get("descriptor")]
        replay = [r for r in local if r.get("event") == "graph_replay_launch_return"
                  and "FULL" in str(r.get("mode")) and r.get("descriptor")]
        if not capture:
            errors.append(f"rank {rank} graph capture did not return")
        if not replay:
            errors.append(f"rank {rank} graph replay launch did not return")
        if capture and replay and not ({r["descriptor"] for r in capture} & {r["descriptor"] for r in replay}):
            errors.append(f"rank {rank} graph replay has no matching captured descriptor")
        coverage[rank] = set(layouts)
        details[str(rank)] = {"cache_layers": sorted(layouts), "routed_layers": sorted(routed),
                             "capture_records": capture, "replay_records": replay}
    if coverage and any(layers != coverage[0] for layers in coverage.values()):
        errors.append("TP ranks disagree on FULL layer identities")
    return {"status": "passed" if not errors else "failed", "errors": errors,
            "ranks": details, "event_count": len(records),
            "graph_capture": "returned" if not any("capture" in e for e in errors) else "missing",
            "graph_replay": "launch_returned" if not any("replay" in e for e in errors) else "missing",
            "device_completion": "established separately by completed service requests, not telemetry alone"}


def parse_mtp_metrics(text):
    wanted = {"vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens"}
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([^\s{]+)(?:\{.*\})?\s+([^\s]+)(?:\s+[^\s]+)?", line)
        if not match:
            continue
        name = match[1].removesuffix("_total")
        if name not in wanted:
            continue
        value = float(match[2])
        if not math.isfinite(value) or value < 0:
            raise ServiceProbeError(f"invalid native MTP metric {name}={value}")
        values[name] = values.get(name, 0.0) + value
    return values


def evaluate_mtp_metrics(before, after):
    names = ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
    if any(name not in after for name in names):
        return {"status": "failed", "reason": "native MTP counters are missing", "before": before, "after": after}
    deltas = {name: after[name] - before.get(name, 0) for name in names}
    drafts, proposed, accepted = (deltas[name] for name in names)
    passed = drafts > 0 and proposed > 0 and 0 <= accepted <= proposed
    return {"status": "passed" if passed else "failed", "before": before, "after": after, "delta": deltas,
            "before_missing": [name for name in names if name not in before],
            "acceptance_rate": accepted / proposed if proposed > 0 else None,
            "mean_acceptance_length": 1 + accepted / drafts if drafts > 0 else None,
            "scope": "native MTP execution observation, not a quality comparison"}


def _timing_summary(trace_dir: Path, log_dir: Path):
    output = log_dir / "timing-summary.json"
    command = [sys.executable, "-m", "tools.summarize_timing", str(trace_dir), "--output", str(output)]
    environment = dict(os.environ, PYTHONUNBUFFERED="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    result = subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    summary = json.loads(output.read_text()) if output.is_file() else {}
    phases = summary.get("phases", {})
    for name, row in sorted(phases.items()):
        _terminal(f"[oscar] TIMING_SUMMARY phase={name} device_count={row['device_count']} "
                  f"device_s={None if row['device_s_sum'] is None else round(row['device_s_sum'], 3)} "
                  f"device_p95_s={None if row['device_s_p95'] is None else round(row['device_s_p95'], 3)} "
                  f"host_s={None if row['host_s_sum'] is None else round(row['host_s_sum'], 4)}")
    for row in summary.get("buckets", [])[:8]:
        _terminal(f"[oscar] TIMING_BUCKET phase={row['phase']} tokens={row['tokens']} "
                  f"reqs={row['requests']} kv≈{row['kv_bucket_k']}K count={row['device_count']} "
                  f"device_s={round(row['device_s_sum'], 3)} p95_s={round(row['device_s_p95'], 3)}")
    _terminal(f"[oscar] TIMING_SUMMARY status={summary.get('status', 'failed')} "
              f"unpaired_waiting={summary.get('unpaired_waiting')} output={output}")
    return {"status": summary.get("status", "failed"), "returncode": result.returncode,
            "output": str(output)}


def parse_gauges(text, names):
    """Sum counter/gauge series with the given names; missing names stay absent."""
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([^\s{]+)(?:\{.*\})?\s+([^\s]+)(?:\s+[^\s]+)?", line)
        if not match:
            continue
        name = match[1]
        if name not in names:
            continue
        value = float(match[2])
        if not math.isfinite(value) or value < 0:
            raise ServiceProbeError(f"invalid native metric {name}={value}")
        values[name] = values.get(name, 0.0) + value
    return values


SYNTHETIC_COUNTER_NAMES = ("vllm:prompt_tokens_total", "vllm:generation_tokens_total")



SYNTHETIC_MIXED_LENGTHS = (20000, 23000, 27000, 30000)
SYNTHETIC_MIXED_OUTPUT_TOKENS = 64


def run_synthetic_mixed(server, config, tokenizer, *, log_dir, deadline):
    """Four unequal long prompts, one bounded diagnostic batch.

    Archive #131/#137-#139: this deliberately exercises shared prefill,
    decode and queueing but cannot stand in for the user's 32-request dataset.
    The repeated local sentence is disclosed as synthetic in every report.
    """
    from benchmarks.compare import canonical_sha256
    from benchmarks.mixed import run_batch
    from benchmarks.measure import metrics_delta, metrics_snapshot

    _require_uninstrumented_synthetic(config)
    lengths = SYNTHETIC_MIXED_LENGTHS
    if max(lengths) + SYNTHETIC_MIXED_OUTPUT_TOKENS > config["max_model_len"]:
        raise ServiceProbeError("synthetic mixed prompts exceed target max_model_len")
    if config["max_num_seqs"] < len(lengths):
        raise ServiceProbeError("synthetic mixed concurrency exceeds max_num_seqs")
    request_limit = _positive_time(config, "service_request_timeout_seconds", 300)
    budget = _remaining(deadline, request_limit)
    rows = [{"id": f"synthetic-{i}-{length}", "token_ids": exact_prompt(tokenizer, length)}
            for i, length in enumerate(lengths)]
    _, _, model_fingerprint = model_geometry(Path(config["model"]))
    manifest = [{"id": row["id"], "prompt_tokens": len(row["token_ids"]),
                 "prompt_sha256": canonical_sha256(row["token_ids"])} for row in rows]
    pair_identity = {"target_config_sha256": canonical_sha256(config),
                     "model_fingerprint": model_fingerprint, "manifest": manifest,
                     "output_tokens": SYNTHETIC_MIXED_OUTPUT_TOKENS,
                     "arrival": "simultaneous_barrier",
                     "cache_salt": "distinct deterministic per request"}
    before = metrics_snapshot(server.base_url, timeout=_remaining(deadline, 10),
                              path=log_dir / "synthetic-mixed-before.prom")
    _terminal(f"[oscar] SYNTHETIC_MIXED start lengths={list(lengths)} K=4 budget={budget:.0f}s")
    window_start = time.time()
    sample = run_batch(server.base_url, rows, model=config["served_model_name"],
                       output_tokens=SYNTHETIC_MIXED_OUTPUT_TOKENS, timeout=budget,
                       repeat=0,
                       sample_interval=_positive_time(config, "synthetic_sample_interval_seconds", 1.0))
    window_end = time.time()
    left = deadline - time.monotonic()
    after = (metrics_snapshot(server.base_url, timeout=min(left, 10),
                             path=log_dir / "synthetic-mixed-after.prom") if left > 0
             else {"status": "failed", "error": "phase deadline expired before final /metrics snapshot"})
    counter_check = {"status": "failed", "reason": "required native token counters missing or nonmonotonic"}
    if before.get("status") == "observed" and after.get("status") == "observed":
        first = parse_gauges(Path(before["path"]).read_text(), SYNTHETIC_COUNTER_NAMES)
        last = parse_gauges(Path(after["path"]).read_text(), SYNTHETIC_COUNTER_NAMES)
        if all(name in first and name in last and last[name] >= first[name]
               for name in SYNTHETIC_COUNTER_NAMES):
            counter_check = {"status": "passed", "delta": {
                name: last[name] - first[name] for name in SYNTHETIC_COUNTER_NAMES}}
    valid_gauges = sum("running" in observation and "waiting" in observation
                       for observation in sample["running_waiting_samples"])
    busy_gauges = sum(observation.get("running", 0) + observation.get("waiting", 0) > 0
                      for observation in sample["running_waiting_samples"]
                      if "running" in observation and "waiting" in observation)
    complete = (sample["status"] == "completed" and valid_gauges > 0 and busy_gauges > 0
                and counter_check["status"] == "passed")
    report = {"status": "measured" if complete else "failed",
              "scope": "synthetic four-request mixed-length HTTP diagnostic; not the user's 32-request load or E06 acceptance",
              "workload_source": "synthetic_repeated_sentence", "prompt_lengths": list(lengths),
              "pair_sha256": canonical_sha256(pair_identity), "pair_identity": pair_identity,
              "prompt_manifest": manifest,
              "total_prompt_tokens": sum(lengths),
              # #34/#36/#132: the omitted CLI budget is resolved by native
              # scheduler code in the engine, unavailable in this HTTP client.
              "theoretical_min_prefill_steps": None,
              "step_floor_scope": "unknown_native_scheduler_token_budget_not_observed",
              "window": [window_start, window_end, "synthetic-mixed-K4"],
              "sample": sample, "metrics_before": before, "metrics_after": after,
              "native_counter_check": counter_check,
              "valid_running_waiting_samples": valid_gauges,
              "busy_running_waiting_samples": busy_gauges,
              "mtp_counter_delta": metrics_delta(before, after),
              "client_timing_scope": "TTFT/TPOT/ITL/E2E are SSE receive times, not NPU device times"}
    atomic_json(log_dir / "synthetic-mixed.json", report)
    _terminal(f"[oscar] SYNTHETIC_MIXED done status={report['status']} "
              f"completed={sample['completed_requests']}/4 failed={sample['failed_requests']} "
              f"timeouts={sample['timeouts']} wall={sample['batch_elapsed_seconds']:.1f}s "
              f"report={log_dir/'synthetic-mixed.json'}")
    return report


def _require_no_guard_diagnostic(config=None) -> None:
    """The new eager guard diagnostic cannot produce service performance."""
    if config is not None and diagnose_guard_enabled(config):
        raise ServiceProbeError("service performance rejects diagnose_guard; diagnostic runs separately")
    value = os.environ.get("OSCAR_GUARD_HOST_SYNC", "0").lower()
    if value not in {"0", "false"}:
        raise ServiceProbeError("service performance requires OSCAR_GUARD_HOST_SYNC=0; diagnostic runs separately")


def _require_uninstrumented_synthetic(config=None) -> None:
    """Reject inherited timing modes before they contaminate paired K4 wall."""
    _require_no_guard_diagnostic(config)
    for name in ("OSCAR_DEBUG_SYNC", "OSCAR_TIMING", "OSCAR_PROFILER"):
        value = os.environ.get(name, "0").lower()
        if value not in {"0", "false", "1", "true"}:
            raise ServiceProbeError(f"{name} must be 0/1/false/true for synthetic measurement")
        if value in {"1", "true"}:
            raise ServiceProbeError(f"paired synthetic baseline requires {name}=0; diagnostic runs separately")


def run_device_event_diagnostic(server, config, tokenizer, *, primary: dict,
                                native_report_path: Path, log_dir: Path,
                                deadline: float, acceptance_path: Path = ROOT / "configs/acceptance.json") -> dict:
    """Run one synchronized event repeat on the existing OSCAR service.

    Archive #133: never start/stop torch_npu's HTTP profiler in this stack.
    Repeat1 has its own salt, report and timing scope; no value from this run
    enters the uninstrumented native-vs-OSCAR ratio gate.
    """
    from benchmarks.compare import canonical_sha256, read_json
    from benchmarks.measure import metrics_delta, metrics_snapshot
    from benchmarks.mixed import run_batch
    from .paired_concurrency_probe import compare_synthetic_reports
    from .summarize_device_events import (compact_cv_shape_lines,
                                          compact_device_event_line,
                                          compact_device_stage_lines, summarize_device_events)

    diagnostic_dir = log_dir / "diagnostic"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    report_path = diagnostic_dir / "diagnostic-report.json"
    result = {"status": "not_run", "scope": "synchronized second K4 batch on the same OSCAR service; "
              "never a paired speed or kernel-level CANN trace",
              "native_report": str(native_report_path), "primary_status": primary.get("status"),
              "performance_acceptance": "not_established_by_diagnostic"}
    atomic_json(report_path, result)
    try:
        native = read_json(native_report_path)
        oscar = {"mode": "synthetic_mixed", "variant": "oscar", "status": primary.get("status"),
                 "synthetic_mixed": primary}
        acceptance = read_json(acceptance_path)
        comparison = compare_synthetic_reports(native, oscar, acceptance)
        result["primary_ratio_screen"] = comparison["status"]
        if comparison.get("diagnostic_status") != "diagnostic_measured":
            result.update(status="needs_evidence", reason="primary native/OSCAR exact pairing was incomplete")
            return result
        if comparison["status"] != "failed":
            result.update(status="not_needed", reason="unmodified K4 client ratio screen did not regress")
            return result
        lengths = SYNTHETIC_MIXED_LENGTHS
        rows = [{"id": f"synthetic-{index}-{length}", "token_ids": exact_prompt(tokenizer, length)}
                for index, length in enumerate(lengths)]
        observed_manifest = [{"id": row["id"], "prompt_tokens": len(row["token_ids"]),
                              "prompt_sha256": canonical_sha256(row["token_ids"])} for row in rows]
        if observed_manifest != primary.get("prompt_manifest"):
            raise ServiceProbeError("diagnostic repeat prompt IDs differ from primary paired workload")
        run_id = uuid.uuid4().hex
        control = server.trace_dir / "device-timing-control.json"
        result.update(status="running", run_id=run_id, control=str(control),
                      workload="synthetic_K4_20K_23K_27K_30K_64_output",
                      cache_salt="same deterministic prompts, repeat=1 new salt")
        atomic_json(report_path, result)
        before = metrics_snapshot(server.base_url, timeout=_remaining(deadline, 10),
                                  path=diagnostic_dir / "metrics-before.prom")
        request_limit = _positive_time(config, "service_request_timeout_seconds", 300)
        budget = _remaining(deadline, request_limit)
        _terminal(f"[oscar] PERF_DIAG_START scope=synchronized_repeat1 K=4 "
                  f"inputs=20K,23K,27K,30K output_tokens=64 budget={budget:.0f}s "
                  f"primary=uninstrumented report={report_path}")
        atomic_json(control, {"enabled": True, "run_id": run_id})
        try:
            window_start = time.time()
            sample = run_batch(server.base_url, rows, model=config["served_model_name"],
                               output_tokens=SYNTHETIC_MIXED_OUTPUT_TOKENS, timeout=budget,
                               repeat=1,
                               sample_interval=_positive_time(config, "synthetic_sample_interval_seconds", 1.0))
            window_end = time.time()
        finally:
            atomic_json(control, {"enabled": False, "run_id": run_id})
        server.check_alive()
        result["sample"] = str(diagnostic_dir / "synthetic-mixed-repeat1.json")
        atomic_json(Path(result["sample"]), sample)
        result["window"] = [window_start, window_end, "synchronized-diagnostic-K4"]
        left = deadline - time.monotonic()
        after = (metrics_snapshot(server.base_url, timeout=min(left, 10),
                                  path=diagnostic_dir / "metrics-after.prom") if left > 0 else
                 {"status": "failed", "error": "diagnostic deadline expired before final metrics"})
        result["mtp_counter_delta"] = metrics_delta(before, after)
        summary_path = diagnostic_dir / "device-event-summary.json"
        summary = summarize_device_events(server.trace_dir, run_id=run_id,
                                          expected_ranks=config["tensor_parallel_size"],
                                          output=summary_path)
        result["device_event_summary"] = str(summary_path)
        result["device_event_status"] = summary["status"]
        result["completed_requests"] = sample["completed_requests"]
        result["failed_requests"] = sample["failed_requests"]
        result["timeouts"] = sample["timeouts"]
        result["status"] = ("observed" if sample["status"] == "completed" and
                            summary["status"] == "observed" else "needs_evidence")
        _terminal(compact_device_event_line(summary, output=summary_path))
        for line in compact_device_stage_lines(summary):
            _terminal(line)
        for line in compact_cv_shape_lines(summary):
            _terminal(line)
    except KeyboardInterrupt:
        raise
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        _terminal(f"[oscar] PERF_DIAG_EVENTS status=failed error={result['error']} report={report_path}",
                  stderr=True)
    finally:
        atomic_json(report_path, result)
    return result


def run_service(config_path, *, output, log_dir, serve=False, correctness_only=False, command=None,
                tokenizer_factory=None, resource_reader=None):
    """Run real service requests; injectable boundaries are only for fault tests."""
    config_path, output, log_dir = Path(config_path).resolve(), Path(output).resolve(), Path(log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    started_wall = time.time()
    report = {"status": "running", "mode": "serve" if serve else "probe", "config": str(config_path),
              "requests": [], "server": {}, "device_completion": "not_run", "quality": "not_run", "performance": "not_run",
              "resource_release": "not_run", "resource_evidence": {}}
    atomic_json(output, report)
    before = None
    resource_reader = read_npu_resources if resource_reader is None else resource_reader
    tokenizer_factory = load_tokenizer if tokenizer_factory is None else tokenizer_factory
    old_signals = {}
    config = None
    observer_stop = None
    observer_ready = None
    observer_thread = None
    observer_result = {}

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    try:
        config = json.loads(config_path.read_text())
        correctness_only = correctness_only or config.get("experimental_bf16_attention", False)
        if correctness_only:
            report.update(validation_mode="correctness_only_user_requested",
                          performance="not_run_user_requested",
                          scope="short_service_startup_graph_mtp_not_model_quality")
        _require_no_guard_diagnostic(config)
        target_env(config)  # Fail before any NPU touch when selection is absent.
        report["devices"] = config["devices"]
        report["target_config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
        tp_size = config.get("tensor_parallel_size")
        if type(tp_size) is not int or tp_size <= 0 or config.get("data_parallel_size") != 1:
            raise ServiceProbeError("this acceptance probe requires positive TP with DP1")
        if config.get("compilation_config", {}).get("cudagraph_mode") != "FULL_DECODE_ONLY":
            raise ServiceProbeError("target graph mode must remain FULL_DECODE_ONLY")
        speculative = config.get("speculative_config", {})
        if (type(speculative.get("num_speculative_tokens")) is not int or speculative.get("num_speculative_tokens") not in (1, 2, 3) or speculative.get("method") != "qwen3_5_mtp"
                or speculative.get("enforce_eager") is not True):
            raise ServiceProbeError("target MTP requires depth 1–3 and eager drafting")
        duration = _positive_time(config, "phase_timeout_seconds", 1800)
        deadline = started + duration
        lengths = (PROBE_LENGTHS[0],) if serve or correctness_only else PROBE_LENGTHS
        if max(lengths) + MIN_OUTPUT_TOKENS > config["max_model_len"]:
            raise ServiceProbeError("configured model length cannot cover mandatory service requests")
        for sig in (signal.SIGTERM, signal.SIGINT):
            old_signals[sig] = signal.signal(sig, interrupt)
        expected_layers, _, fingerprint = model_geometry(Path(config["model"]))
        report["model_fingerprint"] = fingerprint
        before = resource_reader(config, log_dir=log_dir / "resources", timeout=_remaining(deadline, 30))
        report["resource_evidence"]["before"] = before
        atomic_json(output, report)
        tokenizer = tokenizer_factory(config["model"])
        prompts = {length: exact_prompt(tokenizer, length) for length in lengths}
        managed_config = dict(config)
        managed_config["service_startup_timeout_seconds"] = _remaining(deadline,
            _positive_time(config, "service_startup_timeout_seconds", duration))
        with managed_server(managed_config, config_path, log_dir=log_dir, lifecycle=report["server"], command=command) as server:
            metrics_before_text = _http(server.base_url + "/metrics", timeout=_remaining(deadline, 10))
            (log_dir / "metrics_before.prom").write_text(metrics_before_text)
            metrics_before = parse_mtp_metrics(metrics_before_text)
            request_limit = _positive_time(config, "service_request_timeout_seconds", 300)
            for length in lengths:
                record = completion(server, config, tokenizer, length, label=f"serial-{length}",
                                    timeout=_remaining(deadline, request_limit), prompt_ids=prompts[length])
                report["requests"].append(record)
                atomic_json(output, report)
                _terminal(f"[oscar] service request complete prompt={length} generated={record['completion_tokens']}")
            if not serve and not correctness_only:
                pool = ThreadPoolExecutor(max_workers=4)
                futures = []
                try:
                    for i, length in enumerate(PROBE_LENGTHS):
                        futures.append(pool.submit(completion, server, config, tokenizer, length,
                            label=f"mixed-{i}-{length}", timeout=_remaining(deadline, request_limit), prompt_ids=prompts[length]))
                    for future in as_completed(futures, timeout=_remaining(deadline, request_limit)):
                        report["requests"].append(future.result())
                        atomic_json(output, report)
                finally:
                    for future in futures:
                        future.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
            # Native counters are updated asynchronously; the bounded polling
            # observes their publication and never changes numerical gates.
            metric_deadline = min(deadline, time.monotonic() + _positive_time(config, "mtp_metrics_timeout_seconds", 15))
            while True:
                metrics_text = _http(server.base_url + "/metrics", timeout=_remaining(metric_deadline, 5))
                (log_dir / "metrics_after.prom").write_text(metrics_text)
                report["mtp"] = evaluate_mtp_metrics(metrics_before, parse_mtp_metrics(metrics_text))
                if report["mtp"]["status"] == "passed" or time.monotonic() + 0.2 >= metric_deadline:
                    break
                server.check_alive()
                time.sleep(0.2)
            records = read_telemetry(server.trace_dir)
            report["telemetry"] = evaluate_telemetry(records, tensor_parallel_size=tp_size, expected_layers=expected_layers)
            atomic_json(log_dir / "telemetry_records.json", records)
            if report["mtp"]["status"] != "passed" or report["telemetry"]["status"] != "passed":
                raise ServiceProbeError(f"HTTP completed, but mandatory TP{tp_size}/FULL/graph/MTP evidence did not pass")
            report["device_completion"] = "real_service_requests_completed"
            if not serve and not correctness_only:
                try:
                    report["performance"] = run_synthetic_mixed(server, config, tokenizer,
                                                                log_dir=log_dir, deadline=deadline)
                except Exception as error:
                    report["performance"] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
                    atomic_json(output, report)
                    raise
                if report["performance"]["status"] == "failed":
                    atomic_json(output, report)
                    raise ServiceProbeError("synthetic mixed performance probe failed; formal serve prohibited")
            report["status"] = "serving" if serve else "requests_passed_cleanup_pending"
            atomic_json(output, report)
            if serve:
                from benchmarks.passive import observe
                observer_stop = threading.Event()
                observer_ready = threading.Event()
                observer_path = log_dir / "external-load.json"

                def record_external_load():
                    try:
                        observer_result["report"] = observe(server.base_url, output=observer_path,
                            stop=observer_stop, sample_interval=1.0, idle_seconds=15.0,
                            variant="oscar", ready=observer_ready)
                    except BaseException as error:
                        observer_result["report"] = {"status": "failed",
                            "error": f"{type(error).__name__}: {error}"}

                observer_thread = threading.Thread(target=record_external_load,
                    name="oscar-external-load-observer", daemon=True)
                observer_thread.start()
                observer_ready.wait(timeout=10)
                if not observer_thread.is_alive():
                    raise ServiceProbeError(f"external load observer exited during startup: {observer_result.get('report')}")
                report["external_observation"] = {"status": "recording",
                    "output": str(observer_path),
                    "scope": "passive /metrics only; external client supplies 32-request 20-30K traffic"}
                atomic_json(output, report)
                print(f"[oscar] validated server ready {server.base_url}; external load observer={observer_path}; report={output}", flush=True)
                while True:
                    server.check_alive()
                    if not observer_thread.is_alive():
                        raise ServiceProbeError(f"external load observer exited during formal serve: {observer_result.get('report')}")
                    time.sleep(0.2)
    except KeyboardInterrupt as error:
        report.update(status="stopped" if serve and report.get("status") == "serving" else "interrupted", error=str(error))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        if observer_stop is not None:
            observer_stop.set()
        if observer_thread is not None:
            observer_thread.join(timeout=8)
            report["external_observation"] = observer_result.get("report", {
                "status": "failed", "reason": "observer thread did not finish within bounded join"})
        # Restore handlers before bounded cleanup observations so a second
        # Ctrl-C can interrupt a broken driver instead of being swallowed.
        for sig, handler in old_signals.items():
            signal.signal(sig, handler)
        if before is not None and config is not None:
            try:
                report["resource_evidence"]["release"] = wait_for_release(config, before, log_dir=log_dir / "resources",
                    timeout=_positive_time(config, "resource_release_timeout_seconds", 30),
                    tolerance_bytes=config.get("resource_release_tolerance_bytes", DEFAULT_RELEASE_TOLERANCE),
                    reader=resource_reader)
            except BaseException as error:
                report["resource_evidence"]["release"] = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            report["resource_release"] = report["resource_evidence"]["release"]["status"]
            if report["resource_release"] != "passed":
                report["status"] = "failed"
                report.setdefault("error", "NPU free memory did not pass the bounded resource-release check")
        if report["server"].get("cleanup_complete") is False:
            report["status"] = "failed"
            report.setdefault("error", report["server"].get("cleanup_error", "owned service process group cleanup failed"))
        if report["server"].get("debug_sync") and report["server"].get("trace_dir"):
            # Debug-sync phase walls attribute device time per phase. Summary
            # failures never mask the probe outcome.
            try:
                report["timing_summary"] = _timing_summary(Path(report["server"]["trace_dir"]), log_dir)
            except Exception as error:
                report["timing_summary"] = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
                _terminal(f"[oscar] TIMING_SUMMARY_ERROR {report['timing_summary']['reason']}", stderr=True)
        external = report.get("external_observation")
        if (serve and isinstance(external, dict) and external.get("windows")
                and report["server"].get("trace_dir")):
            windows = [[item["start_unix"], item["end_unix"], f"external-{item['index']}"]
                       for item in external["windows"] if "end_unix" in item]
            windows_path = log_dir / "external-windows.json"
            atomic_json(windows_path, windows)
            try:
                report["external_progress"] = _progress_summary(
                    Path(report["server"]["trace_dir"]), log_dir, windows_path,
                    time.monotonic() + 30)
            except Exception as error:
                report["external_progress"] = {"status": "failed",
                    "reason": f"{type(error).__name__}: {error}"}
        if report["status"] == "requests_passed_cleanup_pending":
            report["status"] = "passed"
        if report["status"] in {"failed", "interrupted"}:
            # The owned process-group ledger is captured before cleanup, so
            # departed workers' logs remain attributable after CANN flushes.
            owned = {os.getpid(), *report["server"].get("owned_pids", ())}
            attach_plog(report, started_at=started_wall, owned_pids=owned)
        report["elapsed_seconds"] = time.monotonic() - started
        atomic_json(output, report)
        (log_dir / "probe_result.log").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if report.get("error"):
            print(f"[oscar] service detail: {report['error']}", file=sys.stderr, flush=True)
        print(f"[oscar] whole-service {report['status']} report={output}", flush=True)
    return report


def _progress_summary(trace_dir: Path, log_dir: Path, windows_path: Path, deadline):
    output = log_dir / "progress-summary.json"
    command = [sys.executable, "-m", "tools.summarize_progress", str(trace_dir),
               "--windows", str(windows_path), "--output", str(output)]
    environment = dict(os.environ, PYTHONUNBUFFERED="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    result = subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            timeout=_remaining(deadline, 120))
    summary = json.loads(output.read_text()) if output.is_file() else {}
    for row in summary.get("buckets", [])[:16]:
        _terminal(f"[oscar] PROGRESS_BUCKET arm={row['arm']} reqs={row['requests']} "
                  f"kv={row['kv_bucket_k']}K count={row['count']} "
                  f"rank_seconds={round(row['wall_s_sum'], 3)} "
                  f"mean_rank_s={row.get('wall_s_mean_per_rank')} "
                  f"inter_heartbeat_p95_s={round(row['wall_s_p95'], 3)} "
                  f"scope=host_heartbeat_interval")
    _terminal(f"[oscar] PROGRESS_SUMMARY status={summary.get('status', 'failed')} output={output}")
    return {"status": summary.get("status", "failed"), "output": str(output),
            "returncode": result.returncode}


def run_synthetic_only(config_path, *, output, log_dir, command=None, tokenizer_factory=None,
                       native=False, native_report_path: Path | None = None,
                       acceptance_path: Path = ROOT / "configs/acceptance.json"):
    """Run one bounded mixed-length batch on an owned service.

    Archive #137-#139: this dedicated diagnostic supports paired native and
    OSCAR observations, with no standalone performance acceptance claim.
    """
    config_path, output, log_dir = Path(config_path).resolve(), Path(output).resolve(), Path(log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    mode = "synthetic_mixed"
    report = {"status": "running", "mode": mode, "config": str(config_path),
              "variant": "native" if native else "oscar",
              "synthetic_mixed": "not_run", "diagnostic": "not_run", "progress": "not_run", "server": {},
              "performance_acceptance": "not_run"}
    atomic_json(output, report)
    old_signals = {}
    config = None

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    try:
        _require_uninstrumented_synthetic()
        if native and native_report_path is not None:
            raise ServiceProbeError("native synthetic baseline cannot consume another baseline report")
        if native_report_path is not None:
            native_report_path = Path(native_report_path).resolve()
        config = json.loads(config_path.read_text())
        _require_uninstrumented_synthetic(config)
        target_env(config)  # Fail before any NPU touch when selection is absent.
        report["devices"] = config["devices"]
        duration = _positive_time(config, "synthetic_timeout_seconds", 1800)
        deadline = started + duration
        for sig in (signal.SIGTERM, signal.SIGINT):
            old_signals[sig] = signal.signal(sig, interrupt)
        tokenizer = (load_tokenizer if tokenizer_factory is None else tokenizer_factory)(config["model"])
        managed_config = dict(config)
        managed_config["service_startup_timeout_seconds"] = _remaining(deadline,
            _positive_time(config, "service_startup_timeout_seconds", duration))
        if native_report_path is not None:
            managed_config["diagnostic_device_timing"] = True
        with managed_server(managed_config, config_path, log_dir=log_dir,
                            lifecycle=report["server"], command=command, native=native) as server:
            report["synthetic_mixed"] = run_synthetic_mixed(server, config, tokenizer,
                log_dir=log_dir, deadline=deadline)
            atomic_json(output, report)
            if native_report_path is not None and report["synthetic_mixed"].get("status") == "measured":
                report["diagnostic"] = run_device_event_diagnostic(
                    server, config, tokenizer, primary=report["synthetic_mixed"],
                    native_report_path=native_report_path, log_dir=log_dir, deadline=deadline,
                    acceptance_path=acceptance_path)
                atomic_json(output, report)
            windows = [report["synthetic_mixed"]["window"]]
            if not native:
                windows_path = log_dir / "arm-windows.json"
                atomic_json(windows_path, windows)
                report["progress"] = _progress_summary(Path(report["server"]["trace_dir"]),
                                                       log_dir, windows_path, deadline)
            else:
                report["progress"] = {"status": "not_applicable", "reason": "native has no OSCAR trace"}
        report["status"] = ("measured" if report["synthetic_mixed"].get("status") == "measured"
                            else "failed")
    except KeyboardInterrupt as error:
        report.update(status="interrupted", error=str(error))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        for sig, handler in old_signals.items():
            signal.signal(sig, handler)
        report["elapsed_seconds"] = time.monotonic() - started
        atomic_json(output, report)
        if report.get("error"):
            print(f"[oscar] {mode} detail: {report['error']}", file=sys.stderr, flush=True)
        print(f"[oscar] {mode} {report['status']} report={output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/target.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/service_probe.json")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs/service-probe")
    parser.add_argument("--serve", action="store_true", help="keep the validated owned service running until interrupted")
    parser.add_argument("--correctness-only", action="store_true",
                        help="short startup/TP/graph/MTP request gate without synthetic performance; automatic for BF16")
    parser.add_argument("--synthetic", action="store_true",
                        help="run only four synthetic 20/23/27/30K concurrent streaming requests")
    parser.add_argument("--native", action="store_true",
                        help="explicit native baseline for --synthetic; never an OSCAR fallback")
    parser.add_argument("--native-report", type=Path,
                        help="OSCAR synthetic only: run one separately timed NPU-event repeat if the primary batch regresses")
    parser.add_argument("--acceptance", type=Path, default=ROOT / "configs/acceptance.json",
                        help="frozen policy used by the paired runner's diagnostic trigger")
    args = parser.parse_args()
    if args.synthetic:
        if args.correctness_only:
            parser.error("--correctness-only cannot be combined with --synthetic")
        report = run_synthetic_only(args.config, output=args.output, log_dir=args.log_dir,
                                    native=args.native, native_report_path=args.native_report,
                                    acceptance_path=args.acceptance)
        return 0 if report["status"] == "measured" else 130 if report["status"] == "interrupted" else 1
    if args.native:
        parser.error("--native requires --synthetic")
    if args.native_report is not None:
        parser.error("--native-report requires --synthetic")
    report = run_service(args.config, output=args.output, log_dir=args.log_dir, serve=args.serve,
                         correctness_only=args.correctness_only)
    return 0 if report["status"] in {"passed", "stopped"} else 130 if report["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
