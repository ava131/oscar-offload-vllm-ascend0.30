"""Bounded host-only crash context. Never reads or synchronizes device data."""
from collections import deque
import json
import os
from pathlib import Path
import sys
import threading
import time


class Recorder:
    def __init__(self, directory):
        self.path = Path(directory) / f"flight-{os.getpid()}.jsonl"
        self.lock = threading.Lock()
        self.io_lock = threading.Lock()
        self.batches = deque(maxlen=64)
        self.sequence = 0
        self.batch = 0
        self.saved = 0
        self.warned = False
        self.manifests = {}
        self.manifest_bytes = 0
        self.dropped = 0
        self.manifest_saved_bytes = 0

    def record(self, event, **fields):
        with self.lock:
            if event == "batch_begin" or not self.batches:
                self.batch += 1
                self.batches.append([[], 0])
            self.sequence += 1
            current = self.batches[-1]
            if event not in {"exception", "graph_capture_return"} and (len(current[0]) >= 256 or current[1] >= 65000):
                self.dropped += 1
                return
            row = json.dumps(dict(fields, event=event, pid=os.getpid(),
                                  batch=self.batch, sequence=self.sequence,
                                  wall_time=time.time(), monotonic=time.monotonic()),
                             separators=(",", ":")) + "\n"
            current = self.batches[-1]
            if event == "exception":
                while current[0] and (len(current[0]) >= 256 or current[1] + len(row.encode()) > 65536):
                    _, removed = current[0].pop()
                    current[1] -= len(removed.encode())
            if len(current[0]) < 256 and current[1] + len(row.encode()) <= 65536:
                current[0].append((self.sequence, row))
                current[1] += len(row.encode())
            if event == "graph_capture_return":
                key = str(fields.get("wrapper")) + ":" + fields.get("descriptor", "")
                guards = [json.loads(item) for _, item in current[0]
                          if '"event":"guard_submit"' in item]
                manifest = json.dumps(dict(fields, guards=guards, pid=os.getpid())) + "\n"
                size = len(manifest.encode())
                if key not in self.manifests and self.manifest_bytes + size <= 1 << 20:
                    self.manifests[key] = manifest
                    self.manifest_bytes += size

    def flush(self):
        with self.io_lock:
            with self.lock:
                rows = [(seq, row) for batch, _ in self.batches for seq, row in batch
                        if seq > self.saved]
            if not rows:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock:
                manifest = "".join(self.manifests.values())
            if manifest and len(manifest.encode()) != self.manifest_saved_bytes:
                target = self.path.with_suffix(".captures.jsonl")
                temporary = target.with_suffix(".tmp")
                temporary.write_text(manifest)
                temporary.replace(target)
                self.manifest_saved_bytes = len(manifest.encode())
            chunk = "".join(row for _, row in rows)
            if self.path.exists() and self.path.stat().st_size + len(chunk.encode()) > 8 << 20:
                self.path.replace(self.path.with_suffix(".jsonl.1"))
            with self.path.open("a") as out:
                out.write(chunk)
            self.saved = rows[-1][0]

    def background(self):
        while True:
            time.sleep(1)
            try:
                self.flush()
            except Exception as error:
                self.warn(error)

    def warn(self, error):
        if not self.warned:
            self.warned = True
            print(f"OSCAR flight recorder failed: {error}", file=sys.stderr, flush=True)


_recorder = None
_pid = None
_hook_installed = False


def install_thread_hook():
    global _hook_installed
    if _hook_installed:
        return
    original = threading.excepthook
    def hook(args):
        if args.thread.name == "WorkerAsyncOutputCopy":
            record("exception", site=args.thread.name, error=str(args.exc_value)[:4096])
        original(args)
    threading.excepthook = hook
    _hook_installed = True


def record(event, **fields):
    global _recorder, _pid
    directory = os.environ.get("OSCAR_FLIGHT_LOG_DIR")
    if not directory:
        return
    try:
        if _pid != os.getpid():
            install_thread_hook()
            _recorder = Recorder(directory)
            _pid = os.getpid()
            threading.Thread(target=_recorder.background, daemon=True,
                             name="OscarFlightRecorder").start()
        _recorder.record(event, **fields)
        if event == "exception":
            _recorder.flush()
    except Exception as error:
        if _recorder is not None:
            _recorder.warn(error)
