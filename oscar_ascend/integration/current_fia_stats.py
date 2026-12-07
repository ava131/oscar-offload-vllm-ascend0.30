"""Archive #130/#157: count host enqueues on the rank-zero worker."""
import json
import os
import threading
from collections import Counter
from pathlib import Path


def batch_shape(ends):
    if len(ends) == 1:
        return "single"
    width = ends[0]
    return "equal" if all(end == row * width for row, end in enumerate(ends, 1)) else "ragged"


class RouteCounts:
    def __init__(self, mode):
        self.mode = mode
        self.counts = {"main": Counter(), "mtp": Counter()}
        self.lock = threading.Lock()
        self.changed = True  # Publish a zero sample even if the workload has only hits.
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._report, name="OscarCurrentFIA", daemon=True)

    def record(self, stage, shape, api):
        with self.lock:
            self.counts[stage][f"{shape}_{api}"] += 1
            self.changed = True

    def snapshot(self, *, final=False):
        with self.lock:
            if not self.changed and not final:
                return
            self.changed = False
            row = {"mode": self.mode, "rank": 0, "pid": os.getpid(), "final": final,
                   "layer_calls": {stage: dict(counts) for stage, counts in self.counts.items()}}
        try:
            print("[oscar-fia] SUMMARY " + json.dumps(row, separators=(",", ":")), flush=True)
        except (OSError, ValueError):
            self.stop.set()  # A closed log sink cannot publish further coverage.

    def _report(self):
        while not self.stop.wait(60):
            self.snapshot()

    def close(self):
        self.stop.set()
        self.thread.join()
        self.snapshot(final=True)


_counts = None


def record_current_fia(*, mode, stage, lengths, api):
    counts = _counts
    if counts is not None and counts.mode == mode:
        counts.record(stage, batch_shape(lengths), api)


def install_worker_hooks(module, patch):
    """Hook only a candidate launched with an explicit effective configuration."""
    path = os.environ.get("OSCAR_TARGET_CONFIG")
    if not path or os.environ.get("OSCAR_ENABLED") != "1":
        return
    mode = json.loads(Path(path).read_text()).get("current_fia_mode")
    if mode not in ("v1", "b", "c"):
        return

    def init(original):
        def wrapped(worker, *args, **kwargs):
            global _counts
            result = original(worker, *args, **kwargs)
            if worker.rank == 0 and _counts is None:
                _counts = RouteCounts(mode)
                _counts.thread.start()
            return result
        return wrapped

    def shutdown(original):
        def wrapped(worker, *args, **kwargs):
            global _counts
            try:
                return original(worker, *args, **kwargs)
            finally:
                if worker.rank == 0 and _counts is not None:
                    counts, _counts = _counts, None
                    counts.close()
        return wrapped

    patch(module.NPUWorker, "init_device", init)
    patch(module.NPUWorker, "shutdown", shutdown)
