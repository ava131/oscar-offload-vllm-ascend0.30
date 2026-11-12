"""Resume offline exports without recollecting or deleting raw profiler data."""
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def exports_ready(source):
    outputs = list(Path(source).rglob('ASCEND_PROFILER_OUTPUT'))
    if len(outputs) != 1:
        return False
    output = outputs[0]
    try:
        for name in ('kernel_details.csv', 'op_statistic.csv', 'api_statistic.csv'):
            with (output/name).open() as stream:
                rows = csv.reader(stream)
                if not next(rows, None) or not next(rows, None):
                    return False
        with (output/'trace_view.json').open() as stream:
            trace = json.load(stream)
        return bool(trace if isinstance(trace, list) else trace.get('traceEvents'))
    except (OSError, ValueError, AttributeError):
        return False


def resume(captures, *, rank=None, timeout=1800):
    """Each SDK export owns a bounded process group; lock prevents duplicate recovery."""
    failures = []
    with (captures / '.analysis.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another offline recovery is active for this run') from None
        for manifest in sorted(captures.glob('rank*/**/window.json')):
            row = json.loads(manifest.read_text())
            if rank is not None and row.get('rank') != rank:
                continue
            if row.get('status') not in ('captured', 'partial'):
                continue
            for relative in row.get('captures', []):
                source = (manifest.parent / relative).resolve()
                if not source.is_relative_to(manifest.parent.resolve()):
                    raise ValueError('capture path escapes its window')
                if exports_ready(source):
                    print(f'[profile-analysis] REUSE {source}', flush=True)
                    continue
                print(f'[profile-analysis] EXPORT {source}; timeout={timeout}s', flush=True)
                log = manifest.parent / 'offline-analysis.log'
                with log.open('a') as stream:
                    child = subprocess.Popen([sys.executable, '-c',
                        'from torch_npu.profiler.profiler import analyse; import sys; analyse(sys.argv[1], max_process_number=2)',
                        str(source)], stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = child.wait(timeout=timeout)
                    except BaseException:
                        try:
                            os.killpg(child.pid, signal.SIGTERM)
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                        except ProcessLookupError:
                            pass
                        raise
                if code or not exports_ready(source):
                    failures.append(str(source))
                    print(f'[profile-analysis] INCOMPLETE rc={code}; details={log}', flush=True)
        return failures


def export_capture(source, log, timeout=1800):
    """Export a standalone capture; preserve raw data and bound child processes."""
    source = Path(source)
    with (source / '.analysis.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'another analysis is active: {source}') from None
        if exports_ready(source):
            print(f'[profile-analysis] REUSE {source}', flush=True)
            return
        print(f'[profile-analysis] EXPORT {source}; timeout={timeout}s', flush=True)
        with Path(log).open('a') as stream:
            child = subprocess.Popen([sys.executable, '-c',
                'from torch_npu.profiler.profiler import analyse; import sys; analyse(sys.argv[1], max_process_number=2)',
                str(source)], stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = child.wait(timeout=timeout)
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    pass
                raise
        if code or not exports_ready(source):
            raise RuntimeError(f'incomplete export rc={code}; raw data retained; see {log}')


def exclusive_scopes(scopes):
    """Same innermost interval policy as the legacy helper, O(N log N)."""
    import heapq
    from collections import defaultdict
    starts = defaultdict(list)
    edges = set()
    for index, row in enumerate(scopes):
        a, b = row.get('start_ns'), row.get('end_ns')
        if a is None or b is None or b <= a:
            continue
        starts[a].append((b-a, -index, b, row.get('phase', 'unknown')))
        edges.update((a, b))
    active, result = [], defaultdict(float)
    previous = None
    for point in sorted(edges):
        if previous is not None and active:
            result[active[0][3]] += (point-previous)/1e6
        while active and active[0][2] <= point:
            heapq.heappop(active)
        for item in starts[point]:
            heapq.heappush(active, item)
        previous = point
    return dict(result)
