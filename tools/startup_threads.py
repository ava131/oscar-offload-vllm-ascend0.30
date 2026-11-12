# Archive #84/#85: startup budgets must not leak into request handling.
import math
import os
from pathlib import Path

THREAD_ENV = ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'MKL_NUM_THREADS',
              'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
              'NUMEXPR_MAX_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'CMAKE_BUILD_PARALLEL_LEVEL', 'MAX_JOBS')


def available_cpus():
    count = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    try:
        group = next(x.split(':', 2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
        root = Path('/sys/fs/cgroup')
        path = root / group.lstrip('/')
        while path.is_relative_to(root):
            quota = path / 'cpu.max'
            if quota.is_file():
                amount, period = quota.read_text().split()
                if amount != 'max':
                    count = min(count, math.ceil(int(amount) / int(period)))
            if path == root:
                break
            path = path.parent
    except (OSError, ValueError, StopIteration):
        pass
    return max(1, count)


def resolve_workers(value=None):
    if value is None or value == 'auto':
        return available_cpus()
    if isinstance(value, bool) or not str(value).isdigit() or int(value) < 1:
        raise ValueError('parallelism must be auto or a positive integer')
    return int(value)


def serving_env(env):
    result = dict(env)
    for key in THREAD_ENV:
        result.pop(key, None)
    result['OMP_NUM_THREADS'] = '1'
    return result


def available_memory():
    """Remaining host/cgroup memory, excluding swap and reserved hugepages."""
    values = []
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                values.append(int(line.split()[1]) * 1024)
        group = next(x.split(':', 2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
        root = Path('/sys/fs/cgroup')
        path = root / group.lstrip('/')
        while path.is_relative_to(root):
            limit = path / 'memory.max'
            used = path / 'memory.current'
            if limit.is_file() and used.is_file():
                maximum = limit.read_text().strip()
                if maximum != 'max':
                    values.append(max(0, int(maximum) - int(used.read_text())))
            if path == root: break
            path = path.parent
    except (OSError, ValueError, StopIteration):
        pass
    return min(values) if values else None
