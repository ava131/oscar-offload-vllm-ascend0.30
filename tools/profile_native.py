"""Import torch_npu exports from vLLM --profiler-config without OSCAR manifests."""
import json
import re
from collections import defaultdict
from pathlib import Path


def captures(root):
    root = Path(root).resolve()
    found = set()
    if root.name == 'ASCEND_PROFILER_OUTPUT':
        found.add(root.parent)
    for path in root.rglob('ASCEND_PROFILER_OUTPUT'):
        if path.is_dir():
            found.add(path.parent)
    for path in [root, *root.rglob('*_ascend_pt')]:
        if path.is_dir() and (path.name.endswith('_ascend_pt') or (path / 'FRAMEWORK').is_dir()):
            found.add(path)
    return sorted(found)


def capture_rank(source):
    # torch_npu's profiler_info_<rank>.json is explicit distributed-rank metadata.
    # PID, device ID and directory traversal order are NOT rank identifiers.
    ranks = set()
    for path in source.glob('profiler_info*.json'):
        match = re.fullmatch(r'profiler_info_(\d+)\.json', path.name)
        if match:
            ranks.add(int(match[1]))
        try:
            info = json.loads(path.read_text())
            value = info.get('rank_id')
            if type(value) is int and value >= 0:
                ranks.add(value)
        except (ValueError, OSError, AttributeError):
            pass
    return next(iter(ranks)) if len(ranks) == 1 else None


def evidence(root, rank=None, skip_trace=False, window=None):
    from tools.profile_report import kernel_stats, reconcile, shapes
    from tools.profile_stages import parse_stages
    from tools.summarize_timer import _union
    from tools.profile_engines import read_tasks, task_exports, audit, aicpu_exports
    missing = ['native vLLM capture: workload completion, request/cache/MTP statistics and step shapes unavailable',
               'native capture is an unsegmented interval; not a verified decode/prefill window; no normalized comparison']
    result = dict(run={'source': 'vllm_profiler_config'}, windows=[], missing=missing,
                  transfers={}, transfer_bytes={}, status='PARTIAL')
    sources = captures(root)
    if not sources:
        missing.append('no Ascend captures found; supply torch_profiler_dir or an *_ascend_pt directory')
    for source in sources:
        identity = capture_rank(source)
        if rank is not None and identity != rank:
            if identity is None:
                missing.append(f'{source.name}: rank unknown; omitted by --rank; omit --rank to inspect')
            continue
        reasons = ['step count, shape and host scope metadata unavailable']
        output = source / 'ASCEND_PROFILER_OUTPUT'
        files = task_exports(output)
        tasks = read_tasks(files[0], reasons) if len(files) == 1 else []
        auxiliary = aicpu_exports(output,files,reasons)
        if len(files) != 1:
            reasons.append(f'expected one kernel_details export, found {len(files)}; use --analyze for raw data')
        trace = output / 'trace_view.json'
        trace_tasks = []
        if skip_trace:
            reasons.append('trace stage attribution deferred (--skip-trace)')
        elif trace.exists():
            trace_tasks = parse_stages(trace, reasons)
        else:
            reasons.append('trace_view.json missing')
        # Keep captures and devices separate; never add rank or session times.
        groups = defaultdict(list)
        for task in tasks:
            groups[task['device_id']].append(task)
        for task in [*auxiliary,*trace_tasks]:
            if task.get('placement',{}).get('engine')=='AI_CPU':
                groups.setdefault(task.get('device_id'),[])
        if not groups:
            groups[None] = []
        for device, rows in groups.items():
            issues = list(reasons)
            stages, attribution = reconcile(rows, trace_tasks)
            if stages.get('unknown', 0) or not rows:
                issues.append('target/draft device attribution incomplete')
            if not any(t['counters'] for t in rows):
                issues.append('numeric PMU counters missing')
            intervals = [(t['start_ms'], t['start_ms'] + t['duration_ms']) for t in rows if t['start_ms'] is not None]
            complete = bool(rows) and len(intervals) == len(rows) and device is not None
            if not complete:
                issues.append('device/timestamp coverage incomplete; busy union unavailable')
            kernels, families = defaultdict(float), defaultdict(float)
            for task in rows:
                kernels[task['name']] += task['duration_ms']
                families[task['phase']] += task['duration_ms']
            result['windows'].append(dict(rank=identity, device_id=device, source=str(source),
                window='native', status='PARTIAL', batches=[], steps=None, decode_steps=None,
                task_sum_ms=sum(t['duration_ms'] for t in rows) if rows else None,
                busy_union_ms=_union(intervals) if complete else None,
                kernels=dict(kernels), families=dict(families), kernel_stats=kernel_stats(rows),
                shape=shapes([]), attribution=attribution, stages=stages,
                host_inclusive_ms={}, host_exclusive_ms={}, missing=issues,
                placement=audit(rows, [t for t in trace_tasks if t.get('device_id') == device],
                    [t for t in auxiliary if t.get('device_id') == device])))
    if rank is not None and not result['windows']:
        missing.append(f'no capture with verified rank={rank}')
    return result


def analyze(root, rank=None, timeout=1800):
    """Reuse bounded SDK export machinery without creating fake capture manifests."""
    from tools.profile_recovery import export_capture
    sources = captures(root)
    if not sources:
        raise ValueError('no Ascend raw captures found')
    for source in sources:
        if rank is not None and capture_rank(source) != rank:
            continue
        export_capture(source, source / 'offline-analysis.log', timeout)
