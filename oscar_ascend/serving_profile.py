"""Opt-in, scheduler-coordinated captures. Archive #133/#167: raw-only workers."""
from dataclasses import dataclass
import uuid
import json
import os
import threading
import time
from contextlib import nullcontext, contextmanager
from pathlib import Path

from .diagnostic_timer import _create_profiler, _rank, raw_capture_paths
from .passive_timing import _metadata

_selection = None
_session = None
_prompts = {}
_noop = nullcontext()
_frozen = False
_transfers = {}
_transfer_lock = threading.Lock()


def transfer_phase(name, elapsed, success):
    """Whole-run host aggregates, including file writes; overlapping phases are not additive."""
    with _transfer_lock:
        row = _transfers.setdefault(name, dict(count=0, failed=0, total_s=0., max_s=0.))
        row['count'] += 1
        row['failed'] += int(not success)
        row['total_s'] += elapsed
        row['max_s'] = max(row['max_s'], elapsed)


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def control():
    return json.loads(Path(os.environ['OSCAR_PROFILE_CONTROL']).read_text())


def scheduler_state(scheduler):
    config = control()
    atomic(Path(config['output_dir']) / 'scheduler.json', dict(
        wall_time=time.time(), jobs=len(scheduler.jobs), pending_saves=len(scheduler.pending_saves)))


def freeze_stats(stats):
    """Snapshot before diagnostic flush registration, excluding all flush counters."""
    global _frozen
    config = control()
    if config['enabled'] or _frozen:
        return
    with stats.lock:
        stats.report(force=True)
        atomic(Path(config['output_dir']) / 'statistics-cutoff.json', dict(
            run_id=stats.run_id, sequence=stats.sequence))
    _frozen = True


def select_batch(output, jobs):
    global _selection
    config = control()
    if not config.get('enabled', True):
        return {'stop': True}
    if _selection is None:
        _selection = dict(window=None, ordinal=0, decode=0, early=0, done=[])
    state = _selection
    meta = _metadata(output)
    computed = {}
    for request in getattr(output, 'scheduled_new_reqs', ()):
        tokens = getattr(request, 'prompt_token_ids', None)
        if tokens is not None:
            _prompts[request.req_id] = len(tokens)
        computed[request.req_id] = getattr(request, 'num_computed_tokens', 0)
    cached = getattr(output, 'scheduled_cached_reqs', None)
    if cached is not None:
        computed.update(zip(cached.req_ids, cached.num_computed_tokens))
    counts = getattr(output, 'num_scheduled_tokens', {})
    lengths = [computed[key] for key in counts if key in computed]
    meta.update(request_count=len(counts), context_min=min(lengths, default=None), context_max=max(lengths, default=None))
    if counts:
        if all(key in _prompts and key in computed for key in counts):
            prompt = sum(min(n, max(0, _prompts[key] - computed[key])) for key, n in counts.items())
            decode_requests = sum(computed[key] >= _prompts[key] for key in counts)
            meta.update(bucket='mixed' if prompt and decode_requests else 'prefill' if prompt else 'decode',
                        scheduled_prompt_tokens=prompt, scheduled_decode_requests=decode_requests,
                        scheduled_decode_tokens=sum(counts.values())-prompt,
                        scheduled_prompt_requests=sum(computed[k] < _prompts[k] for k in counts))
        else:
            meta['bucket'] = 'unknown'
    for key in getattr(output, 'finished_req_ids', ()):
        _prompts.pop(key, None)
    load = any(job.operation == 'load' for job in jobs)
    if config.get('mode') == 'control':
        return None
    eligible = meta['bucket'] == 'decode' and (meta.get('scheduled_decode_requests') or 0) >= config.get('min_decode_requests', 24)
    if state['window'] is None:
        choice = ('early' if 'early' not in state['done'] and meta['bucket'] in ('prefill', 'mixed') else
                  'decode' if 'decode' not in state['done'] and eligible else
                  'load' if 'decode' in state['done'] and 'load' not in state['done'] and load else None)
        if choice is None:
            return None
        state.update(window=choice, ordinal=0, decode=0, early=0)
    state['ordinal'] += 1
    recorded = state['ordinal'] > 2
    if recorded and eligible:
        state['decode'] += 1
    if recorded and meta['bucket'] in ('prefill', 'mixed'):
        state['early'] += 1
    window = state['window']
    end = recorded and ((window == 'load' and state['ordinal'] >= 10) or
          (window == 'early' and (state['early'] >= 8 or state['ordinal'] >= 122)) or
          (window == 'decode' and (state['decode'] >= config['decode_steps'] or state['ordinal'] >= 122)))
    result = dict(window=window, ordinal=state['ordinal'], end=end, recorded=recorded,
                  metadata=meta, min_decode_requests=config.get('min_decode_requests', 24), load=load, decode_count=state['decode'], early_count=state['early'],
                  transfers=[j.event_id for j in jobs], selected_wall_time=time.time())
    if end:
        state['done'].append(window)
        state['window'] = None
    return result


def active():
    return _session is not None


def begin_step(output):
    global _session
    metadata = getattr(output, 'kv_connector_metadata', None)
    command = getattr(metadata, 'profile', None)
    if not command:
        return
    if command.get('stop'):
        if _session:
            _finish('partial')
        with _transfer_lock:
            atomic(Path(control()['output_dir']) / f'rank{_rank()}' / 'transfers.json', _transfers)
        atomic(Path(control()['output_dir']) / f'rank{_rank()}' / 'finalized.json',
               dict(rank=_rank(), thread=threading.get_ident(), wall_time=time.time()))
        return
    if _session is None:
        config = control()
        directory = Path(config['output_dir']) / ('rank' + str(_rank())) / command['window']
        directory.mkdir(parents=True, exist_ok=True)
        # Use a dynamic schedule so an early stop saves on the worker thread.
        profiler = _create_profiler(directory, 'PipeUtilization', 'rank' + str(_rank()))
        import torch_npu
        action = torch_npu.profiler.ProfilerAction
        state = dict(profiler=profiler, directory=directory, thread=threading.get_ident(),
                     rows=[], closing=False, saving=False, action=action, setup_start=time.monotonic())
        profiler.schedule = lambda step: (action.NONE if state['closing'] else
                                          action.RECORD_AND_SAVE if state['saving'] else
                                          action.WARMUP if step < 2 else action.RECORD)
        profiler.current_action = profiler.schedule(0)
        atomic(directory / 'window.json', dict(
            status='collecting', rank=_rank(), steps=[], captures=[]))
        _session = state
        try:
            profiler.start()
        except BaseException as error:
            atomic(directory / 'window.json', dict(status='error', rank=_rank(),
                   steps=[], captures=[], error=f'profiler_start: {error}'))
            _session = None
            raise
        state['setup_ms'] = (time.monotonic() - state['setup_start']) * 1000
    _session['command'] = command
    _session['rows'].append(dict(command, batch_id=getattr(metadata, 'batch_id', None),
                                scopes=[], dropped_scopes=0, start_ns=time.perf_counter_ns()))


def _finish(status):
    global _session
    state = _session
    if threading.get_ident() != state['thread']:
        raise RuntimeError('profile finalization must run on inference thread')
    started = time.monotonic()
    record = dict(status=status, rank=_rank(), steps=state['rows'], captures=[],
                  setup_ms=state['setup_ms'])
    try:
        state['saving'] = True
        state['profiler'].step()
        state['closing'] = True
        state['profiler'].step()
        state['profiler'].stop()
        command = state.get('command', {})
        config = control()
        if status == 'captured' and command.get('window') == 'decode' and command.get('decode_count', 0) < config.get('decode_steps', 30):
            status = 'partial'
        if status == 'captured' and command.get('window') == 'early' and command.get('early_count', 0) < 8:
            status = 'partial'
        if any(row.get('unexpected_graph_capture') for row in state['rows']):
            status = 'partial'
        record.update(status=status, captures=raw_capture_paths(state['directory']))
        if not record['captures']:
            record.update(status='error', error='no raw profiler payload')
    except BaseException as error:
        record.update(status='error', error=f'profiler_finish: {error}')
        raise
    finally:
        record['finalize_ms'] = (time.monotonic() - started) * 1000
        atomic(state['directory'] / 'window.json', record)
        _session = None


def end_step(error=None):
    if _session is None:
        return
    row = _session['rows'][-1]
    row['end_ns'] = time.perf_counter_ns()
    if error is not None:
        row['error'] = str(error)[:1000]
    if error is not None or _session['command']['end']:
        _finish('error' if error else 'captured')
    else:
        _session['profiler'].step()


@contextmanager
def phase(name, **fields):
    if not active():
        yield
        return
    row = _session['rows'][-1]
    if len(row['scopes']) >= 4096:
        row['dropped_scopes'] += 1
        yield
        return
    from torch.profiler import record_function
    item = dict(phase=name, start_ns=time.perf_counter_ns())
    row['scopes'].append(item)
    try:
        with record_function('oscar_timer::' + name):
            yield
    finally:
        item['end_ns'] = time.perf_counter_ns()


def note_graph_capture():
    if active():
        _session['rows'][-1]['unexpected_graph_capture'] = True


@dataclass
class ProfileMetadata:
    profile: dict | None
    batch_id: str


def schedule_without_offload(scheduler, output):
    if getattr(scheduler, 'connector', None) is not None:
        return
    if isinstance(output.kv_connector_metadata, ProfileMetadata):
        return
    if output.kv_connector_metadata is not None:
        raise RuntimeError('profiling metadata field already occupied')
    output.kv_connector_metadata = ProfileMetadata(select_batch(output, []), uuid.uuid4().hex)
    atomic(Path(control()['output_dir']) / 'scheduler.json', dict(jobs=0, pending_saves=0, wall_time=time.time()))
