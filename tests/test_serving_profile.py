import json
import pytest
from types import SimpleNamespace

from oscar_ascend import serving_profile as profile


def test_decode_quota_excludes_warmup_and_mixed(tmp_path, monkeypatch):
    control = tmp_path / 'control.json'
    control.write_text(json.dumps(dict(enabled=True, decode_steps=30)))
    monkeypatch.setenv('OSCAR_PROFILE_CONTROL', str(control))
    monkeypatch.setattr(profile, '_selection', None)
    meta = dict(bucket='decode', scheduled_decode_requests=27)
    monkeypatch.setattr(profile, '_metadata', lambda output: dict(meta))
    result = [profile.select_batch(SimpleNamespace(), []) for _ in range(12)]
    assert result[-1]['decode_count'] == 10
    meta['bucket'] = 'mixed'
    for _ in range(3):
        row = profile.select_batch(SimpleNamespace(), [])
        assert row['decode_count'] == 10
        assert not row['end']
    meta['bucket'] = 'decode'
    for _ in range(20):
        row = profile.select_batch(SimpleNamespace(), [])
    assert row['end'] and row['decode_count'] == 30


def test_decode_capture_is_bounded(tmp_path, monkeypatch):
    control = tmp_path / 'control.json'
    control.write_text(json.dumps(dict(enabled=True, decode_steps=30)))
    monkeypatch.setenv('OSCAR_PROFILE_CONTROL', str(control))
    monkeypatch.setattr(profile, '_selection', None)
    meta = dict(bucket='decode', scheduled_decode_requests=27)
    monkeypatch.setattr(profile, '_metadata', lambda output: dict(meta))
    profile.select_batch(None, [])
    meta['bucket'] = 'mixed'
    for _ in range(121):
        row = profile.select_batch(None, [])
    assert row['end'] and row['decode_count'] == 0


def test_empty_report_is_explicit(tmp_path):
    from tools.profile_report import report
    text = report(tmp_path)
    assert 'PARTIAL' in text
    assert text.endswith('OSCAR_PROFILE_SUMMARY_END')


def test_drain_waits_for_terminal_records_and_transfers(tmp_path):
    from tools.profile_serve import Workload
    from tools.profile_report import gauges
    work = Workload()
    metrics = gauges('vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting{engine="0"} 0\n')
    journal = tmp_path / 'stats.jsonl'
    rows = [dict(event='REQUEST_REGISTERED', run_id='r', request_key='a'),
            dict(event='REQUEST_COMPLETE', run_id='r', request_key='a', status='FINISHED_LENGTH_CAPPED')]
    journal.write_text(json.dumps(rows[0])+'\n'+json.dumps(rows[1])[:-1])
    work.poll(tmp_path)
    assert not work.drained(1, metrics, dict(jobs=0, pending_saves=0))
    with journal.open('a') as stream:
        stream.write('}\n')
    work.poll(tmp_path)
    assert not work.drained(1, metrics, dict(jobs=1, pending_saves=0))
    assert not work.drained(2, metrics, dict(jobs=0, pending_saves=0))
    assert not work.drained(1, {}, dict(jobs=0, pending_saves=0))
    assert work.drained(1, metrics, dict(jobs=0, pending_saves=0))
    work.poll(tmp_path)
    assert len(work.completed) == 1


def test_stop_flush_finalizes_on_inference_thread(tmp_path, monkeypatch):
    import threading
    calls = []
    class Profiler:
        def step(self):
            calls.append(('step', profile._session['saving'], profile._session['closing']))
        def stop(self):
            calls.append(('stop',))
    directory = tmp_path / 'rank0/decode'
    directory.mkdir(parents=True)
    monkeypatch.setattr(profile, '_rank', lambda: 0)
    monkeypatch.setattr(profile, 'control', lambda: dict(output_dir=str(tmp_path), decode_steps=30))
    monkeypatch.setattr(profile, 'raw_capture_paths', lambda path: ['raw'])
    monkeypatch.setattr(profile, '_session', dict(profiler=Profiler(), directory=directory,
        thread=threading.get_ident(), rows=[], setup_ms=1, command={}, closing=False, saving=False))
    output = SimpleNamespace(kv_connector_metadata=SimpleNamespace(profile={'stop': True}))
    profile.begin_step(output)
    assert calls == [('step', True, False), ('step', True, True), ('stop',)]
    assert profile._session is None
    assert json.loads((directory/'window.json').read_text())['status'] == 'partial'
    assert (tmp_path/'rank0/finalized.json').exists()


def test_report_missing_exports_and_rank_mismatch_are_partial(tmp_path):
    from tools.profile_report import evidence, report
    root = tmp_path / 'profiles'
    for rank, batch in [(0, 'a'), (1, 'b')]:
        directory = root / f'rank{rank}/decode'
        directory.mkdir(parents=True)
        (directory/'window.json').write_text(json.dumps(dict(rank=rank, status='captured', steps=[
            dict(recorded=True, batch_id=batch, metadata=dict(bucket='decode', scheduled_decode_requests=27))])))
    result = evidence(root)
    assert result['status'] == 'PARTIAL'
    assert 'decode: rank batch IDs differ' in result['missing']
    assert any('PMU' in item for item in result['windows'][0]['missing'])
    text = report(root)
    assert len(text.splitlines()) <= 80 and len(text.encode()) <= 16384


def test_stage_keeps_oscar_kernel_inside_draft(tmp_path):
    from tools.profile_stages import parse_stages
    path = tmp_path/'trace.json'
    path.write_text(json.dumps([
        dict(ph='M', name='process_name', pid=2, args={'name':'Ascend Hardware'}),
        dict(ph='X', name='oscar_timer::draft_forward', pid=1, tid=1, ts=0, dur=100),
        dict(ph='X', name='launch', pid=1, tid=1, ts=10, dur=2, args={'correlation_id':7}),
        dict(ph='X', cat='kernel', name='oscar_attention_kernel', pid=2, tid=1, ts=50, dur=20, args={'correlation_id':7}),
        dict(ph='X', cat='kernel', name='unrelated', pid=2, tid=1, ts=70, dur=10),
    ]))
    tasks = parse_stages(path)
    assert tasks[0]['phase'] == 'draft_forward'
    assert tasks[1]['phase'] == 'unknown'


def test_supervisor_disarms_before_flush_and_cleans_before_analysis(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from tools import profile_serve as launcher, service_probe, npu_resources
    root = tmp_path
    log = root/'service'
    stats = log/'statistics'
    stats.mkdir(parents=True)
    (stats/'s.jsonl').write_text('\n'.join(json.dumps(row) for row in [
        dict(event='REQUEST_REGISTERED', run_id='r', request_key='a'),
        dict(event='REQUEST_COMPLETE', run_id='r', request_key='a', status='FINISHED_LENGTH_CAPPED')])+'\n')
    captures = root/'profiles'
    captures.mkdir()
    (captures/'scheduler.json').write_text('{"jobs":0,"pending_saves":0}')
    settings = dict(enabled=True, output_dir=str(captures), mode='profile', decode_steps=30)
    profile.atomic(root/'profile-control.json', settings)
    calls = []
    @contextmanager
    def managed(config, path, *, log_dir, lifecycle, native=False):
        try:
            yield SimpleNamespace(check_alive=lambda: None, base_url='http://localhost')
        finally:
            lifecycle['cleanup_complete'] = True
            calls.append('cleanup')
    def http(url, **kwargs):
        if url.endswith('/metrics'):
            return 'vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n'
        assert json.loads((root/'profile-control.json').read_text())['enabled'] is False
        calls.append('flush')
        for rank in range(4):
            profile.atomic(captures/f'rank{rank}/finalized.json', {})
        profile.atomic(captures/'statistics-cutoff.json', {})
    def release(*args, **kwargs):
        assert calls == ['flush', 'cleanup']
        calls.append('release')
        return {'status':'passed'}
    monkeypatch.setattr(service_probe, 'managed_server', managed)
    monkeypatch.setattr(service_probe, '_http', http)
    monkeypatch.setattr(npu_resources, 'read_npu_resources', lambda *a, **k: {})
    monkeypatch.setattr(npu_resources, 'wait_for_release', release)
    monkeypatch.setattr(launcher.time, 'sleep', lambda seconds: None)
    profile.atomic(root/'finish.json', {'run_id':root.name})
    args = SimpleNamespace(scene='accuracy', mode='profile', expected_requests=1, idle_timeout=10, workload_timeout=10, drain_timeout=10)
    assert launcher.supervise(root, settings, args, {'served_model_name':'test'}, root/'config.json', {}, log) == 0
    assert calls == ['flush', 'cleanup', 'release']
    assert json.loads((root/'run.json').read_text())['status'] == 'finished'


def test_accuracy_single_request_and_transport(tmp_path, monkeypatch):
    import pickle, copy
    monkeypatch.setattr(profile, '_selection', None)
    monkeypatch.setattr(profile, 'control', lambda: dict(enabled=True, decode_steps=30, min_decode_requests=1, output_dir=str(tmp_path)))
    monkeypatch.setattr(profile, '_metadata', lambda output: dict(bucket='decode', scheduled_decode_requests=1))
    output = SimpleNamespace(kv_connector_metadata=None)
    profile.schedule_without_offload(SimpleNamespace(connector=None), output)
    carrier = output.kv_connector_metadata
    assert carrier.profile['window'] == 'decode'
    for restored in (pickle.loads(pickle.dumps(carrier)), copy.deepcopy(carrier)):
        assert restored == carrier
    assert json.loads((tmp_path/'scheduler.json').read_text())['jobs'] == 0


@pytest.mark.parametrize('report_mode, expected', [('quick', ['--rank', '0', '--skip-trace']), ('full', [])])
def test_launcher_automatic_report_scope(tmp_path, monkeypatch, report_mode, expected):
    from tools import profile_serve, install_serve
    config = tmp_path/'config.json'
    config.write_text(json.dumps({'enable_prefix_caching': True}))
    root = tmp_path/'run'
    calls = []
    def install(argv, **kwargs):
        (root/'run.json').write_text(json.dumps({'lifecycle': {'cleanup_complete': True},
                                              'resource_release': {'status': 'passed'}}))
        return 0
    monkeypatch.setattr(install_serve, 'main', install)
    monkeypatch.setattr(profile_serve.subprocess, 'run', lambda command, **kwargs: calls.append(command))
    for name in ('OSCAR_PROFILE_CONTROL', 'OSCAR_TIMER_CONTROL', 'OSCAR_PASSIVE_TIMING_CONTROL'):
        monkeypatch.delenv(name, raising=False)
    flags = [] if report_mode == 'quick' else ['--report-mode', 'full']
    assert profile_serve.main(['--config', str(config), '--log-dir', str(root), *flags]) == 0
    assert len(calls) == 1
    assert calls[0][4:] == ['--analyze', *expected]
    control = json.loads((root/'profile-control.json').read_text())
    assert control['decode_steps'] == 30
    assert control['enabled'] is False
