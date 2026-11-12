import json

from tools.profile_report import evidence, report, compare
from tools.profile_native import captures, capture_rank


def capture(root, name='host_123_ascend_pt', rank=0):
    source = root / name
    output = source / 'ASCEND_PROFILER_OUTPUT'
    output.mkdir(parents=True)
    if rank is not None:
        (source / f'profiler_info_{rank}.json').write_text('{}')
    (output / 'kernel_details.csv').write_text(
        'Name,Duration(us),Start Time(us),Device Id,Stream Id,Task Id\n'
        'MatMul,1000,10000,4,1,1\n'
        'MatMul,2000,10500,4,1,2\n')
    return source


def test_native_export_import_and_direct_output(tmp_path):
    source = capture(tmp_path)
    for path in (tmp_path, source, source / 'ASCEND_PROFILER_OUTPUT'):
        data = evidence(path, 0, True)
        w, = data['windows']
        assert w['rank'] == 0 and w['device_id'] == '4'
        assert w['steps'] is None and w['decode_steps'] is None
        assert w['task_sum_ms'] == 3
        assert w['busy_union_ms'] == 2.5
        assert w['kernel_stats']['MatMul']['count'] == 2
        assert w['stages'] == {'unknown': 3}
    text = report(tmp_path, skip_trace=True)
    assert '3.000 task-ms MatMul' in text
    assert 'TRANSFER unknown' in text
    assert json.loads((tmp_path / 'profile-report.json').read_text())['status'] == 'PARTIAL'


def test_unknown_rank_is_not_device_or_pid(tmp_path):
    source = capture(tmp_path, rank=None)
    assert capture_rank(source) is None
    assert evidence(tmp_path, 0, True)['windows'] == []
    assert len(evidence(tmp_path, skip_trace=True)['windows']) == 1


def test_multiple_captures_and_devices_are_not_summed(tmp_path):
    source = capture(tmp_path)
    second = capture(tmp_path, 'host_456_ascend_pt')
    with (source / 'ASCEND_PROFILER_OUTPUT/kernel_details.csv').open('a') as f:
        f.write('MatMul,4000,10000,5,1,1\n')
    result = evidence(tmp_path, skip_trace=True)
    assert sorted(w['task_sum_ms'] for w in result['windows']) == [3, 3, 4]
    assert len(captures(tmp_path)) == 2
    assert str(second) in report(tmp_path, skip_trace=True)
    text = compare(tmp_path, tmp_path, skip_trace=True)
    assert 'no normalized comparison' in text
    assert 'FAMILY_DELTA' not in text


def test_raw_export_dispatch_and_rank_filter(tmp_path, monkeypatch):
    from tools import profile_native, profile_recovery
    source = tmp_path / 'host_123_ascend_pt'
    (source / 'FRAMEWORK').mkdir(parents=True)
    (source / 'profiler_info_2.json').write_text('{}')
    calls = []
    monkeypatch.setattr(profile_recovery, 'export_capture', lambda *args: calls.append(args))
    profile_native.analyze(tmp_path, 0)
    assert calls == []
    profile_native.analyze(tmp_path, 2, 42)
    assert calls == [(source, source / 'offline-analysis.log', 42)]
    assert 'use --analyze' in ' '.join(evidence(tmp_path)['windows'][0]['missing'])


def test_native_recovery_reuses_exports(tmp_path, monkeypatch):
    from tools import profile_recovery
    source = capture(tmp_path)
    monkeypatch.setattr(profile_recovery, 'exports_ready', lambda path: True)
    def forbidden(*args, **kwargs):
        raise AssertionError('must reuse existing export')
    monkeypatch.setattr(profile_recovery.subprocess, 'Popen', forbidden)
    profile_recovery.export_capture(source, source / 'analysis.log')


def test_native_export_timeout_retains_raw(tmp_path, monkeypatch):
    import subprocess
    import pytest
    from tools import profile_recovery
    source = capture(tmp_path)
    class Child:
        pid = 123
        calls = 0
        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired('export', timeout)
            return 0
    monkeypatch.setattr(profile_recovery, 'exports_ready', lambda path: False)
    monkeypatch.setattr(profile_recovery.subprocess, 'Popen', lambda *a, **kw: Child())
    killed = []
    monkeypatch.setattr(profile_recovery.os, 'killpg', lambda *args: killed.append(args))
    with pytest.raises(subprocess.TimeoutExpired):
        profile_recovery.export_capture(source, source / 'analysis.log', 1)
    assert killed
    assert (source / 'ASCEND_PROFILER_OUTPUT/kernel_details.csv').exists()


def test_missing_export_is_unknown_not_zero_and_not_a_performance_headline(tmp_path):
    good = capture(tmp_path)
    empty = tmp_path / 'nested' / 'rank0_unexported_ascend_pt'
    (empty / 'FRAMEWORK').mkdir(parents=True)
    (empty / 'profiler_info_0.json').write_text('{}')
    rows = evidence(tmp_path, 0, True)['windows']
    missing, = [w for w in rows if w['source'] == str(empty)]
    assert missing['task_sum_ms'] is None and missing['busy_union_ms'] is None
    text = compare(tmp_path, tmp_path, skip_trace=True)
    assert 'MISSING_CAPTURE baseline' in text and str(empty) in text
    assert text.count('HEADLINE baseline') == text.count('HEADLINE oscar') == 1
    assert 'task_ms=0.000' not in text
    assert str(good) in report(tmp_path, skip_trace=True)
    assert 'DETAIL rank=0 native task_sum_ms=0.000' not in report(tmp_path, skip_trace=True)
