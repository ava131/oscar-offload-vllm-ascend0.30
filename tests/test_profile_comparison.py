import pytest

from tools.profile_report import reconcile, kernel_stats, shapes


def task(name='matmul', phase='target_forward', duration=2):
    return dict(name=name, phase=phase, duration_ms=duration, start_ms=10,
                task_id=1, stream_id=2, device_id=0, counters={})


def test_missing_communication_and_trace_only_tasks_reconcile():
    stages, coverage = reconcile([task(), task('HCCL')], [task(), task('extra')])
    assert stages == {'target_forward': 2, 'unknown': 2}
    assert coverage == {'tasks': 2, 'matched': 1}


def test_ambiguous_and_conflicting_trace_matches_are_unknown():
    assert reconcile([task()], [task(), task()])[0] == {'unknown': 2}
    other = task()
    other['stream_id'] = 9
    assert reconcile([task()], [other])[0] == {'unknown': 2}


def test_kernel_distributions_and_counter_coverage():
    a, b = task(duration=1), task(duration=3)
    for row, value in ((a, 20), (b, 60)):
        row['counters'] = {'aiv_vec_ratio': dict(value=value, unit='%', raw=value)}
    stats = kernel_stats([a,b])['matmul']
    assert stats['count'] == 2
    assert stats['p50_ms'] == 2
    assert stats['p95_ms'] == pytest.approx(2.9)
    assert stats['counters']['aiv_vec_ratio']['duration_weighted_mean'] == 50
    assert stats['counters']['aiv_vec_ratio']['covered_task_ms'] == 4


def test_old_shape_metadata_remains_unverified():
    result = shapes([{'metadata': {'bucket':'decode', 'scheduled_prompt_requests':1}}])
    assert result['inconsistent_steps'] == 1
    assert result['exact_shape_match'] == 'unverified'


def test_existing_capture_skip_trace_and_quota(tmp_path, monkeypatch):
    import json
    from tools import profile_report, profile_stages
    from tools import summarize_timer
    window = tmp_path/'profiles'/'rank0'/'early'
    window.mkdir(parents=True)
    steps = [dict(recorded=True, metadata={'bucket':'decode'}, scopes=[]) for _ in range(119)]
    steps.append(dict(recorded=True, metadata={'bucket':'prefill'}, scopes=[]))
    (window/'window.json').write_text(json.dumps(dict(rank=0, status='partial', steps=steps)))
    (window/'kernel_details.csv').write_text('fixture')
    (window/'trace_view.json').write_text('must not read')
    monkeypatch.setattr(summarize_timer, 'parse_csv', lambda *args: [task()])
    def forbidden(*args):
        raise AssertionError('skip-trace opened trace')
    monkeypatch.setattr(profile_stages, 'parse_stages', forbidden)
    result = profile_report.evidence(tmp_path, 0, True)['windows'][0]
    assert result['shape']['buckets'] == {'decode':119, 'prefill':1}
    assert any('early_quota_unmet' in reason for reason in result['missing'])
    assert not any('unexpected_graph_capture' in reason for reason in result['missing'])
    assert sum(result['stages'].values()) == result['task_sum_ms']
    output = profile_report.compare(tmp_path, tmp_path, skip_trace=True, window="early")
    assert 'baseline early' in output and 'oscar early' in output
    assert len(output.splitlines()) <= 80 and len(output.encode()) <= 16384

def test_shared_trace_identity_is_not_attributed():
    assert reconcile([task(),task()], [task()])[0] == {'unknown':4}


def test_both_operator_summaries_precede_optional_verbose_counters(tmp_path, monkeypatch):
    from tools import profile_report
    kernels = {f'kernel{i}': dict(count=100, total_ms=100-i, mean_ms=1.0,
        p50_ms=1.0, p95_ms=1.1, max_ms=2.0, counters={
            f'aiv_mte2_ratio_{j}': {'value': 0.1, 'unit': 'ratio', 'details': 'x'*100}
            for j in range(12)}) for i in range(10)}
    window = dict(window='native', rank=0, steps=None, task_sum_ms=955,
        busy_union_ms=900, families={'attention': 955}, kernel_stats=kernels,
        shape={}, missing=[], stages={'unknown':955}, host_inclusive_ms={}, host_exclusive_ms={})
    monkeypatch.setattr(profile_report, 'evidence', lambda *a: dict(windows=[window], missing=[]))
    text = profile_report.compare(tmp_path, tmp_path, top=10)
    assert text.count('  kernel9 ') == 2
    assert text.count('  FAMILIES ') == 2
    assert '    PMU ' not in text
    detailed = profile_report.compare(tmp_path, tmp_path, top=10, pmu=True)
    assert detailed.count('  kernel9 ') == 2
    assert detailed.rindex('  kernel9 ') < detailed.index('    PMU ')
    assert len(detailed.splitlines()) <= 80 and len(detailed.encode()) <= 16384
    import json
    saved = json.loads((tmp_path / 'profile-comparison.json').read_text())
    assert saved['oscar']['windows'][0]['kernel_stats']['kernel9']['counters']
