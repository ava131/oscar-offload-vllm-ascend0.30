import json
import random
from tools.profile_recovery import exclusive_scopes, exports_ready, resume
from tools.summarize_timer import _exclusive_scopes
import pytest


def test_overlap_matches_legacy():
    rng = random.Random(5)
    rows = []
    for i in range(200):
        start = rng.randrange(100)
        rows.append(dict(start_ns=start, end_ns=start+rng.randrange(1,100), phase=str(i%7)))
    assert exclusive_scopes(rows) == pytest.approx(_exclusive_scopes(rows))


def test_resume_reuses_complete_export(tmp_path, monkeypatch):
    window = tmp_path/'rank0/decode'
    output = window/'raw/ASCEND_PROFILER_OUTPUT'
    output.mkdir(parents=True)
    (window/'window.json').write_text(json.dumps(dict(rank=0,status='captured',captures=['raw'])))
    for name in ('kernel_details.csv','op_statistic.csv','api_statistic.csv'):
        (output/name).write_text('Name,Duration\na,1\n')
    (output/'trace_view.json').write_text('[{"ph":"X"}]')
    assert exports_ready(window/'raw')
    monkeypatch.setattr('tools.profile_recovery.subprocess.Popen', lambda *a, **k: pytest.fail('must reuse export'))
    assert resume(tmp_path) == []
    (output/'trace_view.json').write_text('[')
    assert not exports_ready(window/'raw')


def test_rank_filter_does_not_parse_other_rank(tmp_path, monkeypatch):
    from tools.profile_report import evidence
    directory = tmp_path/'profiles/rank1/decode'
    directory.mkdir(parents=True)
    (directory/'window.json').write_text(json.dumps(dict(rank=1,steps=[],status='captured')))
    assert evidence(tmp_path, rank=0)['windows'] == []
