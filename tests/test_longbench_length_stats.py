"""Offline statistics: denominators, boundaries, and format failures."""
import csv
import json

import pytest

from tools.longbench_length_stats import main, records


def save(tmp_path, data, name='results.json'):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def test_boundaries_ties_and_weighted_total(tmp_path, capsys):
    path = save(tmp_path, [
        {'prompt_tokens': 0, 'correct': True},
        {'prompt_tokens': 4095, 'correct': False},
        {'prompt_tokens': 4096, 'correct': 1},
        {'prompt_tokens': 12288, 'correct': 1},
    ])
    output = tmp_path / 'table.csv'
    assert main([str(path), '--csv', str(output)]) == 0
    text = capsys.readouterr().out
    assert '75.00%' in text and '\x1b' not in text
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r['samples'] for r in rows] == ['2', '1', '0', '1']
    assert [r['best'] for r in rows] == ['False', 'True', 'False', 'True']
    assert rows[2]['accuracy_percent'] == ''


def test_nested_id_keyed_records(tmp_path, capsys):
    path = save(tmp_path, {'details': {'sample-a': {'usage': {'prompt_tokens': 42}, 'is_correct': 0}}})
    assert main([str(path)]) == 0
    assert 'usage.prompt_tokens' in capsys.readouterr().out


def test_jsonl_stream_and_inspect_redaction(tmp_path, capsys):
    path = tmp_path / 'results.jsonl'
    path.write_text('\n'.join(json.dumps({'prompt_tokens': i, 'correct': True, 'prompt': 'PRIVATE'}) for i in range(5)))
    assert len(list(records(path))) == 5
    assert main([str(path), '--inspect']) == 0
    text = capsys.readouterr().out
    assert 'PRIVATE' not in text and 'Record 3' in text and 'Record 4' not in text
    assert main([str(path)]) == 0


def test_explicit_fields_and_choices(tmp_path, capsys):
    path = save(tmp_path, {'custom': [
        {'context_length': 4000, 'answer': 'A', 'pred': ' a '},
        {'context_length': 4000, 'answer': 'B', 'pred': ''},
    ]})
    assert main([str(path), '--records-field', 'custom', '--length-field', 'context_length',
                 '--prediction-field', 'pred', '--reference-field', 'answer']) == 0
    text = capsys.readouterr().out
    assert '50.00%' in text and 'context_length' in text


@pytest.mark.parametrize('bad', [None, 'yes', 0.5, 100])
def test_invalid_scores_fail_or_explicit_partial(tmp_path, capsys, bad):
    path = save(tmp_path, [{'prompt_tokens': 10, 'correct': True}, {'prompt_tokens': 10, 'correct': bad}])
    assert main([str(path), '--strict']) == 2
    assert '1/2 unusable' in capsys.readouterr().err
    assert main([str(path)]) == 0
    text = capsys.readouterr().out
    assert 'PARTIAL REPORT' in text
    assert 'Records skipped in selected results: 1' in text
    assert text.index('Error / skip summary') > text.index('Overall (run mean)')


@pytest.mark.parametrize('length', [-1, True, 2.5, 'short', float('inf')])
def test_invalid_lengths(tmp_path, length):
    path = save(tmp_path, [{'prompt_tokens': length, 'correct': 1}])
    assert main([str(path)]) == 2


def test_ambiguous_fields(tmp_path):
    path = save(tmp_path, [{'prompt_tokens': 100, 'input_tokens': 120, 'correct': 1}])
    assert main([str(path)]) == 2
    assert main([str(path), '--length-field', 'prompt_tokens']) == 0


def test_aggregate_and_empty_rejected(tmp_path):
    assert main([str(save(tmp_path, {'accuracy': 42.5}))]) == 2
    assert main([str(save(tmp_path, []))]) == 2


def test_directory_ambiguity_and_no_overwrite(tmp_path):
    path = save(tmp_path, [{'prompt_tokens': 1, 'correct': 1}])
    assert main([str(tmp_path)]) == 0
    save(tmp_path, [], 'other.json')
    assert main([str(tmp_path)]) == 2
    original = path.read_bytes()
    assert main([str(path), '--csv', str(path)]) == 2
    assert path.read_bytes() == original


def test_no_prose_answer_guessing(tmp_path):
    path = save(tmp_path, [{'prompt_tokens': 1, 'pred': 'The answer is A', 'ref': 'A'}])
    assert main([str(path), '--prediction-field', 'pred', '--reference-field', 'ref']) == 2


def test_malformed_jsonl_skipped_and_later_records_processed(tmp_path, capsys):
    path = tmp_path / 'bad.jsonl'
    path.write_text('{"prompt_tokens": 1, "correct": 1}\n{broken}\n{"prompt_tokens": 2, "correct": 0}\n')
    assert main([str(path)]) == 0
    text = capsys.readouterr().out
    assert '50.00%' in text and '1 × malformed JSONL record' in text
    assert main([str(path), '--strict']) == 2


def test_color_control(tmp_path, capsys, monkeypatch):
    import sys
    path = save(tmp_path, [{'prompt_tokens': 1, 'correct': 1}])
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: True)
    monkeypatch.delenv('NO_COLOR', raising=False)
    assert main([str(path)]) == 0
    assert '\x1b[1;32m' in capsys.readouterr().out
    assert main([str(path), '--no-color']) == 0
    assert '\x1b' not in capsys.readouterr().out
    monkeypatch.setenv('NO_COLOR', '')
    assert main([str(path)]) == 0
    assert '\x1b' not in capsys.readouterr().out


def make_run(root, name, data):
    run = root / 'outputs' / 'default' / name
    target = run / 'results' / 'model'
    target.mkdir(parents=True)
    (target / 'LongBenchv2.json').write_text(json.dumps({'details': data}))
    summary = run / 'summary'
    summary.mkdir()
    (summary / 'summary.json').write_text(json.dumps({'accuracy': 50}))
    return run


def test_log_macro_average_not_pooled_and_dedup(tmp_path, capsys):
    # Run one: 100%; run two: 0% with three samples. Mean=50%, pooled=25%.
    make_run(tmp_path, 'run1', [{'prompt_tokens': 100, 'correct': 1}])
    make_run(tmp_path, 'run2', [{'prompt_tokens': 100, 'correct': 0}] * 3 +
             [{'prompt_tokens': 8192, 'correct': 1}])
    log = tmp_path / 'bench.log'
    log.write_text('Current exp folder: outputs/default/run1\n'
                   'Current exp folder: outputs/default/run2\n'
                   'Current exp folder: outputs/default/run1\n')
    output = tmp_path / 'bins.csv'
    assert main([str(log), '--csv', str(output)]) == 0
    text = capsys.readouterr().out
    assert 'Runs: 2' in text and '50.00%' in text and '1/2' in text
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]['accuracy_percent'] == '50.0'
    assert rows[0]['samples'] == '4'
    assert rows[0]['contributing_runs'] == '2'
    assert rows[1]['accuracy_percent'] == ''
    assert rows[2]['contributing_runs'] == '1'
    assert rows[2]['best'] == 'True'
    assert '62.50%' in text  # Overall mean: (100% + 25%)/2.


def test_log_absolute_summary_and_relocation(tmp_path):
    run = make_run(tmp_path / 'benchmark', 'run1', [{'prompt_tokens': 1, 'correct': 1}])
    log = tmp_path / 'bench.log'
    log.write_text(f'Current exp folder: outputs/default/run1\nwrite summary to {run}/summary/report.txt\n')
    assert main([str(log)]) == 0
    log.write_text('Current exp folder: /old/location/outputs/default/run1\n')
    assert main([str(log), '--bench-root', str(tmp_path / 'benchmark')]) == 0


def test_log_missing_run_reported_and_skipped(tmp_path, capsys):
    make_run(tmp_path, 'run1', [{'prompt_tokens': 1, 'correct': 1}])
    log = tmp_path / 'bench.log'
    log.write_text('Current exp folder: outputs/default/run1\nCurrent exp folder: outputs/default/missing\n')
    assert main([str(log)]) == 0
    text = capsys.readouterr().out
    assert 'Runs used: 1 | Runs skipped: 1' in text and 'missing' in text
    assert main([str(log), '--strict']) == 2


def test_log_model_ambiguity_and_glob(tmp_path, capsys):
    run = make_run(tmp_path, 'run1', [{'prompt_tokens': 1, 'correct': 1}])
    (run / 'other.json').write_text(json.dumps([{'prompt_tokens': 1, 'correct': 0}]))
    log = tmp_path / 'bench.log'
    log.write_text('Current exp folder: outputs/default/run1\n')
    assert main([str(log), '--strict']) == 2
    assert 'multiple usable' in capsys.readouterr().err
    assert main([str(log), '--result-glob', 'results/model/*.json']) == 0
    assert main([str(log), '--inspect', '--result-glob', 'results/model/*.json']) == 0


def test_log_no_experiment_paths(tmp_path):
    path = tmp_path / 'bench.log'
    path.write_text('accuracy: 50%\n')
    assert main([str(path)]) == 2


def test_zero_json_run_does_not_abort_following_runs(tmp_path, capsys):
    (tmp_path / 'outputs/default/20261113_092706').mkdir(parents=True)
    make_run(tmp_path, 'good', [{'prompt_tokens': 1, 'correct': 1},
                              {'prompt_tokens': 2, 'correct': None}])
    log = tmp_path / 'bench.log'
    log.write_text('Current exp folder: outputs/default/20261113_092706\n'
                   'Current exp folder: outputs/default/good\n')
    assert main([str(log)]) == 0
    text = capsys.readouterr().out
    assert '100.00%' in text
    assert 'Runs used: 1 | Runs skipped: 1' in text
    assert 'Records skipped in selected results: 1' in text
    assert 'among 0 JSON files' in text


def test_all_missing_no_accuracy_and_no_csv(tmp_path, capsys):
    log = tmp_path / 'bench.log'
    log.write_text('Current exp folder: outputs/default/missing\n' * 2)
    csv_path = tmp_path / 'stats.csv'
    assert main([str(log), '--csv', str(csv_path)]) == 2
    text = capsys.readouterr().out
    assert 'accuracy is N/A' in text and 'Runs used: 0 | Runs skipped: 1' in text
    assert not csv_path.exists()


def test_corrupt_json_and_all_invalid_run_reported(tmp_path, capsys):
    broken = make_run(tmp_path, 'broken', [])
    (broken / 'results/model/LongBenchv2.json').write_text('{broken')
    make_run(tmp_path, 'invalid', [{'prompt_tokens': 1, 'correct': None}] * 2)
    make_run(tmp_path, 'good', [{'prompt_tokens': 1, 'correct': 0}])
    log = tmp_path / 'bench.log'
    log.write_text(''.join(f'Current exp folder: outputs/default/{name}\n' for name in ('broken', 'invalid', 'good')))
    assert main([str(log)]) == 0
    text = capsys.readouterr().out
    assert 'Runs used: 1 | Runs skipped: 2' in text
    assert 'Rejected candidate files: 2 | Invalid records in rejected files: 2' in text


def test_request_error_excluded_even_with_score(tmp_path, capsys):
    path = save(tmp_path, [{'prompt_tokens': 1, 'correct': 1},
                           {'prompt_tokens': 1, 'correct': 0, 'error': 'timeout'},
                           {'prompt_tokens': 1, 'correct': 0, 'success': False}])
    assert main([str(path)]) == 0
    text = capsys.readouterr().out
    assert '100.00%' in text and 'Records skipped in selected results: 2' in text
