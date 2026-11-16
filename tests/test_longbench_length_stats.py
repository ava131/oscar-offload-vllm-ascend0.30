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
    assert main([str(path)]) == 2
    assert '1/2 unusable' in capsys.readouterr().err
    assert main([str(path), '--skip-invalid']) == 0
    assert 'PARTIAL REPORT' in capsys.readouterr().out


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


def test_malformed_jsonl_fails_even_with_skip(tmp_path):
    path = tmp_path / 'bad.jsonl'
    path.write_text('{"prompt_tokens": 1, "correct": 1}\n{broken}\n')
    assert main([str(path), '--skip-invalid']) == 2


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
