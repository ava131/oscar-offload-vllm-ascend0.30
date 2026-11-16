import json

import pytest

from tools import extract_longbench_speed as script


def sample(i):
    return {'_id': str(i), 'context': f'Long context {i}\n中文 {{braces}}',
            'question': f'Question {i}?', 'choice_A': 'alpha', 'choice_B': 'beta',
            'choice_C': 'gamma', 'choice_D': 'delta', 'answer': 'C'}


def dataset(tmp_path, count=10, jsonl=False):
    path = tmp_path / ('data.jsonl' if jsonl else 'data.json')
    rows = [sample(i) for i in range(count)]
    path.write_text('\n'.join(json.dumps(row) for row in rows) if jsonl else json.dumps(rows), encoding='utf-8')
    return path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_full_prompts_exact_schema_and_no_tokenizer(tmp_path, monkeypatch):
    source = dataset(tmp_path)
    original = source.read_bytes()
    out = tmp_path / 'speed.jsonl'
    monkeypatch.setattr(script, 'sample_length', lambda *a: pytest.fail('must not tokenize without bounds'))
    assert script.main([str(source), str(out), '--count', '3']) == 0
    rows = read(out)
    assert len(rows) == 3
    assert all(set(row) == {'question', 'answer'} and row['answer'] == 'none' for row in rows)
    assert all('Long context' in row['question'] and '中文 {braces}' in row['question'] for row in rows)
    assert all('(A) alpha' in row['question'] and '(D) delta' in row['question'] for row in rows)
    assert source.read_bytes() == original


def test_seed_deterministic_and_formats_equivalent(tmp_path):
    source = dataset(tmp_path, 100)
    jsonl = dataset(tmp_path, 100, jsonl=True)
    outputs = [tmp_path / f'out{i}.jsonl' for i in range(3)]
    for path, out, seed in [(source, outputs[0], '12'), (jsonl, outputs[1], '12'), (source, outputs[2], '13')]:
        assert script.main([str(path), str(out), '--count', '10', '--seed', seed]) == 0
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert outputs[0].read_bytes() != outputs[2].read_bytes()
    assert len({r['question'] for r in read(outputs[0])}) == 10


def test_token_bounds_and_target_fallback(tmp_path, monkeypatch):
    source = dataset(tmp_path, 5)
    out = tmp_path / 'speed.jsonl'
    seen = []

    def fake_length(record, args):
        seen.append(record['origin_prompt'])
        assert args.aisbench_raw and args.tokenizer_path is None
        i = int(record['origin_prompt'].split('Long context ')[1].split('\n')[0])
        return [4095, 4096, 5000, 8191, 8192][i], 'test tokenizer'

    monkeypatch.setattr(script, 'sample_length', fake_length)
    assert script.main([str(source), str(out), '--count', '3', '--min-tokens', '4096', '--max-tokens', '8192']) == 0
    assert len(seen) == 5
    assert [f'Long context {i}' in row['question'] for i, row in zip((1, 2, 3), read(out))] == [True] * 3


def test_insufficient_and_invalid_rows_leave_no_output(tmp_path):
    source = dataset(tmp_path, 2)
    out = tmp_path / 'speed.jsonl'
    assert script.main([str(source), str(out), '--count', '3']) == 2
    assert not out.exists()
    source.write_text(json.dumps([{'question': 'only question'}]))
    assert script.main([str(source), str(out), '--count', '1']) == 2
    assert not out.exists()


def test_existing_output_is_protected(tmp_path):
    source = dataset(tmp_path)
    out = tmp_path / 'speed.jsonl'
    out.write_text('keep me')
    assert script.main([str(source), str(out), '--count', '1']) == 2
    assert out.read_text() == 'keep me'


def test_stream_large_json_record(tmp_path):
    source = tmp_path / 'large.json'
    row = sample(0)
    row['context'] = 'long text\n' * 50000
    source.write_text('\ufeff' + json.dumps([row, sample(1)], ensure_ascii=False), encoding='utf-8')
    assert list(script.dataset_records(source)) == [row, sample(1)]


@pytest.mark.parametrize('content', ['[', '[{},]', '[{} {}]', '[{}]extra', '[] extra', '[1]', '{"data": []}'])
def test_malformed_array_rejected(tmp_path, content):
    source = tmp_path / 'data.json'
    source.write_text(content)
    with pytest.raises(ValueError):
        list(script.dataset_records(source))


@pytest.mark.parametrize('flags', [['--count', '0'], ['--count', '1', '--min-tokens', '-1'],
                                   ['--count', '1', '--min-tokens', '8192', '--max-tokens', '4096']])
def test_bad_arguments(flags):
    with pytest.raises(SystemExit) as exc:
        script.main(['unused.json', 'unused.jsonl', *flags])
    assert exc.value.code == 2
