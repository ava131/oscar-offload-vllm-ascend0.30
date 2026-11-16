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


def aisbench_run(tmp_path, rows, accuracy=50):
    run = tmp_path / 'outputs/default/20261113_100001'
    predictions = run / 'predictions/vllm-api-stream-chat'
    predictions.mkdir(parents=True)
    result = run / 'results/vllm-api-stream-chat'
    result.mkdir(parents=True)
    (predictions / 'LongBenchv2.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    (result / 'LongBenchv2.json').write_text(json.dumps({'accuracy': accuracy, 'accuracy_short': accuracy}))
    log = tmp_path / 'bench.log'
    log.write_text('Current exp folder: outputs/default/20261113_100001\n')
    return log, run


def test_actual_aisbench_predictions_and_aggregate(tmp_path, capsys):
    rows = [
        {'id': 0, 'success': True, 'uuid': 'x', 'input_tokens': 4096,
         'origin_prompt': [{'role': 'HUMAN', 'prompt': 'Question'}],
         'prediction': '<think>The correct answer is A</think>The correct answer is (B)', 'gold': 'B'},
        {'id': 1, 'success': True, 'input_tokens': 4096,
         'origin_prompt': 'Question', 'prediction': '', 'gold': 'A'},
    ]
    log, _ = aisbench_run(tmp_path, rows)
    assert main([str(log)]) == 0
    text = capsys.readouterr().out
    assert '50.00%' in text and '— MATCH' in text
    assert 'Rejected candidate files: 0' in text
    assert 'Records skipped in selected results: 0' in text
    assert 'aggregate scores only (normal AISBench output)' in text


def test_old_aisbench_without_token_counts_explains_tokenizer(tmp_path, capsys):
    log, _ = aisbench_run(tmp_path, [{'id': 0, 'success': True,
                                    'origin_prompt': 'Question', 'prediction': 'A', 'gold': 'A'}], 100)
    assert main([str(log)]) == 2
    text = capsys.readouterr().out
    assert '--tokenizer /local/model/path' in text
    assert 'Expected a list' not in text


def test_local_tokenizer_and_saved_no_reasoning_processor(tmp_path, capsys, monkeypatch):
    import sys
    import types
    from tools.longbench_length_stats import TOKENIZERS
    tokenizer_path = tmp_path / 'model'
    tokenizer_path.mkdir()
    (tokenizer_path / 'tokenizer_config.json').write_text('{}')
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return [1] * 4096

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert path == str(tokenizer_path)
            assert kwargs == {'local_files_only': True, 'trust_remote_code': False}
            return Tokenizer()

    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoTokenizer=AutoTokenizer))
    rows = [{'id': 0, 'success': True, 'origin_prompt': [{'role': 'HUMAN', 'prompt': 'Question'}],
             'prediction': '<think>The correct answer is (A)</think>The correct answer is (B)', 'gold': 'A'}]
    log, run = aisbench_run(tmp_path, rows, 100)
    configs = run / 'configs'
    configs.mkdir()
    (configs / 'run.py').write_text(
        'raise RuntimeError("must not execute saved config")\n'
        f'models = [dict(abbr="vllm-api-stream-chat", path={str(tokenizer_path)!r})]\n'
        'datasets = [dict(abbr="LongBenchv2", eval_cfg=dict(pred_postprocessor=dict(type="first_option_postprocess", options="ABCD")))]\n')
    try:
        assert main([str(log)]) == 0
        text = capsys.readouterr().out
        assert '100.00%' in text and 'reconstructed chat prompt tokens' in text
        assert 'saved model config' in text and '— MATCH' in text
        assert calls[0] == ([{'role': 'user', 'content': 'Question'}],
                            {'tokenize': True, 'add_generation_prompt': True, 'return_dict': False,
                             'return_tensors': None, 'truncation': False, 'padding': False})
    finally:
        TOKENIZERS.pop(str(tokenizer_path), None)


def test_aisbench_mismatch_is_visible(tmp_path, capsys):
    log, _ = aisbench_run(tmp_path, [{'input_tokens': 1, 'prediction': 'A', 'gold': 'A'}], 0)
    assert main([str(log)]) == 0
    assert 'MISMATCH' in capsys.readouterr().out


@pytest.mark.parametrize(('prediction', 'choice'), [
    ('The correct answer is (C)', 'C'),
    ('The answer is: **B**', 'B'),
    ('答案是 D', 'D'),
    # Upstream gives its end-of-text pattern priority over the answer phrase.
    ('The correct answer is B. Later the correct answer is A.', 'A'),
    ('no answer', ''),
    ('', ''),
])
def test_upstream_answer_extraction(prediction, choice):
    from tools.longbench_length_stats import first_option_postprocess
    assert first_option_postprocess(prediction, 'ABCD') == choice


def test_unsupported_archived_processor_not_guessed(tmp_path, capsys):
    log, run = aisbench_run(tmp_path, [{'input_tokens': 1, 'prediction': 'A', 'gold': 'A'}], 100)
    (run / 'configs').mkdir()
    (run / 'configs/run.py').write_text('models = [dict(abbr="vllm-api-stream-chat", pred_postprocessor=dict(type="custom"))]')
    assert main([str(log)]) == 2
    assert 'Unsupported saved model postprocessor' in capsys.readouterr().out


def test_target_json_fallback_from_other_working_directory(tmp_path, capsys, monkeypatch):
    from tools import longbench_length_stats as stats
    repo = tmp_path / 'repo'
    (repo / 'configs').mkdir(parents=True)
    target = repo / 'configs/target.json'
    target.write_text(json.dumps({'model': 'models/qwen'}))
    model = repo / 'models/qwen'
    model.mkdir(parents=True)
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append(messages)
            return [0] * 4096

    monkeypatch.setattr(stats, 'TARGET_CONFIG', target)
    monkeypatch.setitem(stats.TOKENIZERS, str(model), Tokenizer())
    log, _ = aisbench_run(tmp_path, [{'prediction': 'The correct answer is (A)',
                                    'gold': 'A', 'origin_prompt': 'Question'}], 100)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert main([str(log)]) == 0
    text = capsys.readouterr().out
    assert '100.00%' in text and str(target) in text and str(model) in text
    assert calls == [[{'role': 'user', 'content': 'Question'}]]


def test_tokenizer_override_does_not_read_target(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tools import longbench_length_stats as stats
    target = tmp_path / 'target.json'
    target.write_text('{broken')
    monkeypatch.setattr(stats, 'TARGET_CONFIG', target)
    path, _ = stats.tokenizer_location(SimpleNamespace(tokenizer_path=tmp_path / 'explicit'))
    assert path == tmp_path / 'explicit'
    with pytest.raises(ValueError, match='Cannot read tokenizer fallback'):
        stats.tokenizer_location(SimpleNamespace(tokenizer_path=None))


def test_saved_lengths_do_not_require_target_or_tokenizer(tmp_path, monkeypatch):
    from tools import longbench_length_stats as stats
    target = tmp_path / 'target.json'
    target.write_text('{broken')
    monkeypatch.setattr(stats, 'TARGET_CONFIG', target)
    log, _ = aisbench_run(tmp_path, [{'prediction': 'A', 'gold': 'A', 'input_tokens': 10}], 100)
    assert main([str(log)]) == 0


@pytest.mark.parametrize('model', [None, '', 123])
def test_invalid_target_model(tmp_path, monkeypatch, model):
    from types import SimpleNamespace
    from tools import longbench_length_stats as stats
    target = tmp_path / 'target.json'
    target.write_text(json.dumps({'model': model}))
    monkeypatch.setattr(stats, 'TARGET_CONFIG', target)
    with pytest.raises(ValueError, match='model must be a nonempty local path'):
        stats.tokenizer_location(SimpleNamespace(tokenizer_path=None))


def test_parallel_and_serial_reports_identical(tmp_path, capsys):
    make_run(tmp_path, 'one', [{'prompt_tokens': 1, 'correct': 1},
                              {'prompt_tokens': 1, 'correct': None}])
    make_run(tmp_path, 'two', [{'prompt_tokens': 1, 'correct': 0},
                              {'prompt_tokens': 4096, 'correct': 1}])
    (tmp_path / 'outputs/default/empty').mkdir()
    log = tmp_path / 'bench.log'
    log.write_text(''.join(f'Current exp folder: outputs/default/{n}\n' for n in ('one', 'empty', 'two')))
    serial, parallel = tmp_path / 'serial.csv', tmp_path / 'parallel.csv'
    assert main([str(log), '--workers', '1', '--csv', str(serial)]) == 0
    serial_text = capsys.readouterr().out
    assert main([str(log), '--workers', '3', '--csv', str(parallel)]) == 0
    parallel_text = capsys.readouterr().out
    assert serial.read_bytes() == parallel.read_bytes()
    normalize = lambda text: '\n'.join(line for line in text.splitlines()
                                      if not line.startswith(('Analyzing ', 'CSV: ')))
    assert normalize(serial_text) == normalize(parallel_text)


def test_tokenizers_isolated_and_runs_actually_concurrent(tmp_path, monkeypatch):
    import sys
    import threading
    import types
    from tools import longbench_length_stats as stats
    barrier = threading.Barrier(2, timeout=5)
    instances = []
    lock = threading.Lock()
    model = tmp_path / 'model'
    model.mkdir()

    class Tokenizer:
        def __init__(self):
            self.owner = threading.get_ident()

        def apply_chat_template(self, messages, **kwargs):
            assert self.owner == threading.get_ident()
            barrier.wait()  # A sequential implementation cannot pass this test.
            return [0] * 8

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            instance = Tokenizer()
            with lock:
                instances.append(instance)
            return instance

    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoTokenizer=AutoTokenizer))
    logs = []
    for name in ('one', 'two'):
        root = tmp_path / name
        root.mkdir()
        _, run = aisbench_run(root, [{'prediction': 'A', 'gold': 'A', 'origin_prompt': 'Question'}], 100)
        logs.append(f'Current exp folder: {run}\n')
    log = tmp_path / 'bench.log'
    log.write_text(''.join(logs))
    assert main([str(log), '--workers', '2', '--tokenizer', str(model)]) == 0
    assert len(instances) == 2
    assert len({t.owner for t in instances}) == 2
    assert str(model) not in stats.TOKENIZERS


@pytest.mark.parametrize('workers', ['0', '-1', '33'])
def test_invalid_worker_limit(workers):
    with pytest.raises(SystemExit) as exc:
        main(['unused.log', '--workers', workers])
    assert exc.value.code == 2


@pytest.mark.parametrize('encoded', [
    [1] * 8192,
    [[1] * 8192],
    {'input_ids': [1] * 8192, 'attention_mask': [1] * 8192},
    {'input_ids': [[1] * 8192], 'attention_mask': [[1] * 8192]},
])
def test_token_count_uses_ids_not_dictionary_or_batch_size(encoded):
    from collections import UserDict
    from tools.longbench_length_stats import token_count
    assert token_count(encoded) == 8192
    if isinstance(encoded, dict):
        assert token_count(UserDict(encoded)) == 8192


@pytest.mark.parametrize('encoded', [[], {}, {'attention_mask': [1]}, [[1], [2]], 'abc', 1, [True], [-1], [[[1]]]])
def test_bad_tokenizer_shape_rejected(encoded):
    from tools.longbench_length_stats import token_count
    with pytest.raises(ValueError):
        token_count(encoded)


def test_dictionary_default_no_longer_collapses_long_prompts(tmp_path, monkeypatch, capsys):
    from collections import UserDict
    from tools import longbench_length_stats as stats
    model = tmp_path / 'model'
    model.mkdir()

    class DictDefaultTokenizer:
        def apply_chat_template(self, messages, return_dict=True, **kwargs):
            # Mimic the Transformers default which len() miscounted as 2.
            tokens = [1] * int(messages[0]['content'])
            assert kwargs['truncation'] is False and kwargs['padding'] is False
            return UserDict(input_ids=tokens, attention_mask=tokens) if return_dict else tokens

    monkeypatch.setitem(stats.TOKENIZERS, str(model), DictDefaultTokenizer())
    rows = [{'prediction': 'A', 'gold': 'A', 'origin_prompt': str(n)} for n in (5000, 16000, 33000)]
    log, _ = aisbench_run(tmp_path, rows, 100)
    output = tmp_path / 'bins.csv'
    assert main([str(log), '--tokenizer', str(model), '--csv', str(output)]) == 0
    text = capsys.readouterr().out
    assert 'min=5,000, max=33,000 tokens; nonempty bins=3' in text
    with output.open() as handle:
        populated = [r for r in csv.DictReader(handle) if int(r['samples'])]
    assert [r['lower_inclusive'] for r in populated] == ['4096', '12288', '32768']


def test_tokenizer_load_failure_excludes_whole_file(tmp_path, monkeypatch, capsys):
    import sys
    import types
    model = tmp_path / 'model'
    model.mkdir()
    calls = []

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append(1)
            raise ImportError('test tokenizer import failure')

    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoTokenizer=AutoTokenizer))
    rows = [{'prediction': 'A', 'gold': 'A', 'origin_prompt': 'Question'}] * 5
    log, _ = aisbench_run(tmp_path, rows, 100)
    assert main([str(log), '--tokenizer', str(model)]) == 2
    text = capsys.readouterr().out
    assert len(calls) == 1  # Not retried per record, dropping just the first answer.
    assert 'whole file excluded' in text and 'accuracy is N/A' in text
    assert 'Records skipped in selected results: 0' in text


def test_tokenizer_construction_is_serialized(tmp_path, monkeypatch):
    import sys
    import threading
    import types
    import time
    active, maximum = 0, 0
    lock = threading.Lock()
    model = tmp_path / 'model'
    model.mkdir()

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return [1] * 5000

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.03)  # Release the GIL while another worker tries loading.
            with lock:
                active -= 1
            return Tokenizer()

    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoTokenizer=AutoTokenizer))
    lines = []
    for name in ('one', 'two'):
        root = tmp_path / name
        root.mkdir()
        _, run = aisbench_run(root, [{'prediction': 'A', 'gold': 'A', 'origin_prompt': 'Question'}], 100)
        lines.append(f'Current exp folder: {run}\n')
    log = tmp_path / 'bench.log'
    log.write_text(''.join(lines))
    assert main([str(log), '--workers', '2', '--tokenizer', str(model)]) == 0
    assert maximum == 1


def test_no_answer_distinct_from_wrong_answer_and_request_error(tmp_path, capsys):
    rows = [
        {'input_tokens': 5000, 'prediction': 'A', 'gold': 'A'},
        {'input_tokens': 5000, 'prediction': 'B', 'gold': 'A'},
        {'input_tokens': 5000, 'prediction': '', 'gold': 'A'},
        {'input_tokens': 5000, 'prediction': '<think>some reasoning about A</think>', 'gold': 'A', 'output_tokens': 100},
        {'input_tokens': 5000, 'prediction': '', 'gold': 'A', 'success': False},
        {'input_tokens': 9000, 'prediction': 'A', 'gold': 'A'},
    ]
    log, _ = aisbench_run(tmp_path, rows, 40)
    output = tmp_path / 'stats.csv'
    assert main([str(log), '--csv', str(output)]) == 0
    text = capsys.readouterr().out
    with output.open() as handle:
        bins = list(csv.DictReader(handle))
    first = bins[1]
    assert first['samples'] == first['answer_classified_samples'] == '4'
    assert first['no_answer_count'] == '2'
    assert first['no_answer_rate_percent'] == '50.0'
    assert first['accuracy_percent'] == '25.0'
    assert first['failed_output_tokens_mean'] == '50.0'
    assert first['failed_output_length_count'] == '2'
    assert bins[2]['no_answer_rate_percent'] == '0.0'
    assert bins[2]['failed_output_tokens_mean'] == ''
    assert 'Records skipped in selected results: 1' in text


def test_no_answer_rate_macro_and_output_length_pooled(tmp_path, capsys):
    run_rows = [
        [{'input_tokens': 5000, 'prediction': 'no reply', 'gold': 'A', 'output_tokens': 10},
         {'input_tokens': 5000, 'prediction': 'A', 'gold': 'A'}],
        [{'input_tokens': 5000, 'prediction': 'no reply', 'gold': 'A', 'output_tokens': n} for n in (100, 200, 300)],
    ]
    lines = []
    for i, rows in enumerate(run_rows):
        root = tmp_path / str(i)
        root.mkdir()
        _, run = aisbench_run(root, rows, 0)
        lines.append(f'Current exp folder: {run}\n')
    log = tmp_path / 'all.log'
    log.write_text(''.join(lines))
    output = tmp_path / 'stats.csv'
    assert main([str(log), '--workers', '2', '--csv', str(output)]) == 0
    capsys.readouterr()
    with output.open() as handle:
        row = list(csv.DictReader(handle))[1]
    assert row['no_answer_rate_percent'] == '75.0'  # mean of 50% and 100%
    assert row['no_answer_count'] == '4'
    assert row['no_answer_rate_runs'] == '2'
    assert row['failed_output_tokens_mean'] == '152.5'  # 610 / 4 replies


def test_failed_reply_tokenization_preserves_reasoning(tmp_path, monkeypatch, capsys):
    from tools import longbench_length_stats as stats
    model = tmp_path / 'model'
    model.mkdir()
    raw = '<think>reasoning that mentions A and B</think>'
    calls = []

    class Tokenizer:
        def encode(self, text, **kwargs):
            calls.append((text, kwargs))
            return {'input_ids': [1] * 120, 'attention_mask': [1] * 120}

    monkeypatch.setitem(stats.TOKENIZERS, str(model), Tokenizer())
    log, _ = aisbench_run(tmp_path, [{'input_tokens': 5000, 'prediction': raw, 'gold': 'A'}], 0)
    output = tmp_path / 'stats.csv'
    assert main([str(log), '--tokenizer', str(model), '--csv', str(output)]) == 0
    capsys.readouterr()
    assert calls == [(raw, {'add_special_tokens': False, 'truncation': False})]
    with output.open() as handle:
        row = list(csv.DictReader(handle))[1]
    assert row['no_answer_rate_percent'] == '100.0'
    assert row['failed_output_tokens_mean'] == '120.0'


def test_unavailable_output_length_does_not_drop_accuracy_or_failure(tmp_path, capsys):
    log, _ = aisbench_run(tmp_path, [{'input_tokens': 5000, 'prediction': 'no reply', 'gold': 'A', 'output_tokens': -1}], 0)
    output = tmp_path / 'stats.csv'
    assert main([str(log), '--csv', str(output)]) == 0
    text = capsys.readouterr().out
    with output.open() as handle:
        row = list(csv.DictReader(handle))[1]
    assert row['samples'] == row['no_answer_count'] == '1'
    assert row['no_answer_rate_percent'] == '100.0'
    assert row['failed_output_length_count'] == '0'
    assert row['failed_output_tokens_mean'] == ''
    assert 'No-answer replies with unavailable output length: 1' in text
    assert 'Records skipped in selected results: 0' in text


def test_score_only_records_have_unknown_answer_status(tmp_path, capsys):
    path = save(tmp_path, [{'prompt_tokens': 5000, 'correct': 0}])
    output = tmp_path / 'stats.csv'
    assert main([str(path), '--csv', str(output)]) == 0
    capsys.readouterr()
    with output.open() as handle:
        row = list(csv.DictReader(handle))[1]
    assert row['answer_classified_samples'] == '0'
    assert row['no_answer_rate_percent'] == ''


def test_explicit_no_answer_fields(tmp_path, capsys):
    path = save(tmp_path, [{'prompt_tokens': 5000, 'choice': '', 'ref': 'A', 'usage': {'out': 17}}])
    output = tmp_path / 'stats.csv'
    assert main([str(path), '--prediction-field', 'choice', '--reference-field', 'ref',
                 '--output-length-field', 'usage.out', '--csv', str(output)]) == 0
    capsys.readouterr()
    with output.open() as handle:
        row = list(csv.DictReader(handle))[1]
    assert row['failed_output_tokens_mean'] == '17.0'
