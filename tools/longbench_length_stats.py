#!/usr/bin/env python3
"""Offline per-sample accuracy by token length.

Reads saved results only. Does not load a model or run AISBench evaluation.
Uses the standard library, plus an optional local Transformers tokenizer for
older AISBench predictions that did not save input token counts.
Archive context: #173/#174 distinguish saved quality evidence from new acceptance.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import json
import os
import re
from pathlib import Path
import sys
import threading
from collections import Counter, defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from numbers import Integral


LENGTHS = ("prompt_tokens", "input_tokens", "input_token_count", "prompt_token_count",
           "input_token_len", "input_tokens_len", "prompt_length")
CORRECT = ("correct", "is_correct", "correctness", "is_correct_answer", "score")
OUTPUT_LENGTHS = ('output_tokens', 'completion_tokens', 'output_token_count', 'completion_token_count')
WRAPPERS = ("details", "results", "data", "records", "samples", "predictions")


class InvalidRecord:
    def __init__(self, reason):
        self.reason = reason


class TokenizerLoadError(RuntimeError):
    """Infrastructure failure: reject the file, never just its first sample."""


# AISBench v3.1-20260119-master, text_postprocessors.py (Apache-2.0).
# Preserve pattern order and cushion behavior, including upstream concatenation.
# https://github.com/AISBench/benchmark/blob/v3.1-20260119-master/ais_bench/benchmark/utils/postprocess/text_postprocessors.py
def first_option_postprocess(text: str, options: str, cushion=True) -> str:
    """Find first valid option for text."""

    # yapf: disable
    # flake8: noqa: W605
    patterns = [
        rf'答案是?\s*([{options}])',
        rf'答案是?\s*：\s*([{options}])',
        rf'答案是?\s*:\s*([{options}])',
        rf'答案选项应?该?是\s*([{options}])',
        rf'答案选项应?该?为\s*([{options}])',
        rf'答案应该?是\s*([{options}])',
        rf'答案应该?选\s*([{options}])',
        rf'答案选项为?\s*：\s*([{options}])',
        rf'答案选项为?\s+\(?\*?\*?([{options}])\*?\*?\)?',
        rf'答案选项是?\s*:\s*([{options}])',
        rf'答案为\s*([{options}])',
        rf'答案选\s*([{options}])',
        rf'选择?\s*([{options}])',
        rf'故选?\s*([{options}])'
        rf'只有选?项?\s?([{options}])\s?是?对',
        rf'只有选?项?\s?([{options}])\s?是?错',
        rf'只有选?项?\s?([{options}])\s?不?正确',
        rf'只有选?项?\s?([{options}])\s?错误',
        rf'说法不?对选?项?的?是\s?([{options}])',
        rf'说法不?正确选?项?的?是\s?([{options}])',
        rf'说法错误选?项?的?是\s?([{options}])',
        rf'([{options}])\s?是正确的',
        rf'([{options}])\s?是正确答案',
        rf'选项\s?([{options}])\s?正确',
        rf'所以答\s?([{options}])',
        rf'所以\s?([{options}][.。$]?$)',
        rf'所有\s?([{options}][.。$]?$)',
        rf'[\s，：:,]([{options}])[。，,\.]?$',
        rf'[\s，,：:][故即]([{options}])[。\.]?$',
        rf'[\s，,：:]因此([{options}])[。\.]?$',
        rf'[是为。]\s?([{options}])[。\.]?$',
        rf'因此\s?([{options}])[。\.]?$',
        rf'显然\s?([{options}])[。\.]?$',
        r'答案是\s?(\S+)(?:。|$)',
        r'答案应该是\s?(\S+)(?:。|$)',
        r'答案为\s?(\S+)(?:。|$)',
        rf'(?i)ANSWER\s*:\s*([{options}])',
        rf'[Tt]he answer is:?\s+\(?([{options}])\)?',
        rf'[Tt]he answer is:?\s+\(?\*?\*?([{options}])\*?\*?\)?',
        rf'[Tt]he answer is option:?\s+\(?([{options}])\)?',
        rf'[Tt]he correct answer is:?\s+\(?([{options}])\)?',
        rf'[Tt]he correct answer is option:?\s+\(?([{options}])\)?',
        rf'[Tt]he correct answer is:?.*?boxed{{([{options}])}}',
        rf'[Tt]he correct option is:?.*?boxed{{([{options}])}}',
        rf'[Tt]he correct answer option is:?.*?boxed{{([{options}])}}',
        rf'[Tt]he answer to the question is:?\s+\(?([{options}])\)?',
        rf'^选项\s?([{options}])',
        rf'^([{options}])\s?选?项',
        rf'(\s|^)[{options}][\s。，,：:\.$]',
        r'1.\s?(.*?)$',
        rf'1.\s?([{options}])[.。$]?$',
    ]
    cushion_patterns = [
        rf'([{options}]):',
        rf'([{options}])',
    ]
    # flake8: noqa
    # yapf: enable

    if cushion:
        patterns.extend(cushion_patterns)
    for pattern in patterns:
        text = text.strip()
        match = re.search(pattern, text, re.DOTALL)
        if match:
            if match.group(1) is not None and match.group(1) != '':
                outputs = match.group(1)
            else:
                outputs = match.group(0)
            for i in options:
                if i in outputs:
                    return i
    return ''


def field(record, path):
    value = record
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"missing field {path!r}")
        value = value[part]
    return value


def config_literal(node):
    """Read plain saved config values without importing or executing configs."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [config_literal(x) for x in node.elts]
    if isinstance(node, ast.Dict):
        return {config_literal(k): config_literal(v) for k, v in zip(node.keys, node.values) if k is not None}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        return {k.arg: config_literal(k.value) for k in node.keywords if k.arg}
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def aisbench_args(path, args):
    result = copy.copy(args)
    result.aisbench_raw = path.stem.lower().startswith('longbenchv2')
    result.model_postprocess = 'extract_non_reasoning_content'
    result.model_postprocess_options = {}
    result.scoring_basis = 'AISBench standard config (saved config unavailable)'
    result.tokenizer_path = args.tokenizer
    if not result.aisbench_raw:
        return result
    prediction_root = next((p for p in path.parents if p.name == 'predictions'), None)
    if prediction_root:
        config_dir = prediction_root.parent / 'configs'
        for config in sorted(config_dir.glob('*.py')):
            tree = ast.parse(config.read_text(encoding='utf-8'))
            for statement in tree.body:
                if not isinstance(statement, ast.Assign):
                    continue
                names = [t.id for t in statement.targets if isinstance(t, ast.Name)]
                if 'models' not in names and 'datasets' not in names:
                    continue
                values = config_literal(statement.value)
                if not isinstance(values, list):
                    continue
                for entry in values:
                    if not isinstance(entry, dict):
                        continue
                    if 'models' in names and entry.get('abbr') == path.parent.name:
                        proc = entry.get('pred_postprocessor') or {}
                        if not isinstance(proc, dict):
                            raise ValueError('Saved model postprocessor is not a plain dictionary')
                        name = proc.get('type') if isinstance(proc, dict) else None
                        if isinstance(name, str):
                            name = name.rsplit('.', 1)[-1]
                        if name not in (None, 'extract_non_reasoning_content', 'extract-non-reasoning-content'):
                            raise ValueError(f'Unsupported saved model postprocessor {name!r}; cannot faithfully score raw predictions')
                        result.model_postprocess = name
                        result.model_postprocess_options = {k: v for k, v in proc.items() if k != 'type'}
                        if set(result.model_postprocess_options) - {'think_start_token', 'think_end_token'}:
                            raise ValueError('Unsupported saved reasoning postprocessor options')
                        result.scoring_basis = f'AISBench saved model config: {config.name}'
                        if result.tokenizer_path is None:
                            for key in ('tokenizer_path', 'path', 'model'):
                                value = entry.get(key)
                                if isinstance(value, str) and value:
                                    candidate = Path(value)
                                    if candidate.is_dir() and (candidate / 'tokenizer_config.json').exists():
                                        result.tokenizer_path = candidate
                                        break
                    if 'datasets' in names and entry.get('abbr') == 'LongBenchv2':
                        evaluation = entry.get('eval_cfg') or {}
                        if not isinstance(evaluation, dict):
                            raise ValueError('Saved LongBenchv2 eval_cfg is not a plain dictionary')
                        proc = evaluation.get('pred_postprocessor') or {}
                        if not isinstance(proc, dict):
                            raise ValueError('Saved LongBenchv2 postprocessor is not a plain dictionary')
                        if str(proc.get('type')).rsplit('.', 1)[-1] != 'first_option_postprocess' or proc.get('options') != 'ABCD' or proc.get('cushion', True) is not True:
                            raise ValueError('Unsupported saved LongBenchv2 answer postprocessor; cannot faithfully score raw predictions')
    return result


TOKENIZERS = {}
WORKER_STATE = threading.local()
TOKENIZER_LOAD_LOCK = threading.Lock()
TARGET_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'target.json'


def initialize_worker():
    # Tokenizers may mutate their encoding settings. Never share one instance
    # across concurrent workers; reuse within each worker across its runs.
    WORKER_STATE.tokenizers = {}


def tokenizer_location(args):
    path = getattr(args, 'tokenizer_path', None)
    if path is not None:
        return Path(path), 'explicit --tokenizer or saved AISBench model config'
    if not TARGET_CONFIG.exists():
        raise ValueError(f'no saved token count or tokenizer path; {TARGET_CONFIG} missing; pass --tokenizer /local/model/path')
    try:
        config = json.loads(TARGET_CONFIG.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read tokenizer fallback {TARGET_CONFIG}: {exc}') from exc
    model = config.get('model') if isinstance(config, dict) else None
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f'{TARGET_CONFIG}: model must be a nonempty local path; override with --tokenizer')
    path = Path(model).expanduser()
    if not path.is_absolute():
        path = TARGET_CONFIG.parent.parent / path
    return path, f'{TARGET_CONFIG} model'


def token_count(encoded, allow_empty=False):
    """Count input IDs, never BatchEncoding keys or a batch dimension."""
    if isinstance(encoded, Mapping):
        if 'input_ids' not in encoded:
            raise ValueError('tokenizer output dictionary has no input_ids')
        encoded = encoded['input_ids']
    if hasattr(encoded, 'tolist'):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)):
        raise ValueError('tokenizer output must contain token IDs, not text or a scalar')
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError('expected one tokenized prompt, received multiple sequences')
        encoded = encoded[0]
    if (not encoded and not allow_empty) or any(isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in encoded):
        raise ValueError('tokenizer returned empty or invalid token IDs')
    return len(encoded)


def local_tokenizer(args):
    tokenizer_path, tokenizer_source = tokenizer_location(args)
    key = str(Path(tokenizer_path).resolve())
    cache = getattr(WORKER_STATE, 'tokenizers', TOKENIZERS)
    if key not in cache:
        if not Path(key).is_dir():
            raise ValueError(f'Tokenizer directory not found: {key} (from {tokenizer_source}); pass --tokenizer /local/model/path to override')
        try:
            # Transformers uses lazy imports. Serialize class resolution and
            # construction, while keeping subsequent tokenization parallel.
            with TOKENIZER_LOAD_LOCK:
                from transformers import AutoTokenizer
                cache[key] = AutoTokenizer.from_pretrained(key, local_files_only=True, trust_remote_code=False)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            raise TokenizerLoadError(f'Cannot load local CPU tokenizer (whole file excluded): {exc}') from exc
    tokenizer = cache[key]
    return tokenizer, key, tokenizer_source


def sample_length(record, args):
    if args.length_field or any(p.split('.')[-1] in LENGTHS for p, _ in leaves(record)):
        return select(record, args.length_field, LENGTHS, '--length-field')
    if not getattr(args, 'aisbench_raw', False):
        return select(record, None, LENGTHS, '--length-field')
    tokenizer, key, tokenizer_source = local_tokenizer(args)
    prompt = record.get('origin_prompt')
    roles = {'HUMAN': 'user', 'USER': 'user', 'BOT': 'assistant', 'ASSISTANT': 'assistant', 'SYSTEM': 'system'}
    if isinstance(prompt, str):
        messages = [{'role': 'user', 'content': prompt}]
    elif isinstance(prompt, list):
        messages = []
        for item in prompt:
            if not isinstance(item, dict):
                raise ValueError('unsupported origin_prompt message; expected role and text prompt/content')
            role = roles.get(str(item.get('role', '')).upper())
            content = item.get('prompt', item.get('content'))
            if role is None or not isinstance(content, str):
                raise ValueError('unsupported origin_prompt message role or non-text content')
            messages.append({'role': role, 'content': content})
    else:
        raise ValueError('missing origin_prompt for offline tokenization')
    if not messages:
        raise ValueError('empty origin_prompt')
    try:
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=False, return_tensors=None,
                                               truncation=False, padding=False)
        length = token_count(tokens)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Cannot reconstruct chat prompt tokens: {exc}') from exc
    return length, f'reconstructed chat prompt tokens ({key}; source: {tokenizer_source}; tokenizer default chat template)'


def failed_output_length(record, args):
    if args.output_length_field or any(p.split('.')[-1] in OUTPUT_LENGTHS for p, _ in leaves(record)):
        value, source = select(record, args.output_length_field, OUTPUT_LENGTHS, '--output-length-field')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 <= value < float('inf')) or int(value) != value:
            raise ValueError(f'{source}: output length must be a nonnegative integer token count')
        return int(value), f'saved {source}'
    reply = field(record, args.reply_field) if args.reply_field else record.get('prediction')
    if not isinstance(reply, str):
        raise ValueError('no saved output token count or raw prediction text; use --reply-field for raw reply text')
    if not reply:
        return 0, 'empty raw reply (0 tokens)'
    tokenizer, key, _ = local_tokenizer(args)
    tokens = tokenizer.encode(reply, add_special_tokens=False, truncation=False)
    return token_count(tokens, allow_empty=True), f'reconstructed full reply tokens ({key}; includes reasoning, no chat template or special tokens)'


def leaves(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, f"{prefix}.{key}" if prefix else str(key))
    else:
        yield prefix, value


def select(record, explicit, aliases, flag):
    if explicit:
        return field(record, explicit), explicit
    matches = [(p, v) for p, v in leaves(record) if p.split('.')[-1] in aliases]
    if len(matches) != 1:
        names = ', '.join(p for p, _ in matches) or 'none'
        raise ValueError(f"{flag} required (candidate fields: {names}); use --inspect")
    path, value = matches[0]
    return value, path


def collection(value):
    if isinstance(value, list):
        yield from value
    elif isinstance(value, dict) and value and all(isinstance(v, dict) for v in value.values()):
        yield from value.values()
    else:
        raise ValueError("Expected a list or sample-ID-keyed object; select a container with --records-field")


def records(path, records_field=None, skip_invalid=False):
    with path.open(encoding='utf-8-sig') as handle:
        if path.suffix.lower() in ('.jsonl', '.ndjson'):
            if records_field:
                raise ValueError('--records-field applies to JSON containers, not JSONL')
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        if not skip_invalid:
                            raise ValueError(f'Malformed JSONL at line {line_number}') from exc
                        yield InvalidRecord('malformed JSONL record')
            return
        value = json.load(handle)
    if records_field:
        yield from collection(field(value, records_field))
    elif isinstance(value, list):
        yield from value
    elif isinstance(value, dict):
        wrappers = [k for k in WRAPPERS if isinstance(value.get(k), (list, dict))]
        if len(wrappers) > 1:
            raise ValueError('Multiple record containers; use --records-field: ' + ', '.join(wrappers))
        if wrappers:
            yield from collection(value[wrappers[0]])
        elif any(p.split('.')[-1] in LENGTHS + CORRECT + ('prediction', 'gold', 'origin_prompt') for p, _ in leaves(value)) and not all(
                isinstance(v, dict) for v in value.values()):
            yield value
        else:
            yield from collection(value)
    else:
        raise ValueError('Expected per-sample JSON results')


def resolve(path):
    if path.is_dir():
        candidates = sorted(p for p in path.rglob('*') if p.suffix.lower() in ('.json', '.jsonl', '.ndjson'))
        if len(candidates) != 1:
            listing = '\n'.join(f'  {p}' for p in candidates[:30])
            raise ValueError(f'Found {len(candidates)} candidate files. Pass one result file explicitly.\n{listing}')
        return candidates[0]
    return path


def log_runs(path, bench_root=None, skipped=None):
    """Find experiments in log order; summary paths provide absolute locations."""
    experiments = []
    current = None
    with path.open(encoding='utf-8-sig') as handle:
        for line in handle:
            line = re.sub(r'\x1b\[[0-9;]*m', '', line)
            match = re.search(r'Current exp folder:\s*(.+?)\s*$', line)
            if match:
                current = [Path(match.group(1).strip().strip('"\''))]
                experiments.append(current)
            match = re.search(r'write summary to\s+(.+?)\s*$', line)
            if match:
                summary = Path(match.group(1).strip().strip('"\''))
                if summary.parent.name == 'summary':
                    if current is None:
                        current = []
                        experiments.append(current)
                    current.append(summary.parent.parent)
    if not experiments:
        raise ValueError('No AISBench experiment paths found (expected "Current exp folder:" or "write summary to")')
    found, missing = [], []
    seen_hints = set()
    for hints in experiments:
        identity = str(hints[0])
        if identity in seen_hints:
            continue
        seen_hints.add(identity)
        candidates = []
        for hint in hints:
            if bench_root:
                # Explicit relocation wins over paths on the original machine.
                if 'outputs' in hint.parts:
                    candidates.append(bench_root.joinpath(*hint.parts[hint.parts.index('outputs'):]))
                elif not hint.is_absolute():
                    candidates.append(bench_root / hint)
            elif hint.is_absolute():
                candidates.append(hint)
            else:
                candidates.extend((Path.cwd() / hint, path.resolve().parent / hint))
        existing = list(dict.fromkeys(p.resolve() for p in candidates if p.is_dir()))
        if len(existing) != 1:
            reason = ('ambiguous locations: ' + ', '.join(map(str, existing)) if existing else
                      'directory not found; tried ' + ', '.join(map(str, candidates)))
            missing.append((str(hints[0]), reason))
        elif existing[0] not in found:
            found.append(existing[0])
    if missing:
        if skipped is None:
            raise ValueError('Cannot resolve every logged run. Use --bench-root /path/to/benchmark for moved outputs.\n  ' +
                             '\n  '.join(f'{path}: {reason}' for path, reason in missing))
        skipped.extend(missing)
    return found


def discover_result(run, args, file_errors=None, record_errors=None):
    """Choose a usable per-sample result, never an aggregate summary or config."""
    candidates = sorted(p for p in run.glob(args.result_glob or '**/*')
                        if p.is_file() and p.suffix.lower() in ('.json', '.jsonl', '.ndjson')
                        and not {'summary', 'configs'}.intersection(p.relative_to(run).parts))
    usable, diagnostics = [], []
    for path in candidates:
        try:
            if path.suffix.lower() == '.json' and 'results' in path.relative_to(run).parts:
                with path.open(encoding='utf-8-sig') as handle:
                    result = json.load(handle)
                if isinstance(result, dict) and 'accuracy' in result and not any(k in result for k in WRAPPERS):
                    args.notices.append(f'{path}: aggregate scores only (normal AISBench output); using predictions for length bins')
                    continue
            adapted = aisbench_args(path, args)
            report = summarize(records(path, args.records_field, args.skip_invalid), adapted)
            if not report[0]:
                if record_errors is not None:
                    record_errors.update(report[1])
                reasons = '; '.join(f'{n} × {reason}' for reason, n in report[1].items())
                raise ValueError('No analyzable samples: ' + (reasons or 'empty records'))
            if adapted.aisbench_raw:
                args.notices.append(f'{path}: {adapted.scoring_basis}')
                if 'predictions' in path.relative_to(run).parts:
                    companion = run / 'results' / path.relative_to(run / 'predictions').with_suffix('.json')
                    if companion.exists():
                        with companion.open(encoding='utf-8-sig') as handle:
                            saved = json.load(handle)
                        expected = saved.get('accuracy') if isinstance(saved, dict) else None
                        if isinstance(expected, (int, float)):
                            bins = report[0]
                            replayed = 100 * sum(c for _, c in bins.values()) / sum(n for n, _ in bins.values())
                            state = 'MATCH' if abs(replayed - expected) < 1e-6 else 'MISMATCH (check saved config and excluded records)'
                            args.notices.append(f'{path.parent.name}/{path.name}: saved accuracy={expected:.6f}%, replayed included-record accuracy={replayed:.6f}% — {state}')
            usable.append((path, report))
        except (ValueError, OSError, SyntaxError, TokenizerLoadError) as exc:
            diagnostics.append(f'{path.relative_to(run)}: {str(exc).splitlines()[0]}')
            if file_errors is not None:
                file_errors.append((str(path), str(exc).splitlines()[0]))
    if len(usable) == 1:
        return usable[0]
    if len(usable) > 1:
        raise ValueError(f'{run}: multiple usable result files; select one model/dataset with --result-glob.\n  ' +
                         '\n  '.join(str(p.relative_to(run)) for p, _ in usable))
    raise ValueError(f'{run}: no usable per-sample results among {len(candidates)} JSON files.\n  ' +
                     '\n  '.join(diagnostics[:20]) +
                     '\nUse --inspect and field overrides. Correctness and token lengths must be present in the records.')


def average_runs(reports):
    """Equal weight per run with samples in a bin; never treat empty bins as zero."""
    values = defaultdict(list)
    for bins, _, _, _, _, _ in reports:
        for index, (n, c) in bins.items():
            values[index].append(Fraction(c, n))
    return {i: sum(v) / len(v) for i, v in values.items()}, {i: len(v) for i, v in values.items()}


def aggregate_replies(reports):
    totals, rates = defaultdict(Counter), defaultdict(list)
    errors, sources = Counter(), Counter()
    overall_rates = []
    for report in reports:
        reply_stats = report[5]
        run_total = Counter()
        for index, values in reply_stats['bins'].items():
            totals[index].update(values)
            run_total.update(values)
            if values['classified']:
                rates[index].append(Fraction(values['no_answer'], values['classified']))
        if run_total['classified']:
            overall_rates.append(Fraction(run_total['no_answer'], run_total['classified']))
        errors.update(reply_stats['errors'])
        sources.update(reply_stats['sources'])
    means = {i: sum(v) / len(v) for i, v in rates.items()}
    overall = sum(overall_rates) / len(overall_rates) if overall_rates else None
    return totals, means, {i: len(v) for i, v in rates.items()}, overall, errors, sources


def analyze_run(run, args):
    """Isolate all mutable accounting from other workers and the main thread."""
    local_args = copy.copy(args)
    local_args.notices = []
    file_errors, record_errors = [], Counter()
    result, error = None, None
    try:
        result = discover_result(run, local_args, file_errors, record_errors)
    except (ValueError, OSError, SyntaxError) as exc:
        error = str(exc)
    return result, error, file_errors, record_errors, local_args.notices


def analyze_runs(runs, args):
    """Ordered results regardless of completion order, bounded active runs."""
    workers = min(args.workers, len(runs))
    if workers <= 1:
        for run in runs:
            yield analyze_run(run, args)
        return
    with ThreadPoolExecutor(max_workers=workers, initializer=initialize_worker,
                            thread_name_prefix='longbench') as executor:
        yield from executor.map(lambda run: analyze_run(run, args), runs)


def default_workers():
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return max(1, min(8, cpus))


def aisbench_choice(prediction, args):
    if not isinstance(prediction, str):
        raise ValueError('AISBench prediction must be text')
    if args.model_postprocess:
        start = args.model_postprocess_options.get('think_start_token', '<think>')
        end = args.model_postprocess_options.get('think_end_token', '</think>')
        if not isinstance(start, str) or not isinstance(end, str):
            raise ValueError('unsupported saved reasoning delimiters')
        if start not in prediction and end in prediction:
            prediction = prediction.split(end)[-1].strip()
        else:
            prediction = re.sub(rf'{start}(.*?){end}', '', prediction, flags=re.DOTALL).strip()
    return first_option_postprocess(prediction, 'ABCD')


def outcome(record, args):
    if args.prediction_field:
        prediction = field(record, args.prediction_field)
        reference = field(record, args.reference_field)
        # An empty extracted choice is an incorrect answer, never a correct match.
        if not isinstance(reference, str) or reference.strip().upper() not in 'ABCD' or len(reference.strip()) != 1:
            raise ValueError('reference must be a single A/B/C/D choice')
        if not isinstance(prediction, str) or (prediction.strip() and prediction.strip().upper() not in ('A', 'B', 'C', 'D')):
            raise ValueError('prediction must be an extracted A/B/C/D choice or empty string, not generated prose')
        return int(prediction.strip().upper() == reference.strip().upper()), 'choice comparison', not prediction.strip()
    if (getattr(args, 'aisbench_raw', False) and not args.correct_field
            and not any(p.split('.')[-1] in CORRECT for p, _ in leaves(record))):
        prediction, reference = record.get('prediction'), record.get('gold')
        if not isinstance(prediction, str) or not isinstance(reference, str) or reference not in ('A', 'B', 'C', 'D'):
            raise ValueError('AISBench prediction requires string prediction and single A/B/C/D gold')
        choice = aisbench_choice(prediction, args)
        # Empty / unextractable answers are wrong answers, not invalid records.
        return int(choice == reference), 'AISBench first_option_postprocess(prediction) == gold', not choice
    value, source = select(record, args.correct_field, CORRECT, '--correct-field')
    if not isinstance(value, (bool, int, float)) or value not in (0, 1):
        raise ValueError(f'{source}: correctness must be boolean or numeric 0/1')
    no_answer = None
    if getattr(args, 'aisbench_raw', False) and isinstance(record.get('prediction'), str):
        no_answer = not aisbench_choice(record['prediction'], args)
    return int(value), source, no_answer


def summarize(source, args):
    bins = defaultdict(lambda: [0, 0])
    errors, lengths, scores = Counter(), Counter(), Counter()
    total = 0
    span = {'min': None, 'max': None}
    replies = {'bins': defaultdict(Counter), 'errors': Counter(), 'sources': Counter()}
    for record in source:
        total += 1
        try:
            if isinstance(record, InvalidRecord):
                raise ValueError(record.reason)
            if not isinstance(record, dict):
                raise ValueError('record is not an object')
            if record.get('error') or record.get('success') is False:
                raise ValueError('record reports a request error or success=false')
            length, length_source = sample_length(record, args)
            if isinstance(length, bool) or not isinstance(length, (int, float)) or not (0 <= length < float('inf')) or int(length) != length:
                raise ValueError(f'{length_source}: length must be a nonnegative integer token count')
            correct, score_source, no_answer = outcome(record, args)
            index = int(length) // args.bin_size
            bins[index][0] += 1
            bins[index][1] += correct
            lengths[length_source] += 1
            scores[score_source] += 1
            span['min'] = int(length) if span['min'] is None else min(span['min'], int(length))
            span['max'] = int(length) if span['max'] is None else max(span['max'], int(length))
            reply_bin = replies['bins'][index]
            if no_answer is not None:
                reply_bin['classified'] += 1
                reply_bin['no_answer'] += int(no_answer)
            if no_answer:
                try:
                    output_length, output_source = failed_output_length(record, args)
                    reply_bin['output_known'] += 1
                    reply_bin['output_tokens'] += output_length
                    replies['sources'][output_source] += 1
                except (ValueError, TypeError, TokenizerLoadError) as exc:
                    # Missing reply lengths do not change accuracy or no-answer rate.
                    replies['errors'][str(exc)] += 1
        except ValueError as exc:
            errors[str(exc)] += 1
    if not total and not args.skip_invalid:
        raise ValueError('No sample records found')
    if errors and not args.skip_invalid:
        raise ValueError(f'{sum(errors.values())}/{total} unusable records; no statistics emitted.\n' +
                         '\n'.join(f'  {n} × {reason}' for reason, n in errors.items()) +
                         '\nUse --inspect or explicit field arguments; --skip-invalid permits partial statistics.')
    if not bins and not args.skip_invalid:
        raise ValueError('No usable samples; need per-sample correctness and numeric token lengths. Aggregate scores cannot recover interval accuracy.')
    return bins, errors, lengths, scores, span, replies


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('result_path', type=Path, help='AISBench console log, saved JSON/JSONL file, or experiment directory')
    p.add_argument('--bench-root', type=Path, help='benchmark directory containing outputs/ (for relative or relocated log paths)')
    p.add_argument('--result-glob', help='per-run relative glob selecting one model/dataset, e.g. results/model/LongBenchv2.json')
    p.add_argument('--bin-size', type=int, default=4096, help='tokens per interval (default: 4096)')
    p.add_argument('--workers', type=int, default=default_workers(),
                   help='concurrent runs, including loading/scoring/tokenization (1..32; default: up to 8 available CPUs)')
    p.add_argument('--records-field', help='dotted path to JSON record container')
    p.add_argument('--length-field', help='dotted numeric length field; printed verbatim as length basis')
    p.add_argument('--tokenizer', type=Path, help='local tokenizer override; otherwise use saved AISBench model path, then repository configs/target.json model (CPU only)')
    p.add_argument('--correct-field', help='dotted boolean or numeric 0/1 field')
    p.add_argument('--prediction-field', help='dotted field containing an already extracted choice')
    p.add_argument('--reference-field', help='dotted A/B/C/D reference field; requires --prediction-field')
    p.add_argument('--output-length-field', help='dotted output token count field for no-answer replies')
    p.add_argument('--reply-field', help='dotted raw reply text field for output tokenization (include reasoning)')
    policy = p.add_mutually_exclusive_group()
    policy.add_argument('--skip-invalid', dest='skip_invalid', action='store_true', default=True,
                        help='skip unusable records/runs and report errors at the end (default)')
    policy.add_argument('--strict', dest='skip_invalid', action='store_false', help='fail on unusable records or runs')
    p.add_argument('--inspect', action='store_true', help='show structure of first three records without text values')
    p.add_argument('--csv', type=Path, help='write interval table to a new CSV file')
    p.add_argument('--no-color', action='store_true', help='disable terminal colors')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    args.notices = []
    if args.bin_size <= 0:
        p.error('--bin-size must be positive')
    if not 1 <= args.workers <= 32:
        p.error('--workers must be between 1 and 32')
    if bool(args.prediction_field) != bool(args.reference_field) or (args.correct_field and args.prediction_field):
        p.error('use --correct-field OR both --prediction-field and --reference-field')
    colored = sys.stdout.isatty() and not args.no_color and 'NO_COLOR' not in os.environ
    def color(text, code):
        return f'\033[{code}m{text}\033[0m' if colored else text
    skipped_runs, file_errors = [], []
    rejected_records = Counter()
    def error_summary(used, errors, output_errors=None):
        if args.notices:
            print(color('\nAISBench format / scoring notes', '1;36'))
            for notice in args.notices:
                print(color(f'  {notice}', '1;33' if 'MISMATCH' in notice else '0'))
        print(color('\nError / skip summary', '1;33'))
        print(f'Runs used: {used} | Runs skipped: {len(skipped_runs)}')
        print(f'Records skipped in selected results: {sum(errors.values())}')
        for reason, n in errors.items():
            print(f'  {n} × {reason}')
        print(f'No-answer replies with unavailable output length: {sum((output_errors or {}).values())}')
        for reason, n in (output_errors or {}).items():
            print(f'  {n} × {reason}')
        print(f'Rejected candidate files: {len(file_errors)} | Invalid records in rejected files: {sum(rejected_records.values())}')
        for reason, n in rejected_records.items():
            print(f'  {n} × {reason}')
        for path, reason in skipped_runs:
            print(color(f'  SKIPPED RUN {path}: {reason.splitlines()[0]}', '33'))
        for path, reason in file_errors:
            print(f'  REJECTED FILE {path}: {reason}')
        if skipped_runs or file_errors:
            print('Sample counts in missing/unreadable files are unknown, not zero. Use --inspect to check saved formats.')
    try:
        is_log = args.result_path.is_file() and args.result_path.suffix.lower() not in ('.json', '.jsonl', '.ndjson')
        run_dirs = log_runs(args.result_path, args.bench_root, skipped_runs if args.skip_invalid else None) if is_log else []
        if args.inspect:
            if is_log:
                paths = [p for run in run_dirs for p in sorted(run.glob(args.result_glob or '**/*'))
                         if p.is_file() and p.suffix.lower() in ('.json', '.jsonl', '.ndjson')]
            else:
                paths = [resolve(args.result_path)]
            for path in paths:
                print(f'File: {path}\nRecord structure (text values omitted):')
                try:
                    for i, record in enumerate(records(path, args.records_field)):
                        print(f'  Record {i + 1}:')
                        for name, value in leaves(record):
                            detail = f' ({len(value)} items)' if isinstance(value, (list, str)) else ''
                            print(f'    {name}: {type(value).__name__}{detail}')
                        if i == 2:
                            break
                except ValueError as exc:
                    print(f'  Not a recognized sample container: {exc}')
            error_summary(0, Counter())
            return 0
        if is_log:
            selected = []
            print(color(f'Analyzing {len(run_dirs)} runs with {min(args.workers, len(run_dirs))} worker threads...', '36'), flush=True)
            for run, (result, error, failures, rejected, notices) in zip(run_dirs, analyze_runs(run_dirs, args)):
                file_errors.extend(failures)
                rejected_records.update(rejected)
                args.notices.extend(notices)
                if error:
                    if not args.skip_invalid:
                        raise ValueError(error)
                    skipped_runs.append((str(run), error))
                else:
                    selected.append(result)
        else:
            path = resolve(args.result_path)
            try:
                adapted = aisbench_args(path, args)
                report = summarize(records(path, args.records_field, args.skip_invalid), adapted)
                if not report[0]:
                    rejected_records.update(report[1])
                    raise ValueError('No usable samples')
                selected = [(path, report)]
            except (ValueError, OSError, SyntaxError, TokenizerLoadError) as exc:
                if not args.skip_invalid:
                    raise
                skipped_runs.append((str(path), str(exc)))
                file_errors.append((str(path), str(exc).splitlines()[0]))
                selected = []
        if not selected:
            print(color('No usable samples remain; accuracy is N/A.', '1;33'))
            error_summary(0, Counter())
            return 2
        reports = [report for _, report in selected]
        means, contributing = average_runs(reports)
        reply_totals, reply_means, reply_runs, overall_no_answer, output_errors, output_sources = aggregate_replies(reports)
        bins = defaultdict(lambda: [0, 0])
        errors, lengths, scores = Counter(), Counter(), Counter()
        for run_bins, run_errors, run_lengths, run_scores, _, _ in reports:
            for i, (n, c) in run_bins.items():
                bins[i][0] += n
                bins[i][1] += c
            errors.update(run_errors)
            lengths.update(run_lengths)
            scores.update(run_scores)
        best = max(means.values())
        winners = [i for i, mean in means.items() if mean == best]
        count = sum(n for n, _ in bins.values())
        correct = sum(c for _, c in bins.values())
        overall = sum(Fraction(sum(c for _, c in b.values()), sum(n for n, _ in b.values()))
                      for b, _, _, _, _, _ in reports) / len(reports)
        print(color('\nLongBench v2 · Accuracy by length', '1;36'))
        print(f'Input: {args.result_path}\nRuns: {len(reports)}\nLength basis: {", ".join(lengths)} (tokens)\nCorrectness: {", ".join(scores)}')
        for index, (path, report) in enumerate(selected, 1):
            span = report[4]
            print(f'  Run {index}: {path}')
            print(f'    Measured prompt length: min={span["min"]:,}, max={span["max"]:,} tokens; nonempty bins={len(report[0])}')
        print('Accuracy = arithmetic mean of per-run accuracies; each contributing run has equal weight.')
        print('Samples / Correct are totals across runs (including repeated questions).')
        print(f'Bin width: {args.bin_size:,} tokens · lower inclusive, upper exclusive')
        if errors or skipped_runs:
            print(color('PARTIAL REPORT: unusable records/runs excluded; see error summary below.', '1;33'))
        rows = []
        # Avoid unbounded empty-bin output for a mistaken length field.
        if max(bins) > 10000:
            raise ValueError('More than 10,000 intervals; check --length-field or increase --bin-size')
        print('\n' + f'{"Token interval":<25} {"Runs":>7} {"Samples":>9} {"Correct":>9} {"Mean acc.":>10}  Rank')
        print('─' * 78)
        for i in range(max(bins) + 1):
            n, c = bins.get(i, (0, 0))
            lo, hi = i * args.bin_size, (i + 1) * args.bin_size
            accuracy = f'{100 * float(means[i]):.2f}%' if n else 'N/A'
            winner = i in winners
            coverage = f'{contributing.get(i, 0)}/{len(reports)}'
            line = f'{f"[{lo:,}, {hi:,})":<25} {coverage:>7} {n:>9,} {c:>9,} {accuracy:>10}  {"BEST" if winner else ""}'
            print(color(line, '1;32' if winner else '2' if not n else '0'))
            reply = reply_totals[i]
            output_average = reply['output_tokens'] / reply['output_known'] if reply['output_known'] else ''
            rows.append((lo, hi, n, c, 100 * float(means[i]) if n else '', winner, contributing.get(i, 0), len(reports),
                         reply['classified'], reply['no_answer'],
                         100 * float(reply_means[i]) if i in reply_means else '', reply_runs.get(i, 0),
                         output_average, reply['output_known'], reply['output_tokens']))
        print('─' * 78)
        print(color(f'{"Overall (run mean)":<25} {len(reports):>7} {count:>9,} {correct:>9,} {100 * float(overall):>9.2f}%', '1;36'))
        print('\nBEST = highest observed mean accuracy; compare sample counts and run coverage.')
        print('Empty run/bin combinations are excluded from the mean, not counted as zero.')
        print(color('\nNo-answer replies by prompt length', '1;36'))
        print('No answer = no choice extracted by the same scoring rule; a wrong extracted choice is an answer.')
        print('Mean rate = equal-weight per-run no-answer rate among classified replies.')
        print('Avg out tok = pooled token mean over no-answer replies with known lengths, including reasoning.')
        print('Coverage columns show classified/all samples and known-length/all no-answer replies.')
        print(f'{"Token interval":<25} {"Classified":>12} {"No answer":>10} {"Rate runs":>10} {"Mean rate":>10} {"Avg out tok":>12} {"Tok coverage":>13}')
        print('─' * 100)
        overall_replies = Counter()
        for i in range(max(bins) + 1):
            reply = reply_totals[i]
            overall_replies.update(reply)
            n = bins.get(i, (0, 0))[0]
            rate = f'{100 * float(reply_means[i]):.2f}%' if i in reply_means else 'N/A'
            output_average = f'{reply["output_tokens"] / reply["output_known"]:,.2f}' if reply['output_known'] else 'N/A'
            interval = f'[{i * args.bin_size:,}, {(i + 1) * args.bin_size:,})'
            classified = f'{reply["classified"]}/{n}'
            coverage = f'{reply["output_known"]}/{reply["no_answer"]}'
            runs = f'{reply_runs.get(i, 0)}/{len(reports)}'
            failures = str(reply['no_answer']) if reply['classified'] else 'N/A'
            line = f'{interval:<25} {classified:>12} {failures:>10} {runs:>10} {rate:>10} {output_average:>12} {coverage:>13}'
            print(color(line, '33' if reply['no_answer'] else '0'))
        print('─' * 100)
        rate = f'{100 * float(overall_no_answer):.2f}%' if overall_no_answer is not None else 'N/A'
        avg = f'{overall_replies["output_tokens"] / overall_replies["output_known"]:,.2f}' if overall_replies['output_known'] else 'N/A'
        print(f'Overall: no-answer replies={overall_replies["no_answer"]}, mean rate={rate}, avg out tokens={avg}')
        for source in output_sources:
            print(f'Output length basis: {source}')
        print('Skipped request errors/missing files remain in the error summary; they are not classified as saved no-answer replies.')
        if args.csv:
            # Exclusive creation also protects the source and existing reports.
            with args.csv.open('x', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                writer.writerow(('lower_inclusive', 'upper_exclusive', 'samples', 'correct', 'accuracy_percent', 'best', 'contributing_runs', 'total_runs',
                                 'answer_classified_samples', 'no_answer_count', 'no_answer_rate_percent', 'no_answer_rate_runs',
                                 'failed_output_tokens_mean', 'failed_output_length_count', 'failed_output_tokens_total'))
                writer.writerows(rows)
            print(f'CSV: {args.csv}')
        error_summary(len(reports), errors, output_errors)
        return 0
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        print('Use --inspect to inspect saved records. Aggregate summaries alone are insufficient; '
              'use per-sample evaluation details with token counts or explicitly combined companion data.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
