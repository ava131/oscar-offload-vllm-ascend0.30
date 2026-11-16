#!/usr/bin/env python3
"""Offline per-sample accuracy by token length; Python standard library only.

Reads saved results only. Does not load a model or run AISBench evaluation.
Archive context: #173/#174 distinguish saved quality evidence from new acceptance.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
import sys
from collections import Counter, defaultdict
from fractions import Fraction


LENGTHS = ("prompt_tokens", "input_tokens", "input_token_count", "prompt_token_count",
           "input_token_len", "input_tokens_len", "prompt_length")
CORRECT = ("correct", "is_correct", "correctness", "is_correct_answer", "score")
WRAPPERS = ("details", "results", "data", "records", "samples", "predictions")


class InvalidRecord:
    def __init__(self, reason):
        self.reason = reason


def field(record, path):
    value = record
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"missing field {path!r}")
        value = value[part]
    return value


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
        elif any(p.split('.')[-1] in LENGTHS + CORRECT for p, _ in leaves(value)) and not all(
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
            report = summarize(records(path, args.records_field, args.skip_invalid), args)
            if not report[0]:
                if record_errors is not None:
                    record_errors.update(report[1])
                raise ValueError('No usable samples')
            usable.append((path, report))
        except (ValueError, OSError) as exc:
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
    for bins, _, _, _ in reports:
        for index, (n, c) in bins.items():
            values[index].append(Fraction(c, n))
    return {i: sum(v) / len(v) for i, v in values.items()}, {i: len(v) for i, v in values.items()}


def outcome(record, args):
    if args.prediction_field:
        prediction = field(record, args.prediction_field)
        reference = field(record, args.reference_field)
        # An empty extracted choice is an incorrect answer, never a correct match.
        if not isinstance(reference, str) or reference.strip().upper() not in 'ABCD' or len(reference.strip()) != 1:
            raise ValueError('reference must be a single A/B/C/D choice')
        if not isinstance(prediction, str) or (prediction.strip() and prediction.strip().upper() not in ('A', 'B', 'C', 'D')):
            raise ValueError('prediction must be an extracted A/B/C/D choice or empty string, not generated prose')
        return int(prediction.strip().upper() == reference.strip().upper()), 'choice comparison'
    value, source = select(record, args.correct_field, CORRECT, '--correct-field')
    if not isinstance(value, (bool, int, float)) or value not in (0, 1):
        raise ValueError(f'{source}: correctness must be boolean or numeric 0/1')
    return int(value), source


def summarize(source, args):
    bins = defaultdict(lambda: [0, 0])
    errors, lengths, scores = Counter(), Counter(), Counter()
    total = 0
    for record in source:
        total += 1
        try:
            if isinstance(record, InvalidRecord):
                raise ValueError(record.reason)
            if not isinstance(record, dict):
                raise ValueError('record is not an object')
            if record.get('error') or record.get('success') is False:
                raise ValueError('record reports a request error or success=false')
            length, length_source = select(record, args.length_field, LENGTHS, '--length-field')
            if isinstance(length, bool) or not isinstance(length, (int, float)) or not (0 <= length < float('inf')) or int(length) != length:
                raise ValueError(f'{length_source}: length must be a nonnegative integer token count')
            correct, score_source = outcome(record, args)
            index = int(length) // args.bin_size
            bins[index][0] += 1
            bins[index][1] += correct
            lengths[length_source] += 1
            scores[score_source] += 1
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
    return bins, errors, lengths, scores


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('result_path', type=Path, help='AISBench console log, saved JSON/JSONL file, or experiment directory')
    p.add_argument('--bench-root', type=Path, help='benchmark directory containing outputs/ (for relative or relocated log paths)')
    p.add_argument('--result-glob', help='per-run relative glob selecting one model/dataset, e.g. results/model/LongBenchv2.json')
    p.add_argument('--bin-size', type=int, default=4096, help='tokens per interval (default: 4096)')
    p.add_argument('--records-field', help='dotted path to JSON record container')
    p.add_argument('--length-field', help='dotted numeric length field; printed verbatim as length basis')
    p.add_argument('--correct-field', help='dotted boolean or numeric 0/1 field')
    p.add_argument('--prediction-field', help='dotted field containing an already extracted choice')
    p.add_argument('--reference-field', help='dotted A/B/C/D reference field; requires --prediction-field')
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
    if args.bin_size <= 0:
        p.error('--bin-size must be positive')
    if bool(args.prediction_field) != bool(args.reference_field) or (args.correct_field and args.prediction_field):
        p.error('use --correct-field OR both --prediction-field and --reference-field')
    colored = sys.stdout.isatty() and not args.no_color and 'NO_COLOR' not in os.environ
    def color(text, code):
        return f'\033[{code}m{text}\033[0m' if colored else text
    skipped_runs, file_errors = [], []
    rejected_records = Counter()
    def error_summary(used, errors):
        print(color('\nError / skip summary', '1;33'))
        print(f'Runs used: {used} | Runs skipped: {len(skipped_runs)}')
        print(f'Records skipped in selected results: {sum(errors.values())}')
        for reason, n in errors.items():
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
            for run in run_dirs:
                try:
                    selected.append(discover_result(run, args, file_errors, rejected_records))
                except (ValueError, OSError) as exc:
                    if not args.skip_invalid:
                        raise
                    skipped_runs.append((str(run), str(exc)))
        else:
            path = resolve(args.result_path)
            try:
                report = summarize(records(path, args.records_field, args.skip_invalid), args)
                if not report[0]:
                    rejected_records.update(report[1])
                    raise ValueError('No usable samples')
                selected = [(path, report)]
            except (ValueError, OSError) as exc:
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
        bins = defaultdict(lambda: [0, 0])
        errors, lengths, scores = Counter(), Counter(), Counter()
        for run_bins, run_errors, run_lengths, run_scores in reports:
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
                      for b, _, _, _ in reports) / len(reports)
        print(color('\nLongBench v2 · Accuracy by length', '1;36'))
        print(f'Input: {args.result_path}\nRuns: {len(reports)}\nLength basis: {", ".join(lengths)} (tokens)\nCorrectness: {", ".join(scores)}')
        for index, (path, _) in enumerate(selected, 1):
            print(f'  Run {index}: {path}')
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
            rows.append((lo, hi, n, c, 100 * float(means[i]) if n else '', winner, contributing.get(i, 0), len(reports)))
        print('─' * 78)
        print(color(f'{"Overall (run mean)":<25} {len(reports):>7} {count:>9,} {correct:>9,} {100 * float(overall):>9.2f}%', '1;36'))
        print('\nBEST = highest observed mean accuracy; compare sample counts and run coverage.')
        print('Empty run/bin combinations are excluded from the mean, not counted as zero.')
        if args.csv:
            # Exclusive creation also protects the source and existing reports.
            with args.csv.open('x', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                writer.writerow(('lower_inclusive', 'upper_exclusive', 'samples', 'correct', 'accuracy_percent', 'best', 'contributing_runs', 'total_runs'))
                writer.writerows(rows)
            print(f'CSV: {args.csv}')
        error_summary(len(reports), errors)
        return 0
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        print('Use --inspect to inspect saved records. Aggregate summaries alone are insufficient; '
              'use per-sample evaluation details with token counts or explicitly combined companion data.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
