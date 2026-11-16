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
from pathlib import Path
import sys
from collections import Counter, defaultdict
from fractions import Fraction


LENGTHS = ("prompt_tokens", "input_tokens", "input_token_count", "prompt_token_count",
           "input_token_len", "input_tokens_len", "prompt_length")
CORRECT = ("correct", "is_correct", "correctness", "is_correct_answer")
WRAPPERS = ("details", "results", "data", "records", "samples", "predictions")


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


def records(path, records_field=None):
    with path.open(encoding='utf-8-sig') as handle:
        if path.suffix.lower() in ('.jsonl', '.ndjson'):
            if records_field:
                raise ValueError('--records-field applies to JSON containers, not JSONL')
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f'Malformed JSONL at line {line_number}') from exc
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
            if not isinstance(record, dict):
                raise ValueError('record is not an object')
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
    if not total:
        raise ValueError('No sample records found')
    if errors and not args.skip_invalid:
        raise ValueError(f'{sum(errors.values())}/{total} unusable records; no statistics emitted.\n' +
                         '\n'.join(f'  {n} × {reason}' for reason, n in errors.items()) +
                         '\nUse --inspect or explicit field arguments; --skip-invalid permits partial statistics.')
    if not bins:
        raise ValueError('No usable samples; need per-sample correctness and numeric token lengths. Aggregate scores cannot recover interval accuracy.')
    return bins, errors, lengths, scores


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('result_path', type=Path, help='saved JSON/JSONL file or experiment directory')
    p.add_argument('--bin-size', type=int, default=4096, help='tokens per interval (default: 4096)')
    p.add_argument('--records-field', help='dotted path to JSON record container')
    p.add_argument('--length-field', help='dotted numeric length field; printed verbatim as length basis')
    p.add_argument('--correct-field', help='dotted boolean or numeric 0/1 field')
    p.add_argument('--prediction-field', help='dotted field containing an already extracted choice')
    p.add_argument('--reference-field', help='dotted A/B/C/D reference field; requires --prediction-field')
    p.add_argument('--skip-invalid', action='store_true', help='explicitly allow a partial report')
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
    try:
        path = resolve(args.result_path)
        source = records(path, args.records_field)
        if args.inspect:
            print(f'File: {path}\nRecord structure (text values omitted):')
            for i, record in enumerate(source):
                print(f'  Record {i + 1}:')
                for name, value in leaves(record):
                    detail = f' ({len(value)} items)' if isinstance(value, (list, str)) else ''
                    print(f'    {name}: {type(value).__name__}{detail}')
                if i == 2:
                    break
            return 0
        bins, errors, lengths, scores = summarize(source, args)
        best = max(Fraction(c, n) for n, c in bins.values())
        winners = [i for i, (n, c) in sorted(bins.items()) if Fraction(c, n) == best]
        count = sum(n for n, _ in bins.values())
        correct = sum(c for _, c in bins.values())
        print(color('\nLongBench v2 · Accuracy by length', '1;36'))
        print(f'File: {path}\nLength basis: {", ".join(lengths)} (tokens)\nCorrectness: {", ".join(scores)}')
        print(f'Bin width: {args.bin_size:,} tokens · lower inclusive, upper exclusive')
        if errors:
            print(color(f'PARTIAL REPORT: {sum(errors.values())} records skipped', '1;33'))
            for reason, n in errors.items():
                print(color(f'  {n} × {reason}', '33'))
        rows = []
        # Avoid unbounded empty-bin output for a mistaken length field.
        if max(bins) > 10000:
            raise ValueError('More than 10,000 intervals; check --length-field or increase --bin-size')
        print('\n' + f'{"Token interval":<25} {"Samples":>9} {"Correct":>9} {"Accuracy":>10}  Rank')
        print('─' * 68)
        for i in range(max(bins) + 1):
            n, c = bins.get(i, (0, 0))
            lo, hi = i * args.bin_size, (i + 1) * args.bin_size
            accuracy = f'{100 * c / n:.2f}%' if n else 'N/A'
            winner = i in winners
            line = f'{f"[{lo:,}, {hi:,})":<25} {n:>9,} {c:>9,} {accuracy:>10}  {"BEST" if winner else ""}'
            print(color(line, '1;32' if winner else '2' if not n else '0'))
            rows.append((lo, hi, n, c, 100 * c / n if n else '', winner))
        print('─' * 68)
        print(color(f'{"Overall":<25} {count:>9,} {correct:>9,} {100 * correct / count:>9.2f}%', '1;36'))
        print('\nBEST = highest observed accuracy on these samples; compare sample counts.')
        if args.csv:
            # Exclusive creation also protects the source and existing reports.
            with args.csv.open('x', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                writer.writerow(('lower_inclusive', 'upper_exclusive', 'samples', 'correct', 'accuracy_percent', 'best'))
                writer.writerows(rows)
            print(f'CSV: {args.csv}')
        return 0
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        print('Use --inspect to inspect saved records. Aggregate summaries alone are insufficient; '
              'use per-sample evaluation details with token counts or explicitly combined companion data.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
