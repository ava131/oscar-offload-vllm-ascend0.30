#!/usr/bin/env python3
"""Sample LongBench v2 into question/answer JSONL for speed tests, offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

if __package__:
    from .longbench_length_stats import sample_length, TokenizerLoadError
else:
    from longbench_length_stats import sample_length, TokenizerLoadError


# AISBench LongBenchv2 longbenchv2_gen_75fbba.py prompt layout. Include the
# full context and all choices; the exported answer is deliberately "none".
PROMPT = (
    'Please read the following text and answer the questions below.\n <text> \n {context} \n </text> \n \n '
    'What is the correct answer to this question: {question} \n \n Choices: \n '
    '(A) {choice_A} \n (B) {choice_B} \n (C) {choice_C} \n (D) {choice_D} \n '
    'Let’s think step by step. Based on the above, what is the single, most likely answer choice? '
    'Format your response as follows: "The correct answer is (insert answer here)'
)
FIELDS = ('context', 'question', 'choice_A', 'choice_B', 'choice_C', 'choice_D')


def json_array_records(handle):
    """Stream a JSON array, retaining at most one decoded sample plus a chunk."""
    decoder = json.JSONDecoder()
    buffer = ''
    eof = False

    def fill(size=65536):
        nonlocal buffer, eof
        chunk = handle.read(size)
        buffer += chunk
        eof = not chunk

    def whitespace():
        nonlocal buffer
        buffer = buffer.lstrip()
        while not buffer and not eof:
            fill()
            buffer = buffer.lstrip()

    whitespace()
    if not buffer.startswith('['):
        raise ValueError('Expected a JSON array; use JSONL for one record per line')
    buffer = buffer[1:]
    first = True
    while True:
        whitespace()
        if buffer.startswith(']'):
            buffer = buffer[1:]
            whitespace()
            if buffer:
                raise ValueError('Unexpected data after JSON array')
            return
        if not first:
            if not buffer.startswith(','):
                raise ValueError('Expected comma between dataset records')
            buffer = buffer[1:]
            whitespace()
            if buffer.startswith(']'):
                raise ValueError('Trailing comma in dataset JSON array')
        while True:
            try:
                record, end = decoder.raw_decode(buffer)
                break
            except json.JSONDecodeError as exc:
                if eof:
                    raise ValueError('Incomplete or malformed dataset JSON array') from exc
                fill(max(65536, len(buffer)))
        buffer = buffer[end:]
        if not isinstance(record, dict):
            raise ValueError('Each dataset record must be an object')
        yield record
        first = False


def dataset_records(path):
    with path.open(encoding='utf-8-sig') as handle:
        if path.suffix.lower() in ('.jsonl', '.ndjson'):
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Malformed JSONL at line {number}') from exc
                if not isinstance(record, dict):
                    raise ValueError(f'Line {number}: expected a dataset object')
                yield record
        else:
            yield from json_array_records(handle)


def build_prompt(record):
    missing = [key for key in FIELDS if not isinstance(record.get(key), str) or not record[key].strip()]
    if missing:
        raise ValueError('Missing/non-text/empty LongBench v2 fields: ' + ', '.join(missing))
    return PROMPT.format(**{key: record[key] for key in FIELDS})


def extract(args):
    if args.output.exists():
        raise ValueError(f'Output already exists (will not overwrite): {args.output}')
    if args.input.resolve() == args.output.resolve():
        raise ValueError('Input and output must differ')
    rng = random.Random(args.seed)
    selected = []
    total = eligible = 0
    filter_tokens = args.min_tokens is not None or args.max_tokens is not None
    tokenizer_args = SimpleNamespace(length_field=None, aisbench_raw=True, tokenizer_path=args.tokenizer)
    length_basis = None
    for index, record in enumerate(dataset_records(args.input)):
        total += 1
        try:
            prompt = build_prompt(record)
        except ValueError as exc:
            raise ValueError(f'Dataset record {index}: {exc}') from exc
        length = None
        if filter_tokens:
            length, length_basis = sample_length({'origin_prompt': prompt}, tokenizer_args)
            if args.min_tokens is not None and length < args.min_tokens:
                continue
            if args.max_tokens is not None and length >= args.max_tokens:
                continue
        eligible += 1
        candidate = (index, prompt, length)
        # Uniform reservoir sampling without replacement, bounded by --count.
        if len(selected) < args.count:
            selected.append(candidate)
        else:
            slot = rng.randrange(eligible)
            if slot < args.count:
                selected[slot] = candidate
    if eligible < args.count:
        raise ValueError(f'Requested {args.count} rows, but only {eligible}/{total} qualify; '
                         'reduce --count or widen token bounds. No output written.')
    selected.sort(key=lambda row: row[0])
    # Complete validation precedes writing. Never replace the source or a report.
    with args.output.open('x', encoding='utf-8', newline='\n') as handle:
        for _, prompt, _ in selected:
            handle.write(json.dumps({'question': prompt, 'answer': 'none'}, ensure_ascii=False) + '\n')
    print(f'Input rows: {total:,} | Eligible: {eligible:,} | Exported: {len(selected):,} | Seed: {args.seed}')
    print(f'Output: {args.output}\nSchema: {{"question": "<full context + question + choices>", "answer": "none"}}')
    if filter_tokens:
        lengths = [row[2] for row in selected]
        print(f'Prompt tokens: min={min(lengths):,}, max={max(lengths):,}, mean={sum(lengths)/len(lengths):,.2f}')
        print(f'Length basis: {length_basis}')
        print('Bounds are lower-inclusive / upper-exclusive; prompts were not truncated or padded.')
    else:
        print('No token-length filter: tokenizer was not loaded.')
    print('Speed-test data only: answer="none" is a placeholder, not a quality-evaluation reference.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='original LongBench-v2/data.json array or dataset JSONL')
    parser.add_argument('output', type=Path, help='new speed-test JSONL file')
    parser.add_argument('--count', type=int, required=True, help='exact number of rows to sample without replacement')
    parser.add_argument('--seed', type=int, default=42, help='reproducible random selection (default: 42)')
    parser.add_argument('--min-tokens', type=int, help='minimum reconstructed full chat prompt length, inclusive')
    parser.add_argument('--max-tokens', type=int, help='maximum reconstructed full chat prompt length, exclusive')
    parser.add_argument('--tokenizer', type=Path, help='local tokenizer override; default: configs/target.json model')
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error('--count must be positive')
    if any(x is not None and x < 0 for x in (args.min_tokens, args.max_tokens)):
        parser.error('token bounds must be nonnegative')
    if args.max_tokens is not None and args.max_tokens <= (args.min_tokens or 0):
        parser.error('--max-tokens must exceed --min-tokens (or zero)')
    try:
        extract(args)
        return 0
    except (OSError, ValueError, TokenizerLoadError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
