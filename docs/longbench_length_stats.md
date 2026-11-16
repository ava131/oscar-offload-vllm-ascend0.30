# Offline LongBench v2 length statistics

Run with Python 3; no additional packages, AISBench execution, model, or NPU are required:

```bash
python3 tools/longbench_length_stats.py /path/to/results.json
python3 tools/longbench_length_stats.py /path/to/results.json --csv length_accuracy.csv
```

The colored terminal table shows samples, correct answers, and accuracy for
4096-token intervals: `[0, 4096)`, `[4096, 8192)`, etc. Green `BEST` rows share
the highest observed accuracy; cyan highlights the overall result. Empty bins
show `N/A`. Compare sample counts before interpreting the winner: question
difficulty and small samples can explain differences. This is descriptive
accuracy, not evidence that length causes accuracy changes.

Use `--bin-size 8192` to change interval width. Colors are disabled when output
is redirected, when `NO_COLOR` is set, or with `--no-color`. CSV is uncolored;
an existing output file is never overwritten.

## Saved result formats

The positional argument accepts JSON, JSONL/NDJSON, or a directory containing a
single candidate file. For a directory with multiple files the tool lists
candidates; choose a per-sample file explicitly. Runs and variants are never
automatically pooled. JSONL is streamed; regular JSON is loaded into memory.

JSON supports lists, sample-ID-keyed objects, and a single container named
`details`, `results`, `data`, `records`, `samples`, or `predictions`. Use
`--records-field evaluation.details` for another nested container.

Inspect large results locally without printing prompts or answers:

```bash
python3 tools/longbench_length_stats.py /path/to/results.json --inspect
```

Inspection prints field paths and types for up to three records. Recognized
numeric length fields include `prompt_tokens`, `input_tokens`,
`input_token_count`, `prompt_token_count`, `input_token_len`,
`input_tokens_len`, and `prompt_length`, also nested under objects such as
`usage`. Correctness fields include `correct`, `is_correct`, `correctness`,
and `is_correct_answer`; values must be booleans or numeric 0/1.
Ambiguous fields require explicit selection:

```bash
python3 tools/longbench_length_stats.py /path/to/results.json \
  --length-field usage.prompt_tokens --correct-field score
```

Select a saved numeric dataset context length explicitly if prompt token
counts were not saved (`--length-field context_length`). The printed length
basis names the field used. Context lengths, character counts, and LongBench
`short`/`medium`/`long` labels must not be described as actual model prompt
tokens. The tool cannot verify the units of a custom field.

If correctness was not saved but extracted choices were, compare them offline:

```bash
python3 tools/longbench_length_stats.py /path/to/results.json \
  --length-field usage.prompt_tokens \
  --prediction-field extracted_answer --reference-field answer
```

Choices must be A/B/C/D (case and surrounding whitespace are ignored); an
empty prediction counts as incorrect. Generated prose is rejected rather
than scored using a guessed evaluator rule.

By default, missing or invalid per-sample data fails the report. The error
lists reasons and counts. `--skip-invalid` explicitly enables a partial
report with the skipped counts displayed; malformed JSON still fails.

Aggregate `accuracy`/`accuracy_short` summaries and console logs do not
contain enough information to reconstruct new length bins. If correctness
and lengths are in separate files, first join the per-sample data by verified
sample IDs into one JSON/JSONL file. This tool does not infer positional
matches, tokenize prompts, or rerun inference. Compatibility with a particular
AISBench export must be checked with `--inspect`; no full per-sample export
was available in this repository for validation.
