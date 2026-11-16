# Offline LongBench v2 length statistics

Run with Python 3; no additional packages, AISBench execution, model, or NPU are required:

```bash
python3 tools/longbench_length_stats.py /path/to/ais_bench.log
python3 tools/longbench_length_stats.py /path/to/ais_bench.log --csv length_accuracy.csv
```

The colored terminal table shows samples, correct answers, and accuracy for
4096-token intervals: `[0, 4096)`, `[4096, 8192)`, etc. Green `BEST` rows share
the highest observed mean accuracy; cyan highlights the overall result. Empty bins
show `N/A`. Compare sample counts before interpreting the winner: question
difficulty and small samples can explain differences. This is descriptive
accuracy, not evidence that length causes accuracy changes.

Use `--bin-size 8192` to change interval width. Colors are disabled when output
is redirected, when `NO_COLOR` is set, or with `--no-color`. CSV is uncolored;
an existing output file is never overwritten.

## Multiple runs in an AISBench log

The script reads `Current exp folder:` and `write summary to` lines to locate
each run. It searches those experiment directories for saved per-sample JSONs,
ignoring summary/config directories and files without usable length/score data.
Repeated references to the same experiment directory count only once.

Relative paths are resolved from the current directory or the log's directory;
absolute summary paths are also used. If outputs were moved or the log lives
elsewhere, specify the benchmark root (the directory containing `outputs/`):

```bash
python3 tools/longbench_length_stats.py /path/to/ais_bench.log \
  --bench-root /workspace/benchmark-3.1-20260119-master
```

For each interval, accuracy is computed separately per run, then averaged with
equal weight across runs that have samples in that interval. For example,
1/1 correct in run 1 and 0/3 in run 2 yields **50% mean accuracy**, not 25%.
`Runs` shows contributing/total runs; empty run/bin pairs are excluded, not
treated as zero. Samples and correct counts are totals including repeated
questions. Overall accuracy is likewise the mean of run-level overall scores.
CSV `accuracy_percent` holds this mean, with `contributing_runs` and `total_runs`.
All runs are included, without selecting the best runs or top three.

Missing directories, runs with no JSON files, and runs with no usable results
are skipped by default. Invalid sample records, explicit request errors
(`error` or `success=false`), and malformed JSONL lines are also skipped.
Subsequent runs and JSONL records are still processed. A malformed regular
JSON file is rejected as a whole because its record boundaries are unavailable.

The terminal marks incomplete results `PARTIAL REPORT` and prints an
**Error / skip summary at the end**: runs used/skipped, invalid records in
selected results by reason, rejected candidate files, invalid records counted
in rejected files, and each skipped run/file's path and reason. Record counts
inside missing or unreadable files are unknown; they are never invented.
Rejected candidate files can include unrelated JSON discovered during scanning;
their record counts are reported separately from the selected benchmark results.

Means use only valid records and usable runs; the table's run denominator is
the number of usable runs, and the footer shows how many were excluded.
If no usable samples remain, the tool prints `accuracy is N/A` and the error
summary, exits with status 2, and does not create an accuracy CSV.
Otherwise, it exits with status 0, including for a partial report.
Use `--strict` to restore fail-on-error behavior. `--skip-invalid` remains
accepted for compatibility but is now the default.

If multiple models/datasets yield usable files in one run, select one with a
relative glob; they are never silently pooled:

```bash
python3 tools/longbench_length_stats.py /path/to/ais_bench.log \
  --result-glob 'results/vllm-api-stream-chat/LongBenchv2.json'
```

Use `--inspect` with the log to print discovered files and their record schemas.
The full saved outputs must remain accessible; the console log alone cannot
recover per-sample lengths and correctness.

## Saved result formats

Direct input still accepts JSON, JSONL/NDJSON, or a directory containing a
single candidate file. For a directory with multiple files the tool lists
candidates; choose a per-sample file explicitly. JSONL is streamed; regular
JSON is loaded into memory. Log input discovers runs as described above.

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
`is_correct_answer`, and `score`; values must be booleans or numeric 0/1.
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

Missing or invalid per-sample data is excluded and counted in the final error
summary. Use `--strict` if partial statistics are not wanted.

Aggregate `accuracy`/`accuracy_short` summaries and console logs do not
contain enough information to reconstruct new length bins. If correctness
and lengths are in separate files, first join the per-sample data by verified
sample IDs into one JSON/JSONL file. This tool does not infer positional
matches, tokenize prompts, or rerun inference. Compatibility with a particular
AISBench export must be checked with `--inspect`; no full per-sample export
was available in this repository for validation.
