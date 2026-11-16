# Offline LongBench v2 length statistics

Run with Python 3. Saved token counts need only the standard library. Older
exports without token counts additionally need Transformers and the local
model tokenizer; model weights, inference, and an NPU are never used:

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

## No-answer rate and failed-reply output lengths

The same command now prints a second table over the **same prompt-length bins**:

- **No answer:** saved replies for which the scoring extractor produces no
  A/B/C/D choice after the configured reasoning postprocessor. Empty replies
  count as no answer. A wrong extracted choice is an answer and is not included.
- **Mean rate:** compute `no-answer / classified replies` within each run/bin,
  then average those rates with equal weight across contributing runs. A run
  with classified replies but no failures contributes 0%. A bin with no
  classified replies has rate `N/A`.
- **Avg out tok:** sum output tokens over no-answer replies with known lengths,
  divided by their count, pooled across runs. This is the mean length of those
  replies, not a mean of per-run means. No failures or no known lengths gives
  `N/A`; a known empty reply contributes zero tokens.
- **Classified** and **Tok coverage:** classified/all included samples and
  known-length/all no-answer replies. Correctness-only records cannot establish
  whether a reply contained an answer, so their answer status is unknown.

Failure classification follows the AISBench extractor (including its fallback
patterns); it is not a semantic refusal/truncation detector. For example, a
letter extracted from an unfinished reasoning reply can count as an answer if
AISBench's rules do so. Request errors, invalid records, and missing files remain
in the skip summary and are not silently treated as saved no-answer replies.

Output length prefers saved `output_tokens`/`completion_tokens` (or
`output_token_count`/`completion_token_count`). Without these, it tokenizes the
**full raw reply, including reasoning**, with the same local tokenizer, using
no chat template, added special tokens, or truncation. Reconstructed lengths
cannot recover generated tokens omitted from saved text, such as stripped EOS.
The report prints the saved/reconstructed length sources. Missing output lengths
are excluded only from the length mean; accuracy and no-answer counts remain
unchanged, with reasons listed in the final error summary.

Optional `--output-length-field usage.my_count` and `--reply-field raw_reply`
handle custom saved schemas. CSV includes `answer_classified_samples`,
`no_answer_count`, `no_answer_rate_percent`, `no_answer_rate_runs`,
`failed_output_tokens_mean`, `failed_output_length_count`, and
`failed_output_tokens_total` alongside the existing accuracy fields.

## Multithreading

Runs are processed concurrently: discovery, file reads, answer scoring, and
offline CPU tokenization all happen inside worker threads. By default, the
script uses up to eight available CPUs, capped by the number of runs. Set the
limit explicitly when desired:

```bash
python ../new_oscar_ascend/tools/longbench_length_stats.py \
  oscar_pc_fulllongbenchv2_bench_20261113.log --workers 8
```

`--workers 1` selects serial execution; the accepted range is 1–32. Each worker
has its own tokenizer instance and counters. Tables, CSVs, and diagnostics are
merged in log order, so parallel execution preserves serial results. JSONL
remains streamed per worker; regular JSON files and tokenizer instances consume
memory per active worker, so reduce the limit if memory is constrained. A single
run/file and `--inspect` remain sequential. Speedup depends on I/O and tokenizer
work; Python-only scoring remains subject to the GIL. No benchmark speedup is
claimed from this offline implementation.

Tokenizer class import and construction are serialized to avoid races in
Transformers' lazy initialization; encoding remains parallel. A tokenizer-load
failure rejects the entire affected result file instead of silently losing its
first sample and retrying on later samples.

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
  --result-glob 'predictions/vllm-api-stream-chat/LongBenchv2.jsonl'
```

Use `--inspect` with the log to print discovered files and their record schemas.
The full saved outputs must remain accessible; the console log alone cannot
recover per-sample lengths and correctness.

## Native AISBench prediction exports

AISBench's January 2026 accuracy exporter writes `prediction`, `gold`,
`origin_prompt`, `success`, and `uuid` (plus the writer's sample `id`). It does
not write a `correct` flag or input token count. Its LongBenchv2 evaluator
normally writes only aggregate scores to `results/.../LongBenchv2.json`.
These are valid benchmark files, not corrupt data. The previous script lacked
this adapter, and incorrectly described them as having no usable samples.

For `LongBenchv2*.json[l]`, the script now scores saved `prediction` against
`gold` using AISBench's `first_option_postprocess(options='ABCD')`. It preserves
the upstream pattern order and cushion fallback, rather than treating the last
letter as the answer. Empty or unextractable predictions count as incorrect.
The standard vllm-api-stream-chat model postprocessor removes completed thinking
sections first. Plain archived `models`/`datasets` assignments are read with AST
inspection without executing configurations: supported saved model settings
override that default, and unknown postprocessors are rejected explicitly.
If no readable saved config exists, the standard-config assumption is printed.

Existing numeric token counts take precedence. When tokenization is needed,
the tokenizer path is selected in this order: explicit `--tokenizer`, matching
archived AISBench model config, then this repository's `configs/target.json`
`model` field. The target file is located relative to the script, independent
of your working directory; relative model paths resolve from the repository
root. The report prints the selected path and its source. Invalid or missing
paths produce an actionable error without downloading anything.

With `target.json` pointing to the original model, no extra argument is needed:

```bash
python ../new_oscar_ascend/tools/longbench_length_stats.py \
  oscar_pc_fulllongbenchv2_bench_20261113.log
```

To override the tokenizer (for example, when analyzing a different model):

```bash
python ../new_oscar_ascend/tools/longbench_length_stats.py \
  oscar_pc_fulllongbenchv2_bench_20261113.log \
  --tokenizer /path/to/the/model-used-in-this-run
```

Tokenization runs on CPU with `local_files_only=True` and no remote-code loading.
The saved text messages are converted from HUMAN/BOT roles to user/assistant,
then passed through the tokenizer's default chat template with a generation
prompt. Such counts are labeled **reconstructed**, not server-measured: use the
same tokenizer/template as the original service; server-specific template
overrides cannot be recovered from these prediction files. No approximate
character-to-token ratio is used. Unsupported multimodal prompts are reported.

The script explicitly requests token IDs with `return_dict=False`, no tensors,
no truncation, and no padding. It also validates/normalizes mapping and
single-sequence batched outputs by counting `input_ids`. This fixes the previous
`len(apply_chat_template(...))` bug: newer Transformers versions return a
`BatchEncoding` mapping by default, whose length counts fields (often 2), not
tokens. That could incorrectly put every prompt into the first 4K bin while
answer accuracy still matched. Each run now prints its measured minimum and
maximum prompt length and number of nonempty bins to make length issues visible.
Old length-bin reports from the affected version must be regenerated from the
saved files; no benchmark inference needs rerunning.

For discovered predictions, a matching aggregate result is used to display
saved versus replayed overall accuracy (`MATCH` or a highlighted `MISMATCH`).
A mismatch means scoring has not been verified against the original run; check
custom postprocessing or excluded requests before interpreting the intervals.
Aggregate-only result JSONs are informational and no longer counted as rejected
sample files. Error statistics remain at the end.

Implementation references (AISBench `v3.1-20260119-master`, Apache-2.0):

- [Prediction exporter](https://github.com/AISBench/benchmark/blob/v3.1-20260119-master/ais_bench/benchmark/openicl/icl_inferencer/output_handler/gen_inferencer_output_handler.py)
- [Answer extraction](https://github.com/AISBench/benchmark/blob/v3.1-20260119-master/ais_bench/benchmark/utils/postprocess/text_postprocessors.py)
- [Reasoning postprocessor](https://github.com/AISBench/benchmark/blob/v3.1-20260119-master/ais_bench/benchmark/utils/postprocess/model_postprocessors.py)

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
empty prediction counts as incorrect. These explicit field options expect
already extracted choices; native LongBenchv2 prediction exports use the
AISBench adapter described above.

Missing or invalid per-sample data is excluded and counted in the final error
summary. Use `--strict` if partial statistics are not wanted.

Aggregate `accuracy`/`accuracy_short` summaries and console logs do not
contain enough information to reconstruct new length bins. If correctness
and lengths are in separate files, first join the per-sample data by verified
sample IDs into one JSON/JSONL file. This tool does not infer positional
matches or rerun inference. Tests cover fixtures based on the upstream exporter
and evaluator. The user's complete saved outputs were not available locally.
