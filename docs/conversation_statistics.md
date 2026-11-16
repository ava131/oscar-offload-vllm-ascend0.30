# Real conversation statistics

From the repository root on the machine containing the model, run:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv
```

This uses the current Python environment's `transformers` package and the local
tokenizer at the `model` path in `configs/target.json` (currently
`/softwarePlatform/models_directory/Qwen3.8-27B`). It does not load model weights,
use an NPU, download files, start a server, or change serving configuration.
The actual Qwen tokenizer assets must exist; no character-count fallback is used.

This is a counting-only tool: requests longer than the tokenizer's model context
limit are valid analysis samples. It does not run those sequences through the
model. The repeated Hugging Face "Token indices sequence length is longer"
model-execution warning is disabled in each worker; other warnings remain enabled.
Tokenization explicitly disables truncation, and the original tokenizer limit is
preserved. The report shows that limit and counts of user texts, assistant outputs,
and prompts strictly exceeding it. An unspecified tokenizer limit is reported as
unknown, not as zero violations. In multi-turn mode, reconstructed history can
exceed the limit even when individual requests are short. Use `--no-multi-turn`
when you want only independent requests, not to hide long samples.

By default it uses **all logical CPUs available to the process** (respecting CPU
affinity). No additional flag is needed. Limit CPU and memory usage explicitly:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv --workers 16
```

`--workers 0` means automatic/all available CPUs; `--workers 1` runs serially.
The terminal header and `summary.json` record the worker count.

To disable multi-turn analysis and treat **every CSV request as its own conversation**:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv --no-multi-turn
```

This ignores `user_id` and `context_id`, never carries messages from other rows,
and still uses all available CPU workers. Each prompt uses only that row's
system/user messages with the model chat template; its assistant response is
counted separately. Every row has one turn, and gap, previous-output, and
prompt-growth metrics are unavailable (blank CSV cells, zero statistical samples).
Rows are exported in original CSV order; `global_request_rank` is blank because
cross-request ordering is disabled. This mode requires only the `history` column:
missing IDs or timestamps do not exclude a request. Supplied invalid timestamps
are reported but do not prevent token counting. Invalid message rows still count
as one conversation but have no token metrics. The report and JSON identify the
selected mode. Omitting the flag preserves the multi-turn behavior described below.

To analyze a random subset instead of the whole file:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv \
  --no-multi-turn --sample-rows 10000 --seed 42
```

`--sample-rows N` uniformly selects up to N data rows **without replacement**,
before message parsing and tokenization. N must be positive; if N exceeds the
file's row count, all rows are selected. With no flag, the whole file is analyzed.
`--seed` defaults to 42; the same file and seed reproduce the same selection
regardless of worker count. Change the seed for another sample. Source row
numbers are preserved in `turns.csv`.

Selection uses a reservoir of row numbers, not conversation text. It scans the
whole CSV once to select rows and reads it again to process only the chosen
rows, correctly handling multiline CSV fields. Keep the file unchanged during
the run. Sampling reduces parsing/tokenization work, but does not avoid reading
the full source file. Selected malformed rows remain in the sample and are
reported normally; they are not silently replaced with valid rows.

The report and JSON record source rows, selected rows, requested limit, and seed.
With multi-turn analysis enabled, **only selected requests** form reconstructed
histories, conversation turn counts, and request gaps. These are sampled-history
statistics, not full-dataset conversation statistics; unsampled prior turns and
intervening requests are excluded. `history_complete` describes the available
sample's parsed messages, not completeness relative to the unsampled file.
Use `--no-multi-turn` for independent per-request length sampling.

The CSV path is a required positional argument. Model and output overrides:

```bash
python3 -m tools.analyze_conversations \
  dataset/data_tbl_user_conversation_all_2026_0827_1415.csv \
  --model /softwarePlatform/models_directory/Qwen3.8-27B \
  --output-dir reports/conversation_stats/my_run \
  --color always
```

The output directory must not already exist. Without an override, a fresh
timestamped directory is created. Color is automatic for terminals; `NO_COLOR`
disables automatic color, `--color never` disables it explicitly, and
`--color always` forces it. Progress appears on stderr during reading and
tokenization. Errors propagate with a nonzero exit status and visible traceback;
partial output directories are not successful reports.

## Definitions

### Reading the combined results table

The columns are `Metric | Unit | Samples (N) | Sample basis | Mean | Median (P50)
| Min | Max (P100)`. **Samples (N)** is the number of non-missing observations used
for that particular metric. Its population is given by **Sample basis**; N is
never a token total. All other statistics use the row's **Unit**, repeated in each
percentile block. For example, `Current user input | tokens | 100 | requests |
42.5` means 100 requests have a mean user-text length of 42.5 tokens, not that
there are 100 tokens. Fractions in interpolated percentiles are intentional even
when the observations are integer token or request counts.

| Result row | Unit | Sample basis | Meaning |
| --- | --- | --- | --- |
| Current user input | tokens | requests | Current row's user text, excluding history and chat-template overhead. |
| Current assistant output | tokens | requests | Current row's recorded assistant response; missing responses excluded, explicitly empty responses measured as zero. |
| Reconstructed input prompt | tokens | requests | Available preceding dialogue plus current system/user messages and the chat template. Independent mode uses only the current row. |
| Previous assistant output | tokens | turn transitions | Recorded response from the immediately preceding request in the conversation. |
| Input prompt growth | tokens | turn transitions | Current reconstructed prompt length minus its predecessor; may be negative. |
| Time between requests | seconds | turn transitions | Difference between consecutive request creation timestamps; not response latency. |
| Intervening requests | requests | turn transitions | Other chronologically intervening requests; adjacent turns have a gap of zero requests. |
| Turns per conversation | turns/conversation | conversations | Request rows assigned to each conversation, including invalid message rows. Independent mode always gives one turn. |

`N/A` means unavailable, not zero. Every first turn lacks preceding-turn metrics;
missing responses and invalid prompts can further reduce sample counts. Each
metric independently excludes missing values: a transition may have an elapsed
time but no valid prompt-growth value. In independent mode, all transition metrics
are unavailable. When sampling is enabled, all dialogue reconstruction and gaps
refer only to selected rows, as stated in the report.

The coverage/quality table separately shows **Value** and **Unit** (`rows` or
`conversations`). For example, `Prompt rows above token limit = 12 rows` means
12 requests exceeded the stated limit in tokens. It does not mean a length of
12 tokens. Counters may overlap, so they must not be summed to calculate excluded
rows. The report explains every displayed counter below its metric glossary.

These definitions appear in both the terminal and `report.txt`. `summary.json`
adds `metric_definitions` (label, unit, sample_basis, description) and
`counter_definitions` (label, unit, description). Existing statistic keys and CSV
columns are unchanged: JSON `count` and CSV `*_count` mean observation counts;
JSON missing values remain `null`, and missing CSV cells remain blank. Only the
human-readable report uses `N/A`.

- A conversation is **all rows sharing `(user_id, context_id)`**, across all days.
  There is no inactivity cutoff. The CSV's placeholder `session_id` is ignored.
- A turn is one CSV request row. Sort by `create_date`, then original row order.
  Request gaps count **all intervening dataset requests**, including other
  contexts and rows with invalid message content. For example, A, B, C, A gives
  A a request gap of 2. Adjacent A, A gives 0. The time gap is start-to-start
  elapsed seconds, not response latency or user think time; `update_date` is unused.
- `user_tokens` counts the newly added user text; `output_tokens` counts the
  recorded assistant text. Both use `encode(add_special_tokens=False)`.
  A missing response is unavailable; an explicitly empty response has zero tokens.
- `prompt_tokens` is the complete **reconstructed available history** followed by
  the current user input, rendered with the model's default chat template and
  `add_generation_prompt=True`. No extra system message is invented. Tokenization
  is exact for this reconstruction and is never truncated to model context limits.
  The actual original service may have applied different context selection,
  system instructions, thinking options, or compression. This is not a measured
  original service prompt length. Recorded output text may omit generated special
  tokens or reasoning, so its length is not claimed to be the original generation
  token usage either.
- `previous_output_tokens` measures the preceding turn's recorded response;
  `prompt_growth_tokens` is the signed difference between consecutive reconstructed
  prompt lengths. It includes template effects and need not equal the sum of
  independently tokenized messages. No growth is reported across an invalid turn.
- First-turn gaps are missing. Each metric reports its own sample count. Mean,
  median, minimum, maximum/P100, and P10–P90 use linear interpolation at index
  `(n - 1) * percentile / 100`; fractional percentile lengths are intentional.

## Data quality and output

The parser accepts ordinary JSON and this export's escaped newline/tab formatting
outside JSON strings without altering message content. It requires one user
message, optional preceding system messages, and at most one following assistant
message per row. Other structures are reported as invalid rather than flattened
or silently substituted with `abstract_qa`, summaries, or rewritten questions.

Malformed message rows still contribute to conversation turn counts and traffic
gaps. They do not contribute token lengths. Later reconstructed prompts are marked
`history_complete=0`; missing responses also make subsequent history incomplete.
Rows without valid timestamps or grouping keys appear in `turns.csv` with errors
but cannot be assigned a conversation. Timestamp ties use original row order and
are counted explicitly. Naive timestamps are interpreted on the same local clock;
timezone-aware values normalize to UTC. Do not mix clock conventions in one file.

Output files contain metrics rather than conversation text or user identifiers:

| File | Contents |
| --- | --- |
| `report.txt` | Plain-text version of colored terminal summary |
| `summary.json` | Exact distributions, coverage, assumptions, tokenizer template, and worker settings (schema 2) |
| `turns.csv` | Original row number, anonymous conversation number, turn position, gaps and lengths |
| `conversations.csv` | Turn count, valid message count, duration per conversation |
| `by_turn.csv` | Counts and means by turn position across conversations |

Sorting and staging use temporary SQLite files under the output directory,
removed on normal completion or handled exceptions. Reserve several GB of free
disk for this 1.28 GB dataset and the CSV reports. OS termination can leave a
`.conversation-staging-*` directory containing source message text; remove it
when the process is no longer running. Each worker holds its own tokenizer and
one conversation prefix at a time; memory usage grows with the worker count.
Use `--workers N` to lower it when sharing a machine or if RAM is limited.
Percentiles use disk-sorted frequency counts.

## Parallel processing

- CSV JSON parsing runs in bounded process batches. The parent reads CSV records
  safely, including embedded newlines, and assigns stable original row numbers.
- With `--no-multi-turn`, tokenization runs in independent batches of 256 request
  rows, without history replay, cross-request sorting, or group indexes.
- Tokenization jobs split long conversations into ranges of 64 turns, with longer
  conversations and later ranges scheduled first. Different ranges of the same
  conversation can run simultaneously. Each worker reconstructs preceding messages
  without tokenizing them, then fully renders and tokenizes its assigned prompts.
  It never substitutes summed message counts for full-template token counts.
- Small conversations are batched to reduce dispatch overhead. At most twice the
  worker count of jobs are pending. Workers read staged requests directly from
  disk and return only scalar token counts; full prompts are not sent between
  processes. The parent batches database writes and exports results in stable
  conversation/turn order, independent of worker completion order.
- Independent distributions also run in parallel. CSV input, global ordering,
  database writes, and final CSV exports remain coordinated by one parent; CPU
  utilization therefore varies by phase and available work.
- Processes use `spawn`. Rust tokenizer/Rayon and BLAS/OpenMP pools are limited
  to one thread per worker, preventing workers from each creating a full-machine
  thread pool. No model weights or device runtime are needed by the analyzer.

Full histories are still tokenized at each requested turn to preserve exact
template behavior. The longest observed group has 10,045 rows; splitting its
ranges allows multiple CPUs to contribute. Parallel work reports progress and
periodic in-flight heartbeats. The script has no silent sampling, time cutoff,
or approximate token-count mode. Worker failures abort with a nonzero exit;
no successful summary is written for an incomplete run. Real-machine Qwen
speedup has not been measured.

Local validation:

```bash
python3 -m pytest -q tests/test_analyze_conversations.py
```

Tests compare one-worker and spawned multi-worker results, including byte-identical
CSV exports and full-reference token counts across 64-turn range boundaries.
They cover malformed/missing turns, CPU affinity, worker failures, accounting,
sorting, and quantiles. A locally generated Hugging Face tokenizer exercises
the CLI and chat-template integration when its optional dependencies initialize.
Actual Qwen counts require running on the model machine.

A local parser-only scan of the supplied CSV found 1,286,470 rows: 1,264,554
supported histories (504,283 with a response and 760,271 without), 9,363 JSON
parse failures, and 12,553 rows that do not contain exactly one user request and
at most one response. These are parser coverage figures, not Qwen token results.
