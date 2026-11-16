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
| `summary.json` | Exact distributions, coverage, assumptions, and tokenizer template |
| `turns.csv` | Original row number, anonymous conversation number, turn position, gaps and lengths |
| `conversations.csv` | Turn count, valid message count, duration per conversation |
| `by_turn.csv` | Counts and means by turn position across conversations |

Sorting and staging use temporary SQLite files under the output directory,
removed on normal completion or handled exceptions. Reserve several GB of free
disk for this 1.28 GB dataset and the CSV reports. OS termination can leave a
`.conversation-staging-*` directory containing source message text; remove it
when the process is no longer running. Only one conversation's text is held in
Python memory at once. Percentiles use disk-sorted frequency counts.

Full histories are rendered and tokenized at each turn to preserve exact template
behavior. This can be expensive for users with thousands of turns; progress
updates occur between requests, so a particularly long single request can delay
an update. The longest observed group has 10,045 rows. The script has no silent
sampling, time cutoff, or approximate token-count mode.

Local validation:

```bash
python3 -m pytest -q tests/test_analyze_conversations.py
```

Tests use a deterministic fixture tokenizer to validate accounting, parsing,
sorting, and quantiles, plus a locally generated Hugging Face tokenizer to exercise
the CLI and chat-template integration when `transformers` is installed. Actual
Qwen counts require running on the model machine.

A local parser-only scan of the supplied CSV found 1,286,470 rows: 1,264,554
supported histories (504,283 with a response and 760,271 without), 9,363 JSON
parse failures, and 12,553 rows that do not contain exactly one user request and
at most one response. These are parser coverage figures, not Qwen token results.
