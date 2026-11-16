"""Offline conversation statistics; tokenizer only, never loads model weights.

Archive #77/#100: keep this entry point independent of production/device imports.
Use local tokenizer assets; no runtime downloads.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing
import csv
import datetime as dt
import json
import math
import multiprocessing
import os
import random
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
METRICS = {
    "user_tokens": "User text (tokens)",
    "output_tokens": "Assistant text (tokens)",
    "prompt_tokens": "Reconstructed prompt (tokens)",
    "previous_output_tokens": "Previous response (tokens)",
    "prompt_growth_tokens": "Prompt change (tokens)",
    "gap_seconds": "Request gap (seconds)",
    "gap_requests": "Intervening requests (count)",
}
METRIC_DEFINITIONS = {
    "user_tokens": ("Current user input", "tokens", "requests",
                    "Current row's user-message text; excludes history and chat-template overhead."),
    "output_tokens": ("Current assistant output", "tokens", "requests",
                      "Current row's recorded assistant response; missing responses are excluded, empty responses are zero tokens."),
    "prompt_tokens": ("Reconstructed input prompt", "tokens", "requests",
                      "Available preceding dialogue plus current system/user messages and the model chat template; not measured original service input."),
    "previous_output_tokens": ("Previous assistant output", "tokens", "turn transitions",
                               "Recorded assistant response from the immediately preceding request in the same conversation."),
    "prompt_growth_tokens": ("Input prompt growth", "tokens", "turn transitions",
                             "Current reconstructed prompt length minus the preceding prompt length; signed and possibly negative."),
    "gap_seconds": ("Time between requests", "seconds", "turn transitions",
                    "Difference between consecutive request creation timestamps; not response latency or user think time."),
    "gap_requests": ("Intervening requests", "requests", "turn transitions",
                     "Other requests between consecutive turns in chronological order; adjacent turns have a gap of zero requests."),
    "turns": ("Turns per conversation", "turns/conversation", "conversations",
              "Request rows assigned to each conversation, including rows with invalid messages; ungroupable rows are excluded."),
}
COUNTER_DEFINITIONS = {
    "source_rows": ("Source CSV rows", "rows", "All data rows in the source file, excluding the header."),
    "rows": ("Selected input rows", "rows", "Rows selected for analysis, before validation; all rows when sampling is off."),
    "tokenized_requests": ("Rows successfully tokenized", "rows", "Requests with measured input and reconstructed-prompt lengths; response may be missing."),
    "conversations": ("Conversations", "conversations", "Distinct assigned conversation groups, including groups with no valid message rows."),
    "multi_turn_conversations": ("Multi-turn conversations", "conversations", "Conversation groups containing more than one request row."),
    "invalid_timestamp": ("Rows with invalid timestamps", "rows", "Invalid creation timestamps; multi-turn mode excludes these rows from grouping."),
    "missing_group_key": ("Rows missing grouping IDs", "rows", "Missing user_id or context_id; checked only in multi-turn mode."),
    "invalid_history": ("Rows with invalid history", "rows", "Malformed JSON or unsupported message structure in the history column."),
    "extra_csv_fields": ("Rows with extra CSV fields", "rows", "CSV records containing more fields than the header; excluded from token counting."),
    "ungroupable_rows": ("Rows without a conversation", "rows", "Rows lacking valid timestamps or grouping IDs in multi-turn mode."),
    "excluded_message_rows": ("Assigned rows excluded from tokens", "rows", "Rows assigned a conversation but rejected for token counting; ungroupable rows are counted separately."),
    "missing_responses": ("Rows missing assistant responses", "rows", "Tokenized requests without a recorded response; not zero-token responses."),
    "prompts_with_incomplete_history": ("Rows with incomplete prior history", "rows", "Tokenized requests preceded by invalid messages or missing responses within the analyzed history."),
    "timestamp_ties_extra_rows": ("Extra rows at tied timestamps", "rows", "Beyond the first row at each shared timestamp; ties are ordered by original CSV row number."),
    "user_rows_exceeding_tokenizer_limit": ("User-input rows above token limit", "rows", "Rows whose user-text token length strictly exceeds the tokenizer limit; this value counts rows, not tokens."),
    "output_rows_exceeding_tokenizer_limit": ("Output rows above token limit", "rows", "Rows whose recorded response token length strictly exceeds the tokenizer limit; counts rows, not tokens."),
    "prompt_rows_exceeding_tokenizer_limit": ("Prompt rows above token limit", "rows", "Rows whose reconstructed prompt token length strictly exceeds the tokenizer limit; counts rows, not tokens."),
}


def metric_definitions(multi_turn, sampled):
    definitions = {key: dict(zip(("label", "unit", "sample_basis", "description"), values))
                   for key, values in METRIC_DEFINITIONS.items()}
    if not multi_turn:
        definitions["prompt_tokens"]["description"] = (
            "Current row's system/user messages plus the model chat template; no messages from other requests.")
        definitions["turns"]["description"] = "One request row per conversation, including invalid message rows; always one turn."
        for key in ("previous_output_tokens", "prompt_growth_tokens", "gap_seconds", "gap_requests"):
            definitions[key]["description"] += " Unavailable when multi-turn analysis is disabled."
    if sampled:
        for key in ("prompt_tokens", "previous_output_tokens", "prompt_growth_tokens", "gap_seconds", "gap_requests", "turns"):
            definitions[key]["description"] += " Based on selected rows only."
    return definitions


def text_table(headers, rows, numeric_columns=()):
    rows = [[str(value) for value in row] for row in rows]
    widths = [max([len(header), *(len(row[i]) for row in rows)]) for i, header in enumerate(headers)]
    def line(row):
        return " | ".join(value.rjust(widths[i]) if i in numeric_columns else value.ljust(widths[i])
                          for i, value in enumerate(row))
    return [line(headers), "-+-".join("-" * width for width in widths), *(line(row) for row in rows)]


TURN_CHUNK_SIZE = 64
_WORKER_TOKENIZER = None
_READERS = {}


def available_cpus():
    """Honor process CPU affinity rather than the host-wide CPU count."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, getattr(os, "process_cpu_count", os.cpu_count)() or 1)


def configure_tokenizer_threads():
    # One CPU-heavy task per process; do not multiply this by Rayon/BLAS pools.
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def initialize_worker(tokenizer):
    global _WORKER_TOKENIZER
    configure_tokenizer_threads()
    # These IDs are counted, never passed to a model. Silence only HF's
    # model-execution length warning, independently in every spawned worker.
    warnings = getattr(tokenizer, "deprecation_warnings", None)
    if isinstance(warnings, dict):
        warnings["sequence-length-is-longer-than-the-specified-maximum"] = True
    _WORKER_TOKENIZER = tokenizer


def reader_connection(path):
    if path not in _READERS:
        db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-4096")
        _READERS[path] = db
    return _READERS[path]


def close_reader(path):
    db = _READERS.pop(path, None)
    if db is not None:
        db.close()


def completed_tasks(pool, function, tasks, workers, progress, label):
    """Completion-order results with bounded submission, not eager Executor.map."""
    if pool is None:
        for task in tasks:
            yield function(task)
        return
    source, pending = iter(tasks), set()
    def refill():
        while len(pending) < 2 * workers:
            try:
                task = next(source)
            except StopIteration:
                break
            pending.add(pool.submit(function, task))
    refill()
    try:
        while pending:
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            if not done:
                progress(f"{label}: {len(pending):,} tasks in flight")
            for future in done:
                pending.remove(future)
                yield future.result()  # Preserve worker exceptions; never publish success.
            refill()
    finally:
        for future in pending:
            future.cancel()


def parse_history(value: str) -> list[dict]:
    """Repair escaped export whitespace outside strings, never unescape content."""
    try:
        result = json.loads(value)
    except ValueError:
        out, inside, escaped, i = [], False, False, 0
        while i < len(value):
            char = value[i]
            if not inside and char == "\\" and i + 1 < len(value) and value[i + 1] in "nrt":
                out.append(" ")
                i += 2
                continue
            out.append(char)
            if char == '"' and not escaped:
                inside = not inside
            escaped = inside and char == "\\" and not escaped
            i += 1
        result = json.loads("".join(out))
    if not isinstance(result, list) or not result:
        raise ValueError("history must be a nonempty message list")
    for msg in result:
        if (not isinstance(msg, dict) or msg.get("role") not in {"system", "user", "assistant"}
                or not isinstance(msg.get("content"), str)):
            raise ValueError("unsupported message structure")
    # This export is one request per row. Do not silently count history snapshots twice.
    roles = [m["role"] for m in result]
    if roles.count("user") != 1 or roles.count("assistant") > 1:
        raise ValueError("expected one user request and at most one response per row")
    user_index = roles.index("user")
    if any(r != "system" for r in roles[:user_index]) or roles[user_index + 1:] not in ([], ["assistant"]):
        raise ValueError("unsupported message ordering")
    return result


def timestamp(value: str) -> str:
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return parsed.isoformat(timespec="microseconds")


class Progress:
    def __init__(self):
        self.last = 0.0

    def __call__(self, message, force=False):
        now = time.monotonic()
        if force or now - self.last >= 10:
            print(message, file=sys.stderr, flush=True)
            self.last = now


def message_error(error, multi_turn):
    # Independent requests can be tokenized even without usable timing metadata.
    return bool(error) if multi_turn else any(e not in ("", "invalid_timestamp") for e in error.split(";"))


def parse_batch(task):
    batch, multi_turn = task
    records, counts = [], collections.Counter()
    for n, user, context, date, history, extra in batch:
        counts["rows"] += 1
        stamp, messages, errors = None, None, []
        if date or multi_turn:
            try:
                stamp = timestamp(date or "")
            except ValueError:
                errors.append("invalid_timestamp")
        if multi_turn and (not user or not context):
            errors.append("missing_group_key")
        try:
            messages = json.dumps(parse_history(history or ""), ensure_ascii=False)
        except (ValueError, TypeError):
            errors.append("invalid_history")
        if extra:
            errors.append("extra_csv_fields")
        counts.update(errors)
        records.append((n, user, context, stamp, messages, ";".join(errors)))
    return records, counts


def sample_row_numbers(reader, count, seed, progress):
    """Uniform reservoir sampling of row numbers, never retaining message text."""
    rng, selected, total = random.Random(seed), [], 0
    for total, _ in enumerate(reader, 1):
        if total <= count:
            selected.append(total)
        else:
            slot = rng.randrange(total)
            if slot < count:
                selected[slot] = total
        if total % 10000 == 0:
            progress(f"Selecting random sample: scanned {total:,} CSV rows")
    progress(f"Selected {len(selected):,} of {total:,} rows (seed={seed})", True)
    return set(selected), total


def csv_batches(reader, multi_turn=True, selected=None, progress=None):
    batch, size = [], 0
    for n, row in enumerate(reader, 1):
        if selected is not None:
            if progress is not None and n % 10000 == 0:
                progress(f"Reading sampled rows: scanned {n:,} CSV rows")
            if n not in selected:
                continue
        batch.append((n, row.get("user_id"), row.get("context_id"), row.get("create_date"),
                      row.get("history"), None in row))
        size += len(row.get("history") or "")
        if len(batch) >= 256 or size >= 1024 * 1024:
            yield batch, multi_turn
            batch, size = [], 0
    if batch:
        yield batch, multi_turn


def stage(db, path, progress, pool=None, workers=1, multi_turn=True, sample_rows=None, seed=42):
    db.execute("CREATE TABLE requests (row_no INTEGER PRIMARY KEY, user_id TEXT, context_id TEXT, stamp TEXT, messages TEXT, error TEXT, rank INTEGER)")
    counts = collections.Counter(rows=0)
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"user_id", "context_id", "create_date", "history"} if multi_turn else {"history"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV missing columns: {sorted(required - set(reader.fieldnames or []))}")
        selected, source_rows = None, None
        if sample_rows is not None:
            selected, source_rows = sample_row_numbers(reader, sample_rows, seed, progress)
            source.seek(0)
            reader = csv.DictReader(source)
        uncommitted = 0
        for records, batch_counts in completed_tasks(pool, parse_batch, csv_batches(reader, multi_turn, selected, progress),
                                                     workers, progress, "Parsing CSV"):
            counts.update(batch_counts)
            db.executemany("INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, NULL)", records)
            uncommitted += len(records)
            if uncommitted >= 10000:
                db.commit()
                uncommitted = 0
            progress(f"Reading/parsing CSV: {counts['rows']:,} requests")
        counts["source_rows"] = counts["rows"] if source_rows is None else source_rows
    db.commit()
    if not multi_turn:
        return counts  # No cross-request ordering, ranks, or group index needed.
    progress("Sorting requests on disk…", True)
    db.execute("CREATE INDEX request_time ON requests(stamp, row_no)")
    db.execute("CREATE TABLE ranks AS SELECT row_no, ROW_NUMBER() OVER (ORDER BY stamp, row_no) AS rank FROM requests WHERE stamp IS NOT NULL")
    db.execute("CREATE UNIQUE INDEX rank_row ON ranks(row_no)")
    db.execute("UPDATE requests SET rank=(SELECT rank FROM ranks WHERE ranks.row_no=requests.row_no)")
    db.execute("DROP TABLE ranks")
    db.execute("CREATE INDEX request_group ON requests(user_id, context_id, stamp, row_no)")
    counts["timestamp_ties_extra_rows"] = db.execute(
        "SELECT COALESCE(SUM(n-1),0) FROM (SELECT COUNT(*) n FROM requests WHERE stamp IS NOT NULL GROUP BY stamp HAVING COUNT(*)>1)"
    ).fetchone()[0]
    db.commit()
    return counts


def token_tasks(db, path, multi_turn=True):
    if not multi_turn:
        first, size, last = None, 0, None
        # Batch actual selected rows; sparse original row numbers must not create
        # thousands of empty jobs when sampling a large source file.
        for (row_no,) in db.execute("SELECT row_no FROM requests ORDER BY row_no"):
            first = row_no if first is None else first
            last, size = row_no, size + 1
            if size == 256:
                yield path, [(None, None, first, last + 1)], False
                first, size = None, 0
        if size:
            yield path, [(None, None, first, last + 1)], False
        return
    # Start expensive ranges first to avoid one large conversation at the tail.
    query = """SELECT user_id,context_id,COUNT(*) AS n FROM requests
               WHERE stamp IS NOT NULL AND COALESCE(user_id,'')<>'' AND COALESCE(context_id,'')<>''
               GROUP BY user_id,context_id ORDER BY n DESC,user_id,context_id"""
    batch = []
    for user, context, turns in db.execute(query):
        for first in reversed(range(0, turns, TURN_CHUNK_SIZE)):
            batch.append((user, context, first, min(first + TURN_CHUNK_SIZE, turns)))
            # Amortize IPC for short conversations, while dispatching long ranges individually.
            if turns > TURN_CHUNK_SIZE or len(batch) >= 16:
                yield path, batch, True
                batch = []
    if batch:
        yield path, batch, True


def tokenize_batch(task):
    path, ranges, multi_turn = task
    db = reader_connection(path)
    tokenizer = _WORKER_TOKENIZER
    results = []
    query = """SELECT row_no,messages,error FROM requests
               WHERE user_id=? AND context_id=? AND stamp IS NOT NULL
               ORDER BY stamp,row_no LIMIT ?"""
    for user, context, first, stop in ranges:
        history = []
        rows = (db.execute(query, (user, context, stop)) if multi_turn else db.execute(
            "SELECT row_no,messages,error FROM requests WHERE row_no>=? AND row_no<? ORDER BY row_no", (first, stop)))
        for index, (row_no, raw, error) in enumerate(rows):
            if raw is None or message_error(error, multi_turn):
                continue
            if not multi_turn:
                history = []
            messages = json.loads(raw)
            user_index = next(i for i, m in enumerate(messages) if m["role"] == "user")
            response = messages[user_index + 1:]
            history.extend(messages[:user_index + 1])
            if not multi_turn or index >= first:
                user_tokens = len(tokenizer.encode(messages[user_index]["content"], add_special_tokens=False, truncation=False))
                output_tokens = (len(tokenizer.encode(response[0]["content"], add_special_tokens=False, truncation=False))
                                 if response else None)
                # Prefix replay does no tokenization. Each requested prompt is still rendered
                # in full, preserving template-dependent reasoning rules and BPE boundaries.
                prompt_tokens = len(tokenizer.apply_chat_template(
                    history, tokenize=True, add_generation_prompt=True, truncation=False, return_dict=False))
                results.append((row_no, user_tokens, output_tokens, prompt_tokens))
            history.extend(response)
    return results


def tokenize_requests(db, path, pool, workers, progress, multi_turn=True):
    db.execute("CREATE TABLE token_counts (row_no INTEGER PRIMARY KEY, user_tokens INTEGER, output_tokens INTEGER, prompt_tokens INTEGER)")
    db.commit()
    total = uncommitted = 0
    for records in completed_tasks(pool, tokenize_batch, token_tasks(db, path, multi_turn), workers, progress, "Tokenizing"):
        db.executemany("INSERT INTO token_counts VALUES (?,?,?,?)", records)
        total += len(records)
        uncommitted += len(records)
        if uncommitted >= 10000:
            db.commit()
            uncommitted = 0
        progress(f"Tokenizing: {total:,} requests completed using up to {workers:,} workers")
    db.commit()


def analyze(db, output, progress, multi_turn=True):
    columns = ", ".join(f"{name} REAL" for name in METRICS)
    db.execute(f"CREATE TABLE metrics (conversation INTEGER, turn INTEGER, {columns})")
    db.execute("CREATE TABLE conversations (conversation INTEGER, turns INTEGER)")
    counts = collections.Counter()
    fields = ["row_no", "conversation", "turn", "create_date", "global_request_rank", "error",
              "history_complete", *METRICS]
    with (output / "turns.csv").open("w", newline="", encoding="utf-8") as handle, \
            (output / "conversations.csv").open("w", newline="", encoding="utf-8") as conv_handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        conv_writer = csv.writer(conv_handle)
        conv_writer.writerow(["conversation", "turns", "valid_message_rows", "duration_seconds"])
        group, previous, complete = None, None, True
        conversation = turn = valid = 0
        start = end = None

        def finish():
            if group is not None:
                db.execute("INSERT INTO conversations VALUES (?, ?)", (conversation, turn))
                conv_writer.writerow([conversation, turn, valid, (end - start).total_seconds() if multi_turn else 0])

        # Missing timestamps/keys cannot be placed in a conversation; preserve diagnostics.
        if multi_turn:
            for row_no, error in db.execute("SELECT row_no, error FROM requests WHERE stamp IS NULL OR COALESCE(user_id,'')='' OR COALESCE(context_id,'')='' ORDER BY row_no"):
                writer.writerow({"row_no": row_no, "error": error})
                counts["ungroupable_rows"] += 1
        query = """SELECT r.row_no,user_id,context_id,stamp,error,rank,t.user_tokens,t.output_tokens,t.prompt_tokens
                   FROM requests r LEFT JOIN token_counts t ON r.row_no=t.row_no
                   WHERE stamp IS NOT NULL AND COALESCE(user_id,'')<>'' AND COALESCE(context_id,'')<>''
                   ORDER BY user_id,context_id,stamp,r.row_no"""
        if not multi_turn:
            query = """SELECT r.row_no,user_id,context_id,stamp,error,rank,t.user_tokens,t.output_tokens,t.prompt_tokens
                       FROM requests r LEFT JOIN token_counts t ON r.row_no=t.row_no ORDER BY r.row_no"""
        processed = 0
        for row_no, user, context, stamp, error, rank, user_tokens, output_tokens, prompt_tokens in db.execute(query):
            key = (user, context) if multi_turn else row_no
            if key != group:
                finish()
                group, previous, complete = key, None, True
                conversation += 1
                turn = valid = 0
                start = dt.datetime.fromisoformat(stamp) if stamp else None
            end = dt.datetime.fromisoformat(stamp) if stamp else None
            turn += 1
            values = dict.fromkeys(METRICS)
            if previous is not None:
                values["gap_seconds"] = (end - previous[0]).total_seconds()
                values["gap_requests"] = rank - previous[1] - 1
                values["previous_output_tokens"] = previous[2]
            if not message_error(error, multi_turn):
                if user_tokens is None or prompt_tokens is None:
                    raise RuntimeError(f"Missing tokenization result for CSV row {row_no}")
                values["user_tokens"] = user_tokens
                values["output_tokens"] = output_tokens
                if output_tokens is None:
                    counts["missing_responses"] += 1
                values["prompt_tokens"] = prompt_tokens
                if previous is not None and previous[3] is not None:
                    values["prompt_growth_tokens"] = values["prompt_tokens"] - previous[3]
                if not complete:
                    counts["prompts_with_incomplete_history"] += 1
                valid += 1
                counts["tokenized_requests"] += 1
            else:
                complete = False
                counts["excluded_message_rows"] += 1
            writer.writerow(dict(row_no=row_no, conversation=conversation, turn=turn,
                                  create_date=stamp, global_request_rank=rank, error=error,
                                  history_complete=int(complete), **values))
            db.execute(f"INSERT INTO metrics VALUES ({','.join('?' for _ in range(2 + len(METRICS)))})",
                       (conversation, turn, *values.values()))
            previous = (end, rank, values["output_tokens"], values["prompt_tokens"])
            # A missing response means future prompts can only contain known messages.
            if values["output_tokens"] is None:
                complete = False
            processed += 1
            if processed % 10000 == 0:
                db.commit()
            progress(f"Writing metrics: {processed:,} requests; {conversation:,} conversations")
        finish()
    db.commit()
    counts["conversations"] = conversation
    counts["multi_turn_conversations"] = db.execute("SELECT COUNT(*) FROM conversations WHERE turns>1").fetchone()[0]
    return counts


def distribution(db, table, column):
    """Exact quantiles from a disk-sorted histogram, bounded Python memory."""
    n, mean, minimum, maximum = db.execute(
        f"SELECT COUNT({column}), AVG({column}), MIN({column}), MAX({column}) FROM {table}").fetchone()
    result = dict(count=n, mean=mean, min=minimum, max=maximum)
    percentiles = list(range(10, 100, 10))
    if not n:
        return dict(result, **{f"p{p}": None for p in percentiles}, median=None)
    positions = {p: (n - 1) * p / 100 for p in percentiles}
    needed = {i for x in positions.values() for i in (math.floor(x), math.ceil(x))}
    found, offset = {}, 0
    for value, frequency in db.execute(f"SELECT {column}, COUNT(*) FROM {table} WHERE {column} IS NOT NULL GROUP BY {column} ORDER BY {column}"):
        for index in needed:
            if offset <= index < offset + frequency:
                found[index] = value
        offset += frequency
    for p, pos in positions.items():
        lo, hi = math.floor(pos), math.ceil(pos)
        result[f"p{p}"] = found[lo] + (found[hi] - found[lo]) * (pos - lo)
    result["median"] = result["p50"]
    return result


def distribution_task(task):
    path, metric = task
    table, column = ("conversations", "turns") if metric == "turns" else ("metrics", metric)
    return metric, distribution(reader_connection(path), table, column)


def report(summary):
    multi_turn = summary["assumptions"]["multi_turn"]
    sampling = summary["sampling"]
    limit = summary["tokenizer_model_max_length"]
    lines = ["CONVERSATION TOKEN STATISTICS", "", f"Tokenizer: {summary['model']}",
             f"CPU workers: {summary['execution']['workers']:,} (one tokenizer thread per worker)",
             ("Grouping: all history per (user_id, context_id); no inactivity cutoff." if multi_turn else
              "Grouping: one conversation per CSV request; user_id and context_id ignored."),
             (f"Gaps: start-to-start seconds and intervening {summary['assumptions']['gap_scope']}." if multi_turn else
              "Multi-turn analysis disabled: no request gaps, previous outputs, or prompt growth."),
             ("Prompts: reconstructed available history + model chat template; no truncation." if multi_turn else
              "Prompts: current row's system/user messages + model chat template; no prior requests."),
             "Output: recorded assistant text only; no inferred EOS or missing reasoning tokens.",
             "Percentiles: linear interpolation; P50 = median; P100 = maximum.", "", "DATA QUALITY / COVERAGE"]
    lines.insert(4, f"Tokenizer context limit: {limit:,} tokens; over-limit samples retained (counting only)." if limit else
                 "Tokenizer context limit: unspecified; all token lengths retained.")
    if sampling["requested_rows"] is not None:
        lines[5:5] = [f"Random sample: {sampling['selected_rows']:,} / {sampling['source_rows']:,} rows; seed={sampling['seed']}.",
                      "Histories, turn counts, and request gaps use selected rows only; omitted rows are not reconstructed."]
    counters = summary["counter_definitions"]
    lines.extend(text_table(["Coverage / quality measure", "Value", "Unit"],
                           [(counters[key]["label"], f"{value:,}", counters[key]["unit"])
                            for key, value in summary["counts"].items()], numeric_columns=(1,)))
    lines.append("Quality counters can overlap; do not add them to calculate excluded rows.")
    stats = summary["statistics"]
    definitions = summary["metric_definitions"]
    def number(value):
        return "N/A" if value is None else f"{value:,.2f}".removesuffix(".00")
    lines.extend(["", "COMBINED METRIC SUMMARY",
                  "Samples (N) = non-missing observations, counted in the Sample basis column; never a token total.",
                  "Mean, median, min, max and percentiles use the row's Unit. N/A means unavailable, not zero."])
    lines.extend(text_table(["Metric", "Unit", "Samples (N)", "Sample basis", "Mean", "Median (P50)", "Min", "Max (P100)"],
                           [(definitions[key]["label"], definitions[key]["unit"], f"{stat['count']:,}",
                             definitions[key]["sample_basis"], *(number(stat[k]) for k in ("mean", "median", "min", "max")))
                            for key, stat in stats.items()], numeric_columns=(2, 4, 5, 6, 7)))
    for percentiles in ((10, 20, 30, 40, 50), (60, 70, 80, 90, 100)):
        lines.extend(["", "PERCENTILE BOUNDARIES — VALUES USE EACH ROW'S UNIT"])
        headers = ["Metric", "Unit", *("P50 (median)" if p == 50 else "P100 (max)" if p == 100 else f"P{p}" for p in percentiles)]
        lines.extend(text_table(headers,
                               [(definitions[key]["label"], definitions[key]["unit"],
                                 *(number(stat["max" if p == 100 else f"p{p}"]) for p in percentiles))
                                for key, stat in stats.items()], numeric_columns=tuple(range(2, 7))))
    lines.extend(["", "HOW TO READ THE METRIC ROWS"])
    for definition in definitions.values():
        lines.append(f"  {definition['label']} [{definition['unit']}]: {definition['description']}")
    lines.extend(["", "HOW TO READ THE COVERAGE / QUALITY ROWS"])
    for definition in counters.values():
        lines.append(f"  {definition['label']} [{definition['unit']}]: {definition['description']}")
    lines.extend(["", "The first request in each conversation has no previous-turn observations.",
                  "Missing responses are excluded from output statistics; sample counts may differ by metric.",
                  "Each metric uses its own non-missing values; a transition can have a time gap but no valid prompt growth."])
    lines.extend(["", "Per-turn-position averages: by_turn.csv. Individual metrics: turns.csv.",
                  "Conversation totals: conversations.csv. Machine-readable summary: summary.json.",
                  "Missing values are excluded per metric; first-turn gaps are unavailable."])
    if multi_turn:
        lines.extend(["Invalid message rows remain in traffic ordering. Later prompts use known history",
                      "and are marked incomplete. Tied timestamps use original CSV row order."])
    else:
        lines.append("Every row has turn=1; invalid message rows are counted but have no token metrics.")
    return "\n".join(lines) + "\n"


def run(csv_path, model, output, tokenizer, progress=None, workers=1, multi_turn=True, sample_rows=None, seed=42):
    if workers < 1:
        raise ValueError("workers must be positive")
    if sample_rows is not None and sample_rows < 1:
        raise ValueError("sample_rows must be positive")
    progress = progress or Progress()
    configure_tokenizer_threads()
    output.mkdir(parents=True, exist_ok=False)
    progress(f"Using {workers:,} CPU workers (spawn); parsing and tokenization run in parallel", True)
    with tempfile.TemporaryDirectory(prefix=".conversation-staging-", dir=output) as temporary:
        path = str(Path(temporary) / "staging.sqlite")
        with closing(sqlite3.connect(path)) as db, ExitStack() as resources:
            resources.callback(close_reader, path)
            initialize_worker(tokenizer)
            pool = (resources.enter_context(ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker, initargs=(tokenizer,))) if workers > 1 else None)
            # Workers read immutable requests while the parent writes token counts.
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-32768")
            counts = stage(db, csv_path, progress, pool, workers, multi_turn, sample_rows, seed)
            tokenize_requests(db, path, pool, workers, progress, multi_turn)
            counts.update(analyze(db, output, progress, multi_turn))
            limit = getattr(tokenizer, "model_max_length", None)
            # HF uses very large sentinel integers when no actual limit is supplied.
            limit = limit if isinstance(limit, int) and 0 < limit < 10**20 else None
            if limit is not None:
                for metric in ("user", "output", "prompt"):
                    counts[f"{metric}_rows_exceeding_tokenizer_limit"] = db.execute(
                        f"SELECT COUNT(*) FROM metrics WHERE {metric}_tokens > ?", (limit,)).fetchone()[0]
            progress("Computing exact distributions…", True)
            results = dict(completed_tasks(pool, distribution_task,
                           ((path, key) for key in [*METRICS, "turns"]), workers, progress, "Distributions"))
            stats = {key: results[key] for key in [*METRICS, "turns"]}
            with (output / "by_turn.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["turn", "requests"] + [f"{k}_{s}" for k in METRICS for s in ("count", "mean")])
                expressions = ",".join(f"COUNT({k}),AVG({k})" for k in METRICS)
                writer.writerows(db.execute(f"SELECT turn,COUNT(*),{expressions} FROM metrics GROUP BY turn ORDER BY turn"))
            summary = dict(schema_version=2, csv=str(csv_path.resolve()), model=str(model),
                           chat_template=tokenizer.get_chat_template(),
                           tokenizer_model_max_length=limit,
                           sampling={"requested_rows": sample_rows, "seed": seed if sample_rows is not None else None,
                                     "source_rows": counts["source_rows"], "selected_rows": counts["rows"],
                                     "method": "uniform reservoir without replacement" if sample_rows is not None else "all rows"},
                           counts=dict(sorted(counts.items())), statistics=stats,
                           metric_definitions=metric_definitions(multi_turn, sample_rows is not None),
                           counter_definitions={key: dict(zip(("label", "unit", "description"), COUNTER_DEFINITIONS[key]))
                                                for key in sorted(counts)},
                           execution={"workers": workers, "start_method": "spawn" if workers > 1 else "serial",
                                      "tokenizer_threads_per_worker": 1, "turn_chunk_size": TURN_CHUNK_SIZE},
                           assumptions={"multi_turn": multi_turn,
                                        "grouping": ["user_id", "context_id"] if multi_turn else ["row_no"],
                                        "timestamp_ties": "CSV row order" if multi_turn else None,
                                        "gap_scope": ("sampled requests" if sample_rows is not None else "all requests") if multi_turn else None,
                                        "history_scope": "selected rows" if sample_rows is not None else "all rows",
                                        "prompt": ("reconstructed available history, tokenizer default template options" if multi_turn else
                                                   "current row system/user messages, tokenizer default template options"),
                                        "quantile_method": "linear", "truncation": False})
            (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            plain = report(summary)
            (output / "report.txt").write_text(plain, encoding="utf-8")
    return summary, plain


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to the conversation CSV (required)")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--workers", type=int, default=0,
                        help="CPU worker processes; 0 (default) uses all CPUs available to this process")
    parser.add_argument("--no-multi-turn", action="store_true",
                        help="Treat each CSV request as a separate conversation; ignore user/context IDs and prior requests")
    parser.add_argument("--sample-rows", type=int,
                        help="Uniformly sample up to N CSV rows without replacement before analysis")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random sampling seed (default: 42); used with --sample-rows")
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers must be 0 (all available CPUs) or a positive integer")
    if args.sample_rows is not None and args.sample_rows < 1:
        parser.error("--sample-rows must be a positive integer")
    workers = args.workers or available_cpus()
    if args.model is None:
        args.model = Path(json.loads((ROOT / "configs/target.json").read_text())["model"])
    if not args.model.is_dir():
        parser.error(f"Local model/tokenizer directory does not exist: {args.model}")
    if not args.csv.is_file():
        parser.error(f"CSV does not exist: {args.csv}")
    output = args.output_dir or ROOT / "reports/conversation_stats" / dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # This process needs tokenizer support only, not framework initialization.
    os.environ.setdefault("USE_TORCH", "0")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    configure_tokenizer_threads()
    from transformers import AutoTokenizer
    print(f"Loading local tokenizer: {args.model}", file=sys.stderr, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokenizer.get_chat_template()  # Fail before processing if chat assets are missing.
    _, plain = run(args.csv, args.model, output, tokenizer, workers=workers, multi_turn=not args.no_multi_turn,
                   sample_rows=args.sample_rows, seed=args.seed)
    colored = args.color == "always" or (args.color == "auto" and sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    if colored:
        plain = "\n".join(f"\033[1;36m{line}\033[0m" if line and line == line.upper() else line
                          for line in plain.splitlines()) + "\n"
    print(plain, end="", flush=True)
    print(f"Reports saved to: {output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
