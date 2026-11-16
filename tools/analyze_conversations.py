"""Offline conversation statistics; tokenizer only, never loads model weights.

Archive #77/#100: keep this entry point independent of production/device imports.
Use local tokenizer assets; no runtime downloads.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import math
import os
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


def stage(db, path, progress):
    db.execute("CREATE TABLE requests (row_no INTEGER PRIMARY KEY, user_id TEXT, context_id TEXT, stamp TEXT, messages TEXT, error TEXT, rank INTEGER)")
    counts = collections.Counter()
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"user_id", "context_id", "create_date", "history"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for n, row in enumerate(reader, 1):
            counts["rows"] += 1
            stamp, messages, errors = None, None, []
            try:
                stamp = timestamp(row.get("create_date") or "")
            except ValueError:
                errors.append("invalid_timestamp")
            if not row.get("user_id") or not row.get("context_id"):
                errors.append("missing_group_key")
            try:
                messages = json.dumps(parse_history(row.get("history") or ""), ensure_ascii=False)
            except (ValueError, TypeError):
                errors.append("invalid_history")
            if None in row:
                errors.append("extra_csv_fields")
            counts.update(errors)
            db.execute("INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, NULL)",
                       (n, row.get("user_id"), row.get("context_id"), stamp, messages, ";".join(errors)))
            if n % 10000 == 0:
                db.commit()
                progress(f"Reading CSV: {n:,} requests")
    db.commit()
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


def analyze(db, tokenizer, output, progress):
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
        group, history, previous, complete = None, [], None, True
        conversation = turn = valid = 0
        start = end = None

        def finish():
            if group is not None:
                db.execute("INSERT INTO conversations VALUES (?, ?)", (conversation, turn))
                conv_writer.writerow([conversation, turn, valid, (end - start).total_seconds()])

        # Missing timestamps/keys cannot be placed in a conversation; preserve diagnostics.
        for row_no, error in db.execute("SELECT row_no, error FROM requests WHERE stamp IS NULL OR COALESCE(user_id,'')='' OR COALESCE(context_id,'')=''"):
            writer.writerow({"row_no": row_no, "error": error})
            counts["ungroupable_rows"] += 1
        query = "SELECT row_no,user_id,context_id,stamp,messages,error,rank FROM requests WHERE stamp IS NOT NULL AND COALESCE(user_id,'')<>'' AND COALESCE(context_id,'')<>'' ORDER BY user_id,context_id,stamp,row_no"
        for row_no, user, context, stamp, raw, error, rank in db.execute(query):
            if (user, context) != group:
                finish()
                group, history, previous, complete = (user, context), [], None, True
                conversation += 1
                turn = valid = 0
                start = dt.datetime.fromisoformat(stamp)
            end = dt.datetime.fromisoformat(stamp)
            turn += 1
            values = dict.fromkeys(METRICS)
            if previous is not None:
                values["gap_seconds"] = (end - previous[0]).total_seconds()
                values["gap_requests"] = rank - previous[1] - 1
                values["previous_output_tokens"] = previous[2]
            if raw is not None and not error:
                messages = json.loads(raw)
                user_index = next(i for i, m in enumerate(messages) if m["role"] == "user")
                values["user_tokens"] = len(tokenizer.encode(messages[user_index]["content"], add_special_tokens=False))
                response = messages[user_index + 1:]
                if response:
                    values["output_tokens"] = len(tokenizer.encode(response[0]["content"], add_special_tokens=False))
                else:
                    counts["missing_responses"] += 1
                history.extend(messages[:user_index + 1])
                # Full rendering preserves template-specific reasoning/history rules and BPE
                # boundaries. Summing separately tokenized messages is not exact in general.
                values["prompt_tokens"] = len(tokenizer.apply_chat_template(
                    history, tokenize=True, add_generation_prompt=True))
                if previous is not None and previous[3] is not None:
                    values["prompt_growth_tokens"] = values["prompt_tokens"] - previous[3]
                if not complete:
                    counts["prompts_with_incomplete_history"] += 1
                history.extend(response)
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
            if counts["tokenized_requests"] % 1000 == 0:
                db.commit()
            progress(f"Tokenizing: {counts['tokenized_requests']:,} requests; {conversation:,} conversations; current turn {turn:,}")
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


def report(summary):
    lines = ["CONVERSATION TOKEN STATISTICS", "", f"Tokenizer: {summary['model']}",
             "Grouping: all history per (user_id, context_id); no inactivity cutoff.",
             "Gaps: start-to-start seconds and intervening requests across the entire dataset.",
             "Prompts: reconstructed available history + model chat template; no truncation.",
             "Output: recorded assistant text only; no inferred EOS or missing reasoning tokens.",
             "Percentiles: linear interpolation; P50 = median; P100 = maximum.", "", "DATA QUALITY / COVERAGE"]
    lines.extend(f"  {key.replace('_', ' '):40} {value:>12,}" for key, value in summary["counts"].items())
    stats = summary["statistics"]
    def number(value):
        return "—" if value is None else f"{value:,.2f}".removesuffix(".00")
    for title, keys in [("LENGTHS AND GAPS", ["count", "mean", "median", "min", "max"]),
                        ("DECILES (PERCENTILE BOUNDARIES)", [f"p{i}" for i in range(10, 100, 10)])]:
        lines.extend(["", title])
        for subset in (keys[:5], keys[5:]):
            if not subset:
                continue
            lines.append(f"{'Metric':34}" + "".join(f"{k.upper():>14}" for k in subset))
            lines.append("─" * (34 + 14 * len(subset)))
            for metric, stat in stats.items():
                label = METRICS.get(metric, "Conversation turns (count)")
                lines.append(f"{label:34}" + "".join(f"{number(stat[k]):>14}" for k in subset))
    lines.extend(["", "Per-turn-position averages: by_turn.csv. Individual metrics: turns.csv.",
                  "Conversation totals: conversations.csv. Machine-readable summary: summary.json.",
                  "Missing values are excluded per metric; first-turn gaps are unavailable.",
                  "Invalid message rows remain in traffic ordering. Later prompts use known history",
                  "and are marked incomplete. Tied timestamps use original CSV row order."])
    return "\n".join(lines) + "\n"


def run(csv_path, model, output, tokenizer, progress=None):
    progress = progress or Progress()
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix=".conversation-staging-", dir=output) as temporary:
        with sqlite3.connect(str(Path(temporary) / "staging.sqlite")) as db:
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-32768")
            counts = stage(db, csv_path, progress)
            counts.update(analyze(db, tokenizer, output, progress))
            progress("Computing exact distributions…", True)
            stats = {key: distribution(db, "metrics", key) for key in METRICS}
            stats["turns"] = distribution(db, "conversations", "turns")
            with (output / "by_turn.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["turn", "requests"] + [f"{k}_{s}" for k in METRICS for s in ("count", "mean")])
                expressions = ",".join(f"COUNT({k}),AVG({k})" for k in METRICS)
                writer.writerows(db.execute(f"SELECT turn,COUNT(*),{expressions} FROM metrics GROUP BY turn ORDER BY turn"))
            summary = dict(schema_version=1, csv=str(csv_path.resolve()), model=str(model),
                           chat_template=tokenizer.get_chat_template(),
                           counts=dict(counts), statistics=stats,
                           assumptions={"grouping": ["user_id", "context_id"],
                                        "timestamp_ties": "CSV row order", "gap_scope": "all requests",
                                        "prompt": "reconstructed available history, tokenizer default template options",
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
    args = parser.parse_args(argv)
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
    from transformers import AutoTokenizer
    print(f"Loading local tokenizer: {args.model}", file=sys.stderr, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokenizer.get_chat_template()  # Fail before processing if chat assets are missing.
    _, plain = run(args.csv, args.model, output, tokenizer)
    colored = args.color == "always" or (args.color == "auto" and sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    if colored:
        plain = "\n".join(f"\033[1;36m{line}\033[0m" if line and line == line.upper() else line
                          for line in plain.splitlines()) + "\n"
    print(plain, end="", flush=True)
    print(f"Reports saved to: {output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
