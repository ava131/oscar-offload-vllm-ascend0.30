import csv
import copy
import json
import os
import sqlite3
import sys
import types

import pytest

from tools.analyze_conversations import distribution, main, parse_history, run, timestamp
from tools import analyze_conversations as analyzer


class Tokenizer:
    """Deterministic tokenizer with non-additive template overhead."""
    def encode(self, text, add_special_tokens=False, truncation=False):
        assert not add_special_tokens
        assert truncation is False
        return list(text.encode("utf-8"))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, truncation=False, return_dict=False):
        assert tokenize and add_generation_prompt
        assert truncation is False and return_dict is False
        return self.encode(self.get_chat_template() + json.dumps(messages, ensure_ascii=False) + "assistant:")

    def get_chat_template(self):
        return "fixture-template:"


class WorkerOnlyTokenizer(Tokenizer):
    def __init__(self):
        self.parent_pid = os.getpid()

    def encode(self, text, add_special_tokens=False, truncation=False):
        assert os.getpid() != self.parent_pid, "tokenization must run in a child process"
        return super().encode(text, add_special_tokens, truncation)


class FailingTokenizer(Tokenizer):
    def encode(self, text, add_special_tokens=False, truncation=False):
        raise RuntimeError("fixture tokenization failure")


class RustTokenizer(Tokenizer):
    def __init__(self, backend):
        self.backend = backend

    def encode(self, text, add_special_tokens=False, truncation=False):
        assert truncation is False
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids


class LengthWarningTokenizer(Tokenizer):
    model_max_length = 64

    def __init__(self):
        self.deprecation_warnings = {"unrelated-warning": False}

    def encode(self, text, add_special_tokens=False, truncation=False):
        ids = super().encode(text, add_special_tokens, truncation)
        if len(ids) > self.model_max_length:
            assert self.deprecation_warnings.get("sequence-length-is-longer-than-the-specified-maximum"), \
                "long-sequence warning must be disabled in counting-only workers"
        return ids


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("multi_turn", [True, False])
def test_long_sequences_remain_exact_without_warning_spam(tmp_path, workers, multi_turn):
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        for i, messages in enumerate([message("x" * 64, "y" * 65), message("x" * 65, "")]):
            writer.writerow(["u", "x", f"2026-01-01 00:00:0{i}", json.dumps(messages)])
    tokenizer = LengthWarningTokenizer()
    out = tmp_path / "result"
    summary, plain = run(source, "fixture", out, tokenizer, lambda *args: None,
                         workers=workers, multi_turn=multi_turn)
    assert tokenizer.model_max_length == summary["tokenizer_model_max_length"] == 64
    assert tokenizer.deprecation_warnings["unrelated-warning"] is False
    assert summary["counts"]["user_rows_exceeding_tokenizer_limit"] == 1
    assert summary["counts"]["output_rows_exceeding_tokenizer_limit"] == 1
    assert summary["counts"]["prompt_rows_exceeding_tokenizer_limit"] == 2
    assert "over-limit samples retained" in plain
    with (out / "turns.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["user_tokens"]) for row in rows] == [64, 65]
    assert [int(row["output_tokens"]) for row in rows] == [65, 0]
    expected_history = [] if not multi_turn else message("x" * 64, "y" * 65)
    expected = len(Tokenizer().apply_chat_template(expected_history + message("x" * 65), True, True))
    assert int(rows[1]["prompt_tokens"]) == expected > 64


def message(user, response=None):
    result = [{"role": "user", "content": user}]
    if response is not None:
        result.append({"role": "assistant", "content": response})
    return result


def test_export_whitespace_does_not_modify_escaped_content():
    original = message('中文\nquote " slash \\ literal \\n', "ok")
    pretty = json.dumps(original, ensure_ascii=False, indent="\t")
    exported = pretty.replace("\n", "\\n").replace("\t", "\\t")
    assert parse_history(exported) == original
    assert parse_history(json.dumps(original)) == original


@pytest.mark.parametrize("value", ["", "null", "{}", "[]", '[{"role":"user","content":null}]',
                                  json.dumps(message("a") + message("b")),
                                  '[{"role":"assistant","content":"a"}]'])
def test_invalid_history(value):
    with pytest.raises(ValueError):
        parse_history(value)


def test_exact_percentiles_and_empty():
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE x (v REAL)")
        assert distribution(db, "x", "v")["median"] is None
        db.executemany("INSERT INTO x VALUES (?)", [(0,), (10,), (10,), (40,), (None,)])
        result = distribution(db, "x", "v")
        assert result["count"] == 4
        assert result["mean"] == 15
        assert result["median"] == 10
        assert result["p10"] == pytest.approx(3)
        assert result["p90"] == pytest.approx(31)


def test_timestamp_timezone():
    assert timestamp("2026-08-01 08:00:00+08:00") == "2026-08-01T00:00:00.000000"


def test_available_cpus_respects_affinity(monkeypatch):
    monkeypatch.setattr(analyzer.os, "sched_getaffinity", lambda _: {2, 4, 6}, raising=False)
    assert analyzer.available_cpus() == 3


def test_negative_worker_count_rejected():
    with pytest.raises(SystemExit) as caught:
        main(["input.csv", "--workers", "-1"])
    assert caught.value.code == 2


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_invalid_sample_count_rejected(limit):
    with pytest.raises(SystemExit) as caught:
        main(["input.csv", "--sample-rows", limit])
    assert caught.value.code == 2


def test_reservoir_selection_is_reproducible_and_without_replacement():
    def sample(seed, n=17):
        return analyzer.sample_row_numbers(iter(range(500)), n, seed, lambda *args: None)
    rows, total = sample(42)
    assert total == 500 and len(rows) == 17
    assert rows == sample(42)[0]
    assert rows != sample(43)[0]
    assert min(rows) >= 1 and max(rows) <= 500
    assert max(rows) > 250  # Sample from the full file, not only its beginning.
    assert sample(42, 1000)[0] == set(range(1, 501))


@pytest.mark.parametrize("multi_turn", [True, False])
def test_sample_is_identical_across_worker_counts(tmp_path, multi_turn):
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        for i in range(400):
            writer.writerow([f"u{i % 3}", "x", f"2026-01-01 00:{i // 60:02}:{i % 60:02}",
                             json.dumps(message(f"hello {i}", "answer"), indent=2)])
    first, _ = run(source, "fixture", tmp_path / "one", Tokenizer(), lambda *args: None,
                   workers=1, multi_turn=multi_turn, sample_rows=37, seed=101)
    second, plain = run(source, "fixture", tmp_path / "two", Tokenizer(), lambda *args: None,
                        workers=2, multi_turn=multi_turn, sample_rows=37, seed=101)
    assert first["statistics"] == second["statistics"]
    assert second["counts"]["rows"] == second["counts"]["tokenized_requests"] == 37
    assert second["counts"]["source_rows"] == 400
    assert second["sampling"]["seed"] == 101
    assert "selected rows only" in plain
    if multi_turn:
        assert second["assumptions"]["gap_scope"] == "sampled requests"
    for name in ("turns.csv", "by_turn.csv", "conversations.csv"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    with (tmp_path / "two" / "turns.csv").open() as handle:
        actual = {int(row["row_no"]) for row in csv.DictReader(handle)}
    selected, _ = analyzer.sample_row_numbers(iter(range(400)), 37, 101, lambda *args: None)
    assert actual == selected


def test_sparse_sample_tokenization_jobs_do_not_include_empty_ranges():
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE requests (row_no INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO requests VALUES (?)", [(1,), (1000000,), (2000000,)])
        tasks = list(analyzer.token_tasks(db, "unused.sqlite", multi_turn=False))
    assert tasks == [("unused.sqlite", [(None, None, 1, 2000001)], False)]


def test_empty_csv_sampling(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("history\n")
    summary, _ = run(source, "fixture", tmp_path / "out", Tokenizer(), lambda *args: None,
                     multi_turn=False, sample_rows=10)
    assert summary["sampling"]["source_rows"] == summary["sampling"]["selected_rows"] == 0
    assert summary["statistics"]["prompt_tokens"]["count"] == 0


@pytest.mark.parametrize("multi_turn", [True, False])
@pytest.mark.parametrize("sample_rows", [None, 3])
def test_report_units_sample_bases_and_explanations(tmp_path, multi_turn, sample_rows):
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        for i, messages in enumerate([message("a", "b"), message("c"), message("d", "")]):
            writer.writerow(["u", "x", f"2026-01-01 00:00:0{i}", json.dumps(messages)])
    out = tmp_path / "out"
    summary, plain = run(source, "fixture", out, Tokenizer(), lambda *args: None,
                         multi_turn=multi_turn, sample_rows=sample_rows)
    assert "Samples (N)" in plain and "Sample basis" in plain
    assert "never a token total" in plain
    assert "Median (P50)" in plain and "Max (P100)" in plain
    assert "P50 (median)" in plain and "P100 (max)" in plain
    assert "N/A means unavailable, not zero" in plain
    assert "HOW TO READ THE METRIC ROWS" in plain
    assert "HOW TO READ THE COVERAGE / QUALITY ROWS" in plain
    expected = {
        "user_tokens": ("tokens", "requests"), "output_tokens": ("tokens", "requests"),
        "prompt_tokens": ("tokens", "requests"), "previous_output_tokens": ("tokens", "turn transitions"),
        "prompt_growth_tokens": ("tokens", "turn transitions"), "gap_seconds": ("seconds", "turn transitions"),
        "gap_requests": ("requests", "turn transitions"), "turns": ("turns/conversation", "conversations"),
    }
    for metric, (unit, basis) in expected.items():
        definition = summary["metric_definitions"][metric]
        assert (definition["unit"], definition["sample_basis"]) == (unit, basis)
        assert f"{definition['label']} [{unit}]: {definition['description']}" in plain
        # Each summary and percentile block identifies the unit again.
        assert plain.count(definition["label"] + " " * (26 - len(definition["label"])) + " | " + unit) >= 3
    assert "counter_definitions" in json.loads((out / "summary.json").read_text())
    for key, definition in summary["counter_definitions"].items():
        assert definition["unit"] == ("conversations" if key in ("conversations", "multi_turn_conversations") else "rows")
        assert definition["description"] in plain
    assert summary["statistics"]["user_tokens"]["count"] == 3
    assert summary["statistics"]["output_tokens"]["count"] == 2
    assert summary["statistics"]["output_tokens"]["mean"] == 0.5
    if not multi_turn:
        assert "no messages from other requests" in summary["metric_definitions"]["prompt_tokens"]["description"]
        assert "Unavailable when multi-turn analysis is disabled" in plain
        assert summary["statistics"]["gap_seconds"]["mean"] is None
    if sample_rows is not None:
        assert "Based on selected rows only" in plain
    with (out / "turns.csv").open() as handle:
        assert next(csv.reader(handle)) == ["row_no", "conversation", "turn", "create_date", "global_request_rank", "error",
                                           "history_complete", *analyzer.METRICS]
    with (out / "by_turn.csv").open() as handle:
        assert next(csv.reader(handle)) == ["turn", "requests"] + [f"{key}_{stat}" for key in analyzer.METRICS for stat in ("count", "mean")]
    frozen = copy.deepcopy(summary)
    assert analyzer.report(summary) == plain
    assert summary == frozen  # Presentation must not alter numeric data or nulls.


def test_report_formats_negative_growth_and_missing_values_separately():
    summary = {
        "model": "fixture", "execution": {"workers": 1}, "tokenizer_model_max_length": 262144,
        "assumptions": {"multi_turn": True, "gap_scope": "all requests"},
        "sampling": {"requested_rows": None}, "counts": {}, "counter_definitions": {},
        "metric_definitions": analyzer.metric_definitions(True, False),
        "statistics": {"prompt_growth_tokens": {"count": 1, "mean": -5, "median": -5, "min": -5, "max": -5,
                       **{f"p{p}": -5 for p in range(10, 100, 10)}}},
    }
    plain = analyzer.report(summary)
    assert "262,144 tokens" in plain and "-5" in plain
    assert "signed and possibly negative" in plain


def test_parallel_matches_serial_across_turn_and_parse_batches(tmp_path):
    path = tmp_path / "input.csv"
    long_history = []
    expected_prompts = {}
    fixture = Tokenizer()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        for i in range(310):
            user = "long" if i < 150 else f"user{i % 17}"
            messages = message(f"中文 request {i}", None if i in (65, 129) else f"reply {i}")
            # Damage both sides of a turn-range boundary; include a system message.
            if i == 0:
                messages.insert(0, {"role": "system", "content": "fixture system"})
            raw = "broken" if i in (63, 64, 127) else json.dumps(messages)
            writer.writerow([user, "x", f"2026-08-01 00:{i // 60:02}:{i % 60:02}", raw])
            if i < 150 and raw != "broken":
                current = messages[:-1] if messages[-1]["role"] == "assistant" else messages
                expected_prompts[i + 1] = len(fixture.apply_chat_template(long_history + current, True, True))
                long_history.extend(messages)
        writer.writerow(["", "x", "2026-08-01 00:00:01", "broken"])
        writer.writerow(["u", "x", "bad timestamp", json.dumps(message("u"))])
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    one, _ = run(path, "fixture", serial, fixture, lambda *args: None, workers=1)
    many, _ = run(path, "fixture", parallel, WorkerOnlyTokenizer(), lambda *args: None, workers=2)
    assert one["counts"] == many["counts"]
    assert one["statistics"] == many["statistics"]
    assert many["execution"]["workers"] == 2
    for name in ("turns.csv", "conversations.csv", "by_turn.csv"):
        assert (serial / name).read_bytes() == (parallel / name).read_bytes()
    with (parallel / "turns.csv").open() as handle:
        rows = {int(r["row_no"]): r for r in csv.DictReader(handle)}
    for row_no, expected in expected_prompts.items():
        assert int(rows[row_no]["prompt_tokens"]) == expected
    assert not list(parallel.glob(".conversation-staging-*"))


def test_worker_failure_propagates_without_success_report(tmp_path):
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        writer.writerow(["u", "x", "2026-01-01 00:00:00", json.dumps(message("hello"))])
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="fixture tokenization failure"):
        run(source, "fixture", out, FailingTokenizer(), lambda *args: None, workers=2)
    assert not (out / "summary.json").exists()
    assert not list(out.glob(".conversation-staging-*"))


def test_native_tokenizer_serialization_across_spawn(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        for i in range(3):
            writer.writerow(["u", "x", f"2026-01-01 00:00:0{i}", json.dumps(message("hello world", "hello"))])
    fixture = RustTokenizer(backend)
    # Initialize the native backend in the parent before spawning workers.
    assert fixture.encode("hello world") == [1, 2]
    one, _ = run(source, "fixture", tmp_path / "one", fixture, lambda *args: None, workers=1)
    many, _ = run(source, "fixture", tmp_path / "many", fixture, lambda *args: None, workers=2)
    assert many["statistics"] == one["statistics"]


@pytest.mark.parametrize("color", ["always", "never", "auto"])
@pytest.mark.parametrize("multi_turn", [True, False])
def test_cli_output_and_offline_loading(tmp_path, capsys, monkeypatch, color, multi_turn):
    def load(path, **kwargs):
        assert path == str(tmp_path)
        assert kwargs == {"local_files_only": True}
        return Tokenizer()
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=load)))
    monkeypatch.setenv("NO_COLOR", "1")
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        writer.writerow(["u", "c", "2026-01-01 00:00:00", json.dumps(message("a", "b"))])
    out = tmp_path / "out"
    assert main([str(source), "--model", str(tmp_path), "--output-dir", str(out),
                 "--color", color, "--workers", "1", "--sample-rows", "10", "--seed", "7"] + ([] if multi_turn else ["--no-multi-turn"])) == 0
    captured = capsys.readouterr()
    assert ("\033[1;36m" in captured.out) == (color == "always")
    assert "Reports saved to:" in captured.out
    assert "\033" not in (out / "report.txt").read_text()
    assert json.loads((out / "summary.json").read_text())["assumptions"]["multi_turn"] is multi_turn
    assert json.loads((out / "summary.json").read_text())["sampling"]["selected_rows"] == 1
    assert json.loads((out / "summary.json").read_text())["sampling"]["seed"] == 7


@pytest.mark.parametrize("workers", [1, 2])
def test_independent_requests_ignore_ids_and_history(tmp_path, workers):
    source = tmp_path / "input.csv"
    fixture = Tokenizer()
    expected = {}
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        for i in range(270):
            messages = message(f"request {i}", None if i == 5 else "recorded answer")
            if i == 0:
                messages.insert(0, {"role": "system", "content": "system for this row only"})
            raw = "broken" if i == 2 else json.dumps(messages)
            writer.writerow(["same_user" if i != 3 else "", "same_context" if i != 3 else "",
                             "invalid date" if i == 4 else "2026-08-01 00:00:00", raw])
            if i != 2:
                prompt = messages[:-1] if messages[-1]["role"] == "assistant" else messages
                expected[i + 1] = len(fixture.apply_chat_template(prompt, True, True))
    output = tmp_path / "result"
    summary, plain = run(source, "fixture", output, fixture, lambda *args: None,
                         workers=workers, multi_turn=False)
    assert summary["counts"]["conversations"] == 270
    assert summary["counts"]["multi_turn_conversations"] == 0
    assert summary["counts"]["tokenized_requests"] == 269
    assert summary["counts"]["excluded_message_rows"] == 1
    assert summary["counts"].get("missing_group_key", 0) == 0
    assert summary["counts"].get("prompts_with_incomplete_history", 0) == 0
    assert summary["statistics"]["turns"]["min"] == summary["statistics"]["turns"]["max"] == 1
    assert summary["assumptions"]["grouping"] == ["row_no"]
    assert "Multi-turn analysis disabled" in plain
    with (output / "turns.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for i, row in enumerate(rows, 1):
        assert int(row["row_no"]) == int(row["conversation"]) == i
        assert row["turn"] == "1"
        for metric in ("gap_seconds", "gap_requests", "previous_output_tokens", "prompt_growth_tokens"):
            assert row[metric] == ""
            assert summary["statistics"][metric]["count"] == 0
        assert row["global_request_rank"] == ""
        if i in expected:
            assert int(row["prompt_tokens"]) == expected[i]
            assert row["history_complete"] == "1"
    assert rows[4]["error"] == "invalid_timestamp"
    assert rows[2]["prompt_tokens"] == ""


def test_independent_requests_only_require_history_column(tmp_path):
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["history"])
        writer.writerow([json.dumps(message("hello", "answer"))])
    summary, _ = run(source, "fixture", tmp_path / "single", Tokenizer(), lambda *args: None, multi_turn=False)
    assert summary["counts"]["tokenized_requests"] == 1
    assert summary["counts"].get("invalid_timestamp", 0) == 0
    with pytest.raises(ValueError, match="CSV missing columns"):
        run(source, "fixture", tmp_path / "multi", Tokenizer(), lambda *args: None)


@pytest.mark.parametrize("workers", [1, 2])
def test_end_to_end_interleaving_ties_and_missing_data(tmp_path, workers):
    path = tmp_path / "input.csv"
    def row(user, context, seconds, history):
        return [user, context, f"2026-08-01 00:00:{seconds:02}", history]
    records = [
        row("a", "x", 10, json.dumps(message("三", "yes"))),  # deliberately out of order
        row("b", "x", 0, json.dumps(message("b", ""))),
        row("a", "x", 0, json.dumps(message("a", "one"))),
        row("c", "other", 5, "broken"),  # malformed messages still count as traffic
        row("a", "y", 7, json.dumps(message("separate", "s"))),
        row("a", "x", 10, json.dumps(message("last"))),  # tied timestamps: row order
        row("a", "x", 20, "broken"),
        row("a", "x", 30, json.dumps(message("after", "reply"))),
        ["z", "x", "not a date", json.dumps(message("bad date"))],
        row("", "x", 8, json.dumps(message("missing key"))),
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        writer.writerows(records)
    out = tmp_path / "report"
    tokenizer = Tokenizer()
    summary, plain = run(path, "fixture", out, tokenizer, lambda *args: None, workers=workers)
    with (out / "turns.csv").open() as handle:
        rows = {int(row["row_no"]): row for row in csv.DictReader(handle)}
    assert rows[1]["gap_requests"] == "3"  # c, a/y, missing-key request
    assert rows[1]["gap_seconds"] == "10.0"
    assert rows[6]["gap_requests"] == "0"
    assert rows[6]["gap_seconds"] == "0.0"
    assert rows[3]["gap_seconds"] == ""
    assert rows[1]["user_tokens"] == "3"  # UTF-8 fixture tokens, not characters
    expected = message("a", "one") + message("三")
    exact = len(tokenizer.apply_chat_template(expected, True, True))
    assert int(rows[1]["prompt_tokens"]) == exact
    assert int(rows[1]["prompt_growth_tokens"]) == exact - int(rows[3]["prompt_tokens"])
    assert rows[6]["output_tokens"] == ""
    assert rows[2]["output_tokens"] == "0"
    assert rows[8]["history_complete"] == "0"
    assert rows[8]["prompt_growth_tokens"] == ""
    assert rows[9]["conversation"] == ""
    assert rows[10]["conversation"] == ""
    assert summary["counts"]["conversations"] == 4
    assert summary["counts"]["multi_turn_conversations"] == 1
    assert summary["statistics"]["turns"]["max"] == 5
    assert summary["statistics"]["gap_requests"]["count"] == 4
    assert summary["counts"]["timestamp_ties_extra_rows"] == 2
    assert summary["counts"]["ungroupable_rows"] == 2
    assert "P50 = median" in plain and "\033" not in plain
    assert (out / "summary.json").exists()
    assert (out / "by_turn.csv").exists()
    assert not list(out.glob(".conversation-staging-*"))
    assert "missing key" not in (out / "turns.csv").read_text()
    with pytest.raises(FileExistsError):
        run(path, "fixture", out, tokenizer, lambda *args: None)


def test_cli_with_local_huggingface_tokenizer(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("USE_TORCH", "0")
    monkeypatch.setenv("USE_TF", "0")
    monkeypatch.setenv("USE_FLAX", "0")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "user": 1, "assistant": 2, "hello": 3, "reply": 4, "next": 5, ":": 6},
        unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    try:
        tokenizer_class = getattr(transformers, "TokenizersBackend", transformers.PreTrainedTokenizerFast)
    except (ImportError, RuntimeError) as error:
        pytest.skip(f"Local Hugging Face tokenizer backend cannot initialize: {error}")
    tokenizer = tokenizer_class(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    model = tmp_path / "tokenizer"
    tokenizer.save_pretrained(model)
    path = tmp_path / "input.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "context_id", "create_date", "history"])
        for i, messages in enumerate([message("hello", "reply"), message("next")]):
            writer.writerow(["a", "x", f"2026-08-01 00:00:0{i}", json.dumps(messages)])
    out = tmp_path / "result"
    assert main([str(path), "--model", str(model), "--output-dir", str(out), "--color", "always",
                 "--workers", "1"]) == 0
    captured = capsys.readouterr()
    assert "\033[1;36m" in captured.out
    assert "Reports saved to:" in captured.out
    with (out / "turns.csv").open() as handle:
        turns = list(csv.DictReader(handle))
    expected = len(tokenizer.apply_chat_template(message("hello", "reply") + message("next"),
                                                 tokenize=True, add_generation_prompt=True, return_dict=False))
    assert int(turns[1]["prompt_tokens"]) == expected
    assert "\033" not in (out / "report.txt").read_text()
