import csv
import json
import sqlite3
import sys
import types

import pytest

from tools.analyze_conversations import distribution, main, parse_history, run, timestamp


class Tokenizer:
    """Deterministic tokenizer with non-additive template overhead."""
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode("utf-8"))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return self.encode(self.get_chat_template() + json.dumps(messages, ensure_ascii=False) + "assistant:")

    def get_chat_template(self):
        return "fixture-template:"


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


@pytest.mark.parametrize("color", ["always", "never", "auto"])
def test_cli_output_and_offline_loading(tmp_path, capsys, monkeypatch, color):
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
                 "--color", color]) == 0
    captured = capsys.readouterr()
    assert ("\033[1;36m" in captured.out) == (color == "always")
    assert "Reports saved to:" in captured.out
    assert "\033" not in (out / "report.txt").read_text()


def test_end_to_end_interleaving_ties_and_missing_data(tmp_path):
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
    summary, plain = run(path, "fixture", out, tokenizer, lambda *args: None)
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
    assert main([str(path), "--model", str(model), "--output-dir", str(out), "--color", "always"]) == 0
    captured = capsys.readouterr()
    assert "\033[1;36m" in captured.out
    assert "Reports saved to:" in captured.out
    with (out / "turns.csv").open() as handle:
        turns = list(csv.DictReader(handle))
    expected = len(tokenizer.apply_chat_template(message("hello", "reply") + message("next"),
                                                 tokenize=True, add_generation_prompt=True))
    assert int(turns[1]["prompt_tokens"]) == expected
    assert "\033" not in (out / "report.txt").read_text()
