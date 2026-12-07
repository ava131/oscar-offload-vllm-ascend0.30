"""Archive #130/#171: host tests for route evidence and AISBench comparisons."""
import json
from types import SimpleNamespace

import pytest

from oscar_ascend.integration import current_fia_stats as route
from tools.compare_current_fia import compare, main, parse_client, parse_service


def config(mode):
    return {"mode": mode, "qualification": "control" if mode == "v1" else "passed",
            "implementation": "test-commit", "control_config_sha256": "test-config"}


def summary(mode, calls, final=True):
    return {"mode": mode, "rank": 0, "pid": 321, "layer_calls": {"main": calls, "mtp": {}},
            "final": final}


def lines(mode, calls=None, final=True):
    return ["[oscar-fia] CONFIG " + json.dumps(config(mode)),
            "(worker 321) [oscar-fia] SUMMARY " + json.dumps(summary(mode, calls or {}, final))]


BENCH = """
Task [vllm-api-stream-chat/gsm8k_228]
Seed: 1
Warmup size is 0, skip
Traffic request rate: 0 RPS with burstiness 1.0.
Debug mode, run with concurrency: 32
Api infer task time elapsed: 99.0 s
│ Benchmark Duration       │ total   │ 12,000 ms    │
│ TTFT                     │ total   │ 2.00 s       │ 100 ms │ 3 s │
│ TPOT                     │ total   │ 500.0 us     │ 400 us │ 800 us │
│ Total Input Tokens       │ total   │ 10000        │
│ Total Generated Tokens   │ total   │ 1000         │
│ Success Requests         │ total   │ 10           │
│ Failed Requests          │ total   │ 0            │
"""


def test_measured_client_and_cumulative_worker_pair(tmp_path, capsys):
    control, candidate = tmp_path / "old", tmp_path / "new"
    c_server, v_server = tmp_path / "c-serve", tmp_path / "v-serve"
    first = "[2026-12-05 01:00:00,000] [ais_bench] [INFO] Starting\n"
    second = first.replace("01:00", "02:00")
    control.write_text(first + BENCH)
    candidate.write_text(second + BENCH.replace("12,000 ms", "10.0 s"))
    c_server.write_text("\n".join(lines("c", {"ragged_v2": 8})) + "\n"
                        "[oscar-stats] cache total: local_tokens=4000 fresh_tokens=6000 external_tokens=0")
    v_server.write_text("\n".join(lines("v1", {"ragged_v1": 7})) + "\n"
                        "[oscar-stats] cache total: local_tokens=4100 fresh_tokens=5900 external_tokens=0")
    args = ["--control", str(control), str(v_server), "--candidate", str(candidate), str(c_server)]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "saved_s=2.00 reduction=16.67%" in output
    assert "service_ragged_v2_layer_calls=8" in output and "unverified=" not in output
    assert "local_tokens=4100/4000" in output
    assert parse_client(BENCH.splitlines()).metrics["tpot"] == .0005
    newctrl, newcand = tmp_path / "old2", tmp_path / "new2"
    newctrl.write_text(second + BENCH.replace("12,000 ms", "11,000 ms"))
    newcand.write_text(first + BENCH.replace("12,000 ms", "10,000 ms"))
    c2_server, v2_server = tmp_path / "c2-serve", tmp_path / "v2-serve"
    c2_server.write_text(c_server.read_text())
    v2_server.write_text(v_server.read_text())
    assert main(args + ["--control", str(newctrl), str(v2_server), "--candidate", str(newcand), str(c2_server)]) == 0
    result = capsys.readouterr().out
    assert "pairs=2 observed_wall_faster_pairs=2 median_saved_s=1.50" in result
    assert "client_start_orders=C_first,control_first" in result
    assert main(args + args) == 2 and "reused" in capsys.readouterr().err


def test_scalar_metrics_and_conflicts():
    text = """Benchmark Duration (s): 10
    TTFT mean: 55 ms
    TPOT mean: 10 us
    Success Requests: 10
    Failed Requests: 0
    Total Input Tokens: 10,000
    Total Generated Tokens: 100"""
    data = parse_client(text.splitlines())
    assert data.metrics["input"] == 10000 and data.metrics["wall"] == 10
    table = text.replace("TTFT mean: 55 ms", "| Mean TTFT (ms) | 55 |\nP99 TTFT: 99 ms")
    assert parse_client(table.splitlines()).metrics["ttft"] == .055
    with pytest.raises(ValueError, match="multiple"):
        parse_client((text+"\n"+text).splitlines())
    with pytest.raises(ValueError, match="no time unit"):
        parse_client(text.replace("(s):", ":").splitlines())
    for field, value in (("concurrency: 32", "concurrency: 31"), ("Seed: 1", "Seed: 2"),
                         ("1000 ", "900 "), ("gsm8k_228", "other")):
        with pytest.raises(ValueError, match="mismatch"):
            compare((parse_client(BENCH.splitlines()), parse_service(lines("v1"))),
                    (parse_client(BENCH.replace(field, value).splitlines()), parse_service(lines("c"))))


def test_incomplete_and_zero_evidence():
    row = parse_client(BENCH.splitlines())
    for fin, expected in ((True, "ragged_path_uncovered"), (False, "service_ragged_v2_layer_calls=0+")):
        text, _ = compare((row, parse_service(lines("b", {"ragged_v1": 3}))),
                          (row, parse_service(lines("c", {"single_v2": 3}, fin))))
        assert expected in text
        assert ("final_coverage" in text) == (not fin)
    text, _ = compare((row, parse_service([])), (row, parse_service([])))
    assert "service_ragged_v2_layer_calls=unknown" in text and "unverified=" in text
    assert "cache_lifetime=unknown" in text


def test_rejects_mismatched_worker_evidence():
    with pytest.raises(ValueError, match="unexpected"):
        parse_service(lines("b", {"ragged_v2": 2}))
    with pytest.raises(ValueError, match="decreasing"):
        parse_service(lines("c", {"ragged_v2": 3}, False) + lines("c", {"ragged_v2": 1})[1:])
    with pytest.raises(ValueError, match="multiple FIA"):
        parse_service(lines("c") + lines("c"))


@pytest.mark.parametrize("rank", [0, 1])
def test_worker_lifetime(tmp_path, monkeypatch, capsys, rank):
    target = tmp_path / "cfg.json"
    target.write_text('{"current_fia_mode":"c"}')
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    monkeypatch.setenv("OSCAR_TARGET_CONFIG", str(target))

    class Worker:
        def init_device(self):
            return 4

        def shutdown(self):
            return 5

    def patch(cls, name, wrapper):
        setattr(cls, name, wrapper(getattr(cls, name)))

    route.install_worker_hooks(SimpleNamespace(NPUWorker=Worker), patch)
    worker = Worker()
    worker.rank = rank
    assert worker.init_device() == 4
    if rank == 0:
        route._counts.snapshot()  # Include a zero-eligible first interval.
        route._counts.snapshot()  # No duplicate unchanged heartbeat.
    for stage, ends in (("main", (17,)), ("main", (17, 34)), ("mtp", (17, 50))):
        route.record_current_fia(mode="c", stage=stage, lengths=ends, api="v2")
    assert worker.shutdown() == 5
    rows = capsys.readouterr().out.splitlines()
    if rank == 0:
        assert len(rows) == 2
        service = parse_service(rows)
        assert service.calls["mtp", "ragged_v2"] == 1 and service.final
        assert service.calls["main", "single_v2"] == service.calls["main", "equal_v2"] == 1
    else:
        assert not rows
