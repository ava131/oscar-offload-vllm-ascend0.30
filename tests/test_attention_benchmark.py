import json
import sys
import threading
from itertools import combinations

import pytest

from oscar_ascend.attention_options import FLAGS, writer_flags, writer_selection
from tools import attention_benchmark as bench
from tools.phase import atomic_json
from tools.serving_variants import variant_config


TABLE = """│ Benchmark Duration │ total │ 2000.00 ms │
│ Total Requests │ total │ 2 │
│ Failed Requests │ total │ 0 │
│ Success Requests │ total │ 2 │
│ Total Input Tokens │ total │ 65536 │
│ Total Generated Tokens │ total │ 1024 │"""


@pytest.mark.parametrize("rows", [s for n in range(4) for s in combinations(FLAGS, n)])
def test_independent_candidate_options(rows):
    option = ",".join(map(str, rows)) or "none"
    config = variant_config({}, "candidate", attention_opts=option)
    assert [r for r, flag in FLAGS.items() if config[flag]] == list(rows)
    assert writer_flags(config) == (3 in rows) + 2 * (4 in rows)
    assert writer_selection(config) == ("store_aligned_int2_runs_out" if set(rows) & {3, 4}
                                        else "store_aligned_int2_out")
    assert not any(variant_config(config, "native")[flag] for flag in FLAGS.values())


@pytest.mark.parametrize("option", ["", "1,2", "3,3"])
def test_invalid_candidate_options(option):
    with pytest.raises(ValueError, match="attention-opts"):
        variant_config({}, "candidate", attention_opts=option)


def test_candidate_launchers_pass_independent_options(capsys):
    from tools import install_serve, observe_serve
    for entry in (install_serve.main, observe_serve.main):
        assert entry(["--variant", "candidate", "--plan", "--attention-opts", "2,4"]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert [plan["optimizations"][s] for s in
                ("strided_projection", "skip_negative_slots", "coalesce_history_writes")] == [True, False, True]


def test_benchmark_time_and_counts():
    assert bench.benchmark_metrics(TABLE.splitlines()) == dict(
        duration_s=2, output_tok_s=512, requests=2, failed=0, success=2,
        generated_tokens=1024, input_tokens=65536)
    assert bench.benchmark_metrics(["[client] " + line for line in TABLE.splitlines()])["duration_s"] == 2
    for table in (TABLE + "\n" + TABLE, TABLE.replace("2000.00 ms", "nan s"),
                  TABLE.replace("│ Failed Requests", "│ Missing"), TABLE.replace("Requests │ total │ 2", "Requests │ total │ 0")):
        with pytest.raises(ValueError):
            bench.benchmark_metrics(table.splitlines())


@pytest.mark.parametrize("worker_fields,expected", [
    ({"layer": "model.layers.3.self_attn.attn", "tp_rank": 0}, "layer=model.layers.3.self_attn.attn tp_rank=0"),
    ({"observation_error": "sample_layer_unavailable"}, "coverage=unavailable reason=sample_layer_unavailable"),
])
def test_client_window_with_shared_service(tmp_path, capsys, worker_fields, expected):
    atomic_json(tmp_path / "attention-observation.json", {"run_id":"service-A", "schema":1})
    def service():
        start = bench.wait_for(tmp_path/"attention-begin.json", {"run_id":"service-A"}, 10)
        atomic_json(tmp_path/"attention-ready.json", {**start, "status":"ready", **worker_fields})
        end = bench.wait_for(tmp_path/"attention-end.json", start, 10)
        assert end["duration_s"] == 2 and end["status"] == "complete"
        status = "unavailable" if "observation_error" in worker_fields else "complete"
        atomic_json(tmp_path/"attention-summary.json", {**start, "status":status})
    worker = threading.Thread(target=service, daemon=True)
    worker.start()
    assert bench.main(["--run-dir", str(tmp_path), "--", sys.executable, "-c", f"print({TABLE!r})"]) == 0
    worker.join(10)
    assert not worker.is_alive()
    end = json.loads((tmp_path/"attention-end.json").read_text())
    output = capsys.readouterr().out
    handshake = (f"AISBENCH_OBSERVATION run_id=service-A benchmark_id={end['benchmark_id']} "
                 f"{expected} serve_log={tmp_path / 'serve.log'}")
    assert output.index(handshake) < output.index(TABLE)
    assert end["output_tok_s"] == 512
    assert (tmp_path/f"aisbench-{end['benchmark_id']}.log").read_text().strip() == TABLE


def test_failed_sample_reports_worker_error_without_inventing_route_evidence():
    from oscar_ascend.attention_receipt import make_summary

    receipt = {**bench.benchmark_metrics(TABLE.splitlines()), "run_id": "A", "benchmark_id": "B",
               "status": "complete"}
    summary = make_summary(receipt, {"error": "sample_layer_unavailable"}, 2,
                           dict.fromkeys(("2", "3", "4"), True))
    assert summary["coverage_errors"] == ["sample_layer_unavailable"]
    assert summary["coverage"] == dict.fromkeys(("2", "3", "4"), "unavailable")
    assert summary["benchmark"]["duration_s"] == 2
    assert all(summary[f"opt{i}"] is None for i in "234")
