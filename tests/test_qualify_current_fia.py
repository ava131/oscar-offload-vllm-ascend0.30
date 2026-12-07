"""Archive #55–69/#126/#148: serving requires matching per-card output/LSE evidence."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from tools import qualify_current_fia as qual


def _identity(mode="c", cards=(4, 5)):
    return {"mode": mode, "physical_devices": list(cards), "geometry": [6, 1, 256],
            "stack": {"torch-npu": "2.10.0.post7"}}


def _record(identity):
    cases = {}
    for name, lengths in qual.CASES.items():
        layout = "TND" if identity["mode"] == "c" else "BSND" if len(set(lengths)) == 1 else "v1"
        cases[name] = {"lengths": list(lengths), "layout": layout,
                       "checked_rows": sum(len(qual._query_rows(n)) for n in lengths),
                       "max_output_error_ratio": 0., "max_lse_error_ratio": 0.}
    return {"status": "passed", "identity": identity,
            "cards": {str(card): deepcopy(cases) for card in identity["physical_devices"]}}


@pytest.mark.parametrize("mode", ["b", "c"])
def test_certificate_checks_per_rank_shape_layout_and_release(mode):
    identity = _identity(mode)
    record = _record(identity)
    qual._verify(record, identity)
    with pytest.raises(RuntimeError, match="stale"):
        qual._verify(record, {**identity, "stack": {"torch-npu": "updated"}})
    for invalid in ["missing_card", "missing_case", "misrouted", "wrong_length", "incomplete_oracle"]:
        corrupt = deepcopy(record)
        case = corrupt["cards"]["5"]["long_ragged"]
        if invalid == "missing_card":
            del corrupt["cards"]["4"]
        elif invalid == "missing_case":
            del corrupt["cards"]["5"]["mask_boundary"]
        elif invalid == "misrouted":
            case["layout"] = "BSND"
        elif invalid == "wrong_length":
            case["lengths"] = [16384]
        else:
            case["checked_rows"] = 0
        with pytest.raises(RuntimeError):
            qual._verify(corrupt, identity)


def test_failed_requalification_invalidates_prior_record(tmp_path, monkeypatch):
    path = tmp_path / "proof.json"
    identity = _identity()
    path.write_text(json.dumps(_record(identity)))
    target = {"devices": identity["physical_devices"]}
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(qual, "_select_target_npu", lambda target: None)
    monkeypatch.setattr(qual, "_identity", lambda *args: identity)

    def fail(torch, identity):
        assert json.loads(path.read_text())["status"] == "running"
        raise RuntimeError("device rejected D256")

    monkeypatch.setattr(qual, "_run_cards", fail)
    qual.qualify(target, "c", path, check=True)
    with pytest.raises(RuntimeError, match="rejected D256"):
        qual.qualify(target, "c", path)
    assert json.loads(path.read_text())["status"] == "failed"
    with pytest.raises(RuntimeError, match="unsuccessful"):
        qual.qualify(target, "c", path, check=True)


@pytest.mark.parametrize("metric", ["max_output_error_ratio", "max_lse_error_ratio"])
@pytest.mark.parametrize("error", [float("nan"), float("inf"), 1.0001, -0.1])
def test_certificate_rejects_invalid_or_out_of_tolerance_measurement(metric, error):
    identity = _identity("c")
    record = _record(identity)
    record["cards"]["4"]["long_single"][metric] = error
    with pytest.raises(RuntimeError, match="invalid qualification"):
        qual._verify(record, identity)


def test_device_oracle_rejects_nan_and_uses_elementwise_relative_tolerance():
    tol = {"atol": .005, "rtol": .005}
    reference = torch.tensor([0., 100.])
    assert 0 < qual._error_ratio(torch, torch.tensor([.004, 100.25]), reference, tol) <= 1.
    with pytest.raises(AssertionError):
        qual._error_ratio(torch, torch.tensor([.006, 100.]), reference, tol)
    with pytest.raises(AssertionError):
        qual._error_ratio(torch, torch.tensor([float("nan")]), torch.tensor([float("nan")]), tol)


def test_missing_certificate_returns_actionable_exit_code(tmp_path, capsys):
    config = tmp_path / "target.json"
    config.write_text(json.dumps({"devices": [0], "current_fia_mode": "c"}))
    assert qual.main(["--target", str(config), "--mode", "c", "--check",
                      "--record", str(tmp_path / "absent.json")]) == 1
    assert "--qualify-current-fia c" in capsys.readouterr().err


def test_oracle_requires_boundaries_across_each_sequence():
    assert qual._query_rows(17) == list(range(17))
    assert {0, 1, 2047, 2048, 16383}.issubset(qual._query_rows(16384))
    assert sum(qual.CASES["long_ragged"]) == 16384


@pytest.mark.parametrize("mode, lengths, layout", [("c", (4, 7), "TND"), ("b", (7, 7), "BSND")])
def test_qualifier_detects_cross_request_or_lse_errors_on_every_head(monkeypatch, mode, lengths, layout):
    """Run the production V2 argument/output code with a CPU stand-in for the device op."""
    from oscar_ascend.integration import current_fia_v2

    corrupt = False

    def fake_fia(q, k, v, *, out, **kw):
        attention_out, softmax_lse = out
        assert kw["input_layout"] == layout and kw["return_softmax_lse"]
        outputs, lses = [], []
        start = 0
        for i, n in enumerate(lengths):
            qq, kk, vv = ((a[i] if layout == "BSND" else a[start:start+n]).float() for a in (q, k, v))
            scores = torch.einsum("qhd,kd->hqk", qq, kk[:, 0]) * kw["softmax_scale"]
            scores.masked_fill_(torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf)
            outputs.append(torch.einsum("hqk,kd->qhd", scores.softmax(-1), vv[:, 0]))
            row_lse = scores.logsumexp(-1)
            if corrupt and i == 1:
                row_lse[-1, 0] += 1.
            lses.append(row_lse if layout == "BSND" else row_lse.T)
            start += n
        attention_out.copy_(torch.cat(outputs).reshape_as(attention_out))
        softmax_lse.copy_(torch.cat(lses).reshape_as(softmax_lse))
        return attention_out, softmax_lse

    monkeypatch.setattr(current_fia_v2, "_out_op", lambda device: fake_fia)
    monkeypatch.setattr(current_fia_v2, "_causal_mask", lambda device: torch.ones(1, dtype=torch.bool))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    args = (torch, mode, torch.device("cpu"), (6, 1, 256), lengths, {"atol": .005, "rtol": .005}, 481)
    assert qual._run_case(*args)["checked_rows"] == sum(lengths)
    corrupt = True
    with pytest.raises(AssertionError):
        qual._run_case(*args)


def test_documented_branch_does_not_allow_cpu_certification(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(
        {"num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256}))
    target = {"model": str(model), "soc_version": "ascend910b4", "dtype": "bfloat16",
              "devices": [0, 1, 2, 3], "tensor_parallel_size": 4}
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: False), raising=False)
    with pytest.raises(RuntimeError, match="real visible NPU"):
        qual._identity(torch, target, "c")
