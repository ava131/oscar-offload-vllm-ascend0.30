"""Publication fusion preserves the V4 final-round and inverse contract.

CPU host doubles only; device bit parity is an independent CANN/NPU gate.
"""
import pytest
import torch

from oscar_ascend.integration.official_math import (
    finalize_output, finalize_rounded_output, guard_final_output,
)
from oscar_ascend.integration.runtime_api import OscarReadinessError
from test_official_runtime import Ops, state, workspace


@pytest.mark.parametrize("copy_elision", [False, True])
@pytest.mark.parametrize("kind", ["bf16", "fp32", "strided", "inverse_alias"])
def test_copy_elision_only_removes_safe_bf16_copy(monkeypatch, copy_elision, kind):
    torch.manual_seed(17)
    w = workspace(n=3, d=64)
    s = state(w)
    value = torch.randn(3, 6, 64).bfloat16()
    if kind == "fp32":
        value = value.float() + .001
    elif kind == "strided":
        value = value.transpose(0, 1).contiguous().transpose(0, 1)
        assert not value.is_contiguous()
    elif kind == "inverse_alias":
        w.query_rot_bf16.copy_(value)
        value = w.query_rot_bf16
    expected = torch.matmul(value.bfloat16(), s.rotation_v_bf16.T)
    lse = torch.randn(3, 6)
    output = torch.empty(3, 6, 64, dtype=torch.bfloat16)
    pointers = [x.data_ptr() for x in (w.query_input, w.query_rot_bf16, w.final_status, w.final_lse)]
    copies = []
    original = torch.Tensor.copy_

    def copy_(self, source, *args, **kwargs):
        if self.data_ptr() == w.query_input.data_ptr():
            copies.append(source.dtype)
        return original(self, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    finalize_output(Ops(), s, value, lse, output, copy_elision=copy_elision)
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
    assert len(copies) == (0 if copy_elision and kind == "bf16" else 1)
    assert pointers == [x.data_ptr() for x in (w.query_input, w.query_rot_bf16, w.final_status, w.final_lse)]


def test_fused_round_helper_matches_previous_postmerge_path():
    torch.manual_seed(23)
    w = workspace(n=2, d=128)
    s = state(w)
    merged = torch.randn(2, 6, 128)
    lse = torch.randn(2, 6)
    expected = torch.empty_like(w.query_input)
    actual = torch.empty_like(expected)
    finalize_output(Ops(), s, merged, lse, expected)
    # Models the new kernel's only changed output: its FP32 accumulator is
    # rounded once, at publication, into the same fixed query_input arena.
    w.query_input.copy_(merged)
    finalize_rounded_output(Ops(), s, w.query_input, lse, actual)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("kind", ["fp32", "strided", "inverse_alias"])
def test_rounded_helper_rejects_invalid_direct_input(kind):
    w = workspace(n=2, d=64)
    s = state(w)
    value = torch.ones_like(w.query_input)
    if kind == "fp32":
        value = value.float()
    elif kind == "strided":
        value = value.transpose(0, 1).contiguous().transpose(0, 1)
    else:
        value = w.query_rot_bf16
    with pytest.raises(OscarReadinessError, match="disjoint contiguous BF16"):
        finalize_rounded_output(Ops(), s, value, torch.zeros(2, 6), torch.empty_like(w.query_input))


def test_elision_retains_final_inverse_failure_guard(monkeypatch):
    from oscar_ascend.integration import guard_diag
    monkeypatch.setenv("OSCAR_GUARD_HOST_SYNC", "1")
    monkeypatch.setattr(guard_diag, "_ENABLED", None)
    try:
        w = workspace(n=1, d=64)
        s = state(w)
        s.rotation_v_bf16.fill_(float("nan"))
        finalize_output(Ops(), s, torch.ones_like(w.query_input), torch.zeros(1, 6),
                        torch.empty_like(w.query_input), copy_elision=True)
        assert w.final_status.eq(2).all()
        with pytest.raises(RuntimeError, match="final inverse trap"):
            guard_final_output(Ops(), s, 1, capture=True)
    finally:
        monkeypatch.setattr(guard_diag, "_ENABLED", None)


def test_target_probe_keeps_raw_exceptional_values_and_exact_bit_gate():
    from tools.probe_merge_bf16 import _assert_bits, _fixture
    partial, lse = _fixture(64, 3, torch)
    assert partial.shape == (17, 3, 64) and lse.shape == (17, 3)
    bits = partial.view(torch.int32)
    assert bits[5, 0, 0] == 0x7FC12345 and bits[5, 0, 1] == 0x7FA12345
    assert partial[15, 0].sum() == torch.finfo(torch.float32).max
    assert partial[15, 0, 0].bfloat16().isinf()
    assert lse[12, 1] == -1000
    _assert_bits(partial, partial.clone(), "unchanged", torch)
    changed = partial.clone()
    changed.view(torch.int32)[5, 0, 0] = 0x7FC54321
    with pytest.raises(AssertionError, match="raw bits differ"):
        _assert_bits(partial, changed, "NaN payload", torch)
