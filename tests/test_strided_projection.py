"""V4 projection inputs, including fused-QKV slices and workspace aliases."""

import sys
from types import SimpleNamespace

import pytest
import torch

from oscar_ascend.integration.official_math import project_inputs, rotate_inputs
from test_center_runtime import centered_state
from test_official_runtime import Ops


@pytest.mark.parametrize("current_only", [False, True])
def test_split_kv_skips_explicit_copy_and_preserves_bf16_rotation(current_only):
    w, state = centered_state(n=8)
    rng = torch.Generator().manual_seed(801)
    fused = torch.randn(10, 3584, generator=rng, dtype=torch.bfloat16)
    # Nonzero token offset also occurs when an eager suffix follows a prefix.
    q, k, v = fused[2:, :1536], fused[2:, 3072:3328], fused[2:, 3328:]
    slots = torch.arange(8)
    state.rotation_k_bf16 = torch.randn(256, 256, generator=rng).bfloat16()
    state.rotation_v_bf16 = torch.randn(256, 256, generator=rng).bfloat16()

    baseline = project_inputs(state, None, q, k, v, 6, 1, 256, allow_strided=False)
    expected = [t.clone() for t in rotate_inputs(Ops(), state, *baseline, slots, current_only=current_only)]
    w.key_input.fill_(42)
    w.value_input.fill_(43)
    projected = project_inputs(state, None, q, k, v, 6, 1, 256, allow_strided=True)
    assert projected[0].data_ptr() == w.query_input.data_ptr()
    assert projected[1].data_ptr() == k.data_ptr()
    assert projected[2].data_ptr() == v.data_ptr()
    assert projected[2].stride(0) == 3584
    assert torch.all(w.key_input == 42) and torch.all(w.value_input == 43)
    actual = rotate_inputs(Ops(), state, *projected, slots, current_only=current_only)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


def test_unsupported_row_layout_uses_existing_contiguous_buffer():
    w, _ = centered_state(n=4)
    fused = torch.arange(4 * 768).reshape(4, 768).bfloat16()
    aliases_query_scratch = w.query_input.view(4, -1)[:, :256]
    # The workspace uses empty buffers. Give the alias finite, distinct rows.
    aliases_query_scratch.copy_(fused[:, :256])
    for source in (fused[:, 1:257], fused[:, :512:2], fused[:1, :256].expand(4, -1),
                   fused.as_strided((4, 256), (128, 1)),
                   fused.as_strided((4, 256), (321, 1)), aliases_query_scratch):
        projected = w.projection(source, w.key_input, 4, 1, 256, allow_strided=True)
        assert projected.data_ptr() == w.key_input.data_ptr()
        assert torch.equal(projected.view(4, 256), source)


@pytest.mark.parametrize("enabled,routes,avoided", [
    (False, ("copied", "contiguous", "copied"), 0),
    (True, ("copied", "contiguous", "bypass"), 4 * 256 * 2),
])
def test_observed_route_counts_only_avoided_explicit_copies(monkeypatch, enabled, routes, avoided):
    w, state = centered_state(n=4)
    state.attention_counters = object()
    recorded = []
    observer = SimpleNamespace(record_projection=lambda *args: recorded.append(args))
    monkeypatch.setitem(sys.modules, "oscar_ascend.attention_observation", observer)
    fused = torch.ones(4, 3584, dtype=torch.bfloat16)
    metadata = object()
    k = torch.ones_like(w.key_input)
    project_inputs(state, metadata, fused[:, :1536], k, fused[:, 3328:],
                   6, 1, 256, allow_strided=enabled)
    assert recorded == [(state, metadata, *routes, avoided)]


def test_strided_rotation_gate_requires_npu():
    from tools.probe_strided_projection import stride_rotation_gate
    with pytest.raises(ValueError, match="requires NPU"):
        stride_rotation_gate(torch, torch.device("cpu"))
