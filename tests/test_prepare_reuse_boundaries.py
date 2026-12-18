"""CPU tests for candidate boundary views and same-forward offset reuse."""
from copy import copy
from dataclasses import replace
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.metadata import OscarMetadata
from oscar_ascend.integration.mixed_decode_split import dispatch_mixed_decode, plan_mixed_decode
from oscar_ascend.integration.prepare_reuse import (
    partition_query_starts, remember_prepared, reused_slots,
)


@pytest.fixture
def batch(monkeypatch):
    starts = torch.tensor([0, 4, 8, 520, 535], dtype=torch.int32)
    owner = OscarMetadata(
        starts, torch.tensor([40, 41, 600, 15]), torch.zeros(4, 5, dtype=torch.int32),
        torch.arange(535), 4, 535, 512, 600, num_input_tokens=535,
        current_cumulative=(4, 8, 520, 535), query_start_loc_cpu=starts.clone(),
        mixed_decode_split=True)
    context = NS(attn_metadata={f"full{i}": owner for i in range(16)},
                 cudagraph_runtime_mode=NS(name="NONE"))
    native = NS(get_forward_context=lambda: context, is_forward_context_available=lambda: True)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", native)
    return owner, context, native


def test_16_mixed_layers_keep_guard_and_exact_bytes_with_one_rebase(batch, monkeypatch):
    owner, context, _ = batch
    records, guards, subtractions = [], [], []
    original = torch.Tensor.__sub__
    def observe(tensor, other):
        if tensor.ndim == 1 and tensor.untyped_storage().data_ptr() == owner.query_start_loc.data_ptr():
            subtractions.append(other)
        return original(tensor, other)
    monkeypatch.setattr(torch.Tensor, "__sub__", observe)
    workspace = NS(store_status=torch.empty(0, dtype=torch.int32), validate=lambda *args: None)
    provider = NS(config={"experimental_official_math": True},
                  layer_state=lambda name: NS(workspace=workspace),
                  ops=NS(status_guard=lambda *statuses: guards.append(statuses)))
    impl = NS(num_heads=6, num_kv_heads=1, head_size=256, provider=provider,
              forward=lambda *args, **kw: records.append(args[-1]))
    q = torch.empty(535, 1)
    plan = plan_mixed_decode(owner, 535, immutable_starts=True)
    with torch.inference_mode():
        for enabled in (False, True):
            for name in context.attn_metadata:
                dispatch_mixed_decode(impl, NS(layer_name=name), q, q, q, None, owner, q,
                                      plan, prepare_reuse=enabled)
    assert len(guards) == 32 and all(torch.count_nonzero(g[0]) == 0 for g in guards)
    assert subtractions == [0, 8] * 16 + [8]
    assert len(records) == 64
    for before, after in zip(records[:32], records[32:]):
        assert torch.equal(before.query_start_loc.view(torch.uint8), after.query_start_loc.view(torch.uint8))
        assert before.current_cumulative == after.current_cumulative
    assert all(m.query_start_loc.data_ptr() == owner.query_start_loc.data_ptr() for m in records[32::2])
    assert all(m.query_start_loc is records[33].query_start_loc for m in records[33::2])
    # A tracked mutation inside the suffix may preserve both split endpoints.
    long = records[33]
    geometry = (527, 6, 1, 64, 256, 1)
    stream = torch.cpu.current_stream()
    remember_prepared(workspace, long, "full0", geometry, stream, long.slot_mapping, context)
    owner.query_start_loc[3] += 1
    assert reused_slots(workspace, long, "full1", geometry, stream, context) is None


@pytest.mark.parametrize("cut", [0, 4])
def test_current_suffix_reuses_only_starts_not_per_layer_work(batch, monkeypatch, cut):
    from oscar_ascend.integration import current_only_dispatch as dispatch
    from oscar_ascend.integration.current_only_plan import plan_current_suffix
    from test_official_runtime import Ops, state, workspace
    _, context, _ = batch
    n, h, d = 7, 6, 256
    starts = torch.tensor([0, 4, n], dtype=torch.int32)
    lengths = torch.tensor([4 if cut == 0 else 64, 3], dtype=torch.int32)
    plan = plan_current_suffix(starts.tolist(), lengths.tolist(), actual_tokens=n, padded_tokens=n)
    owner = OscarMetadata(starts, lengths, torch.zeros(2, 1, dtype=torch.int32), torch.arange(n),
                          2, n, 4, 64, current_cumulative=(4, n), current_only_plan=plan,
                          num_input_tokens=n, query_start_loc_cpu=starts.clone())
    context.attn_metadata = {"a": owner, "b": owner}
    w = workspace(n=n)
    w.tasks = torch.empty(n * 3, 16, dtype=torch.int64)
    w.attention_status = torch.empty(n * 3, 2, dtype=torch.int32)
    w.positions = torch.empty(n, dtype=torch.int64)
    w.merge_status = torch.empty(n, h, dtype=torch.int32)
    w.lse = torch.empty(n, h)
    s = state(w)
    s.snapshots.recent_tokens = 256
    prepared, stored, prefixes = [], [], []
    class CurrentOps(Ops):
        def prepare_official_attention_tasks_out(self, boundaries, lens, slots, tasks, pos, *attrs):
            prepared.append(boundaries)
            tasks.zero_()
            pos.zero_()
        def store_aligned_int2_out(self, rk, rv, wk, wv, *args):
            stored.append(rk.shape[0])
            args[6].zero_()
    config = dict(experimental_official_math=True, experimental_prepare_reuse=True, current_fia_mode="c")
    impl = NS(num_heads=h, num_kv_heads=1, head_size=d, scale=d**-.5,
              provider=NS(config=config, ops=CurrentOps(), layer_state=lambda _: s),
              forward=lambda *args, **kw: prefixes.append(args[-1].num_actual_tokens))
    def fia(q, k, v, cumulative, *, output, lse, **kwargs):
        assert cumulative == plan.cumulative
        return output.zero_(), lse.zero_()
    monkeypatch.setattr(dispatch, "current_fia_v2_out", fia)
    monkeypatch.setattr(dispatch, "guard_current_slots", lambda ops, status, *args: status.zero_())
    q = torch.zeros(n, h*d, dtype=torch.bfloat16)
    kv = torch.zeros(n, d, dtype=torch.bfloat16)
    for name in context.attn_metadata:
        dispatch.dispatch_current_suffix(impl, NS(layer_name=name), q, kv, kv, None,
                                         owner, torch.empty_like(q), plan)
    assert prefixes == ([cut, cut] if cut else [])
    assert stored == [n-cut, n-cut] and len(prepared) == 2
    assert prepared[0].data_ptr() == prepared[1].data_ptr()
    assert (prepared[0].data_ptr() == starts.data_ptr()) == (cut == 0)
    assert torch.equal(prepared[0], starts[plan.prefix_requests:] - cut)


@pytest.mark.parametrize("change", [
    "source", "result", "boundary_tuple", "rebind", "owner", "context", "stream",
    "layer", "span", "capture", "profile", "graph", "unregistered", "absent",
])
def test_nonzero_rebase_requires_a_single_unchanged_lease(batch, monkeypatch, change):
    owner, context, native = batch
    first = partition_query_starts(owner, "full0", 2, 4, 8, enabled=True)
    second = partition_query_starts(owner, "full1", 2, 4, 8, enabled=True)
    assert first is second
    name, end = "full2", 4
    if change == "source":
        owner.query_start_loc[3] += 1
    elif change == "result":
        first.fill_(-1)
    elif change == "boundary_tuple":
        object.__setattr__(owner, "current_cumulative", tuple(list(owner.current_cumulative)))
    elif change == "rebind":
        object.__setattr__(owner, "query_start_loc", owner.query_start_loc.clone())
    elif change == "owner":
        owner = replace(owner)
        context.attn_metadata[name] = owner
    elif change == "context":
        new_context = copy(context)
        native.get_forward_context = lambda: new_context
    elif change == "stream":
        monkeypatch.setattr(torch.cpu, "current_stream", lambda device: object())
    elif change == "layer":
        name = "full0"
    elif change == "span":
        end = 3
    elif change == "capture":
        context.capturing = True
    elif change == "profile":
        context.in_profile_run = True
    elif change == "graph":
        context.cudagraph_runtime_mode = NS(name="FULL")
    elif change == "unregistered":
        context.attn_metadata[name] = replace(owner)
    elif change == "absent":
        native.is_forward_context_available = lambda: False
    third = partition_query_starts(owner, name, 2, end, 8, enabled=True)
    assert first is not third
    assert torch.equal(third, owner.query_start_loc[2:end+1] - 8)


@pytest.mark.parametrize("change", ["draft", "capture", "dummy", "disabled", "stride", "untracked"])
def test_unproven_inputs_take_original_path(batch, change):
    owner, context, _ = batch
    if change == "draft":
        owner = replace(owner, is_draft=True, first_draft_current_only=True)
    elif change == "capture":
        owner = replace(owner, capture_origin=True)
    elif change == "dummy":
        owner = replace(owner, dummy_origin=True)
    elif change == "stride":
        owner = replace(owner, query_start_loc=owner.query_start_loc.repeat_interleave(2)[::2])
    elif change == "untracked":
        with torch.inference_mode():
            owner = replace(owner, query_start_loc=owner.query_start_loc.clone())
    context.attn_metadata = dict.fromkeys(context.attn_metadata, owner)
    enabled = change != "disabled"
    results = [partition_query_starts(owner, layer, 2, 4, 8, enabled=enabled)
               for layer in ("full0", "full1")]
    assert results[0] is not results[1]
    assert all(torch.equal(t, owner.query_start_loc[2:] - 8) for t in results)
    if change != "untracked":
        start = partition_query_starts(owner, "full0", 0, 2, 0, enabled=enabled)
        assert start.data_ptr() != owner.query_start_loc.data_ptr()
