"""Eager attention for a proven zero-history suffix in the candidate preset.

Archive #126/#129/#142/#148/#155 and D.4: a proven zero-history suffix has only
exact current BF16 attention. Existing-prefix requests retain the complete
OSCAR path; every current K/V still enters the INT2 writer after attention.
No stored history is materialized or treated as BF16.
#13-20/#148/#164: V4 exact-only rotates Q/K/V and applies one final inverse
(or bypasses identity rotation on MTP layers).
"""
from dataclasses import dataclass, replace

import torch

from .current_attention import guard_current_slots, native_current_partial
from .current_fia_v2 import current_fia_layout, current_fia_v2_out
from .current_fia_stats import record_current_fia
from .guard_diag import guard_diag_enabled, run_status_guard
from .metadata import slice_window_map
from .official_math import _direct_inverse_input, project_inputs
from .prepare_reuse import partition_query_starts, registered_prepare_owner
from .runtime_api import OscarReadinessError
from ..opt_log import emit_opt_once
from ..timing import _NOOP as _NOOP_PHASE, any_active as timing_any_active, phase


@dataclass
class _CurrentOnlyPreparedCache:
    signature: tuple
    layers: set[str]
    slots: torch.Tensor
    slots_version: int
    positions: torch.Tensor
    positions_version: int
    starts: torch.Tensor


def _lookup_current_only_prepare(metadata, layer_name, workspace, cut, actual,
                                 req_offset, fresh_reqs, h, hk, sink, recent):
    if metadata.is_draft or metadata.capture_origin or metadata.dummy_origin:
        return None, None, None
    from vllm.forward_context import get_forward_context, is_forward_context_available
    if not is_forward_context_available():
        return None, None, None
    context = get_forward_context()
    mode = getattr(context, "cudagraph_runtime_mode", None)
    if (not registered_prepare_owner(metadata, layer_name, context)
            or (mode is not None and getattr(mode, "name", None) != "NONE")):
        return None, None, None
    device = metadata.query_start_loc.device
    stream = (torch.get_device_module(device).current_stream(device)
              if device.type in {"npu", "cpu"} and hasattr(torch, "get_device_module") else None)
    sig = (
        id(context),
        id(metadata),
        id(workspace),
        cut,
        actual,
        req_offset,
        fresh_reqs,
        h,
        hk,
        sink,
        recent,
        stream,
        metadata.slot_mapping.data_ptr(),
        metadata.slot_mapping._version,
        metadata.seq_lens.data_ptr(),
        metadata.seq_lens._version,
        metadata.query_start_loc.data_ptr(),
        metadata.query_start_loc._version,
    )
    cached = getattr(context, "_oscar_current_only_prepared", None)
    if (cached is not None
            and cached.signature == sig
            and layer_name not in cached.layers
            and cached.slots._version == cached.slots_version
            and cached.positions._version == cached.positions_version):
        cached.layers.add(layer_name)
        return context, sig, cached
    return context, sig, None


def dispatch_current_suffix(impl, layer, query, key, value, kv_cache, metadata,
                            output, plan):
    first_draft = (metadata.is_draft and metadata.draft_index == 0
                   and metadata.first_draft_current_only)
    if (metadata.capture_origin or metadata.dummy_origin or
            (metadata.is_draft and not first_draft)):
        raise OscarReadinessError('current-only suffix requires real eager main prefill or qualified first MTP')
    n = query.shape[0]
    h, hk, d = impl.num_heads, impl.num_kv_heads, impl.head_size
    cut = plan.prefix_tokens
    fresh = plan.fresh_tokens
    actual = cut + fresh
    if actual != metadata.num_actual_tokens or n - actual != plan.padded_tokens:
        raise OscarReadinessError('current-only plan does not match active/padded tokens')
    state = impl.provider.layer_state(layer.layer_name)
    official_math = impl.provider.config.get("experimental_official_math", False)
    diag_guard = guard_diag_enabled()
    fast_official = official_math and not diag_guard
    identity_bypass = fast_official and getattr(state, "is_identity_rotation", False)
    workspace = state.workspace
    workspace.validate_current_only(n, h, hk, d)
    if cut:
        workspace.validate(cut, h, hk, d)
    ops = impl.provider.ops
    if cut:
        r = plan.prefix_requests
        cpu_starts = metadata.query_start_loc_cpu[:r + 1]
        lengths = cpu_starts[1:] - cpu_starts[:-1]
        prefix = replace(metadata, query_start_loc=metadata.query_start_loc[:r + 1],
                         query_start_loc_cpu=cpu_starts, seq_lens=metadata.seq_lens[:r],
                         block_tables=metadata.block_tables[:r],
                         slot_mapping=metadata.slot_mapping[:cut],
                         num_reqs=r, num_actual_tokens=cut, num_input_tokens=cut,
                         max_query_len=int(lengths.max()),
                         current_cumulative=tuple(int(v) for v in cpu_starts[1:].tolist() if v > 0),
                         current_only_plan=None, first_draft_current_only=False,
                         window_map=slice_window_map(metadata, 0, r))
        impl.forward(layer, query[:cut], key[:cut], value[:cut], kv_cache, prefix,
                     output=output[:cut])
    r = plan.prefix_requests
    window_map = slice_window_map(metadata, r, r + plan.fresh_requests)
    timing_on = timing_any_active()
    fields = ({'layer': layer.layer_name, 'tokens': fresh, 'requests': plan.fresh_requests,
               'current_only': True, 'stage': 'draft' if first_draft else 'prefill',
               'is_draft': metadata.is_draft, 'draft_index': metadata.draft_index}
              if timing_on else None)
    prepare_reuse_enabled = fast_official and impl.provider.config.get("experimental_prepare_reuse", False)
    context = sig = cached_prep = None
    if prepare_reuse_enabled:
        context, sig, cached_prep = _lookup_current_only_prepare(
            metadata, layer.layer_name, workspace, cut, actual, r, plan.fresh_requests,
            h, hk, state.snapshots.sink_tokens, state.snapshots.recent_tokens)

    with (phase('prepare', **fields) if timing_on else _NOOP_PHASE):
        q, k, v = project_inputs(
            state, metadata, query[cut:actual], key[cut:actual], value[cut:actual], h, hk, d,
            allow_strided=(official_math and not identity_bypass
                           and impl.provider.config.get("experimental_strided_projection", False)),
            fused_qk=(fast_official and not identity_bypass))
        if cached_prep is not None:
            slots = cached_prep.slots
            positions = cached_prep.positions
            starts = cached_prep.starts
            emit_opt_once(
                "OPT_CURRENT_ONLY_PREPARE_REUSE",
                layer=layer.layer_name,
                fresh_tokens=fresh,
                fresh_requests=plan.fresh_requests,
                skipped_prepare_kernel=True,
            )
        else:
            slots = metadata.slot_mapping[cut:actual]
            if slots.dtype == torch.int32:
                slot_slice = workspace.slots[cut:actual]
                slot_slice.copy_(slots)
                slots = slot_slice
            starts = partition_query_starts(
                metadata, layer.layer_name, r, r + plan.fresh_requests, cut,
                enabled=official_math and impl.provider.config.get("experimental_prepare_reuse", False))
            task_count = fresh * hk * 3
            tasks = workspace.tasks[:task_count]
            positions = workspace.positions[cut:actual]
            prepare_op = (ops.prepare_official_attention_tasks_out if official_math
                          else ops.prepare_attention_tasks_out)
            prepare_op(starts, metadata.seq_lens[r:r + plan.fresh_requests],
                       slots, tasks, positions, h, hk, state.snapshots.sink_tokens,
                       state.snapshots.recent_tokens, 1, None, False)
            if context is not None and sig is not None:
                context._oscar_current_only_prepared = _CurrentOnlyPreparedCache(
                    signature=sig,
                    layers={layer.layer_name},
                    slots=slots,
                    slots_version=slots._version,
                    positions=positions,
                    positions_version=positions._version,
                    starts=starts,
                )
            if not fast_official:
                # Legacy or diagnostic-guard path retains device task/slot/padding traps.
                bad = (tasks[:, 10] != 0) | ((tasks[:, 1] >= 0) & (tasks[:, 8] != 0))
                status = workspace.attention_status[:task_count]
                status.copy_(bad.to(torch.int32)[:, None])
                empty = workspace.store_status[:0].view(-1)
                run_status_guard(ops, 'current_only.prepare',
                                 [("metadata", status.view(-1)), ("rotate", empty), ("merge", empty), ("store", empty)])
                guard_current_slots(ops, workspace.merge_status, slots, fresh)
                if actual < n:
                    bad_padding = (metadata.slot_mapping[actual:n] >= 0).to(torch.int32)
                    run_status_guard(ops, 'current_only.padding',
                                     [("padding", bad_padding), ("rotate", empty), ("merge", empty), ("store", empty)])

    direct_identity_fia = False
    used_qbuf = False
    with (phase('current_native_fia', **fields) if timing_on else _NOOP_PHASE):
        if official_math:
            from .official_math import rotate_inputs
            attention_q, attention_k, attention_v = rotate_inputs(ops, state, q, k, v, slots, current_only=True)
            used_qbuf = (workspace.query_rot_bf16 is not None
                         and attention_q.data_ptr() == workspace.query_rot_bf16.data_ptr())
        else:
            attention_q, attention_k, attention_v = q, k, v
        mode = impl.provider.config.get("current_fia_mode", "v1")
        layout = current_fia_layout(mode, plan.cumulative)
        if layout is None:
            current, lse = native_current_partial(attention_q, attention_k, attention_v, plan.cumulative,
                                                  heads=h, kv_heads=hk, scale=impl.scale)
        else:
            if not official_math:
                raise OscarReadinessError("current FIA V2 needs the candidate rotated buffers")
            out_slice = output[cut:actual].view(fresh, h, d)
            if (identity_bypass and out_slice.is_contiguous()
                    and _direct_inverse_input(attention_q, out_slice, torch)
                    and _direct_inverse_input(attention_k, out_slice, torch)
                    and _direct_inverse_input(attention_v, out_slice, torch)):
                current, lse = current_fia_v2_out(
                    attention_q, attention_k, attention_v, plan.cumulative,
                    heads=h, kv_heads=hk, scale=impl.scale, layout=layout,
                    output=out_slice, lse=workspace.lse[:fresh].unsqueeze(-1),
                    lse_scratch=workspace.final_lse[:fresh].unsqueeze(-1) if layout == "BSND" else None)
                direct_identity_fia = True
            else:
                fia_out = workspace.query_input[:fresh] if used_qbuf else workspace.query_rot_bf16[:fresh]
                current, lse = current_fia_v2_out(
                    attention_q, attention_k, attention_v, plan.cumulative,
                    heads=h, kv_heads=hk, scale=impl.scale, layout=layout,
                    output=fia_out, lse=workspace.lse[:fresh].unsqueeze(-1),
                    lse_scratch=workspace.final_lse[:fresh].unsqueeze(-1) if layout == "BSND" else None)
        record_current_fia(mode=mode, stage="mtp" if first_draft else "main",
                           lengths=plan.cumulative, api="v1" if layout is None else "v2")

    with (phase('current_only_copy', **fields) if timing_on else _NOOP_PHASE):
        if lse.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise OscarReadinessError('current-only kernel received an unsupported native LSE dtype')
        if direct_identity_fia:
            pass
        elif layout is not None:
            from .official_math import finalize_rounded_output
            inv_buf = workspace.query_rot_bf16[:fresh] if used_qbuf else workspace.query_input[:fresh]
            finalize_rounded_output(ops, state, current, lse, output[cut:actual],
                                    inverse=inv_buf)
        elif official_math:
            from .official_math import finalize_output
            workspace.lse[:fresh].copy_(lse.squeeze(-1))
            finalize_output(ops, state, current.view(fresh, h, d), workspace.lse[:fresh],
                            output[cut:actual],
                            copy_elision=(fast_official or impl.provider.config.get(
                                "experimental_inverse_copy_elision", False)))
        else:
            current_nd = workspace.query_input[:fresh]
            current_nd.copy_(current)
            lse_nd = workspace.rotate_status[:fresh].view(torch.float32)
            lse_nd.copy_(lse.squeeze(-1))
            ops.copy_validate_current_out(current_nd, lse_nd.view(fresh, h, 1),
                output[cut:actual].view(fresh, h, d), workspace.lse[:fresh],
                workspace.merge_status[:fresh])
        if actual < n:
            output[actual:n].zero_()

    with (phase('phase1_stores', **fields) if timing_on else _NOOP_PHASE):
        from .cache_storage_ops import store_current
        store_current(ops, state, k, v, slots, positions, starts, window_map, impl.provider.config,
                      rotated_kv=(attention_k, attention_v) if official_math else None)

    if not fast_official:
        with (phase('status_guard', **fields) if timing_on else _NOOP_PHASE):
            task_count = fresh * hk * 3
            status = workspace.attention_status[:task_count]
            empty = workspace.store_status[:0].view(-1)
            run_status_guard(ops, 'current_only.final',
                             [("metadata", status.view(-1)),
                              ("rotate", workspace.rotate_status[:fresh] if official_math else empty),
                              ("merge", workspace.merge_status[:fresh].view(-1)),
                              ("store", workspace.store_status[:fresh].view(-1))])
            if official_math:
                from .official_math import guard_final_output
                guard_final_output(ops, state, fresh)
    else:
        if identity_bypass:
            emit_opt_once(
                "OPT_MTP_IDENTITY_BYPASS",
                layer=layer.layer_name,
                tokens=fresh,
                draft_index=metadata.draft_index,
                skipped_ops=5,
                direct_output_write=direct_identity_fia or output[cut:actual].is_contiguous(),
            )
        else:
            emit_opt_once(
                "OPT_GUARD_COPY_ELIM",
                layer=layer.layer_name,
                stage="prefill",
                tokens=fresh,
                skipped_query_validate_copy=True,
                skipped_output_validate_copy=True,
                skipped_status_guards=True,
                direct_output_inverse=output[cut:actual].is_contiguous(),
            )
    return output
