"""Archive #13-20/#126/#145/#148/#164: one finite-precision rotation domain.

V4 keeps all sources in the same BF16 rotated frame, normalized partials in
FP32, and applies Rv.T once after their merge. Only pre-profile current-step
buffers are used; no history materialization or implicit CPU path exists.
"""
from .aligned_math import _matrix
from .runtime_api import OscarReadinessError
from ..opt_log import emit_opt_once

CACHE_FORMAT = "striped_rotated_fp32_v3"
CONTRACT = "oscar_bf16_attention_v4"

_TRITON_PACK_KERNEL = None
_TRITON_PACK_CHECKED = False


def _get_pack_q_center_k_and_v_kernel():
    global _TRITON_PACK_KERNEL, _TRITON_PACK_CHECKED
    if _TRITON_PACK_CHECKED:
        return _TRITON_PACK_KERNEL
    _TRITON_PACK_CHECKED = True
    try:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["n", "q_s0", "q_s1", "k_s0", "k_s1", "v_s0", "v_s1"])
        def _pack_q_center_k_and_v_kernel(
            q_ptr,
            k_ptr,
            mean_ptr,
            v_in_ptr,
            qk_out_ptr,
            v_out_ptr,
            n,
            q_s0,
            q_s1,
            k_s0,
            k_s1,
            v_s0,
            v_s1,
            H: tl.constexpr,
            HK: tl.constexpr,
            HAS_MEAN: tl.constexpr,
            COPY_V: tl.constexpr,
            D: tl.constexpr,
        ):
            pid = tl.program_id(0)
            num_progs = tl.num_programs(0)
            rows_per_tok: tl.constexpr = H + HK + (HK if COPY_V else 0)
            total_rows = n * rows_per_tok
            cols = tl.arange(0, D)
            q_total = n * H
            for idx in range(pid, total_rows, num_progs):
                tok = idx // rows_per_tok
                sub = idx - tok * rows_per_tok
                if sub < H:
                    val = tl.load(q_ptr + tok * q_s0 + sub * q_s1 + cols)
                    out_row = tok * H + sub
                    tl.store(qk_out_ptr + out_row * D + cols, val)
                elif sub < H + HK:
                    kh = sub - H
                    k_val = tl.load(k_ptr + tok * k_s0 + kh * k_s1 + cols)
                    if HAS_MEAN:
                        m_val = tl.load(mean_ptr + kh * D + cols)
                        k_val = (k_val.to(tl.float32) - m_val.to(tl.float32)).to(tl.bfloat16)
                    out_row = q_total + tok * HK + kh
                    tl.store(qk_out_ptr + out_row * D + cols, k_val)
                else:
                    if COPY_V:
                        vh = sub - (H + HK)
                        v_val = tl.load(v_in_ptr + tok * v_s0 + vh * v_s1 + cols)
                        out_row = tok * HK + vh
                        tl.store(v_out_ptr + out_row * D + cols, v_val)

        _TRITON_PACK_KERNEL = _pack_q_center_k_and_v_kernel
    except Exception:
        _TRITON_PACK_KERNEL = None
    return _TRITON_PACK_KERNEL


def can_fuse_qk_rotation(state) -> bool:
    """Return True when Q and centered K can share one [(H+Hk)*N, D] @ R_k GEMM."""
    from .guard_diag import guard_diag_enabled
    if guard_diag_enabled() or getattr(state, "is_identity_rotation", False):
        return False
    workspace = getattr(state, "workspace", None)
    if workspace is None:
        return False
    if (getattr(workspace, "_qk_input_arena", None) is None
            or getattr(workspace, "_qk_rot_arena", None) is None):
        return False
    rk = getattr(state, "rotation_k_bf16", None)
    return rk is not None and getattr(rk, "ndim", 0) == 2 and workspace.geometry.head_dim == 256


def _rotation_out(state, name, value, target, torch, *, inverse=False):
    """Archive #86/#111/#164: group Q by KV owner; preserve TP4 matmul.

    All outputs are existing current-step buffers. Static head slices avoid
    broadcasting a head's constants or expanding per-token rotation tables.
    """
    dim = value.shape[-1]
    matrix = getattr(state, name, None)
    if matrix is not None and matrix.ndim == 2:
        matrix = _matrix(state, name, dim, torch)
        torch.matmul(value, matrix.T if inverse else matrix, out=target)
        return
    heads = state.workspace.geometry.kv_heads
    if (matrix is None or matrix.dtype != torch.bfloat16 or
            tuple(matrix.shape) != (heads, dim, dim) or not matrix.is_contiguous()
            or matrix.device != value.device or value.shape[1] % heads):
        raise OscarReadinessError(f"official per-head {name} differs from local KV/GQA geometry")
    group = value.shape[1] // heads
    if value.shape[0] == 1 and value.is_contiguous() and target.is_contiguous():
        rot = matrix.transpose(1, 2) if inverse else matrix
        torch.bmm(value.view(heads, group, dim), rot, out=target.view(heads, group, dim))
        return
    for head in range(heads):
        rotation = matrix[head].T if inverse else matrix[head]
        selection = slice(head * group, (head + 1) * group)
        torch.matmul(value[:, selection], rotation, out=target[:, selection])


def reader_rotation(state):
    """The official C++ reader reserves, but never reads, its [D,D] ABI arg.

    Only the final Python inverse consumes the complete per-head table.
    csrc/official{,_finite,_perf,_pipeline}_attention_bindings.cpp retain this
    ABI, so pass a persistent 2-D view without changing any CANN kernels.
    """
    matrix = state.rotation_v_bf16
    return matrix[0] if matrix.ndim == 3 else matrix


def project_inputs(state, metadata, query, key, value, heads, kv_heads, dim, *,
                   allow_strided, fused_qk=False):
    workspace = state.workspace
    n = query.shape[0]
    if fused_qk and can_fuse_qk_rotation(state):
        ws_storages = workspace._workspace_storages
        qv = query.view(n, heads, dim)
        kv = key.view(n, kv_heads, dim)
        vv = value.view(n, kv_heads, dim)
        q = (qv if (qv.stride(2) == 1 and qv.untyped_storage().data_ptr() not in ws_storages)
             else workspace.projection(query, workspace.query_input, n, heads, dim, allow_strided=False))
        k = (kv if (kv.stride(2) == 1 and kv.untyped_storage().data_ptr() not in ws_storages)
             else workspace.projection(key, workspace.key_input, n, kv_heads, dim, allow_strided=allow_strided))
        if getattr(state, "v_pre_rotated", False):
            v = (vv if (vv.stride(2) == 1 and vv.untyped_storage().data_ptr() not in ws_storages)
                 else workspace.projection(value, workspace.value_input, n, kv_heads, dim, allow_strided=False))
        else:
            v = workspace.projection(value, workspace.value_input, n, kv_heads, dim, allow_strided=allow_strided)
    else:
        q = workspace.projection(query, workspace.query_input, n, heads, dim, allow_strided=allow_strided)
        k = workspace.projection(key, workspace.key_input, n, kv_heads, dim, allow_strided=allow_strided)
        v = workspace.projection(value, workspace.value_input, n, kv_heads, dim, allow_strided=allow_strided)
    if getattr(state, "attention_counters", None) is not None:
        from ..attention_observation import record_projection
        routes = []
        avoided = 0
        for source, projected in ((query, q), (key, k), (value, v)):
            if not projected.is_contiguous():
                routes.append("bypass")
                avoided += projected.numel() * projected.element_size()
            else:
                routes.append("contiguous" if source.is_contiguous() else "copied")
        record_projection(state, metadata, *routes, avoided)
    return q, k, v


def _center_key(state, key, torch):
    """Archive G19-24/#86: subtract only this TP head's BF16 mean.

    V1 has no mean. V2 keeps each local head's own mean; a single-head
    vector is never broadcast over multiple local KV heads.
    """
    mean = getattr(state, "key_mean_bf16", None)
    if mean is None:
        return key
    n, heads, dim = key.shape
    shape = (dim,) if heads == 1 else (heads, dim)
    if (mean.dtype != torch.bfloat16 or tuple(mean.shape) != shape
            or mean.device != key.device or not mean.is_contiguous()):
        raise OscarReadinessError("perhead-center requires a contiguous BF16 mean per local KV head; a [D] mean requires one local KV head")
    buffer = getattr(state.workspace, "centered_key_bf16", None)
    if buffer is None or buffer.shape[0] < n or tuple(buffer.shape[1:]) != (heads, dim):
        raise OscarReadinessError("centered current-key scratch must be reserved before KV profiling")
    centered = buffer[:n]
    # Preserve the official visible BF16 subtraction before BF16 rotation.
    torch.sub(key, mean.view(1, heads, dim), out=centered)
    return centered


def _validate_key_mean(state, heads, dim, device, torch):
    mean = getattr(state, "key_mean_bf16", None)
    if mean is None:
        return None
    shape = (dim,) if heads == 1 else (heads, dim)
    if (mean.dtype != torch.bfloat16 or tuple(mean.shape) != shape
            or mean.device != device or not mean.is_contiguous()):
        raise OscarReadinessError(
            "perhead-center requires a contiguous BF16 mean per local KV head; "
            "a [D] mean requires one local KV head"
        )
    return mean


def _rotate_qk_fused_and_v(state, query, key, value, torch):
    """Fuse Q packing + K centering (+ optional strided V packing) and 1 GEMM."""
    workspace = state.workspace
    n, h, dim = query.shape
    hk = key.shape[1]
    rk = _matrix(state, "rotation_k_bf16", dim, torch)
    mean = _validate_key_mean(state, hk, dim, key.device, torch)
    v_pre = bool(getattr(state, "v_pre_rotated", False))
    vbuf = workspace.value_rot_bf16
    ws_storages = workspace._workspace_storages
    v_external_contig = (
        v_pre
        and value.is_contiguous()
        and value.untyped_storage().data_ptr() not in ws_storages
    )
    copy_v_in_kernel = bool(v_pre and not v_external_contig and value.stride(2) == 1)

    total_qk_rows = (h + hk) * n
    qk_in = workspace._qk_input_arena[:total_qk_rows]
    qk_out = workspace._qk_rot_arena[:total_qk_rows]

    kernel = _get_pack_q_center_k_and_v_kernel() if query.device.type == "npu" else None
    used_triton = False
    if kernel is not None and query.stride(2) == 1 and key.stride(2) == 1:
        rows_per_tok = h + hk + (hk if copy_v_in_kernel else 0)
        total_rows = n * rows_per_tok
        max_progs = max(1, 2 * int(workspace.geometry.cube_cores))
        grid = (min(total_rows, max_progs),)
        mean_arg = mean if mean is not None else rk
        v_out_slice = vbuf[:n]
        kernel[grid](
            query,
            key,
            mean_arg,
            value,
            qk_in,
            v_out_slice,
            n,
            query.stride(0),
            query.stride(1),
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            H=h,
            HK=hk,
            HAS_MEAN=mean is not None,
            COPY_V=copy_v_in_kernel,
            D=dim,
        )
        used_triton = True
    else:
        q_dst = qk_in[:n * h].view(n, h, dim)
        k_dst = qk_in[n * h:total_qk_rows].view(n, hk, dim)
        q_dst.copy_(query)
        if mean is not None:
            torch.sub(key, mean.view(1, hk, dim), out=k_dst)
        else:
            k_dst.copy_(key)
        if copy_v_in_kernel:
            vbuf[:n].copy_(value)

    torch.matmul(qk_in, rk, out=qk_out)
    qr = qk_out[:n * h].view(n, h, dim)
    kr = qk_out[n * h:total_qk_rows].view(n, hk, dim)

    if v_pre:
        if v_external_contig:
            vr = value
        else:
            if not copy_v_in_kernel:
                vbuf[:n].copy_(value)
            vr = vbuf[:n]
    else:
        _rotation_out(state, "rotation_v_bf16", value, vbuf[:n], torch)
        vr = vbuf[:n]

    emit_opt_once(
        "OPT_QK_FUSED_ROTATION",
        tokens=n,
        combined_rows=total_qk_rows,
        v_pre_rotated=v_pre,
        backend="triton" if used_triton else "aten",
    )
    return qr, kr, vr


def rotate_inputs(ops, state, query, key, value, slots, *, current_only=False):
    import torch
    from .guard_diag import guard_diag_enabled
    workspace = state.workspace
    n, h, dim = query.shape
    qbuf, kbuf, vbuf = (workspace.query_rot_bf16, workspace.key_rot_bf16,
                        workspace.value_rot_bf16)
    if any(buffer is None or buffer.shape[0] < n for buffer in (qbuf, kbuf, vbuf)):
        raise OscarReadinessError("official rotation requires full current-step buffers before profiling")
    if getattr(state, "is_identity_rotation", False) and not guard_diag_enabled():
        qr = query if query.is_contiguous() else workspace.projection(query, workspace.query_input, n, h, dim)
        kr = key if key.is_contiguous() else workspace.projection(key, workspace.key_input, n, key.shape[1], dim)
        vr = value if value.is_contiguous() else workspace.projection(value, workspace.value_input, n, value.shape[1], dim)
        return qr, kr, vr
    if can_fuse_qk_rotation(state):
        qk_in_storage = workspace._qk_input_arena.untyped_storage().data_ptr()
        qk_out_storage = workspace._qk_rot_arena.untyped_storage().data_ptr()
        q_storage = query.untyped_storage().data_ptr()
        k_storage = key.untyped_storage().data_ptr()
        if (q_storage not in (qk_in_storage, qk_out_storage)
                and k_storage not in (qk_in_storage, qk_out_storage)):
            return _rotate_qk_fused_and_v(state, query, key, value, torch)
    diag = guard_diag_enabled()
    if current_only:
        qr = workspace.query_input[:n]
        if qr.shape != query.shape:
            raise OscarReadinessError("official rotated query capacity differs")
        if diag:
            _rotation_out(state, "rotation_k_bf16", query, qbuf[:n], torch)
            ops.copy_validate_bf16_query_out(qbuf[:n], slots, qr, workspace.rotate_status[:n],
                                             workspace.geometry.cube_cores)
        elif _direct_inverse_input(query, qr, torch):
            _rotation_out(state, "rotation_k_bf16", query, qr, torch)
        else:
            qr = qbuf[:n]
            _rotation_out(state, "rotation_k_bf16", query, qr, torch)
    else:
        qr = workspace.query_rot[:n]
        if qr.shape != query.shape:
            raise OscarReadinessError("official rotated query capacity differs")
        if diag:
            _rotation_out(state, "rotation_k_bf16", query, qbuf[:n], torch)
            ops.copy_validate_bf16_query_out(qbuf[:n], slots, qr, workspace.rotate_status[:n],
                                             workspace.geometry.cube_cores)
        else:
            _rotation_out(state, "rotation_k_bf16", query, qr, torch)
    _rotation_out(state, "rotation_k_bf16", _center_key(state, key, torch), kbuf[:n], torch)
    if getattr(state, "v_pre_rotated", False) and not diag:
        ws_storages = workspace._workspace_storages
        if value.is_contiguous() and value.untyped_storage().data_ptr() not in ws_storages:
            vr = value
        else:
            vbuf[:n].copy_(value)
            vr = vbuf[:n]
    else:
        _rotation_out(state, "rotation_v_bf16", value, vbuf[:n], torch)
        vr = vbuf[:n]
    return qr, kbuf[:n], vr


def eager_write_extent(metadata, padded_tokens, main_prefill):
    """Use the native CPU length proof only for a live target-model prefill."""
    if not main_prefill or metadata.is_draft or metadata.capture_origin or metadata.dummy_origin:
        return None
    active = metadata.num_actual_tokens
    ends = metadata.current_cumulative
    if (type(active) is int and 0 < active < padded_tokens and
            isinstance(ends, tuple) and ends and ends[-1] == active):
        return active
    return None


def store_rotated(ops, state, key, value, slots, positions, config, *, rotated_kv=None,
                  eager_active_tokens=None):
    import torch
    n, _, dim = key.shape
    if state.cache_format != CACHE_FORMAT:
        raise OscarReadinessError("official writer requires rotated-window cache format")
    if rotated_kv is None:
        kr, vr = state.workspace.key_rot_bf16[:n], state.workspace.value_rot_bf16[:n]
        _rotation_out(state, "rotation_k_bf16", _center_key(state, key, torch), kr, torch)
        if getattr(state, "v_pre_rotated", False):
            ws_storages = state.workspace._workspace_storages
            if value.is_contiguous() and value.untyped_storage().data_ptr() not in ws_storages:
                vr = value
            else:
                vr.copy_(value)
        else:
            _rotation_out(state, "rotation_v_bf16", value, vr, torch)
    else:
        kr, vr = rotated_kv
    # The last K/V pair supplies the exact window, before clipping. Using
    # original-space inputs here would reintroduce the cross-source bias.
    # This immutable host scalar was selected from the authenticated global
    # head table before profiling; MTP/old recipes keep their config scalar.
    k_clip = getattr(state, "key_clip_ratio", None)
    if k_clip is None:
        k_clip = float(config.get("k_clip_ratio", .96))
    from ..attention_options import writer_flags, writer_selection
    flags = writer_flags(config)
    if flags & 1 and eager_active_tokens is not None and eager_active_tokens < n:
        # The caller validated the eager main-prefill CPU cumulative lengths.
        # The regular post-store guard still rejects any live slot in the tail.
        active = eager_active_tokens
        if type(active) is not int or active <= 0:
            raise OscarReadinessError("invalid active length for eager history write")
        state.workspace.store_status[active:n].copy_((slots[active:n] >= 0)[:, None])
        from ..attention_observation import record_crop
        record_crop(state, n - active, key.shape[1])
        kr, vr, slots, positions = kr[:active], vr[:active], slots[:active], positions[:active]
        n = active
    extra = (flags, getattr(state, "attention_counters", None)) if flags else ()
    getattr(ops, writer_selection(config))(kr, vr, kr, vr, slots, positions,
        state.raw, state.window_key, state.window_value, state.window_tags,
        state.workspace.store_status[:n], state.spec.block_size, state.num_blocks,
        state.num_blocks * state.spec.conv_bytes, state.spec.ssm_bytes,
        state.snapshots.sink_tokens, state.snapshots.ring_tokens,
        k_clip, float(config.get("v_clip_ratio", .92)), *extra)


def finalize_rounded_output(ops, state, rounded, lse, output, *, inverse=None):
    """Apply post-merge BF16 inverse rotation directly into caller output.

    Retains the legacy scratch+validate copy only when explicit trap-diagnostic
    guard mode (OSCAR_GUARD_HOST_SYNC=1) is active.
    """
    import torch
    from .guard_diag import guard_diag_enabled
    n, h, dim = rounded.shape
    workspace = state.workspace
    if workspace.final_status is None or workspace.query_rot_bf16.shape[0] < n:
        raise OscarReadinessError("official final inverse buffers were not budgeted")
    if inverse is None:
        inverse = workspace.query_rot_bf16[:n]
    elif inverse.dtype != torch.bfloat16 or not inverse.is_contiguous():
        raise OscarReadinessError("official inverse destination requires contiguous BF16")
    if not _direct_inverse_input(rounded, inverse, torch):
        raise OscarReadinessError("official rounded inverse requires disjoint contiguous BF16 input")
    target_out = output.view(n, h, dim)
    if getattr(state, "is_identity_rotation", False) and not guard_diag_enabled():
        if target_out.data_ptr() != rounded.data_ptr():
            target_out.copy_(rounded)
        return
    if not guard_diag_enabled():
        if target_out.is_contiguous() and _direct_inverse_input(rounded, target_out, torch):
            _rotation_out(state, "rotation_v_bf16", rounded, target_out, torch, inverse=True)
            return
        _rotation_out(state, "rotation_v_bf16", rounded, inverse, torch, inverse=True)
        target_out.copy_(inverse)
        return
    _rotation_out(state, "rotation_v_bf16", rounded, inverse, torch, inverse=True)
    ops.copy_validate_current_out(inverse, lse.view(n, h, 1), target_out,
                                  workspace.final_lse[:n], workspace.final_status[:n])


def _direct_inverse_input(value, inverse, torch):
    if (value.dtype != torch.bfloat16 or not value.is_contiguous()
            or value.device != inverse.device or value.shape != inverse.shape):
        return False
    # Metadata-only interval check. Native current attention normally returns
    # fresh storage, but a view overlapping the inverse arena must keep the
    # original scratch copy. No tensor value read or synchronization is added.
    start, end = value.data_ptr(), value.data_ptr() + value.numel() * value.element_size()
    other, other_end = inverse.data_ptr(), inverse.data_ptr() + inverse.numel() * inverse.element_size()
    return end <= other or other_end <= start


def finalize_output(ops, state, rotated_output, lse, output, *, copy_elision=False):
    import torch
    n = rotated_output.shape[0]
    workspace = state.workspace
    if workspace.final_status is None or workspace.query_rot_bf16.shape[0] < n:
        raise OscarReadinessError("official final inverse buffers were not budgeted")
    inverse = workspace.query_rot_bf16[:n]
    if copy_elision and _direct_inverse_input(rotated_output, inverse, torch):
        rounded = rotated_output
    else:
        # Q and all attention reads have finished. Reuse the current Q-copy
        # arena for the sole post-merge BF16 round. FP32 always takes this path.
        rounded = workspace.query_input[:n]
        rounded.copy_(rotated_output)
    finalize_rounded_output(ops, state, rounded, lse, output)


def guard_final_output(ops, state, tokens, *, capture=False):
    # Preserve #157's original attention/rotation/merge/store error priority.
    # A propagated metadata NaN must not be relabelled as the final inverse's
    # first failure. The caller guards the original families before this one.
    from .guard_diag import run_status_guard
    status = state.workspace.final_status[:tokens]
    empty = status[:0]
    run_status_guard(ops, "official.final_inverse", [("final_inverse",status),
        ("empty",empty),("empty",empty),("empty",empty)], capture=capture)
