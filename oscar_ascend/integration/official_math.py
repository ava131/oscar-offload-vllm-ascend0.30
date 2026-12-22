"""Archive #13-20/#126/#145/#148/#164: one finite-precision rotation domain.

V4 keeps all sources in the same BF16 rotated frame, normalized partials in
FP32, and applies Rv.T once after their merge. Only pre-profile current-step
buffers are used; no history materialization or implicit CPU path exists.
"""
from .aligned_math import _matrix
from .runtime_api import OscarReadinessError

CACHE_FORMAT = "striped_rotated_fp32_v3"
CONTRACT = "oscar_bf16_attention_v4"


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


def project_inputs(state, metadata, query, key, value, heads, kv_heads, dim, *, allow_strided):
    workspace = state.workspace
    n = query.shape[0]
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
    _rotation_out(state, "rotation_v_bf16", value, vbuf[:n], torch)
    return qr, kbuf[:n], vbuf[:n]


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
