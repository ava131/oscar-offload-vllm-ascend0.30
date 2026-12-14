"""Qualified, eager FIA V2 output buffers for a zero-history current suffix.

Archive #126/#148/#164: keep exact real tokens, BF16 output and full LSE.
Archive 23ed471 #178 (2026-12-07): post7 takes both destinations in one Tensor[] out.
Only the explicit comparator B selects the old operator for unequal rows.
"""
import math
from functools import lru_cache

import torch

from .current_attention import CurrentAttentionError, _causal_mask as _v1_mask


def current_fia_layout(mode, cumulative):
    """Return the V2 input layout or None for the original packed V1 call."""
    if mode == "v1":
        return None
    if mode == "c":
        return "TND"
    if mode != "b":
        raise CurrentAttentionError(f"unknown current FIA mode {mode!r}")
    if not cumulative:
        raise CurrentAttentionError("empty current FIA request batch")
    size = cumulative[0]
    return "BSND" if all(end == row * size for row, end in enumerate(cumulative, 1)) else None


@lru_cache(maxsize=None)
def _causal_mask(device):
    # The immutable int8 V1 mask contains only zeroes and ones. Its bool
    # view has the same bytes and orientation, including in a mixed B run.
    return _v1_mask(device).view(torch.bool)


def _out_op(device):
    if device.type != "npu":
        raise CurrentAttentionError("current FIA V2 requires NPU tensors")
    return torch.ops.npu.npu_fused_infer_attention_score_v2.out


def _check_tensor(tensor, shape, dtype, device):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype
            or tensor.device != device or not tensor.is_contiguous()):
        raise CurrentAttentionError(f"current FIA V2 requires contiguous {dtype} {shape} on {device}")


def _check_writable_regions(inputs, outputs):
    # A contiguous slice may share its backing allocation without overlapping.
    # Compare the actual byte intervals, including views with storage offsets.
    occupied = []
    for tensor in (*inputs, *outputs):
        begin = tensor.data_ptr()
        end = begin + tensor.numel() * tensor.element_size()
        if len(occupied) >= len(inputs) and any(begin < stop and start < end for start, stop in occupied):
            raise CurrentAttentionError("current FIA V2 input/output storage overlap")
        occupied.append((begin, end))


def current_fia_v2_out(query, key, value, cumulative, *, heads, kv_heads, scale,
                       layout, output, lse, lse_scratch=None):
    """Launch one V2 call and return caller-owned [T,H,D] and [T,H,1] views."""
    op = _out_op(query.device)
    if query.ndim != 3:
        raise CurrentAttentionError("current FIA V2 requires a [T,H,D] query")
    tokens, _, dim = query.shape
    if (tokens <= 0 or dim <= 0 or type(heads) is not int or type(kv_heads) is not int
            or min(heads, kv_heads) <= 0 or heads % kv_heads
            or type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0
            or not isinstance(cumulative, (tuple, list)) or not cumulative
            or any(type(end) is not int for end in cumulative)
            or cumulative[0] <= 0 or cumulative[-1] != tokens
            or any(a >= b for a, b in zip(cumulative, cumulative[1:]))):
        raise CurrentAttentionError("invalid current FIA V2 geometry or cumulative lengths")
    q_shape = (tokens, heads, dim)
    kv_shape = (tokens, kv_heads, dim)
    lse_shape = (tokens, heads, 1)
    device = query.device
    _check_tensor(query, q_shape, torch.bfloat16, device)
    _check_tensor(key, kv_shape, torch.bfloat16, device)
    _check_tensor(value, kv_shape, torch.bfloat16, device)
    _check_tensor(output, q_shape, torch.bfloat16, device)
    _check_tensor(lse, lse_shape, torch.float32, device)

    native_output, native_lse = output, lse
    mask_required = True
    lengths = {}
    transpose_lse = False
    if layout == "TND":
        lengths = {"actual_seq_qlen": cumulative, "actual_seq_kvlen": cumulative}
    elif layout == "BSND":
        if current_fia_layout("b", cumulative) != "BSND":
            raise CurrentAttentionError("dense current FIA V2 requires equal query lengths")
        batch, size = len(cumulative), cumulative[0]
        query = query.view(batch, size, heads, dim)
        key = key.view(batch, size, kv_heads, dim)
        value = value.view(batch, size, kv_heads, dim)
        native_output = output.view(batch, size, heads, dim)
        # BSND returns a head-major [B,H,S,1] LSE. Rows with a single
        # token only attend to that token and need neither a mask nor a copy.
        mask_required = size > 1
        transpose_lse = size > 1 and heads > 1
        if transpose_lse:
            _check_tensor(lse_scratch, lse_shape, torch.float32, device)
        native_lse = (lse_scratch if transpose_lse else lse).view(batch, heads, size, 1)
    else:
        raise CurrentAttentionError(f"unsupported current FIA V2 layout {layout!r}")

    writable = (output, lse, lse_scratch) if transpose_lse else (output, lse)
    _check_writable_regions((query, key, value), writable)
    output_ptr, lse_ptr = native_output.data_ptr(), native_lse.data_ptr()
    output_shape, native_lse_shape = native_output.shape, native_lse.shape
    result, result_lse = op(
        query, key, value, input_layout=layout, num_query_heads=heads,
        num_key_value_heads=kv_heads, softmax_scale=float(scale),
        atten_mask=_causal_mask(device) if mask_required else None,
        sparse_mode=3 if mask_required else 0, next_tokens=0, return_softmax_lse=True,
        out=[native_output, native_lse], **lengths)
    _check_tensor(result, output_shape, torch.bfloat16, device)
    _check_tensor(result_lse, native_lse_shape, torch.float32, device)
    if result.data_ptr() != output_ptr or result_lse.data_ptr() != lse_ptr:
        raise CurrentAttentionError("current FIA V2 replaced the preallocated outputs")
    if transpose_lse:
        lse.view(batch, size, heads, 1).copy_(result_lse.transpose(1, 2))
    return output, lse
