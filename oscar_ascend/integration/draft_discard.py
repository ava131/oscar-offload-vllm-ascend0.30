"""Archive #27/#34/#36/#37-49/#157/#158/#161: logical cache and discard semantics.

Native model_runner_v1.py:1125-1147 publishes discard_request_mask in current
input_batch order before proposing; llm_base_proposer.py:1535-1666 retains that
order with one token/request on later steps. Only this explicit mask permits
padding. A slot/table error is never evidence that a live request was discarded.
Copies occur in metadata construction, before eager execution or graph replay;
fixed per-draft destinations preserve captured addresses. No device readback,
block-table scan, KV data operation, or per-layer tensor work is introduced.

#161: later cache slots use seq_len - rejected + draft_index - 1, independently
of model RoPE coordinates. On NPU, a single fused Triton kernel computes both
the fixed-address slot copy and fixed-address seq_lens copy in one launch.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch

from ..opt_log import emit_opt_once
from .runtime_api import OscarReadinessError


@dataclass
class _DraftScope:
    proposer: object
    mask: object
    requests: int
    dummy: bool
    has_logical_pos: bool = False
    first_lens: object = None
    first_starts: object = None
    rejected_tokens: object = None
    native_corrects_lengths: bool = False
    _accepted_end_cache: Any = None
    _invalid_counts_cache: Any = None

    def ensure_pytorch_logical_bounds(self):
        if not self.has_logical_pos:
            return None, None
        if self._accepted_end_cache is None:
            lens = self.first_lens
            starts = self.first_starts
            rejected = (torch.zeros_like(lens) if self.rejected_tokens is None
                        else self.rejected_tokens)
            qlen = starts[1:] - starts[:-1]
            self._invalid_counts_cache = ((rejected < 0) | (rejected >= qlen) | (lens < qlen))
            self._accepted_end_cache = lens.to(torch.int64) - rejected.to(torch.int64)
        return self._accepted_end_cache, self._invalid_counts_cache


_scope = ContextVar("oscar_native_draft_discard", default=None)
_FUSED_MTP_METADATA_KERNEL = None


def _get_fused_mtp_metadata_kernel():
    global _FUSED_MTP_METADATA_KERNEL
    if _FUSED_MTP_METADATA_KERNEL is not None:
        return _FUSED_MTP_METADATA_KERNEL
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _fused_later_draft_metadata_kernel(
        src_slots_ptr,
        out_slots_ptr,
        mask_i8_ptr,
        first_lens_ptr,
        first_starts_ptr,
        rejected_ptr,
        table_ptr,
        src_lens_ptr,
        base_lens_ptr,
        out_lens_ptr,
        requests,
        slot_numel,
        len_numel,
        draft_index,
        max_model_len,
        table_cols,
        table_stride0,
        slot_dtype_max,
        HAS_LOGICAL_POS: tl.constexpr,
        HAS_REJECTED: tl.constexpr,
        HAS_LENS: tl.constexpr,
        CHECK_WRAP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

        in_slot = offs < slot_numel
        in_req = offs < requests

        src_s = tl.load(src_slots_ptr + offs, mask=in_slot, other=-1).to(tl.int64)
        disc_i8 = tl.load(mask_i8_ptr + offs, mask=in_req, other=0)
        disc = (disc_i8 != 0) & in_req
        err = tl.zeros([BLOCK_SIZE], dtype=tl.int1)

        if HAS_LOGICAL_POS:
            f_len = tl.load(first_lens_ptr + offs, mask=in_req, other=0).to(tl.int64)
            qs0 = tl.load(first_starts_ptr + offs, mask=in_req, other=0).to(tl.int64)
            qs1 = tl.load(first_starts_ptr + offs + 1, mask=in_req, other=0).to(tl.int64)
            qlen = qs1 - qs0
            if HAS_REJECTED:
                rej = tl.load(rejected_ptr + offs, mask=in_req, other=0).to(tl.int64)
            else:
                rej = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
            invalid_cnt = (rej < 0) | (rej >= qlen) | (f_len < qlen)
            pos = f_len - rej + (draft_index - 1)
            col = tl.where(pos >= 0, pos >> 7, -1)
            bad = invalid_cnt | (pos < 0) | (pos >= max_model_len) | (col < 0) | (col >= table_cols)
            safe_col = tl.minimum(tl.maximum(col, 0), table_cols - 1)
            blk = tl.load(
                table_ptr + offs.to(tl.int64) * table_stride0 + safe_col,
                mask=in_req,
                other=-1,
            ).to(tl.int64)
            logical_slot = blk * 128 + (pos & 127)
            bad = bad | (blk < 0) | (logical_slot > slot_dtype_max)
            live = in_req & (src_s >= 0) & (~disc)
            safe_slot = tl.where(bad, 0, logical_slot)
            final_s = tl.where(
                in_req,
                tl.where(disc, -1, tl.where(live, safe_slot, src_s)),
                src_s,
            )
            err = live & bad
        else:
            final_s = tl.where(disc, -1, src_s)

        tl.store(out_slots_ptr + offs, final_s, mask=in_slot)

        if HAS_LENS:
            in_len = offs < len_numel
            cur_l = tl.load(src_lens_ptr + offs, mask=in_len, other=0).to(tl.int32)
            if CHECK_WRAP:
                base_l = tl.load(base_lens_ptr + offs, mask=in_req, other=0).to(tl.int64)
                before_wrap = base_l + draft_index
                wrapped_live = (
                    in_req
                    & (cur_l == 1)
                    & (before_wrap > max_model_len)
                    & (final_s >= 0)
                    & (~disc)
                )
                clamped = tl.minimum(before_wrap, max_model_len).to(tl.int32)
                cur_l = tl.where(wrapped_live, clamped, cur_l)
            final_l = tl.where(err, 0, cur_l)
            tl.store(out_lens_ptr + offs, final_l, mask=in_len)

    _FUSED_MTP_METADATA_KERNEL = _fused_later_draft_metadata_kernel
    return _FUSED_MTP_METADATA_KERNEL


@contextmanager
def native_draft_scope(proposer, *, dummy=False, common=None, rejected_tokens=None,
                       native_corrects_lengths=False):
    """Keep each native proposal's mask/order within its synchronous call."""
    runner = proposer.runner
    requests = 0 if dummy else runner.input_batch.num_reqs
    mask = None if dummy else getattr(getattr(runner, "discard_request_mask", None), "gpu", None)
    if not dummy:
        if (type(requests) is not int or requests < 0 or not torch.is_tensor(mask)
                or mask.dtype != torch.bool or mask.ndim != 1 or mask.numel() < requests):
            raise OscarReadinessError("native MTP discard mask does not match the current input batch")
        if getattr(proposer, "pcp_size", 1) != 1 or getattr(proposer, "dcp_size", 1) != 1:
            raise OscarReadinessError("native MTP discard bridge requires request order without context parallelism")
    has_logical_pos = False
    lens = starts = None
    if not dummy and common is not None:
        lens = common.seq_lens[:requests]
        starts = common.query_start_loc[:requests + 1]
        if (lens.shape != (requests,) or starts.shape != (requests + 1,)
                or lens.device != mask.device or starts.device != mask.device):
            raise OscarReadinessError("native MTP logical cache metadata does not match request rows")
        if rejected_tokens is not None and (
                not torch.is_tensor(rejected_tokens) or rejected_tokens.shape != (requests,)
                or rejected_tokens.device != lens.device
                or rejected_tokens.dtype not in (torch.int32, torch.int64)):
            raise OscarReadinessError("native MTP rejected counts do not match request rows")
        has_logical_pos = True
    token = _scope.set(_DraftScope(
        proposer=proposer,
        mask=mask,
        requests=requests,
        dummy=dummy,
        has_logical_pos=has_logical_pos,
        first_lens=lens,
        first_starts=starts,
        rejected_tokens=rejected_tokens,
        native_corrects_lengths=native_corrects_lengths,
    ))
    try:
        yield
    finally:
        if hasattr(proposer, "_oscar_fused_later_lengths"):
            proposer._oscar_fused_later_lengths.clear()
        _scope.reset(token)


def _prepare_length_destination(proposer, common, slots_device, requests: int, draft_index: int):
    source = getattr(common, "seq_lens", None)
    limit = getattr(proposer, "max_model_len", None)
    groups = getattr(proposer, "seq_lens_group", None)
    if (source is None or not torch.is_tensor(source)
            or type(limit) is not int or limit <= 0 or groups is None
            or draft_index >= len(groups)):
        return None
    base, native = groups[0], groups[draft_index]
    if (source.data_ptr() != native.data_ptr() or source.ndim != 1 or source.dtype != torch.int32
            or source.device != slots_device or source.numel() < requests
            or base.dtype != source.dtype or base.device != source.device
            or base.numel() < requests):
        return None
    copies = getattr(proposer, "_oscar_later_length_copies", None)
    if copies is None:
        copies = {}
        proposer._oscar_later_length_copies = copies
    entry = copies.get(draft_index)
    if entry is None:
        entry = (native, torch.empty_like(native))
        copies[draft_index] = entry
    original, destination = entry
    if (original.data_ptr() != native.data_ptr() or original.shape != native.shape
            or original.dtype != native.dtype or original.device != native.device):
        raise OscarReadinessError("native MTP length allocation changed after OSCAR binding")
    return source, base, destination[:source.numel()], limit


def later_draft_slot_copy(common, *, draft_index=None, capture=False, require_scope=False):
    """Return a fixed OSCAR slot copy with only native-discarded rows padded."""
    scope = _scope.get()
    source = common.slot_mapping
    if require_scope and scope is None and draft_index != 0 and not capture:
        raise OscarReadinessError(
            "OSCAR native MTP discard bridge missing: later-draft metadata was built "
            "outside the hooked proposer scope")
    if scope is None or draft_index == 0:
        return source
    groups = scope.proposer.slot_mapping_group
    index = next((i for i, group in enumerate(groups)
                  if source.data_ptr() == group.data_ptr()), None)
    if index is None or (draft_index is not None and index != draft_index):
        raise OscarReadinessError("later MTP slots are not the native draft group's fixed buffer")
    if index == 0:
        return source
    native = groups[index]
    if (source.ndim != 1 or source.stride() != (1,)
            or source.dtype not in (torch.int32, torch.int64)
            or source.dtype != native.dtype or source.device != native.device
            or source.numel() > native.numel()):
        raise OscarReadinessError("later MTP slot view does not match its native allocation")
    if not scope.dummy and not capture:
        if (common.max_query_len != 1 or common.num_actual_tokens != scope.requests
                or common.num_reqs < scope.requests or source.numel() < scope.requests
                or scope.mask.device != source.device):
            raise OscarReadinessError("later MTP discard rows do not match native one-token request order")
    copies = getattr(scope.proposer, "_oscar_discard_slot_copies", None)
    if copies is None:
        copies = {}
        scope.proposer._oscar_discard_slot_copies = copies
    entry = copies.get(index)
    if entry is None:
        entry = (native, torch.empty_like(native))
        copies[index] = entry
    original, destination = entry
    if (original.data_ptr() != native.data_ptr() or original.shape != native.shape
            or original.dtype != native.dtype or original.device != native.device):
        raise OscarReadinessError("native MTP slot allocation changed after OSCAR binding")
    result = destination[:source.numel()]

    if scope.dummy or capture:
        result.copy_(source)
        return result

    table = None
    limit = getattr(scope.proposer, "max_model_len", 0)
    if scope.has_logical_pos:
        table = common.block_table_tensor[:scope.requests]
        if table.ndim != 2 or table.shape[0] != scope.requests or table.shape[1] == 0:
            raise OscarReadinessError("native MTP logical cache table is empty or malformed")

    fused_ran = False
    if source.device.type == "npu":
        try:
            kernel = _get_fused_mtp_metadata_kernel()
        except Exception:
            kernel = None
        if kernel is not None:
            len_bundle = _prepare_length_destination(
                scope.proposer, common, source.device, scope.requests, index
            )
            has_lens = len_bundle is not None
            if has_lens:
                src_lens, base_lens, out_lens, len_limit = len_bundle
                limit = len_limit
                upper = getattr(common, "max_seq_len", 0)
                proven_no_wrap = (
                    scope.native_corrects_lengths
                    or (type(upper) is int and 0 < upper and upper + index <= limit)
                )
                check_wrap = not proven_no_wrap
                len_numel = src_lens.numel()
            else:
                src_lens = base_lens = out_lens = source
                check_wrap = False
                len_numel = 0

            max_elems = max(source.numel(), len_numel)
            block_size = 256
            grid = ((max_elems + block_size - 1) // block_size,)
            mask_i8 = scope.mask.view(torch.int8)
            has_rejected = scope.has_logical_pos and scope.rejected_tokens is not None
            kernel[grid](
                source,
                result,
                mask_i8,
                scope.first_lens if scope.has_logical_pos else source,
                scope.first_starts if scope.has_logical_pos else source,
                scope.rejected_tokens if has_rejected else source,
                table if scope.has_logical_pos else source,
                src_lens,
                base_lens,
                out_lens,
                scope.requests,
                source.numel(),
                len_numel,
                index,
                int(limit),
                int(table.shape[1]) if scope.has_logical_pos else 1,
                int(table.stride(0)) if scope.has_logical_pos else 1,
                int(torch.iinfo(source.dtype).max),
                HAS_LOGICAL_POS=scope.has_logical_pos,
                HAS_REJECTED=has_rejected,
                HAS_LENS=has_lens,
                CHECK_WRAP=check_wrap,
                BLOCK_SIZE=block_size,
            )
            if has_lens:
                fused_map = getattr(scope.proposer, "_oscar_fused_later_lengths", None)
                if fused_map is None:
                    fused_map = {}
                    scope.proposer._oscar_fused_later_lengths = fused_map
                fused_map[index] = (
                    src_lens.data_ptr(),
                    getattr(common, "max_seq_len", 0),
                    out_lens,
                )
            fused_ran = True

    if not fused_ran:
        result.copy_(source)
        if scope.has_logical_pos:
            accepted_end, invalid_counts = scope.ensure_pytorch_logical_bounds()
            size = scope.requests
            position = accepted_end + index - 1
            column = torch.div(position, 128, rounding_mode="floor")
            bad = (invalid_counts | (position < 0) | (position >= limit)
                   | (column < 0) | (column >= table.shape[1]))
            block = table.gather(1, column.clamp(0, table.shape[1] - 1)[:, None]).reshape(-1)
            logical_slot = block.to(torch.int64) * 128 + position.remainder(128)
            bad = bad | (block < 0) | (logical_slot > torch.iinfo(source.dtype).max)
            live = (source[:size] >= 0) & ~scope.mask[:size]
            safe_slot = torch.where(bad, torch.zeros_like(logical_slot), logical_slot)
            result[:size].copy_(torch.where(live, safe_slot.to(source.dtype), source[:size]))
            errors = getattr(scope.proposer, "_oscar_logical_slot_errors", None)
            if errors is None:
                errors = {}
                scope.proposer._oscar_logical_slot_errors = errors
            errors[index] = live & bad
        result[:scope.requests].masked_fill_(scope.mask[:scope.requests], -1)

    if not getattr(scope.proposer, "_oscar_discard_bridge_logged", False):
        print("[oscar] MTP_DISCARD_BRIDGE "
              f"proposer={type(scope.proposer).__name__} method=mtp "
              f"requests={scope.requests} mask_capacity={scope.mask.numel()} "
              f"draft_index={index} source=native.discard_request_mask binding=queued "
              f"cache_position={'logical_rejection_boundary' if scope.has_logical_pos else 'native_slot'}",
              flush=True)
        scope.proposer._oscar_discard_bridge_logged = True

    emit_opt_once(
        "OPT_MTP_FUSED_DISCARD",
        proposer=type(scope.proposer).__name__,
        draft_index=index,
        requests=scope.requests,
        padded_slots=source.numel(),
        backend="triton" if fused_ran else "pytorch",
    )
    return result


def later_draft_lengths_copy(common, slots, *, draft_index):
    """Keep valid accepted positions visible when native MTP wraps lens to 1."""
    scope = _scope.get()
    source = common.seq_lens
    if scope is None or scope.dummy or draft_index == 0:
        return source
    proposer = scope.proposer
    limit = getattr(proposer, "max_model_len", None)
    groups = getattr(proposer, "seq_lens_group", None)
    if (type(limit) is not int or limit <= 0 or groups is None
            or draft_index >= len(groups)):
        raise OscarReadinessError("native MTP model limit or fixed length groups are missing")
    base, native = groups[0], groups[draft_index]
    if (source.data_ptr() != native.data_ptr() or source.ndim != 1 or source.dtype != torch.int32
            or source.device != slots.device or source.numel() < scope.requests
            or base.dtype != source.dtype or base.device != source.device
            or base.numel() < scope.requests):
        raise OscarReadinessError("native MTP length groups do not match this proposal")

    fused_map = getattr(proposer, "_oscar_fused_later_lengths", None)
    if fused_map is not None:
        cached = fused_map.pop(draft_index, None)
        if cached is not None:
            cached_ptr, cached_upper, cached_out = cached
            if cached_ptr == source.data_ptr() and cached_upper == getattr(common, "max_seq_len", 0):
                return cached_out

    copies = getattr(proposer, "_oscar_later_length_copies", None)
    if copies is None:
        copies = {}
        proposer._oscar_later_length_copies = copies
    entry = copies.get(draft_index)
    if entry is None:
        entry = (native, torch.empty_like(native))
        copies[draft_index] = entry
    original, destination = entry
    if (original.data_ptr() != native.data_ptr() or original.shape != native.shape
            or original.dtype != native.dtype or original.device != native.device):
        raise OscarReadinessError("native MTP length allocation changed after OSCAR binding")
    result = destination[:source.numel()]
    result.copy_(source)
    if scope.has_logical_pos:
        errors = getattr(proposer, "_oscar_logical_slot_errors", {}).get(draft_index)
        if errors is None:
            raise OscarReadinessError("logical MTP slots must be prepared before their lengths")
        result[:scope.requests].masked_fill_(errors, 0)
    if scope.native_corrects_lengths:
        return result
    upper = getattr(common, "max_seq_len", 0)
    if type(upper) is int and 0 < upper and upper + draft_index <= limit:
        return result
    size = scope.requests
    before_wrap = base[:size] + draft_index
    wrapped_live = ((source[:size] == 1) & (before_wrap > limit)
                    & (slots[:size] >= 0) & ~scope.mask[:size])
    result[:size].copy_(torch.where(wrapped_live, before_wrap.clamp(max=limit), result[:size]))
    if scope.has_logical_pos:
        result[:size].masked_fill_(errors, 0)
    return result
