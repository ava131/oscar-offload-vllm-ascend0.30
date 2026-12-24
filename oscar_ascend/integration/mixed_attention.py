"""Per-step mixed FULL dispatch for Ascend v0.30.

Only FULL attention sees a partition. Residual, GDN, sampling and the draft
proposer retain the original batch and token order. All decisions use CPU
request IDs and the runner's CPU query boundaries.
"""
from dataclasses import dataclass, replace
from itertools import accumulate

import torch

from .dummy_context import is_native_dummy_run
from .runtime_api import OscarReadinessError


def route(provider, common):
    if is_native_dummy_run():
        return provider.capture_route or "oscar", ()
    ids = provider.mixed_batch.req_ids
    if len(ids) > common.num_reqs:
        raise OscarReadinessError("mixed FULL lost live request rows")
    flags = tuple(provider.mixed_routes[rid] for rid in ids)
    mode = "oscar" if not any(flags) else "native" if all(flags) else "mixed"
    return mode, flags


def _device(cpu, device):
    if device.type == "cpu":
        return cpu
    return cpu.pin_memory().to(device, non_blocking=True)


def _partition(native, flags, wanted):
    starts = [0, *native.actual_seq_lengths_q]
    rows = [i for i, flag in enumerate(flags) if flag == wanted]
    lengths = [starts[i + 1] - starts[i] for i in rows]
    if not lengths or min(lengths) <= 0:
        raise OscarReadinessError("mixed FULL expects a positive query per live request")
    cpu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
    device = native.block_tables.device
    if rows[-1] - rows[0] + 1 == len(rows):
        row_ids = slice(rows[0], rows[-1]+1)
        tokens = slice(starts[rows[0]], starts[rows[-1]+1])
    else:
        row_ids = _device(torch.tensor(rows, dtype=torch.long), device)
        if starts[len(flags)] == len(flags) and all(x == i+1 for i, x in enumerate(starts[1:len(flags)+1])):
            tokens = row_ids
        else:
            tokens = _device(torch.cat([torch.arange(starts[i], starts[i+1]) for i in rows]), device)
    return rows, row_ids, tokens, cpu, _device(cpu, device), max(lengths)


def _select(tensor, ids):
    return tensor[ids] if isinstance(ids, slice) else tensor.index_select(0, ids)


def _stream_key(device):
    if device.type == "cpu":
        return device, None
    return device, torch.get_device_module(device).current_stream(device)


def _partitions(native, oscar, flags, cache):
    # Only partition indices and offsets are invariant. Never cache KV tables,
    # lengths, accepted positions or slots between MTP rounds or requests.
    if cache is not None:
        key = (_stream_key(native.block_tables.device), tuple(flags),
               tuple(native.actual_seq_lengths_q[:len(flags)]))
        family = "draft" if oscar.is_draft and oscar.draft_index else "main"
        old = cache.get(family)
        if old is not None and old[0] == key:
            return old[1]
    parts = tuple(_partition(native, flags, wanted) for wanted in (False, True))
    if cache is not None:
        cache[family] = (key, parts)
    return parts


def compact(native, oscar, flags, cache=None):
    """Eager prefill and MTP: gather only participating tokens, once per layer."""
    if native.actual_seq_lengths_q[len(flags)-1] != oscar.num_actual_tokens:
        raise OscarReadinessError("mixed query boundaries do not cover live tokens")
    long_plan, short_plan = _partitions(native, oscar, flags, cache)
    rows, idx, tokens, cpu, starts, longest = long_plan
    # Only from_common's qualified main prefill / first MTP has these
    # bounds. Never infer zero history from prompt length or a slot number.
    bounds = oscar.current_upper_bounds
    plan = None
    if bounds is not None:
        from .current_only_plan import plan_current_suffix
        bounds = tuple(bounds[i] for i in rows)
        plan = plan_current_suffix(cpu.tolist(), bounds, actual_tokens=int(cpu[-1]),
                                   padded_tokens=int(cpu[-1]))
    compressed = replace(oscar, query_start_loc=starts, query_start_loc_cpu=cpu,
        current_cumulative=tuple(cpu[1:].tolist()), current_only_plan=plan,
        current_upper_bounds=bounds,
        seq_lens=_select(oscar.seq_lens, idx),
        block_tables=_select(oscar.block_tables, idx),
        slot_mapping=_select(oscar.slot_mapping, tokens),
        num_actual_tokens=int(cpu[-1]), num_input_tokens=int(cpu[-1]),
        num_reqs=len(rows), max_query_len=longest)
    long_tokens = tokens
    rows, idx, tokens, cpu, starts, longest = short_plan
    decodes = sum(i < native.num_decodes for i in rows)
    lengths = native.seq_lens[idx if isinstance(idx, slice) else rows]
    result = replace(native, query_start_loc=starts, query_start_loc_gpu=starts,
        seq_lens=lengths, seq_lens_cpu=lengths, seq_lens_list=lengths.tolist(),
        seq_lens_gpu=_select(native.seq_lens_gpu, idx),
        actual_seq_lengths_q=cpu[1:].tolist(), max_query_len=longest,
        num_actual_tokens=int(cpu[-1]), num_decodes=decodes,
        num_prefills=len(rows)-decodes, num_decode_tokens=int(cpu[decodes]),
        slot_mapping=_select(oscar.slot_mapping, tokens),
        block_tables=_select(native.block_tables, idx))
    # Keep the original descriptor available to the native MTP proposer.
    native.oscar_parts = (result, tokens, compressed, long_tokens)
    return native


@dataclass
class DecodeBuffers:
    mask: torch.Tensor
    short_slots: torch.Tensor
    long_slots: torch.Tensor
    short_table: torch.Tensor | None
    invalid: torch.Tensor
    signature: tuple | None = None
    staging: torch.Tensor | None = None
    row_mask: torch.Tensor | None = None


def unified_decode_supported(provider):
    workspaces = getattr(provider, "workspaces", {})
    config = getattr(provider, "config", {})
    return (bool(workspaces) and config.get("experimental_official_math", False)
            and config.get("experimental_bf16_attention", False)
            and all(w.geometry.head_dim == 256 and w.geometry.query_heads <= 8*w.geometry.kv_heads
                    for w in workspaces.values()))


def masked_decode(buffers, native, oscar, flags, *, unified=False):
    """One persistent input per graph shape, independent of route ratio.

    CPU masks are immutable once submitted. The pinned allocator tracks their
    asynchronous copies. Never overwrite a previous step's in-flight source.
    """
    n = oscar.num_input_tokens
    slots = oscar.slot_mapping[:n]
    table = native.block_tables
    rows = table.shape[0]
    if len(flags) > rows or slots.numel() != n:
        raise OscarReadinessError("short mixed graph buffers")
    ends = tuple(native.actual_seq_lengths_q)
    if not flags:
        flags = tuple(i % 2 == 0 for i in range(min(rows, len(ends))))
    if len(ends) < len(flags) or not ends or ends[-1] > n:
        raise OscarReadinessError("invalid mixed graph query boundaries")
    key = (n, rows, table.shape[1], slots.dtype, slots.device, unified)
    if key not in buffers:
        buffers[key] = DecodeBuffers(torch.empty(n, dtype=torch.bool, device=slots.device),
            torch.empty_like(slots), torch.empty_like(slots),
            None if unified else torch.empty_like(table), slots.new_full((1,), -1))
    buf = buffers[key]
    signature = (_stream_key(slots.device), tuple(flags), ends)
    if buf.signature != signature:
        import numpy as np
        counts = np.diff((0, *ends[:len(flags)]))
        if (counts < 0).any():
            raise OscarReadinessError("decreasing mixed graph query boundaries")
        staging = torch.zeros(n + (0 if unified else rows), dtype=torch.bool,
                              pin_memory=slots.device.type != "cpu")
        host = staging.numpy()
        host[:ends[len(flags)-1]] = np.repeat(flags, counts)
        if not unified:
            host[n:n+len(flags)] = flags
        buf.mask.copy_(staging[:n], non_blocking=True)
        if not unified:
            buf.row_mask = staging[n:].to(slots.device, non_blocking=True)
        buf.staging = staging
        buf.signature = signature
    # Both outputs are address-stable. Negative padding is never reactivated.
    torch.where(buf.mask, slots, buf.invalid, out=buf.short_slots)
    torch.where(buf.mask, buf.invalid, slots, out=buf.long_slots)
    native.slot_mapping = buf.short_slots
    native.oscar_mask = buf.mask
    native.oscar_unified = unified
    if not unified:
        lengths = list(native.seq_lens_list)
        for i, end in enumerate(ends):
            if i >= len(flags) or not flags[i]:
                lengths[i] = max(end - (ends[i-1] if i else 0), 1)
        buf.short_table.copy_(table).masked_fill_(~buf.row_mask[:, None], 0)
        native.block_tables = buf.short_table
        native.seq_lens_list = lengths
        native.seq_lens = native.seq_lens_cpu = native.seq_lens.new_tensor(lengths)
    native.oscar_compressed = replace(oscar, slot_mapping=buf.long_slots, current_only_plan=None,
        mixed_decode_split=False, first_draft_current_only=False,
        native_mask=buf.mask if unified else None, mixed_slots=slots if unified else None)
    return native


def dispatch(impl, state, layer, query, key, value, cache, metadata, output):
    native = impl.native_impl
    aliases = state.native_kv
    if native.use_bnsd_kv_cache:
        aliases = tuple(t.view(t.shape[0], impl.num_kv_heads, 128, impl.head_size) for t in aliases)
    if metadata.oscar_route == "native":
        return native.forward(layer, query, key, value, aliases, metadata, output=output)
    if hasattr(metadata, "oscar_parts"):
        short, short_ids, long, long_ids = metadata.oscar_parts
        output[metadata.num_actual_tokens:].zero_()
        for backend, kv, part, ids in ((native, aliases, short, short_ids),
                                       (impl, cache, long, long_ids)):
            q, k, v = (_select(x, ids) for x in (query, key, value))
            contiguous = isinstance(ids, slice)
            result = output[ids] if contiguous else output.new_empty((ids.numel(), *output.shape[1:]))
            backend.forward(layer, q, k, v, kv, part, output=result)
            if not contiguous:
                output.index_copy_(0, ids, result)
        return output
    if getattr(metadata, "oscar_unified", False):
        # Write only live BF16 slots before the single reader. INT2 stores
        # still follow attention so the previous exact ring stays readable.
        native.reshape_and_cache(query, key, value, aliases, metadata, output)
        return impl.forward(layer, query, key, value, cache, metadata.oscar_compressed, output=output)
    short = torch.empty_like(output)
    native.forward(layer, query, key, value, aliases, metadata, output=short)
    impl.forward(layer, query, key, value, cache, metadata.oscar_compressed, output=output)
    mask = metadata.oscar_mask.view(-1, *([1] * (output.ndim - 1)))
    torch.where(mask, short, output, out=output)
    return output


class RouteEntries(dict):
    """Preserve native clear/values semantics and distinguish identical shapes."""
    route = "oscar"

    def __init__(self):
        super().__init__()
        self.bindings = {}

    def clear(self):
        super().clear()
        self.bindings.clear()

    def check_inputs(self, descriptor, metadata):
        # FIA can update runtime parameters. The captured reshape-and-cache
        # writer, OSCAR kernels and final selection keep their input pointers.
        ptrs = [metadata.slot_mapping.data_ptr()]
        if self.route == "mixed":
            compressed = metadata.oscar_compressed
            if getattr(metadata, "oscar_unified", False):
                ptrs.append(compressed.mixed_slots.data_ptr())
            ptrs.extend(t.data_ptr() for t in (metadata.oscar_mask, compressed.slot_mapping,
                        compressed.block_tables, compressed.query_start_loc, compressed.seq_lens))
        key = (self.route, descriptor)
        if descriptor not in self:
            self.bindings[key] = ptrs
        elif self.bindings.get(key) != ptrs:
            raise OscarReadinessError("mixed FULL graph inputs moved since capture")

    def __contains__(self, key):
        return super().__contains__((self.route, key))

    def __getitem__(self, key):
        return super().__getitem__((self.route, key))

    def __setitem__(self, key, value):
        super().__setitem__((self.route, key), value)

    def get(self, key, default=None):
        return super().get((self.route, key), default)


def graph_call(original, module):
    def wrapped(wrapper, *args, **kwargs):
        context = module.get_forward_context()
        if (context.cudagraph_runtime_mode != wrapper.runtime_mode
                or wrapper.runtime_mode.name != "FULL"):
            return original(wrapper, *args, **kwargs)
        entries = wrapper.concrete_aclgraph_entries
        if not isinstance(entries, RouteEntries):
            if entries:
                raise OscarReadinessError("cannot switch a captured graph to mixed FULL")
            wrapper.concrete_aclgraph_entries = entries = RouteEntries()
        metadata = context.attn_metadata or {}
        selected = next((m for m in metadata.values() if hasattr(m, "oscar_route")), None)
        entries.route = selected.oscar_route if selected is not None else "oscar"
        if selected is not None:
            entries.check_inputs(context.batch_descriptor, selected)
        if entries.route == "oscar" or getattr(selected, "oscar_unified", False):
            return original(wrapper, *args, **kwargs)
        # v0.30 uses issubclass(attn_backend, AscendAttentionBackend) to
        # enable FIA/PA parameter refresh. Direct OSCAR ops need no updates.
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
        prev = wrapper.attn_backend
        wrapper.attn_backend = AscendAttentionBackend
        try:
            return original(wrapper, *args, **kwargs)
        finally:
            wrapper.attn_backend = prev
    return wrapped


def capture_routes(original):
    def wrapped(runner, desc, cudagraph_runtime_mode, *args, **kwargs):
        from .runtime_api import require_runtime
        provider = require_runtime()
        if cudagraph_runtime_mode.name != "FULL":
            return original(runner, desc, cudagraph_runtime_mode, *args, **kwargs)
        routes = ["oscar", "native"]
        if desc.num_reqs is None or desc.num_reqs > 1:
            routes.append("mixed")
        previous = provider.capture_route
        try:
            for mode in routes:
                provider.capture_route = mode
                original(runner, desc, cudagraph_runtime_mode, *args, **kwargs)
        finally:
            provider.capture_route = previous
    return wrapped
