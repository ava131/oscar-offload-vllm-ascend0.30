"""Per-step mixed FULL dispatch for Ascend v0.30.

Only FULL attention sees a partition. Residual, GDN, sampling and the draft
proposer retain the original batch and token order. All decisions use CPU
request IDs and the runner's CPU query boundaries.
"""
from dataclasses import replace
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
    logged = getattr(provider, "mixed_batches_logged", None)
    if ids and logged is not None and mode not in logged:
        logged.add(mode)
        short = sum(flags)
        print(f"[oscar] MIXED_BATCH batch={mode} native_rows={short} oscar_rows={len(ids)-short} "
              "evidence=full_metadata", flush=True)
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
    row_ids = _device(torch.tensor(rows, dtype=torch.long), device)
    if rows[-1] - rows[0] + 1 == len(rows):
        tokens = slice(starts[rows[0]], starts[rows[-1]+1])
    else:
        tokens = _device(torch.cat([torch.arange(starts[i], starts[i+1]) for i in rows]), device)
    return rows, row_ids, tokens, cpu, _device(cpu, device), max(lengths)


def _select(tensor, ids):
    return tensor[ids] if isinstance(ids, slice) else tensor.index_select(0, ids)


def compact(native, oscar, flags):
    """Eager prefill and MTP: gather only participating tokens, once per layer."""
    if native.actual_seq_lengths_q[len(flags)-1] != oscar.num_actual_tokens:
        raise OscarReadinessError("mixed query boundaries do not cover live tokens")
    rows, idx, tokens, cpu, starts, longest = _partition(native, flags, False)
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
        seq_lens=oscar.seq_lens.index_select(0, idx),
        block_tables=oscar.block_tables.index_select(0, idx),
        slot_mapping=_select(oscar.slot_mapping, tokens),
        num_actual_tokens=int(cpu[-1]), num_input_tokens=int(cpu[-1]),
        num_reqs=len(rows), max_query_len=longest)
    long_tokens = tokens
    rows, idx, tokens, cpu, starts, longest = _partition(native, flags, True)
    decodes = sum(i < native.num_decodes for i in rows)
    lengths = native.seq_lens[rows]
    result = replace(native, query_start_loc=starts, query_start_loc_gpu=starts,
        seq_lens=lengths, seq_lens_cpu=lengths, seq_lens_list=lengths.tolist(),
        seq_lens_gpu=native.seq_lens_gpu.index_select(0, idx),
        actual_seq_lengths_q=cpu[1:].tolist(), max_query_len=longest,
        num_actual_tokens=int(cpu[-1]), num_decodes=decodes,
        num_prefills=len(rows)-decodes, num_decode_tokens=int(cpu[decodes]),
        slot_mapping=_select(oscar.slot_mapping, tokens),
        block_tables=native.block_tables.index_select(0, idx))
    # Keep the original descriptor available to the native MTP proposer.
    native.oscar_parts = (result, tokens, compressed, long_tokens)
    return native


def masked_decode(buffers, native, oscar, flags):
    """Keep graph topology independent of request ordering and route ratio.

    Mask writers before either backend sees a slot. Native FIA reads a null
    block for inactive rows. OSCAR's task kernel skips negative slots before
    looking at the table. Refill persistent inputs outside graph replay.
    """
    n = oscar.num_input_tokens
    slots = oscar.slot_mapping[:n]
    table = native.block_tables
    rows = table.shape[0]
    if len(flags) > rows or slots.numel() != n:
        raise OscarReadinessError("short mixed graph buffers")
    if not flags:  # warmup/capture
        flags = tuple(i % 2 == 0 for i in range(rows))
    cpu = torch.zeros(n, dtype=torch.bool)
    lengths = list(native.seq_lens_list)
    begin = 0
    for i, end in enumerate(native.actual_seq_lengths_q):
        if i < len(flags) and flags[i]:
            cpu[begin:end] = True
        else:
            lengths[i] = max(end - begin, 1)
        begin = end
    key = (n, rows, table.shape[1], slots.dtype)
    if key not in buffers:
        buffers[key] = (torch.empty(n, dtype=torch.bool, device=slots.device),
                        torch.empty_like(slots), torch.empty_like(slots), torch.empty_like(table))
    mask, short_slots, long_slots, short_table = buffers[key]
    mask.copy_(cpu if slots.device.type == "cpu" else cpu.pin_memory(), non_blocking=True)
    row_mask = _device(torch.tensor([*flags, *([False] * (rows - len(flags)))]), slots.device)
    short_slots.copy_(slots).masked_fill_(~mask, -1)
    long_slots.copy_(slots).masked_fill_(mask, -1)
    short_table.copy_(table).masked_fill_(~row_mask[:, None], 0)
    native.slot_mapping = short_slots
    native.block_tables = short_table
    native.seq_lens_list = lengths
    native.seq_lens = native.seq_lens_cpu = native.seq_lens.new_tensor(lengths)
    native.oscar_mask = mask
    native.oscar_compressed = replace(oscar, slot_mapping=long_slots, current_only_plan=None,
                                      mixed_decode_split=False, first_draft_current_only=False)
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
    short = torch.empty_like(output)
    native.forward(layer, query, key, value, aliases, metadata, output=short)
    impl.forward(layer, query, key, value, cache, metadata.oscar_compressed, output=output)
    mask = metadata.oscar_mask.view(-1, *([1] * (output.ndim - 1)))
    output.copy_(torch.where(mask, short, output))
    return output


class RouteEntries(dict):
    """Preserve native clear/values semantics and distinguish identical shapes."""
    route = "oscar"

    def __init__(self):
        super().__init__()
        self.bindings = {}
        self.trace_provider = None

    def clear(self):
        super().clear()
        self.bindings.clear()

    def check_inputs(self, descriptor, metadata):
        # FIA can update runtime parameters. The captured reshape-and-cache
        # writer, OSCAR kernels and final selection keep their input pointers.
        ptrs = [metadata.slot_mapping.data_ptr()]
        if self.route == "mixed":
            compressed = metadata.oscar_compressed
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
            from .runtime_api import require_runtime
            wrapper.concrete_aclgraph_entries = entries = RouteEntries()
            provider = require_runtime()
            if getattr(provider, "mixed_trace", None) is not None:
                entries.trace_provider = provider
        metadata = context.attn_metadata or {}
        selected = next((m for m in metadata.values() if hasattr(m, "oscar_route")), None)
        entries.route = selected.oscar_route if selected is not None else "oscar"
        if selected is not None:
            entries.check_inputs(context.batch_descriptor, selected)
        if entries.trace_provider is not None:
            provider = entries.trace_provider
            return provider.mixed_trace.graph(lambda: execute(wrapper, entries, *args, **kwargs),
                                              entries, context, provider)
        return execute(wrapper, entries, *args, **kwargs)

    def execute(wrapper, entries, *args, **kwargs):
        if entries.route == "oscar":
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
