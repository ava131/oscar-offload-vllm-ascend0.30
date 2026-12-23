"""Opt-in evidence from FULL writers. Never read device tensors during capture."""
from dataclasses import dataclass, field
from functools import wraps
import json

import torch

from .dummy_context import is_native_dummy_run
from .mixed_length import is_native


@dataclass
class Writes:
    layer: str
    writers: dict = field(default_factory=dict)
    inputs: tuple = ()
    slots: dict = field(default_factory=lambda: {"native": [], "oscar": []})


def _host(tensor):
    return tensor.detach().cpu().tolist()


def _bindings(meta):
    ptrs = [meta.slot_mapping.data_ptr()]
    if hasattr(meta, "oscar_compressed"):
        ptrs.extend([meta.oscar_compressed.slot_mapping.data_ptr(), meta.oscar_mask.data_ptr()])
    return tuple(ptrs)


def _columns(meta, writes, replay):
    """Restore original query order, including noncontiguous eager partitions."""
    if replay:
        # Replay bypasses Python writers. Inspect the current graph inputs,
        # never the dummy values used to discover the writers at capture.
        route = getattr(meta, "oscar_route", "oscar")
        short = _host(meta.slot_mapping) if route != "oscar" else []
        long = _host(getattr(meta, "oscar_compressed", meta).slot_mapping) if route != "native" else []
        return short, long
    short, long = writes.slots["native"], writes.slots["oscar"]
    if not hasattr(meta, "oscar_parts"):
        return short, long
    _, short_ids, _, long_ids = meta.oscar_parts
    columns = []
    for values, ids in ((short, short_ids), (long, long_ids)):
        indices = range(ids.start, ids.stop) if isinstance(ids, slice) else _host(ids)
        column = [-1] * meta.num_actual_tokens
        if len(indices) != len(values):
            return None
        for index, slot in zip(indices, values):
            column[index] = slot
        columns.append(column)
    return columns


class MixedTrace:
    """One worker, one sample per live request, execution mode, batch type and stage."""

    def __init__(self):
        self.prompts = {}
        self.seen = {}
        self.active = None
        self.inside = False
        self.capturing = False
        self.captured = None
        self.rank = None

    def update(self, runner, output):
        self.rank = getattr(getattr(runner, "parallel_config", None), "rank", None)
        for rid in output.finished_req_ids:
            self.prompts.pop(rid, None)
            self.seen.pop(rid, None)
        for req in output.scheduled_new_reqs:
            self.prompts.setdefault(req.req_id, req.prompt_len)
            self.seen.setdefault(req.req_id, set())

    def record(self, route, writer, slots):
        if self.active is not None:
            self.active.writers[route] = writer
            if not self.capturing:
                # A split OSCAR prefill can reuse its scratch slots immediately.
                self.active.slots[route].extend(_host(slots))

    def instrument(self, impl):
        """Wrap only traced instances. Preserve native signatures and recursion."""
        native = impl.native_impl
        reshape = native.reshape_and_cache

        @wraps(reshape)
        def cache(query, key, value, kv_cache, attn_metadata, output):
            result = reshape(query, key, value, kv_cache, attn_metadata, output)
            if (self.active is not None and len(kv_cache) > 1
                    and native.kv_sharing_target_layer_name is None
                    and native.key_cache.dtype == native.value_cache.dtype == torch.bfloat16
                    and native.key_cache.data_ptr() == kv_cache[0].data_ptr()
                    and native.value_cache.data_ptr() == kv_cache[1].data_ptr()):
                self.record("native", type(native).__name__ + ".reshape_and_cache",
                            attn_metadata.slot_mapping[:attn_metadata.num_actual_tokens])
            return result

        native.reshape_and_cache = cache
        forward = impl.forward

        @wraps(forward)
        def traced(layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
            def run():
                return forward(layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)

            if self.inside or attn_metadata is None or not query.shape[0]:
                return run()
            # A sampled or skipped outer call can recursively invoke OSCAR
            # on a subset. Its token offsets never describe the whole batch.
            self.inside = True
            try:
                if self.capturing:
                    if self.captured is not None:
                        return run()
                elif is_native_dummy_run() or not self.prompts or not self.pending(impl.provider, attn_metadata, "eager"):
                    return run()
                writes = self.active = Writes(layer.layer_name)
                result = run()
            finally:
                self.active = None
                self.inside = False
            if self.capturing:
                writes.inputs = _bindings(attn_metadata)
                self.captured = writes
            else:
                self.report(impl.provider, attn_metadata, writes, "eager")
            return result

        impl.forward = traced

    def graph(self, run, entries, context, provider):
        descriptor = context.batch_descriptor
        entry = entries.get(descriptor)
        replay = getattr(entry, "aclgraph", None) is not None
        self.capturing = not replay
        self.captured = None
        try:
            result = run()
        finally:
            self.capturing = False
        if not replay:
            entries[descriptor].mixed_writes = self.captured
            print(f"[oscar] MIXED_GRAPH route={entries.route} event=capture "
                  f"tokens={descriptor.num_tokens}", flush=True)
        elif not is_native_dummy_run():
            if not getattr(entry, "mixed_replayed", False):
                print(f"[oscar] MIXED_GRAPH route={entries.route} event=replay "
                      f"tokens={descriptor.num_tokens}", flush=True)
                entry.mixed_replayed = True
            writes = getattr(entry, "mixed_writes", None)
            if writes is None or writes.layer not in (context.attn_metadata or {}):
                print("[oscar] MIXED_KV status=UNVERIFIED reason=missing_capture", flush=True)
            else:
                meta = context.attn_metadata[writes.layer]
                if self.pending(provider, meta, "replay"):
                    self.report(provider, meta, writes, "replay")
        return result

    @staticmethod
    def signature(meta, execution):
        stage = "mtp" if getattr(meta, "oscar_draft", getattr(meta, "is_draft", False)) else "target"
        return execution, getattr(meta, "oscar_route", "oscar"), stage

    def pending(self, provider, meta, execution):
        signature = self.signature(meta, execution)
        return any(rid in self.seen and signature not in self.seen[rid]
                   for rid in provider.mixed_batch.req_ids)

    def report(self, provider, meta, writes, execution):
        signature = self.signature(meta, execution)
        _, batch, stage = signature
        ids = provider.mixed_batch.req_ids
        ends = (meta.actual_seq_lengths_q if hasattr(meta, "oscar_route")
                else _host(meta.query_start_loc[1:len(ids)+1]))
        replay = execution == "replay"
        if replay and writes.inputs != _bindings(meta):
            print("[oscar] MIXED_KV status=UNVERIFIED reason=graph_input_changed", flush=True)
            return
        columns = _columns(meta, writes, replay)
        if columns is None or len(ends) < len(ids):
            print("[oscar] MIXED_KV status=UNVERIFIED reason=incomplete_rows", flush=True)
            return
        short, long = columns
        mask = _host(meta.oscar_mask) if hasattr(meta, "oscar_mask") else None
        start = 0
        for rid, end in zip(ids, ends):
            native_slots = sum(s >= 0 for s in short[start:end])
            oscar_slots = sum(s >= 0 for s in long[start:end])
            row_mask = mask[start:end] if mask is not None else ()
            start = end
            if rid not in self.seen or signature in self.seen[rid]:
                continue
            self.seen[rid].add(signature)
            tokens = self.prompts[rid]
            route = {(True, False): "native", (False, True): "oscar",
                     (True, True): "both", (False, False): "none"}[bool(native_slots), bool(oscar_slots)]
            writer = writes.writers.get(route)
            expected = "native" if is_native(tokens) else "oscar"
            if route == "none":
                status = "NO_WRITE"
            elif route != expected or any(selected != is_native(tokens) for selected in row_mask):
                status = "MISMATCH"
            else:
                status = "OK" if writer else "UNVERIFIED"
            kv = {"native": "BF16", "oscar": "INT2"}.get(route, "unknown") if writer else "unknown"
            print(f"[oscar] MIXED_KV rank={self.rank} req_id={json.dumps(rid)} prompt_tokens={tokens} "
                  f"layer={writes.layer} stage={stage} execution={execution} batch={batch} route={route} kv={kv} "
                  f"writer={writer or 'unknown'} native_slots={native_slots} oscar_slots={oscar_slots} status={status}",
                  flush=True)
