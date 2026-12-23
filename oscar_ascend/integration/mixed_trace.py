"""FULL writer evidence for the server log. Never read device data in capture."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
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
    """Snapshot on the producer stream before scratch/graph input reuse."""
    if tensor.device.type == "cpu":
        return tensor.detach().clone()
    host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
    return host.copy_(tensor.detach(), non_blocking=True)


def _bindings(meta):
    ptrs = [meta.slot_mapping.data_ptr()]
    if hasattr(meta, "oscar_compressed"):
        ptrs.extend([meta.oscar_compressed.slot_mapping.data_ptr(), meta.oscar_mask.data_ptr()])
    return tuple(ptrs)


def _snapshot(meta, writes, replay, rows):
    ends = (tuple(meta.actual_seq_lengths_q[:rows]) if hasattr(meta, "oscar_route")
            else _host(meta.query_start_loc[1:rows+1]))
    mask = _host(meta.oscar_mask) if hasattr(meta, "oscar_mask") else None
    if replay:
        # The writers are fixed by capture. Only current input buffers carry
        # actual request slots. Never mutate the graph entry's receipts.
        route = getattr(meta, "oscar_route", "oscar")
        short = [_host(meta.slot_mapping)] if route != "oscar" else []
        long = [_host(getattr(meta, "oscar_compressed", meta).slot_mapping)] if route != "native" else []
    else:
        short, long = writes.slots["native"], writes.slots["oscar"]
    parts = None
    if hasattr(meta, "oscar_parts"):
        _, short_ids, _, long_ids = meta.oscar_parts
        parts = tuple(ids if isinstance(ids, slice) else _host(ids) for ids in (short_ids, long_ids))
    return ends, mask, short, long, parts, meta.num_actual_tokens


def _columns(snapshot):
    """Reassemble split writers and restore mixed eager rows on the CPU."""
    ends, mask, short, long, parts, tokens = snapshot
    columns = []
    for i, chunks in enumerate((short, long)):
        values = [slot for chunk in chunks for slot in chunk.tolist()]
        if parts is None:
            columns.append(values)
            continue
        ids = parts[i]
        indices = range(ids.start, ids.stop) if isinstance(ids, slice) else ids.tolist()
        if len(indices) != len(values):
            return None
        column = [-1] * tokens
        for index, slot in zip(indices, values):
            column[index] = slot
        columns.append(column)
    return (ends if isinstance(ends, tuple) else ends.tolist(),
            mask.tolist() if mask is not None else None, *columns)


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
        self.sampled = set()
        self.executor = None
        self.capacity = BoundedSemaphore(32)

    def update(self, runner, output):
        self.rank = getattr(getattr(runner, "parallel_config", None), "rank", getattr(runner, "tp_rank", 0))
        self.sampled.clear()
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
                self.active.slots[route].append(_host(slots))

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
        if signature in self.sampled:
            return False
        if any(rid in self.seen and signature not in self.seen[rid]
               for rid in provider.mixed_batch.req_ids):
            return True
        self.sampled.add(signature)
        return False

    def report(self, provider, meta, writes, execution):
        signature = self.signature(meta, execution)
        replay = execution == "replay"
        if replay and writes.inputs != _bindings(meta):
            print("[oscar] MIXED_KV status=UNVERIFIED reason=graph_input_changed", flush=True)
            return
        # Request order and prompts may change before the device finishes.
        # Keep only immutable row information and CPU snapshots in the queue.
        ids = tuple(provider.mixed_batch.req_ids)
        pending = {rid: self.prompts[rid] for rid in ids
                   if rid in self.seen and signature not in self.seen[rid]}
        device = meta.slot_mapping.device
        if device.type != "cpu" and not self.capacity.acquire(blocking=False):
            print("[oscar] MIXED_KV status=UNVERIFIED reason=log_queue_full", flush=True)
            return
        snapshot = _snapshot(meta, writes, replay, len(ids))
        args = (self.rank, signature, ids, pending, writes.layer, writes.writers, snapshot)
        for rid in pending:
            self.seen[rid].add(signature)
        self.sampled.add(signature)
        if device.type == "cpu":
            return self._emit(*args)
        # This is a completion fence, without timing. The inference thread
        # never waits on the NPU or reads the contents of pinned buffers.
        ready = torch.get_device_module(device).Event()
        ready.record()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oscar-log")
        self.executor.submit(self._drain, device, ready, args)

    def _drain(self, device, ready, args):
        try:
            with torch.get_device_module(device).device(device):
                ready.synchronize()
            self._emit(*args)
        except Exception as error:
            print(f"[oscar] MIXED_KV status=UNVERIFIED reason={type(error).__name__}", flush=True)
        finally:
            self.capacity.release()

    @staticmethod
    def _emit(rank, signature, ids, pending, layer, writers, snapshot):
        execution, batch, stage = signature
        columns = _columns(snapshot)
        if columns is None or len(columns[0]) < len(ids):
            print("[oscar] MIXED_KV status=UNVERIFIED reason=incomplete_rows", flush=True)
            return
        ends, mask, short, long = columns
        start = 0
        for rid, end in zip(ids, ends):
            begin, start = start, end
            if rid not in pending:
                continue
            native_slots = sum(s >= 0 for s in short[begin:end])
            oscar_slots = sum(s >= 0 for s in long[begin:end])
            row_mask = mask[begin:end] if mask is not None else ()
            tokens = pending[rid]
            route = {(True, False): "native", (False, True): "oscar",
                     (True, True): "both", (False, False): "none"}[bool(native_slots), bool(oscar_slots)]
            writer = writers.get(route)
            expected = "native" if is_native(tokens) else "oscar"
            if route == "none":
                status = "NO_WRITE"
            elif route != expected or any(selected != is_native(tokens) for selected in row_mask):
                status = "MISMATCH"
            else:
                status = "OK" if writer else "UNVERIFIED"
            kv = {"native": "BF16", "oscar": "INT2"}.get(route, "unknown") if writer else "unknown"
            print(f"[oscar] MIXED_KV rank={rank} req_id={json.dumps(rid)} prompt_tokens={tokens} "
                  f"layer={layer} stage={stage} execution={execution} batch={batch} route={route} kv={kv} "
                  f"writer={writer or 'unknown'} native_slots={native_slots} oscar_slots={oscar_slots} status={status}",
                  flush=True)
