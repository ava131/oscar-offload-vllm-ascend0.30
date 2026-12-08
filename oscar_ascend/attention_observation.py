"""Work counters for one target FULL layer on TP rank 0.

The writer increments its four counters on device, including on replay. Host
projection choices are fixed for a captured graph. Remember them at capture
and charge them once per actual replay submission. Worker control RPCs run
on the worker execution thread, between the client's measured requests.
"""
from collections import Counter
from contextvars import ContextVar
import os
import re

from .integration.dummy_context import is_native_dummy_run


class WorkerObservation:
    def __init__(self):
        self.layer = None
        self.device_counts = None
        self.trial = None
        self.counts = Counter()
        self.capture = ContextVar("oscar_projection_capture", default=None)
        self.incomplete = set()

    def graph_call(self, original, wrapper, context, args, kwargs):
        if self.layer is None or context.cudagraph_runtime_mode != wrapper.runtime_mode:
            return original(wrapper, *args, **kwargs)
        descriptor = context.batch_descriptor
        entry = wrapper.concrete_aclgraph_entries.get(descriptor)
        graph = getattr(entry, "aclgraph", None)
        if graph is None:
            template = Counter()
            token = self.capture.set(template)
            try:
                result = original(wrapper, *args, **kwargs)
            finally:
                self.capture.reset(token)
            entry = wrapper.concrete_aclgraph_entries.get(descriptor)
            if getattr(entry, "aclgraph", None) is not None:
                entry._oscar_projection_template = (id(entry.aclgraph), template)
            if self.trial:
                self.incomplete.add("graph_captured_during_benchmark")
            return result
        result = original(wrapper, *args, **kwargs)
        if self.trial:
            if is_native_dummy_run():
                self.incomplete.add("dummy_replayed_during_benchmark")
            else:
                graph_id, template = getattr(entry, "_oscar_projection_template", (None, None))
                if graph_id != id(graph) or not template:
                    self.incomplete.add("unobserved_projection_graph")
                else:
                    self.counts.update(template)
                self.counts["graph_replays"] += 1
        return result

    def projection(self, metadata, routes, nbytes):
        dest = self.capture.get()
        if dest is None:
            if self.trial is None:
                return
            if (is_native_dummy_run() or getattr(metadata, "dummy_origin", False)
                    or getattr(metadata, "capture_origin", False)):
                self.incomplete.add("synthetic_forward_during_benchmark")
                return
            dest = self.counts
            dest["eager_projection_calls"] += 1
        for component, route in zip("qkv", routes):
            dest[f"{component}_{route}"] += 1
        dest["avoided_explicit_copy_bytes"] += nbytes

    def control(self, action, trial):
        if self.device_counts is None or self.layer is None:
            return {"error": "sample_layer_unavailable"}
        import torch
        device = self.device_counts.device
        if action == "begin":
            # Compare cumulative device values at two idle boundaries. A
            # reset on a different stream could race a just-finished replay.
            torch.npu.synchronize(device)
            self.start = self.device_counts.cpu().sum(0).tolist()
            self.counts.clear()
            self.incomplete.clear()
            self.trial = trial
            return {"layer": self.layer, "tp_rank": 0}
        if action != "end" or self.trial != trial:
            return {"error": "worker_benchmark_id_mismatch"}
        self.trial = None
        torch.npu.synchronize(device)
        values = self.device_counts.cpu().sum(0).tolist()
        skipped, records, dmas, visited = [v - s for v, s in zip(values, self.start)]
        if not (0 <= skipped <= visited and 0 <= dmas <= records <= visited - skipped):
            self.incomplete.add("invalid_writer_counters")
        host = self.counts
        return {
            "tp_rank": 0, "layer": self.layer,
            "graph_replays": host["graph_replays"],
            "eager_projection_calls": host["eager_projection_calls"],
            "coverage_errors": sorted(self.incomplete),
            "opt2": {**{f"{p}_{r}": host[f"{p}_{r}"] for p in "qkv"
                        for r in ("contiguous", "bypass", "copied")},
                     "avoided_explicit_copy_bytes": host["avoided_explicit_copy_bytes"]},
            "opt3": {"cropped_token_rows": host["cropped_token_rows"],
                     "skipped_negative_records": skipped,
                     "avoided_kv_quant_calls": 2 * (host["cropped_records"] + skipped)},
            "opt4": {"history_records": records, "history_dma": dmas,
                     "avoided_history_dma": records - dmas},
            "visited_writer_records": visited,
        }


worker_observation = WorkerObservation()


def bind_sample_layer(names, device):
    from vllm.distributed import get_tensor_model_parallel_rank
    if get_tensor_model_parallel_rank() != 0 or not names:
        return
    import torch
    # The caller supplies target FULL layers only. Compare numeric layer IDs
    # so layer 11 cannot win over layer 3 by lexicographic order.
    name = min(names, key=lambda n: int(re.search(r"\.layers\.(\d+)\.", n)[1]))
    obs = worker_observation
    if obs.device_counts is None:
        obs.device_counts = torch.zeros((32, 4), dtype=torch.int64, device=device)
    obs.layer = name


def record_projection(state, metadata, q_route, k_route, v_route, avoided_explicit_copy_bytes):
    obs = worker_observation
    if obs.device_counts is not None and getattr(state, "attention_counters", None) is obs.device_counts:
        obs.projection(metadata, (q_route, k_route, v_route), avoided_explicit_copy_bytes)


def record_crop(state, cropped_token_rows, num_kv_heads):
    obs = worker_observation
    if (obs.trial and obs.device_counts is not None
            and getattr(state, "attention_counters", None) is obs.device_counts):
        obs.counts["cropped_token_rows"] += cropped_token_rows
        obs.counts["cropped_records"] += cropped_token_rows * num_kv_heads


def worker_control(worker, action, run_id, benchmark_id):
    from vllm.distributed import get_tensor_model_parallel_rank
    if get_tensor_model_parallel_rank() != 0:
        return None
    if not run_id or run_id != os.environ.get("OSCAR_ATTENTION_RUN_ID"):
        return {"error": "unknown_service_run"}
    return worker_observation.control(action, benchmark_id)
