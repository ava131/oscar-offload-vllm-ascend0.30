"""Archive #130/#157/#171/#177: host observations, no device synchronization.

Request completion is counted after native stop clipping; async batch snapshots
are immutable. Diagnostic I/O cannot fail inference or block its hot path.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import struct
import sys
import threading
import time
from uuid import uuid4


class Writer:
    def __init__(self, stats):
        self.stats = stats
        self.queue = queue.Queue(maxsize=4096)
        self.stop = threading.Event()
        self.dropped = 0
        self.error = None
        directory = Path(os.environ.get("OSCAR_SERVING_STATS_DIR", "logs/serving-statistics"))
        self.path = directory / (stats.run_id + ".jsonl")
        self.thread = threading.Thread(target=self.run, daemon=True, name="OscarStatistics")
        self.thread.start()

    def emit(self, row):
        try:
            self.queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def run(self):
        stream = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            stream = self.path.open("a", encoding="utf-8")
            print(f"[oscar-stats] statistics_file={self.path}", flush=True)
        except OSError as exc:
            self.error = str(exc)
            print(f"[oscar-stats] persistence unavailable: {exc}", file=sys.stderr, flush=True)
        while not self.stop.is_set() or not self.queue.empty():
            try:
                row = self.queue.get(timeout=1)
            except queue.Empty:
                if stream:
                    try:
                        stream.flush()
                    except OSError as exc:
                        self.error = str(exc)
                        print(f"[oscar-stats] logging error: {exc}", file=sys.stderr, flush=True)
                        stream = None
                self.stats.report()
                continue
            try:
                line = json.dumps(row, allow_nan=False)
                self.stats.print_record(row)
                if stream:
                    stream.write(line + "\n")
                    if row["event"] == "SUMMARY":
                        stream.flush()
            except (OSError, ValueError) as exc:
                self.dropped += 1
                if self.error is None:
                    self.error = str(exc)
                    print(f"[oscar-stats] logging error: {exc}", file=sys.stderr, flush=True)
                if stream:
                    try:
                        stream.close()
                    except OSError as close_error:
                        self.error = f"{exc}; close: {close_error}"
                    stream = None
            finally:
                self.queue.task_done()
            self.stats.report()
        if stream:
            try:
                stream.close()
            except OSError as exc:
                self.error = str(exc)
                print(f"[oscar-stats] close error: {exc}", file=sys.stderr, flush=True)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            print("[oscar-stats] incomplete shutdown: log writer still draining", file=sys.stderr, flush=True)


def mtp_counts():
    return {"events": 0, "drafted": 0, "accepted": 0, "positions": []}


def add_mtp(dst, src):
    for key in ("events", "drafted", "accepted"):
        dst[key] += src[key]
    while len(dst["positions"]) < len(src["positions"]):
        dst["positions"].append(0)
    for i, value in enumerate(src["positions"]):
        dst["positions"][i] += value


def console_record(row):
    """Pure terminal projection; full JSONL and offline MTP stay intact."""
    total, interval = row.get("cumulative", {}), row.get("interval", {})
    cohorts = total.get("cohorts", {})
    full = cohorts.get("zero_prompt_compute", {})
    shares = total.get("token_shares", {})

    def number(value, precision=0, scale=1, suffix=""):
        return "-" if value is None else f"{value * scale:.{precision}f}{suffix}"

    def count(mapping, key):
        return number(mapping.get(key))

    duration = number(row.get("interval_seconds"), suffix="s")
    lines = [
        f"[oscar-stats] requests: total={count(total, 'requests')} "
        f"(+{count(interval, 'requests')}/{duration}) pending={count(row, 'incomplete_requests')} | "
        f"reuse={count(total, 'reused_requests')}/{count(total, 'cache_accounted_requests')} "
        f"({number(total.get('request_reuse_fraction'), 1, 100, '%')})",
        "[oscar-stats] cache total: " + " ".join(
            f"{label}={number(shares.get(key), 1, 100, '%')}"
            for label, key in (("local", "local_tokens"), ("external", "external_tokens"), ("fresh", "fresh_tokens")))
        + f" | full-hit={count(full, 'N')} logits-only={count(cohorts.get('logits_only', {}), 'N')}",
        f"[oscar-stats] full-hit total: TTFT={number(full.get('mean_ttft_s'), 2, suffix='s')} "
        f"E2E={number(full.get('mean_e2e_s'), 2, suffix='s')} "
        f"TPOT={number(full.get('mean_tpot_s'), 1, 1000, 'ms')} | "
        f"decode batches/{duration}={count(interval, 'decode_only_batches')}",
    ]
    routes = total.get("mixed_routes")
    if routes:
        lines.append(f"[oscar-stats] MIXED_ROUTES registered_native_bf16={routes['native']} "
                     f"registered_oscar_int2={routes['oscar']} evidence=scheduler")
        for route, bucket in total.get("mixed_latency", {}).items():
            lines.append(f"[oscar-stats] MIXED_LATENCY route={route} completed={bucket['N']} "
                         f"mean_ttft_ms={number(bucket['mean_ttft_s'], 1, 1000)} "
                         f"mean_tpot_ms={number(bucket['mean_tpot_s'], 2, 1000)}")
    if row.get("dropped_records") or row.get("persistence_error"):
        lines.append(f"[oscar-stats] warning: dropped={row.get('dropped_records', 0)} "
                     f"persistence={'failed' if row.get('persistence_error') else 'ok'}")
    return "\n".join(lines)


def totals():
    return {"completed_batches": 0, "decode_only_batches": 0,
            "decode_only_requests_scheduled": 0, "decode_only_emitted_tokens": 0,
            "decode_only_host_latency_sum_s": 0., "requests": 0,
            "cache_accounted_requests": 0, "reused_requests": 0,
            "prompt_tokens": 0, "local_tokens": 0, "external_tokens": 0,
            "fresh_tokens": 0, "mtp": mtp_counts(), "decode_mtp": mtp_counts(),
            "cohorts": {}, "lookup_outcomes": {}}


def cohort():
    return {"N": 0, "ttft_n": 0, "ttft_sum_s": 0., "e2e_sum_s": 0.,
            "tpot_n": 0, "tpot_sum_s": 0., "mtp": mtp_counts()}


class ServingStats:
    def __init__(self, *, sink=None, clock=time.monotonic, background=False):
        self.clock = clock
        self.run_id = f"{os.getpid()}-{uuid4().hex}"
        self.sequence = self.request_sequence = 0
        self.lock = threading.RLock()
        self.requests, self.batches, self.pending = {}, {}, {}
        self.context = None
        self.last = clock()
        self.cumulative, self.interval = totals(), totals()
        self.writer = Writer(self) if background else None
        self.sink = sink or (self.writer.emit if self.writer else self.print_record)

    @staticmethod
    def print_record(row):
        if row["event"] == "SUMMARY":
            print(console_record(row), flush=True)

    def emit(self, event, **fields):
        self.sequence += 1
        self.sink({"event": event, "run_id": self.run_id, "sequence": self.sequence,
                   "wall_time": time.time(), "monotonic": self.clock(), **fields})

    def registered(self, request):
        with self.lock:
            rid = request.request_id
            if rid in self.requests:
                self.requests[rid]["streaming"] = True
                return
            self.request_sequence += 1
            tokens = getattr(request, "prompt_token_ids", None)
            fingerprint = None
            if tokens is not None:
                digest = hashlib.sha256()
                for token in tokens:
                    digest.update(struct.pack("<q", token))
                fingerprint = digest.hexdigest()
            record = {"key": self.request_sequence, "request_id": rid, "start": self.clock(),
                      "first": None, "last": None, "tokens": 0, "prompt": request.num_prompt_tokens,
                      "cached": None, "local": None, "external": None, "terminal": None,
                      "preemptions": request.num_preemptions, "recomputed": False,
                      "streaming": bool(getattr(request, "resumable", False)),
                      "fingerprint": fingerprint, "mtp": mtp_counts()}
            self.requests[rid] = record
            # Count the scheduler's pinned decision only. Never infer execution
            # from a length, or label an unpatched/native service as mixed.
            native = getattr(request, "_oscar_native", None)
            fields = {}
            if type(native) is bool:
                route = "native" if native else "oscar"
                fields["mixed_route"] = record["mixed_route"] = route
                for total in (self.cumulative, self.interval):
                    total.setdefault("mixed_routes", {"native": 0, "oscar": 0})[route] += 1
            self.emit("REQUEST_REGISTERED", request_id=rid, request_key=record["key"],
                      prompt_tokens=record["prompt"], fingerprint=fingerprint, **fields,
                      fingerprint_status="token_ids" if fingerprint else "unavailable_non_token_input")

    def coverage(self, request, local, external, terminal):
        with self.lock:
            record = self.requests.get(request.request_id)
            if record is not None:
                if request.num_preemptions != record["preemptions"]:
                    record["recomputed"] = True
                if record["local"] is None:
                    record.update(local=local, external=external, terminal=terminal)

    def diagnostic(self, event, **fields):
        with self.lock:
            if event == "LOOKUP":
                for total in (self.interval, self.cumulative):
                    reasons = total["lookup_outcomes"]
                    reason = fields["outcome"]
                    reasons[reason] = reasons.get(reason, 0) + 1
            self.emit(event, **fields)

    def scheduled(self, scheduler, output):
        with self.lock:
            rows = [scheduler.requests[r] for r in output.num_scheduled_tokens]
            identities = {}
            for r in rows:
                if r.request_id not in self.requests:
                    self.registered(r)
                rec = self.requests[r.request_id]
                if rec["cached"] is None:
                    rec["cached"] = min(r.num_prompt_tokens, r.num_computed_tokens)
                    prefill = getattr(r, "prefill_stats", None)
                    if rec["local"] is None and prefill is not None:
                        local = getattr(prefill, "num_local_cached_tokens", None)
                        external = getattr(prefill, "num_external_cached_tokens", None)
                        if local is not None and external is not None:
                            rec.update(local=local, external=external)
                    self.emit("FIRST_EXECUTION", request_id=r.request_id, request_key=rec["key"],
                              cached_tokens=rec["cached"], remaining_prompt_tokens=rec["prompt"]-rec["cached"])
                rec["recomputed"] |= r.num_preemptions != rec["preemptions"]
                identities[r.request_id] = rec["key"]
            pure = bool(rows) and not output.scheduled_encoder_inputs and all(
                r.num_computed_tokens >= max(r.num_prompt_tokens, r.num_tokens-1) for r in rows)
            self.batches[id(output)] = {"output": output, "pure": bool(pure),
                "start": self.clock(), "size": len(rows), "identities": identities, "mtp": mtp_counts()}

    def observe_mtp(self, drafted, accepted, width, request_id):
        with self.lock:
            sample = {"events": 1, "drafted": drafted, "accepted": accepted,
                      "positions": [int(i < accepted) for i in range(width)]}
            for total in (self.cumulative, self.interval):
                add_mtp(total["mtp"], sample)
            if self.context:
                add_mtp(self.context["mtp"], sample)
                if self.context["pure"]:
                    for total in (self.cumulative, self.interval):
                        add_mtp(total["decode_mtp"], sample)
                rec = self.requests.get(request_id)
                if rec and self.context["identities"].get(request_id) == rec["key"]:
                    add_mtp(rec["mtp"], sample)

    def freed(self, request):
        with self.lock:
            rec = self.requests.get(request.request_id)
            if not rec:
                return
            rec["recomputed"] |= request.num_preemptions != rec["preemptions"]
            status = getattr(request.status, "name", "UNKNOWN")
            if self.context is not None:
                self.pending[request.request_id] = status
            else:
                self.finish(request.request_id, status, self.clock())

    def finish(self, rid, status, now):
        rec = self.requests.pop(rid, None)
        if rec is None:
            return
        success = status in {"FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"}
        cached = rec["cached"]
        remaining = rec["prompt"]-cached if cached is not None else None
        if not success:
            label = "aborted_or_error"
        elif rec["streaming"]:
            label = "streaming_unsupported"
        elif rec["recomputed"]:
            label = "preempted_or_recomputed"
        elif remaining is None:
            label = "unobserved_execution"
        elif remaining == 0:
            label = "zero_prompt_compute"
        elif remaining <= 1:
            label = "logits_only"
        elif rec["terminal"] and cached >= rec["terminal"]:
            label = "full_checkpoint_with_tail"
        else:
            label = "partial_hit" if cached else "cold"
        ttft = rec["first"]-rec["start"] if rec["first"] is not None else None
        tpot = (rec["last"]-rec["first"])/(rec["tokens"]-1) if rec["tokens"] > 1 else None
        e2e = now-rec["start"]
        for total in (self.cumulative, self.interval):
            total["requests"] += 1
            bucket = total["cohorts"].setdefault(label, cohort())
            bucket["N"] += 1
            bucket["e2e_sum_s"] += e2e
            for metric, value in (("ttft", ttft), ("tpot", tpot)):
                if value is not None:
                    bucket[metric+"_n"] += 1
                    bucket[metric+"_sum_s"] += value
            add_mtp(bucket["mtp"], rec["mtp"])
            if success and "mixed_route" in rec and not rec["streaming"]:
                route = rec["mixed_route"]
                latency = total.setdefault("mixed_latency", {}).setdefault(
                    route, {"N": 0, "ttft_n": 0, "ttft_sum_s": 0., "tpot_n": 0, "tpot_sum_s": 0.})
                latency["N"] += 1
                for metric, value in (("ttft", ttft), ("tpot", tpot)):
                    if value is not None:
                        latency[metric+"_n"] += 1
                        latency[metric+"_sum_s"] += value
            if success and not rec["recomputed"] and not rec["streaming"] and rec["local"] is not None:
                total["cache_accounted_requests"] += 1
                total["reused_requests"] += int(rec["local"]+rec["external"] > 0)
                total["prompt_tokens"] += rec["prompt"]
                total["local_tokens"] += rec["local"]
                total["external_tokens"] += rec["external"]
                total["fresh_tokens"] += rec["prompt"]-rec["local"]-rec["external"]
        self.emit("REQUEST_COMPLETE", request_id=rid, request_key=rec["key"],
                  fingerprint=rec["fingerprint"], cohort=label, status=status,
                  prompt_tokens=rec["prompt"], cached_tokens=cached, remaining_prompt_tokens=remaining,
                  local_tokens=rec["local"], external_tokens=rec["external"],
                  output_tokens=rec["tokens"], ttft_s=ttft, e2e_s=e2e, tpot_s=tpot,
                  mtp=copy.deepcopy(rec["mtp"]))

    def completed(self, output, results, now=None):
        with self.lock:
            batch = self.batches.pop(id(output), None)
            if batch is None:
                return
            now = self.clock() if now is None else now
            emitted = 0
            for result in results.values():
                for row in result.outputs:
                    rec = self.requests.get(row.request_id)
                    if not rec or batch["identities"].get(row.request_id) != rec["key"]:
                        continue
                    if row.new_token_ids:
                        rec["first"] = rec["first"] if rec["first"] is not None else now
                        rec["last"] = now
                        rec["tokens"] += len(row.new_token_ids)
                        emitted += len(row.new_token_ids)
                    if getattr(row, "finish_reason", None) is not None:
                        self.pending.setdefault(row.request_id, "FINISHED_STOPPED")
            for rid, status in self.pending.items():
                self.finish(rid, status, now)
            self.pending.clear()
            for total in (self.cumulative, self.interval):
                total["completed_batches"] += 1
                if batch["pure"]:
                    total["decode_only_batches"] += 1
                    total["decode_only_requests_scheduled"] += batch["size"]
                    total["decode_only_emitted_tokens"] += emitted
                    total["decode_only_host_latency_sum_s"] += now-batch["start"]
            self.context = None
            self.report()

    @staticmethod
    def rendered(total):
        result = copy.deepcopy(total)
        for name in ("zero_prompt_compute", "logits_only", "full_checkpoint_with_tail"):
            result["cohorts"].setdefault(name, cohort())
        for bucket in (*result["cohorts"].values(), *result.get("mixed_latency", {}).values()):
            for metric in ("ttft", "tpot"):
                bucket["mean_"+metric+"_s"] = bucket[metric+"_sum_s"]/bucket[metric+"_n"] if bucket[metric+"_n"] else None
            if "e2e_sum_s" in bucket:
                bucket["mean_e2e_s"] = bucket["e2e_sum_s"]/bucket["N"] if bucket["N"] else None
        p, n = result["prompt_tokens"], result["cache_accounted_requests"]
        result["request_reuse_fraction"] = result["reused_requests"]/n if n else None
        result["token_shares"] = {key: result[key]/p if p else None for key in ("local_tokens", "external_tokens", "fresh_tokens")}
        b = result["decode_only_batches"]
        result["decode_only_mean_batch_size"] = result["decode_only_requests_scheduled"]/b if b else None
        result["decode_only_mean_host_latency_s"] = result["decode_only_host_latency_sum_s"]/b if b else None
        return result

    def report(self, force=False):
        with self.lock:
            now = self.clock()
            if force or now-self.last >= 30:
                self.emit("SUMMARY", cumulative=self.rendered(self.cumulative), interval=self.rendered(self.interval),
                          interval_seconds=now-self.last, incomplete_requests=len(self.requests),
                          outstanding_batches=len(self.batches), dropped_records=self.writer.dropped if self.writer else 0,
                          persistence_error=self.writer.error if self.writer else None,
                          scope="scheduler host observations; async batch durations overlap; not device throughput")
                self.interval = totals()
                self.last = now

    def close(self):
        self.report(force=True)
        if self.writer:
            self.writer.close()


def observer(scheduler):
    if not hasattr(scheduler, "_oscar_serving_stats"):
        scheduler._oscar_serving_stats = ServingStats(background=True)
        scheduler._oscar_serving_stats.emit("CONFIGURED", effective_draft_depth=getattr(scheduler, "num_spec_tokens", None),
            statistics_only=os.environ.get("OSCAR_ENABLED") != "1")
    return scheduler._oscar_serving_stats


def install(module, patch):
    def registered(original):
        def wrapped(scheduler, request, *args, **kwargs):
            stats = observer(scheduler)
            if os.environ.get("OSCAR_PROFILE_CONTROL"):
                from oscar_ascend.serving_profile import freeze_stats
                freeze_stats(stats)
            stats.registered(request)
            return original(scheduler, request, *args, **kwargs)
        return wrapped

    def mtp(original):
        def wrapped(scheduler, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                    num_invalid_spec_tokens, request_id):
            result = original(scheduler, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                              num_invalid_spec_tokens, request_id)
            if result is not None and num_draft_tokens:
                observer(scheduler).observe_mtp(num_draft_tokens-(num_invalid_spec_tokens or {}).get(request_id, 0),
                    num_accepted_tokens, scheduler.num_spec_tokens, request_id)
            return result
        return wrapped

    def scheduled(original):
        def wrapped(scheduler, output):
            if os.environ.get("OSCAR_PROFILE_CONTROL"):
                from oscar_ascend.serving_profile import schedule_without_offload
                schedule_without_offload(scheduler, output)
            observer(scheduler).scheduled(scheduler, output)
            return original(scheduler, output)
        return wrapped

    def completed(original):
        def wrapped(scheduler, output, *args, **kwargs):
            stats = observer(scheduler)
            now = stats.clock()
            stats.context = stats.batches.get(id(output))
            try:
                result = original(scheduler, output, *args, **kwargs)
                connector = getattr(scheduler, "connector", None)
                if getattr(connector, "_oscar_offload", False):
                    connector.scheduler_state.after_output(output)
                stats.completed(output, result, now)
                return result
            finally:
                stats.context = None
        return wrapped

    def freed(original):
        def wrapped(scheduler, request, *args, **kwargs):
            result = original(scheduler, request, *args, **kwargs)
            observer(scheduler).freed(request)
            return result
        return wrapped

    def shutdown(original):
        def wrapped(scheduler, *args, **kwargs):
            try:
                return original(scheduler, *args, **kwargs)
            finally:
                observer(scheduler).close()
        return wrapped
    for name, builder in (("add_request", registered), ("_update_after_schedule", scheduled),
                          ("update_from_output", completed), ("_free_request", freed),
                          ("shutdown", shutdown), ("make_spec_decoding_stats", mtp)):
        patch(module.Scheduler, name, builder)
