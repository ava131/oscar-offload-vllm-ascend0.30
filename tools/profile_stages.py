"""Independent target/draft attribution using exact trace flow/correlation IDs."""
from collections import defaultdict
import math
from tools.summarize_timer import (_read_json, _UNIT_MS, _identity, _num,
    _is_device_trace, _scope_tree, _scopes_at, _correlations, _flow_identity,
    _canon, classify_kernel, _counter, _unit, _marker)


def _stage(name):
    marker = _marker(name)
    return marker if marker in {'target_forward', 'draft_forward', 'draft_proposal', 'sample_tokens'} else None


def parse_stages(path, missing=None, time_unit="us"):
    """Normalize SDK string timestamps once; only real device events add time.

Ascend _trace_event_manager.create_x_event emits ts=str and dur=float. Flow
families torch_to_npu/HostToDevice identify device tasks by exact pid/tid/ts;
wall-clock coincidence alone is never used for cross-thread attribution.
displayTimeUnit changes only Chrome's UI, not the timestamp unit.
"""
    missing = missing if missing is not None else []
    document = _read_json(path, missing)
    events = document.get("traceEvents", []) if isinstance(document, dict) else document
    if not isinstance(events, list) or not isinstance(time_unit, str) or time_unit not in _UNIT_MS:
        missing.append(f"unsupported_trace_schema_or_clock:{path}")
        return []
    factor = _UNIT_MS[time_unit]
    normalized, invalid = [], defaultdict(int)
    for raw in events:
        if not isinstance(raw, dict):
            invalid["non_object_event"] += 1
            continue
        event = dict(raw)
        if not isinstance(event.get("ph"), str):
            invalid["invalid_event_phase"] += 1
            continue
        args = event.get("args")
        if args is None:
            args = {}
        elif not isinstance(args, dict):
            invalid["non_object_args"] += 1
            args = {}
        event.update(args=args, pid=_identity(event.get("pid")), tid=_identity(event.get("tid")))
        if event.get("ph") in {"X", "s", "f"}:
            # Percent counters are accepted by _num; percentages are not clocks.
            start = None if isinstance(event.get("ts"), str) and "%" in event["ts"] else _num(event.get("ts"))
            duration = (None if isinstance(event.get("dur"), str) and "%" in event["dur"] else _num(event.get("dur"))) if event["ph"] == "X" else 0.0
            if (start is None or duration is None or duration < 0 or not math.isfinite(start + duration)
                    or not math.isfinite(start * factor) or not math.isfinite(duration * factor)):
                invalid["invalid_clock_or_duration"] += 1
                continue
            event.update(ts=start, dur=duration, end=start + duration)
        normalized.append(event)
    for reason, count in sorted(invalid.items()):
        missing.append(f"trace_invalid_records:{reason}:{count}:{path}")
    devices = {e["pid"] for e in normalized if e.get("ph") == "M" and e["pid"] is not None
               and e.get("name") == "process_name" and any(v in str(e["args"].get("name", "")).lower()
                                                           for v in ("ascend hardware", "npu", "device"))}
    complete = [e for e in normalized if e.get("ph") == "X"]
    device_events = [e for e in complete if _is_device_trace(e, devices)]
    markers = [e for e in complete if _stage(e.get("name")) and e["pid"] is not None and e["tid"] is not None]
    thread_scopes = defaultdict(list)
    for marker in markers:
        thread_scopes[(marker["pid"], marker["tid"])].append(marker)
    scope_indexes = {thread: _scope_tree(scopes) for thread, scopes in thread_scopes.items()}

    def containing(event, point=False):
        choices = [m for m in _scopes_at(scope_indexes.get((event["pid"], event["tid"])), event["ts"])
                   if m["end"] >= (event["ts"] if point else event["end"])]
        if not choices:
            return []
        smallest = min(m["dur"] for m in choices)
        return [m for m in choices if m["dur"] == smallest]

    anchors = defaultdict(list)
    for event in complete:
        if _is_device_trace(event, devices) or event["pid"] is None or event["tid"] is None:
            continue
        scopes = [event] if _stage(event.get("name")) else containing(event)
        for scope in scopes:
            for key in _correlations(event):
                anchors[key].append(scope)
    correlations = {}
    for key, scopes in anchors.items():
        # Many launches share one enclosing stage and correlation ID.
        # Deduplicate identical scopes before containment comparisons.
        scopes = list({(s["pid"], s["tid"], s["ts"], s["end"], s["name"]): s for s in scopes}.values())
        leaves = [s for s in scopes if not any(t["pid"] == s["pid"] and t["tid"] == s["tid"]
                  and t["ts"] >= s["ts"] and t["end"] <= s["end"] and t["dur"] < s["dur"] for t in scopes)]
        correlations[key] = {_stage(s["name"]) for s in leaves}

    flows = defaultdict(list)
    for event in normalized:
        if event.get("ph") in {"s", "f"} and (key := _flow_identity(event)) is not None:
            flows[key].append(event)
    device_points = defaultdict(list)
    for index, event in enumerate(device_events):
        if event["pid"] is not None and event["tid"] is not None:
            device_points[(event["pid"], event["tid"], event["ts"])].append(index)
    flow_phases = defaultdict(set)
    for endpoints in flows.values():
        phases = {_stage(scope["name"]) for e in endpoints if e["ph"] == "s" for scope in containing(e, point=True)}
        for event in endpoints:
            if event["ph"] == "f":
                for index in device_points.get((event["pid"], event["tid"], event["ts"]), []):
                    flow_phases[index].update(phases)
    from tools.profile_engines import engine_fields
    output = []
    for index, event in enumerate(device_events):
        args = {_canon(k): v for k, v in event["args"].items()}
        name, kind = str(event.get("name", "unknown")), str(args.get("optype", ""))
        phases = flow_phases[index].union(*(correlations.get(key, set()) for key in _correlations(event)))
        named = classify_kernel(name, kind)
        # Stage is independent of kernel family; ambiguous correlation remains unknown.
        phase = next(iter(phases)) if len(phases) == 1 else "unknown"
        output.append({"name": name, "op_type": kind, "duration_ms": event["dur"] * factor,
                       "start_ms": event["ts"] * factor, "task_id": _identity(args.get("taskid")),
                       "stream_id": _identity(args.get("streamid", event["tid"])), "device_id": _identity(args.get("deviceid")),
                       "phase": phase, "attribution": "trace_correlation" if phase != "unknown" else "unknown",
                       "counters": {k: {"value": n, "unit": _unit(k), "raw": v}
                                    for k, v in event["args"].items() if _counter(k) and (n := _num(v)) is not None},
                       "source": str(path), "placement": engine_fields(event["args"])})
    return output
