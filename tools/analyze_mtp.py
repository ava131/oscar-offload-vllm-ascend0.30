"""Standalone vLLM MTP analyzer (standard library only).

Archive #130/#177: count-weighted acceptance; rounded native text cannot
identify exact draft-event counts. No fixed log interval or draft width.
"""
import argparse
import json
import re
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def rates(counts):
    a, d, q = counts["accepted"], counts["drafted"], counts.get("events")
    return {**counts, "acceptance": a/d if d else None,
            "mean_acceptance_length": 1+a/q if q else None,
            "position_acceptance": [x/q for x in counts.get("positions", [])] if q else None}


def add(target, value):
    for field in ("accepted", "drafted", "events"):
        if value.get(field) is None or target.get(field) is None:
            target[field] = None
        else:
            target[field] += value[field]
    positions = value.get("positions")
    if positions is None or target.get("positions") is None:
        target["positions"] = None
    else:
        while len(target["positions"]) < len(positions):
            target["positions"].append(0)
        for i, count in enumerate(positions):
            target["positions"][i] += count


def empty():
    return {"accepted": 0, "drafted": 0, "events": 0, "positions": []}


def validate(counts):
    if any(type(counts[k]) is not int or counts[k] < 0 for k in ("accepted", "drafted", "events")):
        raise ValueError("invalid counters")
    if counts["accepted"] > counts["drafted"]:
        raise ValueError("accepted exceeds drafted")
    positions = counts["positions"]
    if (any(type(n) is not int or n < 0 or n > counts["events"] for n in positions)
            or positions != sorted(positions, reverse=True) or sum(positions) != counts["accepted"]):
        raise ValueError("invalid positions")


def analyze(path):
    samples, warnings, seen = [], [], set()
    structured, groups, clocks, active_runs = {}, {}, {}, {}
    segment = 0
    for number, raw in enumerate(Path(path).read_text(errors="replace").splitlines(), 1):
        line = ANSI.sub("", raw)
        start = line.find("{")
        if start >= 0 and (line.lstrip().startswith("{") or "[oscar-stats]" in line):
            try:
                row = json.loads(line[start:])
                if row.get("event") == "SUMMARY" and "cumulative" in row:
                    source_identity = row["run_id"]
                    identity = active_runs.get(source_identity, source_identity)
                    previous = structured.get(identity)
                    seq = row["sequence"]
                    if previous is None or seq > previous["sequence"]:
                        counts = row["cumulative"]["mtp"]
                        validate(counts)
                        validate(row["cumulative"]["decode_mtp"])
                        if previous and any(counts[k] < previous["cumulative"]["mtp"][k] for k in ("accepted", "drafted", "events")):
                            warnings.append({"line": number, "reason": "cumulative counter reset within run identity"})
                            identity = identity + ":reset:" + str(seq)
                        active_runs[source_identity] = identity
                        structured[identity] = row
                    if row.get("dropped_records") or row.get("persistence_error"):
                        warnings.append({"line": number, "reason": "incomplete detailed telemetry", "dropped": row.get("dropped_records")})
            except (ValueError, KeyError, TypeError):
                warnings.append({"line": number, "reason": "malformed structured statistics"})
        if "Initializing a V1 LLM engine" in line or "Starting vLLM API server" in line:
            segment += 1
        if "SpecDecoding metrics:" not in line:
            continue
        counts = re.search(r"Accepted:\s*(\d+) tokens,\s*Drafted:\s*(\d+) tokens", line)
        if not counts:
            warnings.append({"line": number, "reason": "missing integer counters"})
            continue
        a, d = map(int, counts.groups())
        if a > d:
            warnings.append({"line": number, "reason": "accepted exceeds drafted"})
            continue
        pid = re.search(r"pid[=:](\d+)", line)
        engine = re.search(r"Engine\s+(\w+)", line)
        timestamp = re.search(r"(?:(\d{4}-)?(\d{2}-\d{2})[ T])?(\d{2}:\d{2}:\d{2}(?:\.\d+)?)", line)
        pid_name = pid[1] if pid else "unknown"
        engine_name = engine[1] if engine else "unknown"
        identity = f"segment={segment};pid={pid_name};engine={engine_name}"
        stamp = timestamp[0] if timestamp else None
        payload = line.split("SpecDecoding metrics:", 1)[1]
        dedup_key = (identity, stamp, payload)
        if stamp and dedup_key in seen:
            warnings.append({"line": number, "reason": "duplicate timestamp/identity/payload omitted"})
            continue
        seen.add(dedup_key)
        day = 0
        if timestamp:
            h, m, sec = map(float, timestamp[3].split(":"))
            seconds = h*3600+m*60+sec
            prev, day = clocks.get(identity, (seconds, 0))
            if seconds < prev:
                if prev-seconds > 43200:
                    day += 1
                else:
                    warnings.append({"line": number, "reason": "out-of-order timestamp or unmarked restart"})
            clocks[identity] = (seconds, day)
        mean = re.search(r"Mean acceptance length:\s*([\d.]+)", payload)
        positions = re.search(r"Per-position acceptance rate:\s*([\d., ]+)", payload)
        try:
            printed_positions = [float(x) for x in positions[1].strip().rstrip(",").split(",")] if positions else None
            printed_mean = float(mean[1]) if mean else None
        except ValueError:
            printed_positions = printed_mean = None
            warnings.append({"line": number, "reason": "malformed rounded fields"})
        sample = {"line": number, "identity": identity, "timestamp": stamp, "midnight_rollovers": day,
                  "accepted": a, "drafted": d, "events": None, "positions": None,
                  "printed_mean": printed_mean, "printed_positions": printed_positions,
                  "acceptance": a/d if d else None}
        samples.append(sample)
        add(groups.setdefault(identity, empty()), sample)
    total = empty()
    decode = empty()
    if structured:
        for identity, row in structured.items():
            add(total, row["cumulative"]["mtp"])
            add(decode, row["cumulative"]["decode_mtp"])
        source_kind = "structured cumulative snapshots (latest per run); text not double-counted"
    else:
        for value in groups.values():
            add(total, value)
        source_kind = "native interval counts; rounded fields retained without invented aggregate event counts"
    if not structured and not samples:
        warnings.append({"reason": "no usable MTP records"})
        total["events"] = None
        total["positions"] = None
    return {"source": str(path), **rates(total), "source_kind": source_kind,
            "decode_only": rates(decode) if structured else None,
            "recent_native_intervals": [{k:v for k,v in row.items() if k not in {"positions", "events"}}
                                        for row in samples[-3:]],
            "groups": {k: rates(v) for k, v in groups.items()}, "samples": samples,
            "warnings": warnings, "coverage": "observed records only; missing log intervals cannot be reconstructed",
            "position_definition": "accepted-at-position / draft-events; cumulative, not conditional on prior position"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "baseline", "candidate", "output"):
        parser.add_argument("--"+name)
    args = parser.parse_args()
    if bool(args.log) == bool(args.baseline or args.candidate) or (not args.log and not (args.baseline and args.candidate)):
        parser.error("use --log or both --baseline and --candidate")
    result = {"log": analyze(args.log)} if args.log else {"baseline": analyze(args.baseline), "candidate": analyze(args.candidate)}
    if not args.log:
        b, c = result["baseline"]["acceptance"], result["candidate"]["acceptance"]
        result["acceptance_change_percentage_points"] = 100*(c-b) if b is not None and c is not None else None
        b, c = result["baseline"]["mean_acceptance_length"], result["candidate"]["mean_acceptance_length"]
        result["mean_acceptance_length_change"] = c-b if b is not None and c is not None else None
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    summary = {k: {a:b for a,b in v.items() if a not in {"samples", "groups"}}
               if isinstance(v, dict) else v for k,v in result.items()}
    for value in summary.values():
        if isinstance(value, dict) and "warnings" in value:
            value["warning_count"] = len(value["warnings"])
            value["warnings"] = value["warnings"][:10]
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
