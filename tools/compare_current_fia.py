"""Archive #130/#171: compare matched AISBench clients and rank-zero FIA logs."""
import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import statistics
import sys


NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"
UNIT = r"(?:ms|msec|milliseconds?|s|sec|seconds?|us|µs|μs)"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
METRICS = {
    "benchmark duration": "wall", "success requests": "success",
    "failed requests": "failed", "total input tokens": "input",
    "total generated tokens": "generated", "total requests": "requests",
    "ttft": "ttft", "tpot": "tpot",
}
PLAIN_METRIC = re.compile(
    r"\b(" + "|".join(METRICS) + r")\b(?:\s+(?:mean|average))?"
    rf"(?:\s*\(({UNIT})\))?\s*[:=]\s*({NUM}(?:\s*{UNIT}\b)?)", re.I)
TABLE_NAME = re.compile(r"(?:(?:mean|average)\s+)?(" + "|".join(METRICS) + r")"
                        rf"(?:\s+(?:mean|average))?(?:\s*\(({UNIT})\))?", re.I)
NON_MEAN = re.compile(r"\b(?:p\d+|median|min|max|std(?:dev)?)\s*$", re.I)
WORKLOAD_PATTERNS = {
    "task": r"(?:Performance Results of task|\bTask)\s*\[([^\]]+)\]",
    "dataset": r"\b(?:dataset(?:[_ ]path)?|test[_ ]?path)\s*[:=]\s*['\"]?([^'\",\s;]+\.jsonl)\b",
    "concurrency": r"(?:run with concurrency|(?<!achieved )\bconcurrency)\s*[:=]\s*(\d+)",
    "seed": r"\b(?:random[_ ]seed|seed)\s*[:=]\s*(\d+)",
    "rps": rf"Traffic request rate:\s*({NUM})",
    "burstiness": rf"burstiness\s*[:=]?\s*({NUM})",
    "warmups": r"Warmup finished Total Count:\s*(\d+)",
}
WORKLOAD_PATTERNS = {k: re.compile(pattern, re.I) for k, pattern in WORKLOAD_PATTERNS.items()}
SHAPES = ("single", "equal", "ragged")
START = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[,.](\d{3})\]\s*\[ais_bench\]", re.I)


@dataclass
class Client:
    metrics: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    started: str | None = None


def _quantity(field, cell, unit_hint=None):
    match = re.fullmatch(rf"({NUM})\s*({UNIT})?", cell.strip(), flags=re.I)
    if not match:
        raise ValueError(f"invalid {field} value {cell!r}")
    raw, unit = match.groups()
    if field in ("wall", "ttft", "tpot"):
        unit = (unit or unit_hint or "").lower()
        if not unit:
            raise ValueError(f"{field} has no time unit")
        if unit.startswith(("ms", "milli")):
            factor = .001
        elif unit in ("us", "μs", "µs"):
            factor = .000001
        else:
            factor = 1.
        value = float(raw.replace(",", "")) * factor
        if not math.isfinite(value) or (field == "wall" and value <= 0):
            raise ValueError(f"invalid {field} time {cell!r}")
        return value
    if unit or unit_hint or not raw.replace(",", "").isdecimal():
        raise ValueError(f"invalid {field} count {cell!r}")
    return int(raw.replace(",", ""))


def parse_client(lines):
    data = Client()
    for raw in lines:
        line = ANSI.sub("", raw).strip()
        if data.started is None and (timestamp := START.search(line)):
            data.started = ".".join(timestamp.groups())
        for key, pattern in WORKLOAD_PATTERNS.items():
            found = pattern.search(line)
            if found:
                value = found[1]
                if key in ("seed", "warmups", "concurrency", "rps", "burstiness"):
                    value = float(value.replace(",", ""))
                data.settings[key] = value
        if re.search(r"warmup size is 0|skip(?:ping)? warmup", line, re.I):
            data.settings["warmups"] = 0
        match = PLAIN_METRIC.search(line)
        if match:
            name, unit, cell = match.groups()
            if NON_MEAN.search(line[:match.start()]):
                continue
        else:
            cells = re.split(r"[│|]", line)
            if len(cells) < 4:
                continue
            label = TABLE_NAME.fullmatch(cells[1].strip())
            if not label:
                continue
            name, unit = label.groups()
            if cells[2].strip().lower() == "total":
                cell = cells[3]  # Average for performance, Value for common metrics.
            elif len(cells) == 4 and not cells[3].strip():
                cell = cells[2]  # Two-column Metric/Value table.
            else:
                continue
        key = METRICS[name.lower()]
        value = _quantity(key, cell, unit)
        if key in data.metrics and (data.metrics[key] != value or key == "wall"):
            raise ValueError(f"multiple {name} results; supply one measured run per file")
        data.metrics[key] = value
    needed = {"wall", "success", "failed", "input", "generated", "ttft", "tpot"}
    if missing := needed - data.metrics.keys():
        raise ValueError("missing AISBench fields: " + ", ".join(sorted(missing)))
    if not data.metrics["success"] or not data.metrics["generated"]:
        raise ValueError("empty measured workload")
    if "requests" in data.metrics and data.metrics["requests"] != data.metrics["success"] + data.metrics["failed"]:
        raise ValueError("AISBench total requests disagrees with success and failed counts")
    return data


@dataclass
class Service:
    config: dict = field(default_factory=dict)
    calls: dict = field(default_factory=dict)
    final: bool = False
    pid: int | None = None
    mode: str | None = None
    cache: dict = field(default_factory=dict)


def parse_service(lines):
    service = Service()
    for raw in lines:
        line = ANSI.sub("", raw)
        if "[oscar-stats] cache total:" in line:
            service.cache = {k: int(v) for k, v in re.findall(
                r"\b(local_tokens|external_tokens|fresh_tokens|cache_accounted_requests)=(\d+)\b", line)}
        if "[oscar-fia] " not in line:
            continue
        message = line.split("[oscar-fia] ", 1)[1]
        kind, _, payload = message.partition(" ")
        if kind not in ("CONFIG", "SUMMARY"):
            continue
        row = json.loads(payload)
        if not isinstance(row, dict) or row.get("mode") not in ("v1", "b", "c"):
            raise ValueError(f"invalid FIA {kind} record")
        if service.mode and row["mode"] != service.mode:
            raise ValueError("multiple FIA modes in service log")
        service.mode = row["mode"]
        if kind == "CONFIG":
            if service.config:
                raise ValueError("multiple FIA configurations; supply one service run per file")
            service.config = row
            continue
        if row.get("rank") != 0 or type(row.get("pid")) is not int or type(row.get("final")) is not bool:
            raise ValueError("invalid rank-zero FIA summary")
        if (service.pid is not None and service.pid != row["pid"]) or service.final:
            raise ValueError("multiple FIA worker lifetimes in service log")
        if not isinstance(row.get("layer_calls"), dict) or set(row["layer_calls"]) != {"main", "mtp"}:
            raise ValueError("missing FIA stage counters")
        counts = {}
        for stage, counters in row["layer_calls"].items():
            if not isinstance(counters, dict):
                raise ValueError(f"invalid {stage} counters")
            for shape in SHAPES:
                for api in ("v1", "v2"):
                    key = f"{shape}_{api}"
                    count = counters.get(key, 0)
                    if type(count) is not int or count < service.calls.get((stage, key), 0):
                        raise ValueError("invalid or decreasing FIA call count")
                    expected = "v1" if service.mode == "v1" or (service.mode == "b" and shape == "ragged") else "v2"
                    if count and api != expected:
                        raise ValueError(f"FIA {service.mode} recorded an unexpected {stage} {key} enqueue")
                    counts[stage, key] = count
            if any((stage, key) not in counts for key in counters):
                raise ValueError(f"unknown {stage} counter")
        service.calls, service.pid, service.final = counts, row["pid"], row["final"]
    return service


def _read(path, parser):
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as stream:
            return parser(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def compare(control, candidate):
    left, right = control[0], candidate[0]
    old, new = control[1], candidate[1]
    if old.mode not in (None, "v1", "b") or new.mode not in (None, "c"):
        raise ValueError("expected control v1 or b and candidate c")
    for key in ("success", "failed", "input", "generated"):
        if left.metrics[key] != right.metrics[key]:
            raise ValueError(f"workload mismatch: {key}={left.metrics[key]}/{right.metrics[key]}")
    if left.metrics["failed"]:
        raise ValueError("failed requests in the measured workload")
    for key in left.settings.keys() & right.settings.keys():
        if left.settings[key] != right.settings[key]:
            raise ValueError(f"client setting mismatch: {key}={left.settings[key]}/{right.settings[key]}")
    unknown = []
    for key in ("control_config_sha256", "implementation"):
        a, b = old.config.get(key), new.config.get(key)
        if not a or not b:
            unknown.append(key)
        elif a != b:
            raise ValueError(f"service setting mismatch: {key}")
    for service in (old, new):
        qualification = service.config.get("qualification")
        if not qualification:
            unknown.append("qualification")
        elif qualification != ("control" if service.mode == "v1" else "passed"):
            raise ValueError(f"invalid qualification in {service.mode} service")
    if not (left.settings.keys() & right.settings.keys() & {"task", "dataset"}):
        unknown.append("dataset")
    for key in ("concurrency", "warmups", "rps", "burstiness", "seed"):
        if key not in left.settings or key not in right.settings:
            unknown.append(key)
    if not old.final or not new.final:
        unknown.append("final_coverage")
    a, b = left.metrics, right.metrics
    saved = a["wall"] - b["wall"]
    pct = 100 * saved / a["wall"]
    calls = (sum(new.calls[stage, "ragged_v2"] for stage in ("main", "mtp"))
             if new.pid is not None else None)
    coverage = "unknown" if calls is None else str(calls) + ("" if new.final else "+")
    cache = ""
    if old.cache and new.cache:
        cache = " cache_lifetime[control/C]=" + ",".join(
            f"{key}={old.cache[key]}/{new.cache[key]}"
            for key in ("cache_accounted_requests", "local_tokens", "fresh_tokens", "external_tokens")
            if key in old.cache and key in new.cache)
    else:
        cache = " cache_lifetime=unknown"
    text = (f"control={old.mode or 'unknown'} C success={a['success']} failed={a['failed']} "
            f"input_tok={a['input']} output_tok={a['generated']} wall_s={a['wall']:.2f}/{b['wall']:.2f} "
            f"saved_s={saved:.2f} reduction={pct:.2f}% "
            f"output_tok_s={a['generated']/a['wall']:.2f}/{b['generated']/b['wall']:.2f} "
            f"delta_mean_TTFT_ms={(b['ttft']-a['ttft'])*1000:+.2f} "
            f"delta_mean_TPOT_ms={(b['tpot']-a['tpot'])*1000:+.2f} "
            f"service_ragged_v2_layer_calls={coverage}")
    if calls == 0 and new.final:
        text += " ragged_path_uncovered"
    if unknown:
        text += " unverified=" + ",".join(dict.fromkeys(unknown))
    return text + cache, saved


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare one AISBench client run and its dedicated service per arm.")
    for flag in ("control", "candidate"):
        p.add_argument("--" + flag, action="append", nargs=2, required=True,
                       metavar=("CLIENT_LOG", "SERVICE_LOG"), help="repeat for each matched pair, in order")
    args = p.parse_args(argv)
    if len(args.control) != len(args.candidate):
        p.error("supply one control and candidate per pair")
    try:
        results = []
        signatures = set()
        seen_logs = set()
        orders = set()
        for left, right in zip(args.control, args.candidate):
            for path in (*left, *right):
                resolved = Path(path).resolve()
                if resolved in seen_logs:
                    raise ValueError(f"reused client/service log: {path}; use a dedicated service per run")
                seen_logs.add(resolved)
            control, candidate = [(_read(client, parse_client), _read(service, parse_service))
                                  for client, service in (left, right)]
            results.append(compare(control, candidate))
            client, service = control
            a, b = client.started, candidate[0].started
            if a and b and a != b:
                orders.add("control_first" if a < b else "C_first")
            else:
                orders.add("unknown")
            signatures.add((service.mode, client.metrics["success"], client.metrics["input"],
                            client.metrics["generated"], tuple(sorted(client.settings.items())),
                            service.config.get("control_config_sha256"), service.config.get("implementation")))
        if len(signatures) != 1:
            raise ValueError("repetitions have different workloads, controls or builds")
    except ValueError as exc:
        print(f"FIA comparison unavailable: {exc}", file=sys.stderr)
        return 2
    for i, (line, _) in enumerate(results, 1):
        print(f"pair={i} {line}")
    if len(results) > 1:
        saved = [x for _, x in results]
        print(f"pairs={len(saved)} observed_wall_faster_pairs={sum(x>0 for x in saved)} "
              f"median_saved_s={statistics.median(saved):.2f} range_s=[{min(saved):.2f},{max(saved):.2f}] "
              f"client_start_orders={','.join(sorted(orders))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
