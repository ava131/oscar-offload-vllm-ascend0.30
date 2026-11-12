"""Offline cache/request statistics. Archive #171/#177: attempts are not requests."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def distribution(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return {"N": 0, "mean": None}
    def percentile(p):
        i = (len(values)-1)*p
        lo = int(i)
        return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(i-lo)
    return {"N": len(values), "mean": sum(values)/len(values), "min": values[0], "max": values[-1],
            **{name: percentile(p) for name,p in (("p50",.5),("p75",.75),("p90",.9),("p99",.99))}}


def analyze(path):
    path = Path(path)
    paths = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows, seen, warnings = [], set(), []
    for source in paths:
        for n, line in enumerate(source.read_text().splitlines(), 1):
            try:
                row = json.loads(line[line.index("{"):])
                key = (row["run_id"], row["sequence"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
            except (ValueError, KeyError):
                warnings.append({"source": str(source), "line": n, "reason": "malformed record"})
    rows.sort(key=lambda r: (r["run_id"], r["sequence"]))
    identities, groups, cohorts = {}, {}, defaultdict(list)
    lookups, latest, transactions = Counter(), {}, {}
    selected = set()
    selected_retries = 0
    for row in rows:
        run = row["run_id"]
        key = (run, row.get("request_id"))
        event = row["event"]
        if event == "REQUEST_REGISTERED":
            identity = row.get("fingerprint")
            identities[key] = identity
            if identity:
                group = groups.setdefault((run, identity), {"arrivals": [], "completions": 0,
                    "publication_times": [], "lookup_outcomes": Counter(), "cache_identities": set(),
                    "reused_completions": 0, "prompt_tokens": row["prompt_tokens"]})
                group["arrivals"].append(row["monotonic"])
        group = groups.get((run, identities.get(key)))
        if group and row.get("endpoint_hash"):
            group["cache_identities"].add((row.get("cache_identity"), row["endpoint_hash"]))
        if event == "LOOKUP":
            if key in selected:
                selected_retries += 1
                selected.discard(key)
            if row["outcome"] == "external_selected":
                selected.add(key)
            lookups[row["outcome"]] += 1
            if group:
                group["lookup_outcomes"][row["outcome"]] += 1
                if row.get("endpoint_hash"):
                    group["cache_identities"].add((row.get("cache_identity"), row["endpoint_hash"]))
        if event == "CHECKPOINT_PUBLISHED" and group:
            group["publication_times"].append(row["monotonic"])
        if event == "ALLOCATION":
            selected.discard(key)
        if row.get("event_id"):
            transaction = transactions.setdefault((run, row["event_id"]), {})
            transaction.setdefault(event, []).append({k:row[k] for k in ("monotonic", "rank", "success", "request_id") if k in row})
        if event == "REQUEST_COMPLETE":
            cohorts[row["cohort"]].append(row)
            if group:
                group["completions"] += 1
                group["reused_completions"] += int((row.get("cached_tokens") or 0)>0)
        if event == "SUMMARY":
            latest[run] = row
    output_groups = []
    for (run, fingerprint), group in groups.items():
        first = min(group["publication_times"], default=None)
        output_groups.append({"run_id": run, "fingerprint": fingerprint, **group,
            "cache_identities": sorted(group["cache_identities"], key=str),
            "native_cache_variants_observed": len(group["cache_identities"]),
            "arrivals_before_first_publication": sum(t < first for t in group["arrivals"]) if first is not None else None,
            "publication_observed": first is not None})
    return {"registered_token_groups": len(groups), "groups": output_groups,
        "lookup_attempt_outcomes": dict(lookups),
        "selected_then_retried_without_observed_allocation": selected_retries,
        "selected_with_no_observed_allocation_at_end": len(selected),
        "cohorts": {name: {"N": len(records), **{metric:distribution([r.get(metric) for r in records])
                       for metric in ("ttft_s", "e2e_s", "tpot_s", "remaining_prompt_tokens")}}
                    for name, records in cohorts.items()},
        "final_summaries": latest,
        "transactions": [{"run_id":run, "event_id":event, "events":events} for (run,event),events in transactions.items()],
        "warnings": warnings,
        "coverage": "Check final summary dropped_records, persistence_error and incomplete_requests; absence of a publication is not proof none occurred.",
        "interpretation": "Repeated token fingerprints do not prove identical native cache identity. Request reuse and combined token shares have different denominators."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = analyze(args.input)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in {"groups", "transactions", "final_summaries"}}, indent=2))


if __name__ == "__main__":
    main()
