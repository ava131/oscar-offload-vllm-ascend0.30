"""Measured placement enrichment, independent of the frozen timer parser."""
import csv
import json
from collections import defaultdict
from pathlib import Path

from tools.summarize_timer import parse_csv, _canon, _identity

_ENGINES = {"aicore": "AI_CORE", "aivectorcore": "AI_VECTOR_CORE",
            "aivector": "AI_VECTOR_CORE", "mixaic": "MIX_AIC",
            "mixaiv": "MIX_AIV", "aicpu": "AI_CPU", "hccl": "HCCL",
            "hcclaicpu": "HCCL_AI_CPU", "communication": "COMMUNICATION",
            "sdma": "SDMA", "fftsplus": "FFTS_PLUS"}
_FIELDS = {"type", "optype", "tasktype", "acceleratorcore", "inputshapes",
           "inputdatatypes", "inputformats", "outputshapes", "outputdatatypes",
           "outputformats", "blocknum", "mixblocknum", "contextid", "taskid",
           "streamid", "deviceid", "correlationid", "launchid", "executionmode", "role"}


def engine_fields(raw):
    """Operator type, names and PMU ratios are not engine placement evidence."""
    raw = {str(k): v for k, v in raw.items() if _canon(str(k)) in _FIELDS}
    values = {_canon(k): v for k, v in raw.items()}
    observed = [(key, values[key]) for key in ("acceleratorcore", "tasktype")
                if values.get(key) not in (None, "", "N/A")]
    # A generic Task Type (e.g. COMPUTE) cannot override an explicit known core.
    labels = {_ENGINES[_canon(str(value))] for _, value in observed if _canon(str(value)) in _ENGINES}
    engine = next(iter(labels)) if len(labels) == 1 else "CONFLICT" if labels else "OTHER" if observed else "UNKNOWN"
    return {"engine": engine, "evidence": [key for key, _ in observed], "raw": raw,
            "expected_engine": None, "expected_evidence": "not supplied"}


def read_tasks(path, missing=None):
    """Join enrichment by exact CSV row, preserving skipped-row alignment."""
    tasks = parse_csv(path, missing)
    by_row = {task["row"]: task for task in tasks}
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            for index, raw in enumerate(csv.DictReader(handle), 2):
                if index in by_row:
                    by_row[index]["placement"] = engine_fields({k: v for k, v in raw.items() if k is not None})
    except (OSError, csv.Error, UnicodeError):
        pass  # The base parser already records failures.
    return tasks


def task_exports(directory):
    """Prefer kernel details; use per-task op_summary only when absent."""
    details = sorted(Path(directory).rglob("kernel_details*.csv"))
    return details if details else sorted(Path(directory).rglob("op_summary*.csv"))


def aicpu_exports(directory, primary=(), missing=None):
    """Observe explicit AiCPU rows from auxiliary exports, never infer by name."""
    excluded={Path(p).resolve() for p in primary}
    rows=[]
    files=set(Path(directory).rglob('op_summary*.csv')) | set(Path(directory).rglob('*aicpu*.csv'))
    for path in sorted(files):
        if path.resolve() in excluded:
            continue
        rows.extend(dict(r,placement_source='auxiliary_csv') for r in read_tasks(path,missing)
                    if r['placement']['engine']=='AI_CPU')
    return rows


def _identity_key(task):
    values = tuple(task.get(k) for k in ("device_id", "stream_id", "task_id"))
    if any(value is None for value in values) or task.get("start_ms") is None:
        return None
    return tuple(_identity(value) for value in values) + (round(task["start_ms"], 6),
        round(task["duration_ms"], 6), task["name"])


def audit(tasks, trace_tasks=(), auxiliary_tasks=()):
    """Count CSV evidence and supplement only strictly identified AiCPU tasks.

    Mixed AIC/AIV component records remain separate observations, not two logical
    kernel launches. CSV and trace copies with exact identities add time once.
    """
    rows, duplicates, unidentified, ambiguous = [], 0, 0, 0
    unresolved=[]
    seen, csv_keys = set(), defaultdict(list)
    for source in tasks:
        row = dict(source)
        row.setdefault("placement", engine_fields({}))
        key = _identity_key(row)
        component = (key, row["placement"]["engine"]) if key is not None else None
        if component is not None and component in seen:
            duplicates += 1
            continue
        if component is not None:
            seen.add(component)
            csv_keys[key].append(row)
        rows.append(row)
    supplemented = 0
    for source in [*auxiliary_tasks,*trace_tasks]:
        placement = source.get("placement", engine_fields({}))
        if placement["engine"] != "AI_CPU":
            continue
        key = _identity_key(source)
        if key is None:
            unidentified += 1
            unresolved.append(source)
            continue
        matches = csv_keys.get(key, [])
        if matches:
            if len(matches) == 1 and matches[0]["placement"]["engine"] in ("UNKNOWN", "AI_CPU"):
                if matches[0]["placement"]["engine"] == "UNKNOWN":
                    matches[0]["placement"] = placement
                duplicates += 1
            else:
                ambiguous += 1
                unresolved.append(source)
            continue
        # An incomplete CSV identity may already represent this task.
        if any(r["name"] == source["name"] and r.get("start_ms") == source.get("start_ms")
               and r["duration_ms"] == source["duration_ms"] for r in rows):
            ambiguous += 1
            unresolved.append(source)
            continue
        component = (key, "AI_CPU")
        if component in seen:
            duplicates += 1
            continue
        seen.add(component)
        rows.append(dict(source, placement=placement, placement_source=source.get('placement_source','trace_only')))
        supplemented += 1
    engines, kernels, cohort_index = {}, {}, {}
    provenance=[];sample_counts=defaultdict(int)
    mixed_components = 0
    for task in rows:
        placement = task["placement"]
        engine = placement["engine"]
        data = engines.setdefault(engine, {"records": 0, "task_ms": 0.0})
        data["records"] += 1
        data["task_ms"] += task["duration_ms"]
        mixed_components += engine in ("MIX_AIC", "MIX_AIV")
        kernel = kernels.setdefault(task["name"], {"records": 0, "task_ms": 0.0,
            "engines": {}, "engine_task_ms":{}, "signatures": [], "cohorts": [], "expected_engine": None})
        kernel["records"] += 1
        kernel["task_ms"] += task["duration_ms"]
        kernel["engines"][engine] = kernel["engines"].get(engine, 0) + 1
        kernel['engine_task_ms'][engine]=kernel['engine_task_ms'].get(engine,0)+task['duration_ms']
        values = {_canon(k): v for k, v in placement["raw"].items()}
        signature = {k: values.get(k) for k in ("optype", "type", "inputshapes",
            "inputdatatypes", "inputformats", "outputshapes", "outputdatatypes", "outputformats", "executionmode", "role")}
        signature_key=json.dumps(signature,sort_keys=True,separators=(',',':'))
        cohort=cohort_index.get((task['name'],signature_key))
        if cohort is None:
            kernel['signatures'].append(signature)
            cohort={'signature':signature,'engines':{},'records':0,'task_ms':0.0}
            kernel['cohorts'].append(cohort)
            cohort_index[task['name'],signature_key]=cohort
        cohort['records']+=1;cohort['task_ms']+=task['duration_ms']
        cohort['engines'][engine]=cohort['engines'].get(engine,0)+1
        sample_key=(task['name'],signature_key,engine)
        if sample_counts[sample_key]<2:
            provenance.append({k:task.get(k) for k in ('name','duration_ms','start_ms',
                'device_id','stream_id','task_id','source','row','placement','placement_source')})
            sample_counts[sample_key]+=1
    known = sum(v["records"] for k,v in engines.items() if k not in ("UNKNOWN", "CONFLICT", "OTHER"))
    return {"schema": "oscar_engine_placement_v1", "csv_records": len(tasks),
        "records": len(rows), "known_engine_records": known, "engines": engines,
        "kernels": kernels, "provenance_samples":provenance,
        "provenance_sample_limit":'2 per kernel/exported signature/engine; complete records remain in raw exports',
        "duplicates_excluded": duplicates, "trace_aicpu_added": supplemented,
        "trace_aicpu_unidentified": unidentified, "trace_aicpu_ambiguous": ambiguous,
        "auxiliary_aicpu_records":len(auxiliary_tasks), "unjoined_aicpu_records":unresolved,
        "mixed_component_records": mixed_components,
        "notes": ["Task sums are not wall time or logical launch counts.",
                  "AI_CORE does not mean pure Cube; AIV and MIX are not intrinsically regressions.",
                  "Expected placement unavailable unless separately verified; names are not evidence."]}


def lines(placement, top=10, kernel=None, engine=None):
    engines = {k: {"n":v["records"], "task_ms":round(v["task_ms"],3)}
               for k,v in placement.get("engines", {}).items()}
    out = ["PLACEMENT " + json.dumps({"known":placement.get("known_engine_records",0),
        "records":placement.get("records",0), "engines":engines}, separators=(",", ":"))]
    out.append("  PLACEMENT_COVERAGE " + json.dumps({k:placement.get(k) for k in
        ("duplicates_excluded", "trace_aicpu_added", "trace_aicpu_unidentified", "trace_aicpu_ambiguous", "auxiliary_aicpu_records", "mixed_component_records")}, separators=(",", ":")))
    kernels = [(name,row) for name,row in placement.get("kernels",{}).items()
               if (kernel is None or kernel in name) and (engine is None or engine in row['engines'])]
    for name,row in sorted(kernels, key=lambda item:-item[1]["task_ms"])[:top]:
        out.append(f"  ENGINE {name} n={row['records']} task_ms={row['task_ms']:.3f} " +
                   json.dumps(row["engines"], separators=(",", ":")) + " expected=unverified")
    # A rare slow fallback must remain visible even outside the global top-N.
    for name,row in sorted(kernels, key=lambda item:-item[1]['task_ms']):
        if row['engines'].get('AI_CPU'):
            out.append(f"  AICPU {name} records={row['engines']['AI_CPU']} task_ms={row['engine_task_ms']['AI_CPU']:.3f}")
    for row in placement.get('unjoined_aicpu_records',[])[:top]:
        if (kernel is None or kernel in row['name']) and engine in (None,'AI_CPU'):
            out.append(f"  AICPU_UNJOINED {row['name']} duration_ms={row['duration_ms']:.6f} source={row.get('source')} (excluded from sums; identity ambiguous/incomplete)")
    out.append("  All kernels and raw engine/shape/dtype evidence retained in JSON; AIC/AIV/MIX are not speed verdicts.")
    return out


def compare_placement(candidate, baseline):
    """Only fully specified exported cohorts can support placement comparison.

    Existing native exports usually lack target/draft and execution mode. Report
    their shape matches as unverified, not as an expected-engine assertion.
    """
    result = []
    for name, current in candidate.get('kernels', {}).items():
        reference = baseline.get('kernels', {}).get(name)
        if reference is None:
            result.append(dict(kernel=name, status='unverified', reason='no same operator in reference'))
            continue
        required = ('inputshapes', 'inputdatatypes', 'inputformats')
        signatures = [s for s in current['signatures'] if all(s.get(k) for k in required) and s in reference['signatures']]
        matched=[s for s in signatures if s.get('executionmode') and s.get('role')]
        if matched:
            for signature in matched:
                c=next(c for c in current['cohorts'] if c['signature']==signature)
                b=next(c for c in reference['cohorts'] if c['signature']==signature)
                result.append(dict(kernel=name,status='matched_exported_cohort',signature=signature,
                    observed_baseline=b['engines'],observed_candidate=c['engines'],
                    baseline_mean_task_ms=b['task_ms']/b['records'],candidate_mean_task_ms=c['task_ms']/c['records'],
                    placement_changed=set(b['engines'])!=set(c['engines']),
                    note='Measured reference placement; an engine change alone is not a regression.'))
            continue
        result.append(dict(kernel=name, status='unverified', matched_signatures=signatures,
            observed_baseline=reference['engines'], observed_candidate=current['engines'],
            reason='target/draft role and graph/eager mode unavailable; no matched execution cohort' if signatures else 'exact shape/dtype/format unavailable or differ'))
    return result
