"""Run each configuration separately on the same hardware, then compare JSON."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time
from urllib.request import Request, urlopen

# Keep this HTTP client runnable outside the server environment.
DEFAULT_THRESHOLD = 16 * 1024
LEGACY_REPORT_THRESHOLD = 32 * 1024  # Reports predating the threshold field.


def complete(args, length, seed):
    # Nested inputs stress salt isolation at the exact routing boundary.
    rng = random.Random(seed)
    tokens = [rng.randrange(1000, 20000) for _ in range(length)]
    body = dict(model=args.model, prompt=tokens, temperature=0, max_tokens=args.generate,
                add_special_tokens=False, ignore_eos=True, return_token_ids=True,
                stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = Request(args.url.rstrip("/") + "/v1/completions", json.dumps(body).encode(), headers)
    generated, usage = [], {}
    begin = time.perf_counter()
    first = last = None
    with urlopen(req, timeout=args.timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            chunk = json.loads(raw)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                ids = choice.get("token_ids") or []
                if ids:
                    last = time.perf_counter()
                    first = first or last
                    generated.extend(ids)
    if usage.get("prompt_tokens") != length or len(generated) != args.generate:
        raise RuntimeError(f"unexpected token counts for {length}: {usage}, generated={len(generated)}")
    return dict(length=length, input_hash=hashlib.sha256(req.data).hexdigest(), ids=generated,
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                ttft_ms=1000*(first-begin), tpot_ms=1000*(last-first)/(len(generated)-1))


def run(args):
    if args.generate < 2 or args.rounds < 1 or args.concurrency < 2:
        raise ValueError("need >=2 generated tokens, >=1 round and >=2 concurrent requests")
    rows = []
    # Same concurrency schedule for all configurations. Repeat each group
    # unchanged for warm-prefix checks; vary inputs across rounds.
    threshold = args.threshold
    if threshold < 2:
        raise ValueError("the mixed probe needs a threshold >= 2 for a nonempty short prompt")
    short = min(1024, threshold // 2)
    cases = {"short": [short, threshold - 1], "long": [threshold, threshold + 1],
             "mixed": [threshold - 1, threshold, short, threshold + 1]}
    with ThreadPoolExecutor(args.concurrency) as pool:
        for i in range(args.rounds):
            for group, lengths in cases.items():
                seed = args.seed + i*17 + min(lengths) + len(lengths)
                for repeat in range(2):
                    start = time.perf_counter()
                    futures = [pool.submit(complete, args, n, seed) for n in lengths]
                    requests = [future.result() for future in futures]
                    rate = len(lengths)*args.generate/(time.perf_counter()-start)
                    rows.append(dict(group=group, repeat=repeat, round=i, tokens_s=rate, requests=requests))
                    print(f"{group} round={i} repeat={repeat} generated_tokens/s={rate:.2f}", flush=True)
    report = dict(mode=args.mode, model=args.model, concurrency=args.concurrency, threshold=threshold, rows=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def compare(reports):
    threshold = reports["mixed"].get("threshold", LEGACY_REPORT_THRESHOLD)
    for mode, report in reports.items():
        if report.get("threshold", LEGACY_REPORT_THRESHOLD) != threshold:
            raise ValueError("mismatched routing thresholds")
        if report["mode"] != mode or report["concurrency"] != reports["mixed"]["concurrency"]:
            raise ValueError("mismatched configuration or concurrency")
    mismatches = []
    for native, oscar, mixed in zip(*(reports[m]["rows"] for m in ("native", "oscar", "mixed")), strict=True):
        for baseline in (native, oscar):
            if any(mixed[k] != baseline[k] for k in ("group", "round", "repeat")):
                raise ValueError("mismatched run order")
        for a, b, result in zip(native["requests"], oscar["requests"], mixed["requests"], strict=True):
            if not a["input_hash"] == b["input_hash"] == result["input_hash"]:
                raise ValueError("mismatched requests")
            ref = a if result["length"] < threshold else b
            if result["ids"] != ref["ids"]:
                first = next((i for i, (x, y) in enumerate(zip(ref["ids"], result["ids"]))
                              if x != y), min(len(ref["ids"]), len(result["ids"])))
                mismatches.append((mixed["group"], mixed["round"], mixed["repeat"], result["length"], first))
    stats = {}
    for mode, report in reports.items():
        for group in ("short", "long", "mixed"):
            for repeat in range(2):
                rows = [r for r in report["rows"] if r["group"] == group and r["repeat"] == repeat]
                requests = [q for r in rows for q in r["requests"]]
                stats[f"{mode}/{group}/{repeat}"] = {
                    "tokens_s": statistics.median(r["tokens_s"] for r in rows),
                    "ttft_ms": statistics.median(r["ttft_ms"] for r in requests),
                    "tpot_ms": statistics.median(r["tpot_ms"] for r in requests)}
    return {"first_token_differences": mismatches, "medians": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("run")
    modes = ("native", "oscar", "mixed")
    serve.add_argument("mode", choices=modes)
    serve.add_argument("output", type=Path)
    serve.add_argument("--url", default="http://127.0.0.1:1144")
    serve.add_argument("--model", default="qwen3.8")
    serve.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD,
                       help="match mixed_length_threshold in tokens for all three runs")
    serve.add_argument("--rounds", type=int, default=3)
    serve.add_argument("--concurrency", type=int, default=4)
    serve.add_argument("--generate", type=int, default=64)
    serve.add_argument("--timeout", type=float, default=600)
    serve.add_argument("--seed", type=int, default=431)
    comparison = commands.add_parser("compare")
    for mode in modes:
        comparison.add_argument(mode, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        result = compare({key: json.loads(getattr(args, key).read_text()) for key in modes})
        print(json.dumps(result, indent=2))
        return int(bool(result["first_token_differences"]))


if __name__ == "__main__":
    raise SystemExit(main())
