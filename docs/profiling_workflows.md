# 性能分支采集与报告分析

[文档目录](README.md) · [项目首页](../README.md)

> 这些命令来自独立的性能分支，工作目录为仓库根目录。先确认采集脚本和报告格式与实验提交一致。当前版本启动请看[插件指南](OSCAR_SERVE_GUIDE.md)，开启诊断时的耗时不能用于正式验收。

## Standalone performance and profiling branch

Prefix caching reads `configs/target.json` (`enable_prefix_caching: true`).
The managed profiling and kernel breakdown launchers use the local KV cache.
For the HTTP-controlled profiling comparison, select the same cache mode with
`--no-kv-offload`.

### Method 1: repository-managed profiling (OSCAR and native)

Use `codex/oscar-perf-profile`, from the repository root in the prepared
Python/CANN environment. Stop any existing service first. Remove
`profiler_config` from the selected configuration, or set it to `null`: do not
run this profiler together with native HTTP profiling or `--diagnose-trap`.
The script prepares and starts its own service; no separate `install_serve.sh`
launch is needed. Use fresh log-directory names for every trial.

Terminal 1, OSCAR:

```bash
bash scripts/profile_serve.sh --variant candidate --log-dir logs/profile-oscar-new
```

After `READY`, terminal 2 (configure AISBench to use the printed service port
and served model):

```bash
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
# After AISBench completes:
bash scripts/profile_serve.sh --finish logs/profile-oscar-new
```

Wait for terminal 1 to finish request draining, profiler finalization, service
shutdown, device release and analysis. Then repeat sequentially for native:

```bash
# Terminal 1:
bash scripts/profile_serve.sh --native --log-dir logs/profile-native-new
# Terminal 2, after READY:
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
bash scripts/profile_serve.sh --finish logs/profile-native-new
```

Profiling defaults to the external accuracy workload; `--scene accuracy` remains
compatible. APC stays enabled as configured; observed hits are reported.
Both commands accept `--config /path/to/config.json`; model, devices, port, MTP,
token budget and prefix caching follow that config or explicit overrides.
`--variant baseline` is historical OSCAR, **not native vLLM**: use `--native`.
APC means this is not a guaranteed cold-cache/pure-prefill test. Default quick
analysis processes rank 0 without traces; `--report-mode full` processes all
ranks and traces and takes longer. `--decode-steps` defaults to 30.

### Method 2: native vLLM HTTP-controlled profiling (OSCAR and native)

This method also works on `codex/oscar-bf16-attention`. Its existing captures
can be analyzed with the tools on `codex/oscar-perf-profile` without recollection.
Add the following **top-level field** to the selected JSON config, inserting
a comma between adjacent fields as needed:

```json
"profiler_config": {
  "profiler": "torch",
  "torch_profiler_dir": "./vllm_profile_oscar",
  "torch_profiler_with_stack": false
}
```

The JSON field uses an underscore (`profiler_config`), while the vLLM CLI flag
uses a hyphen (`--profiler-config`). Nested keys start with **torch**, not
`touch`. Use separate output directories for each service and trial. Relative
paths use the service working directory; absolute paths avoid ambiguity.

Launch OSCAR:

```bash
bash scripts/install_serve.sh --variant candidate --config configs/target.json --no-kv-offload
```

The launcher forwards the JSON field; it does **not** accept `--profiler-config`
directly as a shell argument. Inspect the generated argv without starting NPU work:

```bash
python3 -m tools.target_cli --config configs/target.json --no-kv-offload --print-command
```

For native vLLM, stop OSCAR and make a separate copy of the same config with
`torch_profiler_dir` set to `./vllm_profile_native`. In the already prepared
environment, start native computation with:

```bash
python3 -m tools.target_cli --native --config /path/to/native-profile.json
```

This command does not install dependencies or compile OSCAR. If using your own
direct `vllm serve` command instead, retain the same model/serving arguments
and append this flag:

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile_native","torch_profiler_with_stack":false}'
```

For **each** service, wait for readiness, then in another terminal:

```bash
# Replace 9090 with the actual port printed by the service.
PROFILE_URL=http://127.0.0.1:9090
curl --fail-with-body -X POST "$PROFILE_URL/start_profile"
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
curl --fail-with-body -X POST "$PROFILE_URL/stop_profile"
```

Wait for stop/export to complete. Endpoints are **POST `/start_profile` and
`/stop_profile`, without `/v1`**. Do not use `profile_serve.sh --finish` for this
method. Long recording intervals generate large captures and slow exports.
Profiling itself adds overhead; these timings are not unprofiled benchmarks.

### Explicit normal and detailed kernel passes

`profile_kernel_breakdown.sh` is an additional diagnostic entry point. Each
command starts one service and owns its native vLLM profiler. It reuses
`configs/target.json` through a generated copy, including MTP, local prefix
caching, devices, port and token budget. It does not change `install_serve.sh`
or the original configuration. Do not combine it with another timing controller
or send separate `/start_profile` requests to its service.

The candidate also enables C4 resident K/V and C4/C16 lazy accumulator
initialization. Their independent switches, preservation checks, and validation
limits are described in [the implementation note](attention_pipeline_breakdown_20261113.md).
Real-NPU correctness and speed remain to be measured; compilation is not a
performance result.

Run independent passes with the same benchmark inputs and concurrency:

Run the commands from the repository root on `codex/oscar-perf-profile` after
`git pull --ff-only`. Stop any service using the configured devices/port first.
Point AISBench at the host, port and served model in `configs/target.json`.
**`--run-id bs4` is only a directory label; it does not set batch size.** Set
concurrency in your AISBench configuration (4 for the BS4 comparison, 8 for
BS8), and keep the dataset, output length and sampling settings identical
between passes. Use `--run-id bs8` for the separate BS8 captures.

```bash
# Terminal 1: ordinary profiler capture, without internal kernel counters.
bash scripts/profile_kernel_breakdown.sh --mode normal --run-id bs4 --config configs/target.json
# Terminal 2, after READY: run the benchmark, then finish this exact pass.
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
bash scripts/profile_kernel_breakdown.sh --mode normal --run-id bs4 --finish

# After the first service exits, terminal 1: bounded internal kernel counters.
bash scripts/profile_kernel_breakdown.sh --mode detailed --run-id bs4 --config configs/target.json
# Terminal 2, after READY: repeat the same benchmark, then finish.
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
bash scripts/profile_kernel_breakdown.sh --mode detailed --run-id bs4 --finish

# Native baseline: same configuration, OSCAR disabled.
bash scripts/profile_kernel_breakdown.sh --native --mode normal --run-id bs4 --config configs/target.json
# After benchmarking:
bash scripts/profile_kernel_breakdown.sh --native --mode normal --run-id bs4 --finish
```

The default output directories are
`logs/kernel-breakdown-bs4-oscar-normal`,
`logs/kernel-breakdown-bs4-oscar-detailed`, and
`logs/kernel-breakdown-bs4-native-normal`. Use a fresh run ID for subsequent runs;
existing captures are never overwritten. `--log-dir PATH` selects a custom
directory, and `--finish PATH` finishes that directory. `--plan` prints the
derived profiler configuration without installation or device access.

Wait for `[oscar-breakdown] READY` before starting AISBench. Once AISBench
finishes, run the matching `--finish` command in terminal 2 and let terminal 1
exit normally: it drains requests, stops profiling, flushes counters and cleans
up the service. Then start the next pass. Do not terminate terminal 1 to finish
a successful capture. Normal and detailed are separate runs; detailed mode
does not replay the normal run's saved inputs. No memcache connector is needed,
and prefix caching follows the target configuration.

Detailed mode builds an independent diagnostic library and preallocates bounded
counter storage (`--samples 1..8`, default 8; `--max-mib 1..64`, default 64).
Counters describe sampled actor invocations, not every graph replay. The stop
RPC flushes idle workers before service cleanup; missing or failed rank
acknowledgements fail the pass. Native closed operators have no OSCAR internal
phase counters: their placement, durations and available PMU remain observable.
Instrumentation changes pipeline overlap. Per-actor ticks/phase shares are
diagnostic work measurements, not production latency. Instrumentation overhead
is explicitly unavailable unless matched normal/detailed call timing exists.

```bash
# Reuse raw data; no benchmark rerun is needed for export or reporting.
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --analyze --engine-audit --skip-trace
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --analyze --engine-audit --skip-trace
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --rank 0 --skip-trace
# Optional exact sidecar call/actor and operator-name filters:
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --kernel cluster4 --actor AIC --skip-trace
# Attach a separately collected detailed pass explicitly to an ordinary report:
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --section breakdown --breakdown-dir logs/kernel-breakdown-bs4-oscar-detailed --skip-trace
# --call-id selects the printed site identity; --engine filters measured engines.
python3 -m tools.profile_report ./vllm_profile_oscar --engine-audit --engine AI_CPU --skip-trace
```

To compare the ordinary OSCAR and native captures, export the native capture
once, then analyze the existing files:

```bash
python3 -m tools.profile_report logs/kernel-breakdown-bs4-native-normal --analyze --rank 0 --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --compare-baseline logs/kernel-breakdown-bs4-native-normal --rank 0 --skip-trace --top 10
```

For text-only sharing, save and paste these reports; no raw-file transfer is
required. The first command summarizes actual engine placement, and the next
two show sampled internal phases for C4 and C16 across their recorded actors:

```bash
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --engine-audit --rank 0 --skip-trace --top 10 | tee bs4-engines.txt
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --kernel cluster4 --rank 0 --skip-trace --top 4 | tee bs4-c4-phases.txt
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --kernel cluster16 --rank 0 --skip-trace --top 4 | tee bs4-c16-phases.txt
```

`PHASE_PER_ACTOR` reports phase ticks and, when the clock contract is available,
microseconds per sampled actor invocation. `ACTOR` reports phase work shares;
neither is an end-to-end latency sum. Use `--actor AIC`, `--actor AIV0` or
`--actor AIV1` to narrow the report, and `--call-id node-N` with a printed node
ID to inspect a specific site. Missing internal samples cannot be reconstructed
from an older ordinary capture; engine auditing can still reuse its exports.
If offline analysis times out, rerun the analysis command against the same
directory with `--analysis-timeout 1800`; do not repeat the benchmark just to
retry export. Once exports exist, omit `--analyze` for faster summaries.

The same `--engine-audit` works on existing `profile_serve.sh` captures and
native `--profiler-config` directories. It reads **Accelerator Core** (or
**Task Type** in an `op_summary` export), not the operator's Type column.
AiCPU fallbacks are listed separately even outside the largest kernels.
`AI_CORE` does not imply pure Cube execution, and `AI_VECTOR_CORE`/`MIX_AIC`
are not automatically errors. Reference placement comparisons require matching
exported shape, dtype, format, role and execution mode; missing evidence stays
unverified. All kernel totals, sampled raw field provenance and duplicate counts
remain in JSON; complete task records remain in the original exports. Exact IDs link internal sidecars to the owned capture; time
proximity never invents a task association. Text is bounded to 200 lines/50 KiB
(comparison output remains within 80 lines/16 KiB).

For an isolated ArgSort dtype/placement check on the target machine:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m tools.probe_argsort_engine --output logs/argsort-probe-unique --device 0
python3 -m tools.profile_report logs/argsort-probe-unique --analyze --engine-audit --skip-trace
```

Choose the visible physical device explicitly for that probe. Its six captures
compare native/candidate Boolean, int32 and int64 sorting, including large
integers; no general integer-to-float cast is applied. The reported engine is
established by the target export, not by the warning text or a kernel name.

### Analyze profiling reports (`tools.profile_report`)

Run these commands from the repository root on `codex/oscar-perf-profile`.
The report analyzer is `python3 -m tools.profile_report` (there is no separate
`analyze_report` module). It accepts captures from either profiling method and
does not start a service or repeat the benchmark.

#### Existing native HTTP-profiler captures

Use the directories configured by `torch_profiler_dir`, or an individual
`rank0_*_ascend_pt` directory. Select the specific trial to avoid combining
unrelated captures nested under a common parent.

```bash
# Fast summaries when kernel_details exports already exist:
python3 -m tools.profile_report /workspace/vllm_profile_native --rank 0 --skip-trace --top 10
python3 -m tools.profile_report /workspace/vllm_profile_oscar --rank 0 --skip-trace --top 10

# If exports are missing, analyze the retained raw data in the CANN/torch_npu environment:
# Finish profiling and stop the serving workload first.
python3 -m tools.profile_report /workspace/vllm_profile_native --analyze --rank 0 --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report /workspace/vllm_profile_oscar --analyze --rank 0 --skip-trace --analysis-timeout 1800

# Compare OSCAR (positional argument) against native vLLM (--compare-baseline):
python3 -m tools.profile_report /workspace/vllm_profile_oscar --compare-baseline /workspace/vllm_profile_native --rank 0 --skip-trace --top 10
# Add --pmu to the comparison command for detailed pipeline counters.
```

`--analysis-timeout` is seconds per raw capture. Existing valid exports are
reused; if analysis times out, keep the raw directories and rerun the analysis
command with a larger timeout. Run `--analyze` separately for each side before
comparison; it cannot be combined with `--compare-baseline`.

Native HTTP captures appear as an unsegmented `native` interval: request counts,
cache hits, MTP statistics and decode/prefill step shapes may be unavailable.
`--window decode` cannot turn such a capture into a verified decode-only window.
Missing exports are unavailable, not zero cost. Task sums and PMU ratios do not
establish end-to-end latency or equal work between captures.

#### Managed captures from `profile_serve.sh`

Raw captures survive analysis failures. Reuse them without another service run:

```bash
# Fast reports from existing exports:
python3 -m tools.profile_report logs/profile-oscar-new --rank 0 --skip-trace --top 5
python3 -m tools.profile_report logs/profile-native-new --rank 0 --skip-trace --top 5
# Recover SDK exports if necessary, after service cleanup:
python3 -m tools.profile_report logs/profile-oscar-new --analyze --rank 0 --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report logs/profile-native-new --analyze --rank 0 --skip-trace --analysis-timeout 1800
# Compare already exported decode windows:
python3 -m tools.profile_report logs/profile-oscar-new --compare-baseline logs/profile-native-new --rank 0 --window decode --skip-trace --top 3
```

Use `--window early` or `--window all` for other comparison windows; early
windows may contain mixed prefill/decode. Window selection does not establish
equal request shapes. `--skip-trace` avoids expensive trace parsing; omit it
to attempt target/draft correlation from available traces. Focus a report with
`--section kernels`, `--section stages` or `--section host`.
Comparisons show compact timing summaries for both sides first. Add `--pmu`
to include detailed pipeline counters in terminal output; full counters remain
in JSON regardless. Missing exports are reported as unavailable, not zero time.

Full evidence is written to `profile-report.json` or `profile-comparison.json`
in the input/candidate directory (its parent when passing managed `profiles`).
Terminal output is bounded. Paste the text between `OSCAR_PROFILE_SUMMARY_BEGIN`
and `OSCAR_PROFILE_SUMMARY_END`, or `OSCAR_PROFILE_COMPARISON_BEGIN` and
`OSCAR_PROFILE_COMPARISON_END`; no file transfer is required.
Missing or ambiguous matches remain unknown. Pipeline counters overlap and are
not wall time; do not sum rank costs into end-to-end latency.
MTP analysis is offline only. `OSCAR_FLIGHT_LOG_DIR` enables optional bounded
host-only crash context.

The candidate enables `experimental_compact_all_later_mtp`: eligible later eager
MTP calls trim padding while retaining original CV split geometry. To compare
the old policy, generate a candidate config, set this field false, and launch
that config using `python3 -m tools.target_cli --config /path/to/effective-target.json`
without `--variant` (which reapplies the preset). The installer itself defaults
to candidate, so omitting its variant argument does not preserve overrides.
This compaction policy does not change CANN kernels or numerical contracts.
Hardware speed and model accuracy for the new compaction policy are unverified.

The candidate also enables `experimental_cluster_finite_fastpath`, selecting
separate C4/C16 kernels that batch eligible finite checks while retaining the
original exceptional-value checks. The original kernels remain available by
setting this flag false in a generated config and launching through `target_cli`
without `--variant`. Disable dependent cluster performance flags as well.
See [BS4/BS8 bottleneck analysis](profile_bottleneck_20261112.md) for the
evidence and validation limits; the speed benefit is not yet measured on NPU.

The combined attention bundle adds resident softmax statistics, cached SDK
tiling, batched query staging/publication, merge-to-BF16 fusion and qualified
current-only BF16-copy elimination. The candidate enables the bundle; each
feature has an independent control. See [combined attention bundle](attention_bundle_20261112.md)
for configuration fields, rollback commands and validation boundaries.

Standalone MTP analyzer accepts baseline vLLM service logs and OSCAR statistics journals.
Run `python3 -m tools.analyze_mtp --help` for supported inputs; no service is started.

```bash
python3 -m tools.analyze_mtp --log /path/to/service.log
python3 -m tools.analyze_mtp --baseline /path/to/native.log --candidate /path/to/oscar.log --output mtp-comparison.json
```
Use either vLLM SpecDecoding log lines or the recorded statistics journal.
Acceptance is accepted/drafted tokens; mean acceptance length includes the
non-draft token. Missing intervals remain missing, not zero acceptance.

### Analyze HTTP-controlled captures

Captures collected with `--profiler-config` and `torch_profiler_dir` can be
read directly, without rerunning the benchmark:

```bash
python3 -m tools.profile_report ./vllm_profile --skip-trace --top 5
# If kernel_details.csv has not been exported, stop/finalize profiling first:
python3 -m tools.profile_report ./vllm_profile --analyze --skip-trace --analysis-timeout 1800
# Export each side separately before comparing HTTP-controlled runs:
python3 -m tools.profile_report ./vllm_profile_oscar --analyze --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report ./vllm_profile_native --analyze --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report ./vllm_profile_oscar --compare-baseline ./vllm_profile_native --rank 0 --skip-trace --top 3
# Compare existing captures (rank must be recorded in profiler_info_<rank>.json):
python3 -m tools.profile_report logs/profile-oscar-new --compare-baseline ./vllm_profile --rank 0 --skip-trace --top 3
```

The parent profiler directory, a single `*_ascend_pt` capture, or its
`ASCEND_PROFILER_OUTPUT` directory are accepted. Analysis requires the target
machine's torch_npu SDK; reading exported CSVs does not. Raw data is preserved,
exports are reused when complete, and analysis has a timeout per capture.
`--compare-baseline` cannot be combined with `--analyze`; export each side first.
Each session/device is reported separately. Rank is never inferred from a PID
or physical device ID; omit `--rank` if rank metadata is absent.

HTTP-controlled captures lack OSCAR workload, cache, MTP, step-shape and host-scope
metadata. They are labeled `native`/`PARTIAL` even for OSCAR computation: this
label identifies the capture format, not the model implementation. This remains
true when `--window decode` is
requested for comparison. Operator counts and timing distributions are usable,
but whole-capture totals are not a matched decode comparison or an end-to-end
speedup. No automatic family deltas are computed for native intervals.

### Troubleshooting

- **404 from start_profile:** use the actual service port and `/start_profile`,
  not `/v1/start_profile`. Check that printed argv includes `--profiler-config`
  and restart the service after editing its config. An ordinary launch without
  profiling does not register that route.
- **Unexpected keyword argument:** use `torch_profiler_dir` and
  `torch_profiler_with_stack`, not `touch_*`; keep `profiler_config` top-level.
- **Rank unknown:** omit `--rank` for a standalone report if rank metadata is
  absent. Rank-filtered comparison requires verified rank metadata.
- **Analysis timeout:** retain raw captures, stop/finalize profiling, and rerun
  analysis with a larger `--analysis-timeout`. Start with `--skip-trace` and a
  single verified rank. Managed recovery requires recorded service cleanup and
  device-memory release; do not modify records to bypass that check.
- **Missing PMU/stage/shape data:** `PARTIAL` means incomplete evidence, not
  zero cost. Analysis cannot reconstruct counters that were never captured.

The standalone MTP commands above analyze vLLM service logs or OSCAR statistics
journals, not profiler kernel CSVs. Preserve each service log for acceptance-rate
comparisons. For cache-reuse inputs, run `python3 -m tools.analyze_cache_reuse --help`
and see [serving statistics](serving_statistics.md).
