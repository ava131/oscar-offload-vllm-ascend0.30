# Combined attention optimization round

This round builds on the finite-check candidate, not the earlier BF16 branch.
The supplied BS4/BS8 captures show 52.70/52.06 seconds of OSCAR task sums versus
40.76/39.12 seconds native. C4+C16 account for 10.95/11.53 seconds. Captures are
unsegmented and exact shapes are unverified; these are not normalized latency
or throughput measurements.

## Changes and controls

The candidate combines six independently selectable changes:

| Config field | Behavior |
|---|---|
| `experimental_cluster_resident_stats` | Keep member FP32 max/sum in UB; mask bit 1. |
| `experimental_cluster_cached_softmax_tiling` | Cache the same SDK tiling within an invocation; bit 2. |
| `experimental_cluster_query_batch` | Stage at most 16 query rows, preserving conversions and finite checks; bit 4. |
| `experimental_cluster_publish_batch` | Batch independent Log/publication waits, retaining scalar normalization/addition; bit 8. |
| `experimental_merge_bf16_output` | Merge in FP32 and publish BF16 directly to the inverse input. |
| `experimental_inverse_copy_elision` | Avoid redundant BF16 copy in qualified eager current-only calls. |

The four cluster bits select separate `attention_cv_official_perf_cluster4_out`
and `attention_cv_official_perf_cluster16_out` operators. Mask zero selects the
existing finite-check operators. The original and finite kernels remain controls.
The new merge uses `merge_lse_bf16_out`; original FP32 merge remains available.

No q4/q1 kernel, guard priority, quantization, prefix-cache semantics, native
scheduler, MTP setting, token budget or timer contract is intentionally changed.
No offload connector is required. Cross-core schedules and accumulator ownership
remain unchanged. References: archive #126/#145/#148/#164/#172 and capability
integration failure #175; D.4 prohibits full-history materialization.

## Launch and rollback

Normal deployment uses `bash scripts/install_serve.sh --variant candidate`.
This preset enables the delivered features. To isolate a feature after building,
edit a complete generated effective config and run:

```bash
python3 -m tools.target_cli --config /path/to/effective-target.json
```

Set the relevant fields false and do not pass a variant to `target_cli`.
Omitting `--variant` from **install_serve.sh** does not preserve overrides:
that installer defaults to the candidate preset. Baseline/native presets clear
the candidate features.

## Validation boundary

The expanded host regression set passed 387 tests (eight intentional skips
and four subtests), covering all 64 feature combinations, C16 masks, operator
schemas/meta registration, launch/probe selection, runtime and frozen source
controls. A separate focused root verification passed 238 tests; the final
generator/dispatch/lifecycle/source-protection rerun passed 203 tests.
A separate launch/prefix/GDN/plugin/profiling regression
set passed 143 tests. These are host tests, not device graph execution.

The new C4/C16 and merge device sources compile locally with CANN 9.3.0 for
`ascend910b4`. C4/C16 explicit UB allocation is 159,296/165,440 bytes; their
compiler stack records match the finite controls. GM workspace is unchanged.
Merge uses 4,224 bytes UB and removes the intermediate FP32 output write/read
and the separate conversion-copy launch. These are structural changes, not
measured bandwidth or speed gains.

The merge's 12 official CPU-debug cases passed exact BF16/LSE/status equality,
unchanged inputs and allocation guards against the original merge plus a
separate CANN cast. Cases cover D64/128/256, splits 1/3/6/128, finite and
exceptional values. Receipts and reproduction are in
[`csrc/experiments/merge_bf16`](../csrc/experiments/merge_bf16/README.md).
Cluster CPU-debug passed the control, independent feature masks and the combined
mask for C4/C16. The final sources also passed all-on checks with nonfinite
current K, nonfinite rotated Q and malformed metadata, covering both dequant
modes. Partial outputs, LSE, status and valid-case merged results matched the finite
controls byte for byte; allocation guards and read-only inputs were unchanged.
The receipt distinguishes pre-stride-guard feature ablations from final-source
combined checks. See
[`csrc/experiments/cluster_perf_20261112`](../csrc/experiments/cluster_perf_20261112/README.md).

The integrated production kernel library compiled and linked locally. The full
Torch extension build did not complete: local Torch 2.14 headers require C++20,
while production CMake retains C++17. This is recorded separately from the
device compilation result; production flags were not changed to accommodate
the local environment. Separate C++20 binding syntax checks passed. The build
helper's clean retry removed the linked kernel library, so no reusable build
artifact is claimed. Target-stack extension build remains unverified. See the
[build boundary receipt](../reports/attention_bundle_20261112/build_boundary.json).

No real-NPU execution, graph replay, model-quality or performance acceptance is
claimed. In particular CANN CPU-debug cast equality does not establish equality
with the target `torch_npu` copy implementation. The explicit functional probe
compares actual native copy and graph replay without timing:

```bash
python3 -m tools.probe_merge_bf16 --output logs/merge-bf16-probe.json
```

This probe requires the target NPU environment and the newly built extension;
it was not run by the agent. It also runs as part of the official attention
probe when the merge feature is enabled. The direct `install_serve.sh` entry
continues to build and serve without running probes.
