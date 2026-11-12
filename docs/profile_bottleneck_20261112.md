# BS4/BS8 attention follow-up

The supplied captures came from the BF16 branch and native vLLM, using the
native HTTP profiler. The performance branch inherited the same C4/C16 sources.
These unsegmented captures do not establish equal step shapes or wall time.

| Task sum | BS4 | BS8 |
|---|---:|---:|
| Native | 40.762 s | 39.117 s |
| OSCAR | 54.818 s | 54.725 s |
| OSCAR C4+C16 | 12.929 s | 13.783 s |
| Native fused attention | 2.586 s | 2.490 s |

MatMulV3 changes by only +0.345 s / -0.201 s. Attention is the first
OSCAR-specific investigation target. PMU ratios suggest scalar/vector work
and limited Cube activity, but are not additive time shares or bandwidth.

The finite-check candidate targets C4's repeated score-row visibility and
finite reductions, and C4/C16 current-source K/V finite reductions. It reuses
the existing sufficient finite certificate and original reduction fallback.
Masked/diagonal C4 work and window-tag error ordering remain unchanged.
The old kernels remain controls; no full-history materialization is introduced.

A separate MTP issue was found: the public call retained the old size gate,
preventing short calls from reaching the enabled inner compaction policy.
Public-entry tests must cover the real routing path, not only its inner helper.
This fix affects later eager draft work, not the C4/C16 hotspot above.

The extra BS4 baseline capture lacked an export. Missing timings must remain
unavailable rather than a measured zero. Compact comparisons must show both
sides before detailed PMU data exhausts the terminal output limit.

Hardware speed and model quality remain unverified. Local source, host and
compiler checks are not substitutes for NPU execution or model acceptance.

## Local validation

- 326 focused host regressions passed (8 duplicate large-shape cases skipped): MTP public routing, profiler imports and
  reporting, candidate launch/configuration, source preservation, prefix-cache
  lifecycle, GDN state handling, plugin integration and finite-check generation.
- Both new kernels compiled and linked for ascend910b4 with local CANN 9.3.
  The new binding passed syntax validation against the local torch/CANN headers.
  This does not qualify a different target toolkit or prove NPU execution.
- The existing finite-helper suite passed 1,507 official CANN CPU-debug cases,
  with unchanged score bytes and passing guard checks.
- Eight full-kernel old/new CPU-debug pairs passed, covering C4/C16 full
  history/window/current inputs, masked/tail work, NaN/Inf current inputs and
  metadata errors. Exported outputs, statuses and counters matched byte-for-byte;
  healthy cases also passed the independent numerical oracle. Both versions
  passed guard and input-immutability checks.
- Original C4/C16, q4/q1, the finite helper and frozen status guard are unchanged.
  Candidate dispatch is reversible through
  `experimental_cluster_finite_fastpath=false`; the normal candidate preset
  enables it and requires the new operator capabilities.

No real machine was accessed and no performance experiment was run.

Reproduction commands and the exact old/new CPU comparison protocol are in
[the functional experiment](../csrc/experiments/cluster_finite_20261112/README.md).
The fixture checks guaranteed fault ownership, then compares complete status
buffers; it does not assume how the SDK matmul propagates NaNs to other lanes.
