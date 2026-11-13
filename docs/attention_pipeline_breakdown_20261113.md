# Attention pipeline and measured engine diagnostics

This round targets the C4/C16 attention cost observed in the user's retained
profiles. Those captures are unsegmented and lack exact workload normalization;
their task-time totals are not end-to-end latency or proof of a critical path.

## Implementation boundaries

- C4 resident K/V uses two BF16 NZ L1 buffers while retaining the existing
  interleaved QK/PV order and two score slots. The local CANN 9.3 tiling reports
  67,584 bytes of SDK Matmul L1 workspace plus 262,144 bytes of external operands:
  329,728 bytes total, below 524,160 usable bytes. Compile-time checks also retain
  the 64/64/128 basic tile. No full-history BF16 buffer is introduced.
- Lazy C4/C16 initialization removes the first zero-state spill and restore.
  The first tile initializes the same FP32 accumulator/max/sum values locally.
  The post-softmax spill, publication handshake, subsequent restores and final
  restore remain necessary for the Cube atomic update and are retained.
- Original, finite and previous performance variants remain available as
  controls. The two switches are `experimental_c4_resident_kv` and
  `experimental_cluster_lazy_acc_init`.
- Diagnostic clones have separate symbols and build receipts. They measure
  current sources, including the selected new variants; the old timer and frozen
  status guard are not rewritten. Completion fences perturb overlap, so detailed
  phase results are diagnostic evidence rather than production speed claims.

## Interpretation

Counter records belong to a particular actor, node and capture. Exclusive phase
ticks plus unclassified ticks account for that actor's interval. Do not sum
actors or ranks into kernel latency. Bounded per-actor sampling does not imply
complete kernel executions, and missing samples are not zero-time phases.
Native opaque operators retain whole-kernel durations and exported PMU counters.

Engine placement comes from runtime exports, retaining the original engine,
operator-type, shape and dtype fields separately. `AI_CORE` alone does not prove
exclusive Cube execution. Vector softmax/reductions and mixed Cube/Vector
attention are expected design choices, not evidence of fallback. AiCPU hotspots
and placement differences require measured evidence; missing or ambiguous
fields remain unverified.

The separate `tools.probe_argsort_engine` command checks the actual production
boolean-sort wrapper on a real NPU, captures both paths, and verifies exact stable
indices. Non-boolean integer values above FP32's exact range are included to
guard against an unsafe general integer-to-float conversion.

## Validation boundary

The agent does not connect to the real machine. CPU-debug numerical checks,
source/dispatch tests and local CANN compilation are distinct from NPU execution,
graph replay, model accuracy and performance. Those target-device results remain
unrun until the user runs the explicit diagnostic workflow documented in README.

Root verification included four ArgSort host tests, 65 existing
statistics/compaction/dequant-policy tests, 37 report/import/recovery tests, and
11 exact source-reconstruction checks. These are separate test selections, not
an assertion that the whole repository test suite passes. The full-suite attempt
stopped on existing stable-branch APC-off expectations (the unchanged current
target already has APC enabled) and missing
`references/vllm/vllm/v1/attention/backends/utils.py`. Those tests were not weakened
and reference trees were not modified.

The reviewed reverse-hunk fixtures in `tests/fixtures/attention_pipeline_*`
restore this round's host/build edits to `7e0ba35` before the older source pins
are checked. They do not exempt kernels or arbitrary dispatch changes from
the preservation checks.

The independent diagnostic library compiled all nine kernel sources and linked
all five Torch binding translation units locally. CPU-debug prepare, single
store mutation, query validation and BF16 merge outputs matched production
byte-for-byte (41,624 bytes; SHA-256
`6b4514c2c54223242441d0a71c88b74b477eebec8d68e947822a672390959574`).
The small C4 resident/lazy clone with counters enabled also matched all seven
control exports, including cluster and independent-tail work, with intact
guards and inputs. CPU counter values were not used as performance evidence.
Detailed receipts are kept with the experiments under
`csrc/experiments/internal_breakdown` and
`csrc/experiments/cluster_pipeline_20261113`.

The optimized C4/C16 variants passed 22 CPU-debug pairwise exact comparisons
covering independent/combined switches, multiple KV rounds, tails, metadata
errors and nonfinite inputs. All three new kernels compiled for Ascend910B4;
14 focused generation/source tests passed. These functional results establish
neither actual graph replay nor performance on the target device.

After combining the commits, 88 selected tests passed across diagnostic
collection, collector/report schema integration, launch lifecycle, engine
evidence, dispatch, generation and ArgSort. Diagnostic C16/q4/q1 CPU parity was
not run; those diagnostic sources were compiled, while the production C16
optimization had the separate exact-output checks above. The target config,
ordinary install script/launcher and status-guard source have no changes in
this round.
