# Merge publication and inverse-copy fusion

The independent `merge_lse_bf16_out` operator preserves the original
`merge_lse_out` split order, FP32 weights/accumulation/LSE, finite checks,
statuses and their priority. It replaces only FP32 output publication with
one BF16 round-to-nearest-even publication, using the existing
`attention_bf16_cast.h` helper. The caller consumes that fixed-address BF16
arena directly before the original inverse matmul and final validation.
`experimental_merge_bf16_output` controls this route.

This removes one tensor-copy launch and `8 * rows * dim` bytes of intermediate
GM traffic. It adds 512 bytes of UB per core (4,224 bytes total allocated UB).
These are structural counts, not measured performance gains. The old merge
operator and the frozen status guard remain unchanged.

`experimental_inverse_copy_elision` independently removes a BF16-to-BF16
scratch copy for the current-only eager native-attention result. It requires
a contiguous BF16 input, matching shape/device and no overlap with the inverse
output arena. Other inputs retain the original copy. The current-only route
already rejects graph capture and dummy metadata; graph merge uses its fixed
workspace input instead. No inverse matmul, output validation, guard or store
is removed or reordered.

The D.4 review applies to merge/final-round work, never to historical KV
restoration. Scratch is bounded by the current row and at most 128 splits.
No cache layout, source ownership, input-length threshold, FP32 arithmetic
order, native graph policy, MTP behavior or model acceptance tolerance changes.

Local correctness validation uses the unchanged production FP32 merge plus
a separate CANN FP32-to-BF16 RNE cast as the control. It covers D64/128/256,
1/3/6/128 splits and 17 rows, including normal values, odd/even rounding ties,
signed zero, quiet/signaling NaN payloads, infinities, subnormals, finite
FP32 values that overflow only during BF16 conversion, finite row-sum
overflow, invalid/empty LSE, zero-weight poisoned sources and tail rows.
Every output BF16 bit, FP32 LSE bit and int32 status must match; input bytes
and allocation canaries must remain unchanged. There is no error tolerance
relaxation and no NaN-payload exemption.

Fresh local validation on 2026-11-12 passed CANN 9.3.0 `ascend910b4` device
compilation, official CPU-debug for all 12 cases, and the focused host tests.
The binding passed a local C++ syntax check. The installed local Torch
headers require C++20 for that isolated check; production build parameters
are unchanged. See `validation.json` for the result and source identities.

CPU-debug compares CANN cast to CANN cast. It does **not** establish parity
with the target `torch_npu` copy implementation for exceptional values.
`tools.probe_merge_bf16` is the separate real-NPU functional gate: it compares
the fused operator with the original merge followed by actual native NPU
`.copy_`, then replays both graphs with changed contents at fixed addresses.
It requires exact raw bits for all three outputs and fails on any mismatch.

```bash
python3 -m tools.probe_merge_bf16 --output logs/merge-bf16-probe.json
```

Run that command only in the already configured target environment with
explicit `ASCEND_RT_VISIBLE_DEVICES` ownership and the newly built extension.
The agent has **not** run this probe, a real-NPU graph, model-quality
validation or a performance test. It has no CPU fallback and records
`performance: not_run` even when the functional probe succeeds.

Local reproduction (adjust the CANN root and system C++ header paths):

```bash
cmake -S csrc/experiments/merge_bf16 -B /tmp/merge-bf16-cpu \
  -DSOC_VERSION=ascend910b4 -DASCEND_HOME_PATH=/path/to/cann \
  -DOSCAR_MERGE_BF16_CPU_DEBUG=ON
cmake --build /tmp/merge-bf16-cpu -j2
(cd /tmp/merge-bf16-cpu && ./oscar_merge_bf16_cpu)
cmake -S csrc/experiments/merge_bf16 -B /tmp/merge-bf16-device \
  -DSOC_VERSION=ascend910b4 -DASCEND_HOME_PATH=/path/to/cann
cmake --build /tmp/merge-bf16-device -j2
```
