# Diagnostic decode startup failure: recorder linkage

The user reported failure at the first FULL decode graph warmup on
2026-11-13 03:45:29. All four worker plogs (PIDs 786056–786059) name
`oscar_attention_cv_official_decode_kernel_diagnostic_2`; the device reports
scalar access to invalid GM. The copy and HCCL exceptions occur afterwards.

Inspection of the retained local CANN 9.3.0 objects exposed a concrete
mixed-engine linkage defect. `Recorder` contains `GlobalTensor` members whose
layout differs between AIC and AIV compilation. Both emitted a weak, identically
named `oscar_internal::Recorder::Finish()`. The combined device object retained
only one version. Its first `enabled` load used offset 1424, whereas the AIV
decode object's helper used offset 1568. Calling the retained function from
the other layout can mistake unrelated bytes for `enabled` and dereference
the wrong bank pointer even while sampling is disabled.

The supplied addresses belong to the user's binary, not this local build:
the local disassembly establishes the linkage defect but is not claimed as
an exact symbolization of the user's faulting PC.

The fix places diagnostic helpers in an anonymous namespace inside
`oscar_internal`, preventing coalescing across translation units and engines.
It changes no production kernel, numerical operation, launch argument,
counter schema, or graph address policy. Build source hashing includes this
header, so the next detailed run rebuilds the diagnostic library automatically.

Validation:

- 48 host tests passed, including compiling/linking two simulated engine
  layouts against the real recorder body. The old linkage reproduces one
  weak helper; the fixed linkage preserves two local helpers.
- Actual diagnostic q4/q1 sources compiled for AIC and AIV with CANN 9.3.0,
  then linked into one relocatable object. Its symbol table contains two
  local `Recorder::Finish()` definitions (offsets 0x5450 and 0x1301c).
- No NPU execution, service startup, graph replay, or performance test was run.
  The real-machine startup fix therefore remains to be confirmed.

Retry the detailed command with a fresh run ID after pulling the fix. Keep
the failed run directory for evidence; deleting caches is unnecessary.
