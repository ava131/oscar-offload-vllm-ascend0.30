Independent internal phase diagnostics
======================================

This opt-in backend is used only by the detailed process of
`scripts/profile_kernel_breakdown.sh`. It generates current-source clones in a
fresh external build directory and registers the `oscar_internal_ops` namespace.
The production kernels, frozen status guard and old timer remain unchanged.
Each mutating operation executes once against the real cache in that process.

Coverage includes current C4/C16, q4/q1, the new pipeline/resident variants,
prepare, aligned INT2 store, query validation and BF16 merge. CV scopes separate
metadata, input loads, reconstruction, publication, QK/PV, finite/mask,
softmax tiling/compute/alpha, state spill/restore, cross-core waits and output.
The native BF16 rotation/final inverse and other closed library operators have
whole-operator profiler boundaries only; internal phases are unavailable.

The fixed pool has separate eager/graph banks per operator, 96 actors per bank,
and eight physical sample slots per actor (the selected write cap is 1–8).
With 11 operators it occupies 17,436,800 bytes per rank. Addresses are allocated
before capture, selectors remain disabled during warmup, and epoch changes reset
the sample state after warmup without overwriting old in-flight records. One
submission stream is required during recording. Each actor independently records
its first bounded invocations: these are **not complete kernel invocation sets**.
Actor, node, mode, source and session/capture identities accompany the raw ticks.

The native worker `profile(bool)` or `start_profile`/`stop_profile` RPC owns the
start/stop lifecycle. Stop disables the selectors, synchronizes the diagnostic
device and flushes the sidecar even while the server is idle. Native profiler
stop still executes if diagnostic control/flush raises. No background NPU thread
or extra inference request is used. Empty or malformed counters are not valid
timing evidence; failed raw records are retained.

`GetSystemCycle` uses the existing Ascend910B4 50 MHz clock contract. Scope exits
add completion fences. These diagnostic actor intervals perturb overlap and
must not be interpreted as uninstrumented latency or hardware-engine busy time.
Exclusive phases close within each actor; summing cores/ranks or independent
phase maxima is not a critical-path estimate. Exact exported native launch-ID
joins and matched instrumentation overhead remain explicitly unavailable until
such evidence exists. CPU-debug counters are never device timing evidence.

Local validation is recorded in `validation.json`: nine generated kernel sources
compiled for AIC/AIV and all five binding translation units linked. Independent
CPU-debug runs compare original and diagnostic prepare/store/query/merge from
identical input/cache state, including padding and error domains. A small C4
resident+lazy diagnostic run with counters enabled matches the seven control
exports and the existing oracle. Host tests cover the fixed-bank fake replay,
single mutation routing, schema rejection, idle RPC stop and sidecar identity.
Actual NPU execution, real graph replay, device timebase validation and performance
remain unrun.

The CPU-only targets can be built after generation using
`-DOSCAR_INTERNAL_CPU=ON`. `internal_support_production` and
`internal_support_diagnostic` each accept an output binary path; compare those
files byte-for-byte. `internal_cv_diagnostic` accepts the existing cluster probe
arguments. Run CPU probes from a temporary working directory to keep their SDK
scratch files outside the source tree.
