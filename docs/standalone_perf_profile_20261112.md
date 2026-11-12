# Standalone performance/profile delivery — 2026-11-12

Branch: codex/oscar-perf-profile.
Base: fdb8eba90522bd8942333bc27472bb3e6808649b (live codex/oscar-bf16-attention).
Curated host improvements and tools were ported from codex/add-offload at cf5da32;
this is not a merge of the offload branch.

Includes Boolean-only stable ArgSort via FP32, startup thread isolation, parallel
CPU rotation fitting, runtime cache statistics, optional flight logging, profiling,
resumable analysis, rank/window comparison and separate MTP analysis.
Prefix caching defaults on through target.json. No memcache connector or host/file
offload runtime is installed. Offline readers accept historical cache records.

Candidate flag experimental_compact_all_later_mtp extends padding removal to
eligible small later eager MTP calls, preserving original CV split geometry,
discard semantics and context restoration. Unsupported new short-shape modes
retain existing padded execution. Disable the flag in a generated config and
launch without --variant to restore the previous policy.

Validation: 258 local tests passed for compaction, profiling/recovery, statistics,
plugin, startup, calibration, launch, prefix lifecycle, GDN and kernel regression
protection. Native profile --plan emits APC on, MTP3, TP4, 16K budget and no KV
transfer connector. Production CANN sources, runtime.py and prefix_checkpoint.py
are identical to base. No NPU benchmark, real-machine connection or model-quality
test was performed. CPU checks do not establish NPU rounding or performance.

See README.md for launch, raw-profile recovery and standalone MTP analysis.
