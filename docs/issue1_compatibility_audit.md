# Issue #1 compatibility audit

Source: https://github.com/smyao/oscar-0.30-offload/issues/1

Archive: #37–49 (ownership), #127/#128 (physical/kernel blocks), #157–161
(asynchronous guard errors). This is CPU/source evidence, not NPU acceptance.

The working baseline uses native offload, not OscarAscendStoreConnector. It
establishes a reference but does not validate this custom connector. Our
baseline preset removes `kv_offload`; compare effective argv rather than names.

## Confirmed defect repaired

AscendKVBlockZeroer.init_meta computes `ratio = spec.block_size / kernel_bs`.
For strided input it emits one segment per subblock and multiplies the stride
by ratio. OSCAR's packed tensor is already indexed by physical page, with
separate exact-window slabs. At block_size=2304, kernel_bs=128 the native
algorithm expands that physical view 18 times. The new CPU test executes the
pinned native initializer and proves generated write ranges leave the storage.
It never executes the invalid writes.

The plugin excludes OSCAR layers from native zero metadata and clears their
packed/window tensors by physical page index. Tags become -1. Other pages,
descriptor offsets, GDN bytes and native attention zeroing are preserved.
Operations use the existing stream before restore/forward; no tensor is rebound.

Reachability: pinned MRV1 initializes its zeroer for multi-token Eagle3/Mamba,
not ordinary `method=mtp`. This is a confirmed latent OSCAR compatibility defect,
not proof that it caused the reported Qwen MTP crash.

## Actual MTP and custom offload checks

Release tests execute pinned MTP metadata building, rejection-length correction
and virtual128 table transitions on CPU. Offload tests cover accepted GDN state,
nonzero layer offsets, save-before-reuse, TP receipts, asynchronous restore
admission, metadata RPC and prefix checkpoints. This does not establish real
NPU/SDK DMA or graph completion.

The issue lacks the first failing guard's site/family/code and preceding
save/restore records. Index/Sub/Slice expose an asynchronous stream failure.
That stack cannot distinguish an earlier target graph error from an MTP guard.
Neither disabling MTP nor fixing the zeroer proves the reported crash resolved.

## Collect attribution in one startup if hardware validation is needed

```bash
bash scripts/install_serve.sh --variant candidate --diagnose-trap
```

Keep original model/config and `--rear-cards` if used. MTP3 and custom offload
remain enabled. This existing mode runs the target eagerly and synchronizes
guards to report site/family/code. It is not a performance measurement.
Attention code=5 denotes slot/table/length inconsistency, 2 nonfinite values,
3 quantization metadata, 4 exact-window tags. `prior_work` means earlier queued
work failed; do not assign it to the current family. A passing eager run does
not prove the original graph issue fixed.

No CANN source or numerical contract was changed. Keep an existing checkout's
build directory when moving to the new remote; the Python adapter repair does
not itself change AscendC compilation sources.

## 2026-12-10: custom offload checkpoint source-reuse fence

New evidence: https://github.com/ava131/oscar-offload-vllm-ascend0.30/issues/1
records an asynchronous prefix restore at 25344 tokens followed by a private
swap save at 28395 tokens, then the same 0x254/0x264 device Trap signature.
It reports enforce_eager=False and no guard family/code. Copy/Transpose/Matmul
and output-event synchronization remain failure observation points.

The native MRV1 postprocessor records `num_accepted_tokens_event` before the
external connector clones its checkpoint counters on global_stream. Next
`_prepare_inputs` waits only for that native event before overwriting both
`num_computed_tokens` and accepted counters on the model stream. The tracker's
private ready event protects when its clone results can be read, but previously
did not protect the SOURCE counters from reuse. This matters for retained
records of requests not executed in the following batch.

The connector now re-records the native event after its counter clones. The
existing native wait thus covers those extra reads without a new host sync or
changes to model arithmetic, MTP3, graph settings, or async offload policy.

The delayed-queue regression uses the actual tracker and resolve function.
Old boundary: a committed cursor of 102 is saved as 106 and the wrong GDN
accepted-state column is selected. Extended boundary: cursor 102 and column 2
survive subsequent source-buffer reuse. A negative control drops the event
extension and reproduces corruption. This proves a source-ordering defect;
real NPU timing and the exact status family of the reported crash remain
unverified. It is not evidence that every possible Trap is eliminated.

## 2026-12-10: cache reuse and partial-state publication audit

The [latest issue comment](https://github.com/ava131/oscar-offload-vllm-ascend0.30/issues/1#issuecomment-7585707840)
is a separate run. KV pool occupancy reaches 99.2%, then the server executes
several private swap and prefix restores before the 12:13:55 failure. Its dump
reports target `max_seq_len=262144`, MTP3 and FULL_DECODE_ONLY. It supplies no
draft-model length limit, loaded commit identity or guard family/code. It has
no OOM marker. Pool occupancy and active-request growth do not establish an
allocation leak; the tracker retains one record per request and releases it
on preemption/finish, and the async queue removes consumed completions.

### Fixed: the accepted-counter wait was too late to protect cache pages

Pinned MRV1 `_prepare_inputs` uploads the persistent block table at line 1302,
before waiting for `num_accepted_tokens_event` at line 1493. `_update_states`
can zero/copy recycled pages even earlier. Meanwhile the preceding iteration's
GDN fused postprocessor on `global_stream` still resolves physical addresses
through that same GPU table and writes the shared cache pool. The earlier
counter-clone fence therefore did not protect page contents or the table.

The external offload wrapper now queues a model-stream wait on that existing
event **before** `_update_states` performs any cache copy/zero. This also orders
the subsequent table upload and async restore producer event after the prior
GDN writer. Native host waits, graph tensors, arithmetic and MTP depth remain
intact; there is no additional host synchronization.

`test_offload_page_reuse_fence.py` executes the pinned native fused postprocess
decision function with scalar Triton stand-ins and the native temporal copy
specification. Two CPU queues reproduce old table `[3,5]` being replaced by
`[9,11]` before the old writer runs: the negative control copies `11 -> 9`,
corrupting another request's page. With the dependency it copies `5 -> 3`
before reuse. Additional cases cover the real plugin hook order and the
async-load producer event. This is a deterministic ordering counterexample,
not execution of Triton/SDK DMA on NPU.

### Fixed: a restored partial GDN state acquired a full-prefix hash

A private swap can restore any committed cursor, including 25278. The
connector is `kv_both`, so Ascend's consumer splitter returns early for an
already-computed prefix. OSCAR previously delegated non-state-aligned starts
to that splitter, allowing a long prefill continuation to cross the next
768-token GDN boundary without materializing its state.

The regression executes pinned native `MambaManager.allocate_new_blocks`,
`cache_blocks` and `BlockPool.cache_full_blocks`. The old path advertises the
retained `state(25278)` as a `25344` checkpoint after continuing to 28617.
The native non-consumer splitter would first schedule 66 tokens. OSCAR now
applies that same first-boundary rule to a real partial prefill, producing
`state(25344)` before it can receive the corresponding hash. It never increases
the available token budget. Single-real-token `1+K` verifier windows, genuine
decode and indivisible encoder spans retain native handling; the original
splitter still applies its other constraints.

`test_offload_partial_restore_alignment.py` covers the actual native hash
publication counterexample, native splitter boundary, local/external cursor
inputs and the verifier/decode/budget boundaries. The log does not expose
whether the particular 25278-token request was still prefilling; this is a
confirmed reachable defect, not a claim to have replayed that request.

### MTP batch skip: confirmed general gap, not changed by these repairs

The native fit test compares the batch's maximum length plus draft width with
the independent drafter limit. `_skip_drafting` updates sampling bookkeeping
and zero placeholders but performs no draft forward. On resumption,
`set_inputs_first_pass` processes only new inputs, so a shorter peer can retain
an unwritten draft-history position. `test_release_mtp_skip_contract.py`
executes those actual methods and checks the missing position against the
production causal-window rule, for limits 32768 and 262144. A draft limit can
remain smaller than the target limit; the issue dump alone does not reveal it.

Simply relaxing the fit test is unsafe: a separate real-native negative-mRoPE
case has logical KV position beyond the limit while the RoPE coordinate still
appears in range. The current plugin correctly rejects that live row. A general
repair requires a coherent per-request draft-maintenance/termination protocol;
these changes do not provide it or claim to fix that separate boundary.

### Limits of the supplied Trap analysis

The PC signature is consistent with the archived frozen guard Trap, but the
runtime error numbers 507011/507035 do not alone identify the first failing
operation or prove graph versus eager origin. Every guard block scans its
1024-element stripes of **each** supplied status array, so block 0/1/2 cannot
uniquely identify a status family or token without the actual tensor lengths
and status values. Likewise, successful current-stream synchronization before
a swap save is not a device-wide proof that a different stream was clean.
Neither the two fixes nor these CPU regressions establish NPU service success.

Validation for this change: 332 CPU tests passed across three disjoint runs:
217 connector/transport/state/plugin/cache regressions, 27 partial-restore,
MTP-skip, scheduler and prefix regressions, and 88 metadata RPC/service-probe
contract regressions. The last group used local Unix IPC with isolated pyzmq;
no NPU service or performance test ran. `git diff --check` passed. All tests
demonstrating the unmodified MTP skip gap are explicitly negative controls,
not assertions that that gap has been repaired.
