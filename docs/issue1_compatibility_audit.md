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

The initial issue fragment lacked the first failing guard's site/family/code
and preceding save/restore records. Later comments supply transfer records,
but still no first failing status family/code. Index/Sub/Slice expose an asynchronous stream failure.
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

The official [Qwen3.8-27B config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)
has `text_config.max_position_embeddings=262144`; its
[tokenizer config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/tokenizer_config.json)
also declares 262144. The pinned Qwen MTP conversion preserves that text length,
and unspecified draft length resolves to `min(draft, target)`. With those
unmodified files and the current target length, both limits are 262144. There
is no implicit 32768 MTP limit: the reported 25K--40K checkpoints do not support
that explanation. The general boundary regression remains separate.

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

## 2026-12-11: restored request row ownership and producer protocol

Hardware evidence: the [01:35:46 error](https://github.com/ava131/oscar-offload-vllm-ascend0.30/issues/1#issuecomment-7606736410)
again reports PC offsets 0x254/0x264 and 507011. The Python observation point is
MTP compact forward -> OSCAR prepare -> aclnnAdds. It is the same guard-Trap
signature, not proof of the same first failing family or cause.

The [additional preceding log](https://github.com/ava131/oscar-offload-vllm-ascend0.30/issues/1#issuecomment-7606887568)
identifies the same worker PIDs and shows complete four-rank swap save/restore
pairs for checkpoints 37334, 37002 and 39936 (generations 81, 86 and 90).
Meanwhile External prefix hit remains 0.0%, local hit rises from 37.3% to
43.3%, and Running reaches 31. These are checkpoint cursors, not measured
network traffic; local-prefix pages may already be resident. HTTP 200 and
the `oscar-stats total` counter are not completed-request evidence.

### Fixed: resume reset overwrote a different request's previous-row count

`reset_restored_cursor` runs after native batch update/reordering but before
native accepted-count synchronization. Its old write
`runner.num_accepted_tokens.np[current_index] = 1` therefore addressed a buffer
that still belonged to the **previous** batch order. A restored row can occupy
the old position of a live request whose accepted count is still needed.

The real native reorder supplies a concrete example: old batch `[finished A,C]`,
restored prefill R filling the hole -> `[R,C]`, followed by decode/prefill
reorder -> `[C,R]`. R's current row 1 overwrites C's previous row 1. With C's
accepted count 4 and an already-completed D2H, the old code publishes `[1,1]`
instead of `[4,1]`. GDN then selects temporal column 0 instead of column 3,
or the wrong conv history slice. A GPU stream dependency cannot repair this
CPU row-identity error.

The repair leaves the previous-row buffer untouched, resets only the current
InputBatch row, and removes only the restored identity from the previous map.
The existing native remapper initializes that new row to one after D2H while
preserving every still-running request. Native GPU computed-token correction
and deferred CPU correction continue to use their own valid-count/mapping
contracts. The regression verifies them too: the old CPU accepted bug does
**not** by itself prove a computed-token or slot error.

`test_offload_restore_row_order.py` executes native reorder, previous-row
mapping, remapping, GPU correction and temporal copy specifications, with a
negative control restoring the old write. It covers accepted 1--4, D2H before
and after reset, simultaneous restores and sync/async empty mappings.
`test_offload_canonical_cycles.py` adds repeated restore/execute/preempt cycles,
native GDN pre/postprocessing, physical-page reuse and poisoned unused state.
`test_offload_dma_ownership.py` checks actual CPU byte transfers preserve local
shared FULL windows/tags, GDN null pages and unconsumed lookahead allocations.

### Fixed: repaired producers no longer select old-protocol prefixes

The byte layout has not changed, but old lifecycle bugs could have produced
incorrect complete checkpoints under the same model/PT/geometry namespace.
Restarting Python alone does not invalidate surviving shared remote objects.
Namespace manifests now include
`checkpoint_protocol=oscar-vllm-v0.30-checkpoint-v2`. All index/payload keys
automatically derive a new namespace; old objects are left intact. New-version
processes/ranks still share a stable identity, so caching across subsequent
restarts remains supported. The readiness log prints the protocol identifier.

`test_offload_checkpoint_protocol.py` publishes actual CPU payloads with the old
identity and proves the old connector hits them. The repaired identity misses
those objects without deleting them, can publish/select a new checkpoint,
and a fresh connector session can reuse the new checkpoint. This is protection
against a reachable stale-data risk, not evidence this run read an old prefix.

### External hit and swap completion are different evidence

Native `PrefixCacheStats.record(preempted=True)` records swap resume matches
in `preempted_hits/queries`. Terminal `CachingMetrics` and the external-prefix
Prometheus counters consume ordinary new-request `hits/queries` only. Thus a
real swap restore can coexist with a displayed 0.0%; the new log confirms it
does here. A local hit that already covers the reusable checkpoint also needs
no remote prefix GET. The native external metric keeps its existing meaning.

The scheduler now prints `KV_OFFLOAD_SWAP_COMPLETE action=save|restore` once
after the final unique TP receipt, with request, checkpoint tokens, rank count
and `discarded` status. Duplicate/late receipts do not print twice, and a zero
token snapshot does not claim a data transfer. Restore completion means every
SDK read finished; native admission/cancellation follows independently. These
lines do not measure bytes or count TP shards as separate requests and add no
device synchronization. `test_offload_swap_completion_logs.py` covers the
receipt joins, duplicates, cancellation and zero-token case.

This change repairs confirmed source defects and improves completion evidence.
It does not identify the first nonzero device status in the user's run or
guarantee that every possible NPU Trap has been eliminated. MTP3, target graph,
async offload, default launch settings, PT and all CANN sources are unchanged.

Validation: the combined lifecycle, row-remapping, protocol-isolation, receipt,
connector, transport, prefix, plugin and metadata IPC suite passed **408 CPU
tests** in one run. `git diff --check` passed and both pinned reference trees
remain unmodified. No NPU service, SDK DMA or performance validation ran.
