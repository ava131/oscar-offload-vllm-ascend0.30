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
