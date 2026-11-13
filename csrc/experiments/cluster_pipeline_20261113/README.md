# Cluster operand reuse and lazy initialization

This directory is a local functional harness. It executes the actual CANN
CPU-debug kernels, checks the existing BF16 oracle, guarded allocations and
input immutability, and compares the new outputs byte-for-byte with the existing
`official_perf` controls. It does not measure performance or run an NPU.

The independent `resident_cluster4` candidate keeps one K and one V tile in
256 KiB of external B1 storage. It preserves C4's existing
`QK0,QK1,PV0,QK2,PV1,QK3,PV2,PV3` interleaving, two score slots and completion
tokens. C16 retains its existing resident-B schedule. Both `pipeline` candidates
can initialize the first online accumulator in UB when first needed; all later
accumulator spills/restores, FP32 atomic accumulation and final readback remain.

`OSCAR_TEST_OPT_MASK` selects the prior four optimizations (0–15).
`OSCAR_TEST_LAZY_ACC` independently selects first-state initialization (0/1).
The resident binary chooses the independent C4 B1 candidate; its C16 entry is
the same pipeline C16 kernel, so the runner does not duplicate C16 comparisons.

```bash
cmake -S csrc/experiments/cluster_pipeline_20261113 \
  -B /tmp/oscar-cluster-pipeline-cpu \
  -DASCEND_HOME_PATH="$ASCEND_HOME_PATH"
cmake --build /tmp/oscar-cluster-pipeline-cpu --parallel 2
/tmp/oscar-cluster-pipeline-cpu/oscar_cluster_pipeline_tiling
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m csrc.experiments.cluster_pipeline_20261113.run_cpu \
  --build /tmp/oscar-cluster-pipeline-cpu \
  --output /tmp/oscar-cluster-pipeline-results
```

The local CANN 9.3 packaging additionally needed
`-DCMAKE_CXX_FLAGS="-idirafter $ASCEND_HOME_PATH/x86_64-linux/asc/include"` on
the CPU configure command. This is a local header-layout workaround, not a
production source or compiler-policy change.

For a bounded ablation, select `--case c4:1 --mask 0
--arms pipeline:1,resident:1`. Available case suffixes are `full`, `metadata`,
`key`, `value`, `both`, and `query`; the middle field is dequantization mode 0/1.
Default cases include multiple KV tiles, multiple cluster owners, independent
tails, both dequantization modes and invalid inputs. Results include source
hashes, phase logs and exact compared exports. Large SDK instruction traces are
removed after each completed phase; fixtures, outputs and receipts are retained.

The `device/` CMake project separately compiles the three production candidates
for Ascend910B4. Its resulting library is a compile receipt, not execution or
performance evidence. CANN 9.1 compatibility still requires that toolchain;
these local receipts use CANN 9.3 only.
