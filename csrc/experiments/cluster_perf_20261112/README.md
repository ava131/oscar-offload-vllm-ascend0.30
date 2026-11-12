This is a local functional gate for the independent C4/C16 masked kernels.
It runs the installed CANN CPU-debug implementation, not an NPU or performance
simulator. The unchanged finite kernels are the byte comparator; the existing
official-math fixture supplies the independent frozen numerical oracle.

Build with a fresh directory and the local CANN toolkit:

```bash
cmake -S csrc/experiments/cluster_perf_20261112 -B /tmp/oscar-cluster-perf-cpu \
  -DASCEND_HOME_PATH=/path/to/Ascend/cann \
  -DCMAKE_CXX_FLAGS='-idirafter /path/to/Ascend/cann/x86_64-linux/asc/include'
cmake --build /tmp/oscar-cluster-perf-cpu -j2
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m csrc.experiments.cluster_perf_20261112.run_cpu \
  --build /tmp/oscar-cluster-perf-cpu --output /tmp/oscar-cluster-perf-results
```

The default masks are `0,1,2,4,8,15`: no feature, each independent feature,
and all four. `--masks` accepts another comma-separated list. Mask bits are
resident max/sum UB (`1`), invocation-local SDK softmax tiling cache (`2`),
bounded query staging (`4`), and batched LSE/output publication (`8`).
`--case c4:0` selects a small valid case; `c16:0:full` covers multiple KV
tiles; `c4:0:key`, `c4:1:query`, and `c16:1:metadata` check nonfinite current-K,
nonfinite rotated-query, and malformed-metadata error propagation.
Mode `0` and `1` keep the existing dequant policies.

Each launch checks allocation guards, read-only inputs, task ownership,
finite/status domains and the frozen numerical oracle. Each candidate's
partial/LSE/status/merged/metadata exports are then compared byte for byte to
the finite control. Completed instruction traces are removed by default to
bound disk usage; logs, phase receipts, inputs and tensor outputs are retained.
Use `--keep-instruction-traces` to retain the SDK's large `npuchk`/`cceprint`
directories. Passing these checks does not establish NPU completion, graph
replay, model accuracy or speed.
