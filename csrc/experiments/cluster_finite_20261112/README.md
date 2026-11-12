# Cluster finite-check functional validation

This is an official Ascend C CPU-debug comparison of the unchanged C4/C16
kernels and their separately named finite-check candidates. It does not run
on an NPU or measure performance. It reuses the guarded official-math harness
and the independent v4 reference with its existing tolerances.

Build in a fresh directory with the locally installed SDK. The commands below
were used with CANN 9.3.0 on x86_64; this is not a qualification of the target
machine's CANN version.

```bash
cmake -S csrc/experiments/cluster_finite_20261112 \
  -B /tmp/oscar-finite-cpu-build \
  -DASCEND_HOME_PATH=/home/luxinliang/Ascend/cann-9.3.0 \
  '-DCMAKE_CXX_FLAGS=-idirafter /home/luxinliang/Ascend/cann-9.3.0/x86_64-linux/asc/include'
cmake --build /tmp/oscar-finite-cpu-build --parallel 4
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m csrc.experiments.cluster_finite_20261112.run_cpu \
  --build /tmp/oscar-finite-cpu-build --output /tmp/oscar-finite-cpu-check \
  --case c4:0 --case c4:0:full --case c16:0:full \
  --case c4:0:key --case c4:0:value --case c16:0:both \
  --case c4:1:metadata --case c16:1:metadata
```

Use a Python environment with PyTorch; the local run used
`/home/luxinliang/miniconda3/envs/llm_deploy/bin/python`. Each phase has a
600-second timeout, and its command, log and return code are retained. Output
directories must be new. Independent invocations may use different output
directories, with at most two kernel processes concurrently on the validation
host. Execution time here is simulator overhead and is not a speed result.

The normal C4 fixture has 85 active tokens and two KV heads; C16 has 337 tokens
and one KV head. Full fixtures use 337 tokens, context 1024 and a 512-token
precise window: they cover fully visible history/window/current score tiles,
diagonal and tail masks, and both complete and partial current K/V loads.
Both dequant modes are exercised; the modified certificates are independent
of the dequant mode. Existing metadata-error cases verify error code 3 and
unchanged mature-cluster/tail ownership. Extra current-source cases inject a
NaN into K row 7 and/or an infinity into V row 15, invoking the exact fallback
for the loading AIV.

For healthy cases each executable independently passes the original FP32
partial/LSE and merged-output oracle. Every exported binary is then compared
byte-for-byte, including partials, LSE, all task/lane statuses and cluster
counters. GM boundaries and immutable inputs are checked by both executions.
For poisoned cases no finite-output oracle is meaningful: exact output bytes
(including NaN payloads where present) and the complete status buffer are
compared against the unchanged kernel. An independent ownership check requires
error code 2 in every AIV that loads a poisoned current row, and zero for
unaffected sources. It deliberately does not predict downstream matmul NaN
propagation into a non-loading AIV.

The copied build-directory harness differs from the original only by disabling
its metadata/QR-only status formula when the fixture declares marker `-2`.
The ownership checks and complete old/new status comparison remain enabled.
The original harness and all original kernels are unchanged.

`validation.json` records completed checks and their limits. Initial setup
attempts are distinguished from the completed validation: an early run was
interrupted after a passing C4 pair to increase CPU-debug parallelism, and an
extra-current fault oracle initially overpredicted non-loading-lane errors on
the unchanged control. That fixture expectation was corrected as described
above, without changing either kernel or weakening byte equality.
