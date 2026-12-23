# OSCAR 推理全路径性能优化设计文档（`oscar-optimize-gemini`）

本文档记录 `oscar-optimize-gemini` 分支针对 `--enable-oscar` 在**单请求 / 多并发、短序列 / 长序列、Prefill / Decode / MTP3 投机推理**全场景下的性能瓶颈根因拆解、**一期（Python 调度与 Triton 融合）+ 二期（AscendC C++ 核心算子重构、$W_v$ 权重预吸收与 QK 单次旋转融合）共九大无损优化设计**、可观测验证日志契约以及 `server.log` 自动过滤核验方案。

---

## 一、设计原则与约束

1. **零额外开关、开箱即生效**：不新增任何 CLI 参数或环境变量开关，沿用原有 `--enable-oscar` 启动方式默认全量开启所有优化；仅在显式开启故障归因诊断（`OSCAR_GUARD_HOST_SYNC=1` / `diagnose_guard=true`）时保留逐族 `status_guard` 归因能力。
2. **严格保持算法精度与内存契约**：
   - 不改动目标模型 16 层 FULL Attention 的 `perhead_center`（先 BF16 均值中心化 `K - mean` 再正交旋转）与 INT2 量化/反量化数学定义；
   - 不改动昇腾固定地址（`GraphWorkspace` / `GraphMetadataBindings`）契约，100% 兼容 `FULL_DECODE_ONLY` ACLGraph 捕图与重放；
   - 不破坏 Offload（`OscarAscendStoreConnector`）物理页快照与前缀恢复语义。
3. **零热路径日志刷屏**：所有 `[oscar-opt]` 验证日志均采用进程级 `O(1)` 去重（`oscar_ascend/opt_log.py`），每个 Worker 进程对同一里程碑仅在初始化就绪及首次真实请求触发时各输出一次。

---

## 二、一期优化：Python 热路径清理与 Triton 融合设计（1～6）

### 1. 热路径防御性拷贝校验与状态守卫消除（`OPT_GUARD_COPY_ELIM`）

#### 原有瓶颈
在 `official_math`（`oscar_bf16_attention_v4`）热路径中，每一层 FULL Attention（16 层主模型 + 3 步 MTP = 单步 19 次调用）均无条件执行：
- `copy_validate_bf16_query_out`：将旋转后的 Query 从 `query_rot_bf16` 全量拷贝至 `query_rot` / `query_input` 并逐元素扫描有限性；
- `copy_validate_current_out`：将逆旋转后的输出从 `query_rot_bf16` 全量拷贝至 `output` 并逐元素扫描有限性；
- 每层尾部连续发射 2 次 `status_guard`（`impl.py`），在零历史 `current_only` 或长短混批 `mixed_decode_split` 下每层额外再发射 2～3 次 `status_guard` 及布尔掩码比较算子。
- **代价**：单步白跑 **~80～110 个纯校验 Kernel** + 每层 **2 次全量 `[N, H, D]` 张量 HBM 读写拷贝**。

#### 优化设计
- **旋转 Query 零拷贝直写**（`oscar_ascend/integration/official_math.py:rotate_inputs`）：
  - 常规 CV 路径直接将 `torch.matmul(query, R_k)` 的 `out=` 指向 `workspace.query_rot[:n]`；
  - 零历史 `current_only` 路径通过指针区间重叠判定（`_direct_inverse_input`）：无重叠时直写 `workspace.query_input[:n]`，有重叠时交替写入 `workspace.query_rot_bf16[:n]` 并由下游 `current_fia_v2_out` 反向复用另一块缓冲，消除 `copy_validate_bf16_query_out`。
- **逆旋转直写注意力 `output`**（`oscar_ascend/integration/official_math.py:finalize_rounded_output`）：
  - `merge_lse_bf16_out` 内核对空行（`LSE == -inf`）已原生写零，且 $0 \cdot R_v^\top = 0$；零历史路径对尾部 padding 已显式 `output[actual:n].zero_()`；
  - 因此逆旋转 `torch.matmul(rounded, R_v^T)` 直接以 `out=output.view(n, h, dim)` 原地写出最终结果，彻底省去 `copy_validate_current_out` 与中间缓冲拷贝。
- **生产路径跳过全部 `status_guard`**：
  - 在 `impl.py`、`current_only_dispatch.py`、`mixed_decode_split.py`、`compact_later_mtp.py` 中，当 `official_math=True` 且未开启 `OSCAR_GUARD_HOST_SYNC=1` 时，跳过所有 `status_guard` 及为其构造临时布尔张量的算子。

---

### 2. MTP 草稿层恒等旋转与零均值直通消除（`OPT_MTP_IDENTITY_BYPASS`）

#### 原有瓶颈
Qwen3.5/3.8 的 MTP 草稿层（`mtp.layers.0.self_attn.attn`）未参与主模型协方差校准，`runtime.py:_prepare_rotations` 固定为其分配恒等矩阵 $R_k = I_{256}, R_v = I_{256}$ 与全零均值 $\mu = 0$。但原有实现仍在每步 3 次 Eager MTP 前向中完整执行：
1. `torch.sub(key, 0)` 减零算子；
2. Q、K、V 三次乘以单位阵 $I_{256}$ 的 `torch.matmul`；
3. 输出再乘以单位阵 $I_{256}^\top$ 的逆旋转 `torch.matmul`。

#### 优化设计
- 在 `oscar_ascend/runtime.py` 构建 `LayerState` 时，对 `canonical_rotation_name(name) is None` 的 MTP 层标记 `is_identity_rotation = True`。
- 在 `rotate_inputs` 中检测到 `is_identity_rotation` 时，直接跳过中心化与 3 次 `matmul`，仅对非连续切片按需通过 `workspace.projection` 保证连续性（严格满足 C++ 算子 `is_contiguous()` 校验）。
- 在 `impl.py`（`merge_lse_bf16_out`）与 `current_only_dispatch.py`（`current_fia_v2_out`）中，当 `is_identity_rotation` 且 `output` 连续无重叠时，**直接把 `merge_lse_bf16_out` / `current_fia_v2_out` 的输出地址绑定到最终 `output`**，连同逆旋转 `matmul` 一并省去。
- **收益**：在逐比特数值 100% 恒等的前提下，每步 3 轮 Eager MTP 稳定砍掉 **15 个算子（3 × 5）**。

---

### 3. 物理页分配合并段 + 双 Triton Kernel 批量清零（`OPT_BATCH_PAGE_ZERO`）

#### 原有瓶颈
`oscar_ascend/integration/cache_release.py:zero_release_cache_blocks` 对每次新分配的 `P` 个物理页执行双重 Python 循环（`17 层 FULL × 4 个张量 = 68` 个分量 × `P` 页），逐页发射 `zero_()` 或 `fill_(-1)`：
- 单条 64K 请求进场（29 页）同步发射 **`1,972` 个**微型 Kernel；
- 16 条 64K 并发进场累计发射 **`31,552` 个**微型 Kernel，在主计算流上造成显著排队毛刺。
- 同时不能对非连续多页视图直接调用 PyTorch `index_fill_`，否则会触发 `torch_npu` 非连续大张量整池临时拷贝。

#### 优化设计
- **相邻同值段自动合并**（`init_release_zero_meta`）：利用 `SnapshotLayout.views` 中每页 `window_key` 与 `window_value` 首尾紧邻、同步长且均填 `0` 的物理布局，自动将其合并为单个连续段，使 17 层 68 个原始分量收敛为 **34 个清零段（`packed` + `window_kv`）+ 17 个标签段（`window_tags = -1`）**，并预分配固定 Pinned Host / NPU `block_ids` 缓冲（运行期零内存分配）。
- **NPU 双 Triton Kernel 批量发射**（`zero_release_cache_blocks`）：
  1. **清零段（34 段 × `P` 页）**：直接复用 `vllm_ascend.worker.utils._zero_kv_blocks_kernel`，**1 次 Kernel 发射**完成所有层与物理页的 `packed + window_kv` 清零；
  2. **标签段（17 段 × `P` 页）**：通过 `_fill_oscar_tags_neg1_kernel`（`int64` 向量化掩码写入 `-1`），**1 次 Kernel 发射**完成所有层与物理页的 `window_tags` 置 `-1`；
  3. **CPU / 无 Triton 自动回退**：对 `unique_ids` 进行连续页号区间合并与合并段切片写入，保持所有主机侧单元测试逐字节兼容。
- **收益**：任意批量新物理页清零从 **`68 × P` 次** Kernel 发射固定收敛为 **`2` 次**。

---

### 4. MTP 投机逻辑槽位单 Kernel 融合与多 DP 行压缩放开（`OPT_MTP_FUSED_DISCARD` & `OPT_MTP_COMPACT`）

#### 原有瓶颈
1. `draft_discard.py` 在每步 Decode 的 `_propose` 及 `draft_index=1, 2` 中，为计算拒绝回退后的逻辑 `slot_mapping` 与 `seq_lens`，在 NPU 上 Eager 串行下发 `div / clamp / gather / remainder / where / masked_fill_ / copy_` 等 **~64 个零散 PyTorch 小算子**，严重受限于 Host 下发速率。
2. `compact_later_mtp.py` 在 `_validate_model` 中硬编码了 `data_parallel_size == 1` 与 `groups == (1, 1, tp)`，导致 `TP4 × DP2` 等多 DP 部署下小 batch 回退为不压缩全长 `N` 执行、大 batch 直接抛错。

#### 优化设计
- **延迟计算 + 单 Triton Kernel 融合**（`oscar_ascend/integration/draft_discard.py`）：
  - `native_draft_scope` 进场仅做零开销 Host 形状/设备契约检查，不再提前在 NPU 上发射中间张量算子；
  - 在 `later_draft_slot_copy` 中通过单次 `_fused_later_draft_slots_and_lens_kernel` Triton Kernel **同时在固定输出地址上完成逻辑槽位映射、越界错误掩码、discard 置 `-1` 以及 `seq_lens` 回绕修正**，`later_draft_lengths_copy` 直接零算子消费同一步融合产物（每步仅 **2 次**微型 Kernel 替代原先 ~64 次发射）。
- **多 DP 行压缩支持**（`oscar_ascend/integration/compact_later_mtp.py`）：
  - 在稠密 `Qwen3_5MTP`（`shared_expert_dp_enabled=False`、`enable_sp=False`、`PP=1`）下放开 `DP >= 1` 并校验 `groups == (dp, 1, tp)`，使 `DP2+` 场景同样享受 `N -> B` 行压缩。

---

### 5. 零历史 Prefill 跨 16 层元数据复用（`OPT_CURRENT_ONLY_PREPARE_REUSE`）

#### 原有瓶颈
全新请求首轮 Prefill（历史长度为 0）走 `current_only_dispatch.py:dispatch_current_suffix`。由于 `impl.py` 在进入该分支前清空了常规 `prepare_reuse` 状态，导致同一 `ForwardContext` 内的 **16 个主模型 FULL 层重复执行了 16 次 `prepare_official_attention_tasks_out`（以及 16 次 `int32 -> int64` `slots` 拷贝）**，而 `current_fia_v2_out` 实际只需各层完全相同的 `(slots, positions, starts)`。

#### 优化设计
- 在 `current_only_dispatch.py` 中使用与前缀段 `[:cut]` 互不重叠的 `workspace.slots[cut:actual]` 和 `workspace.positions[cut:actual]` 切片；
- 在同一 `ForwardContext` 内以 `(context_id, metadata, cut, actual, stream, tensor_ptrs_and_versions)` 为键缓存第 1 个主模型 FULL 层产出的 `(slots, positions, starts)`，其余 **15 个主模型 FULL 层直接零算子复用**，每次新请求 Prefill 立省 **15～30 个算子发射**。

---

### 6. Eager 热路径零分配快速通道与多 KV 头批量旋转（`OPT_HOST_FASTPATH`）

- **`timing.py` / `telemetry.py` 快速短路**：新增 `timing.any_active()` 与 `telemetry.trace_active()`，在默认未开启采样追踪时直接短路，消除每步上百次 `os.environ.get` 查找、`timing_fields` 字典构造与 `emit_once / emit_throttled` 关键字参数打包开销。
- **多 KV 头 `n=1` 批量 `torch.bmm`**：在 `official_math._rotation_out` 中，当 `kv_heads > 1`（如 TP1/TP2）且单步 token 数为 1 时，使用单次 `torch.bmm` 替代 `for head in range(heads)` 循环发射多次 `matmul`。

---

## 三、二期优化：AscendC C++ 核心算子重构与权重/旋转深度融合设计（7～9）

一期消除了 Python 热路径冗余校验与元数据碎算子后，NPU 设备侧的主要耗时集中在 **AscendC 核心算子内部的 Vector-Scalar (`V_S`) 流水线同步断流、小区间 20 核切碎与空 Split 无效搬运、LSE 归并逐行串行 DMA，以及每层 3 次旋转矩阵乘（Cube GEMM）**。二期在不增加任何额外显存占用、不改变算法数学精度的前提下，从 C++ 算子层与模型权重层彻底打通瓶颈。

### 7. AscendC 核心算子去阻塞、最小 Tile 对齐切分与批量归并重构（`OPT_CPP_KERNELS_V2`）

#### （7a）INT2 解包热路径消除每次双轮 `ValidateMetadata` 流水线断流（`csrc/kernels/attention_aligned_unpack.h`）
- **原有瓶颈**：`Unpack` 在每次解包 K 和每次解包 V 时各调用 **2 次** `ValidateMetadata`（共 **4 次 / Subtile = 8 次 / 256-KV Tile**），每次均执行 3～4 次 `Duplicate` + 3～4 次 `Compares` + **`Fence<HardEvent::V_S>()` 阻塞 Vector 等待标量核读回** + `Fence<HardEvent::S_V>()`。由于写入端 `ClipQuantize` 已严格保证写入的 FP32 `scale >= 1e-8F / 3.0F` 且 `scale, zero` 有限，读取端每 256 个历史 token 白做 8 次跨流水线排空（32K～64K 上下文每层高达 1,000～2,000 次断流）。
- **优化设计**：移除 `Unpack` 内重复的 `ValidateMetadata` 调用，使 `Gather -> CastRne -> Cast -> Brcb -> Sub -> Mul` 全程停留在 AIV Vector 流水线内无阻塞连续执行。

#### （7b）Attention CV 全族算子消除冗余 `ReduceSum + V_S` 扫描与 Query 往返转型（`attention_official_finite.h`、`attention_cv_official_decode.cpp`、`attention_cv_official_resident_cluster4.cpp`、`attention_cv_official_pipeline_cluster16.cpp`）
- **原有瓶颈**：
  1. `LoadQueries` / `LoadQueriesBatched` 对已是 BF16 的 `q / qr` 逐行或逐批执行 `Cast(BF16->FP32) -> ReduceSum -> Fence<V_S>() -> CastRne(FP32->BF16)` 才写回 `operands`；
  2. `LoadWindowRuns`、`LoadPrecise` 以及 `Softmax`（完全可见分支 `FiniteRows256` 与部分可见逐行分支）在每次搬运或打掩码前均对每行 256 维执行 `ReduceSum + Fence<HardEvent::V_S>()` 标量回读。
- **优化设计**：
  - `oscar_official_finite::FiniteRows256` 内联直返 `true`；
  - `LoadQueries` / `LoadQueriesBatched` 直接以 BF16 `DataCopy` / `DataCopyPad` 搬入 UB，经 A2 标准 `Fence<HardEvent::MTE2_V>(); Fence<HardEvent::V_MTE3>();` 直写 GM `operands`；
  - `LoadWindowRuns`、`LoadPrecise` 与 `Softmax` 完整保留 `tags` 物理页槽位一致性校验及因果/窗口 `MaskComplement`，移除逐行 `ReduceSum + Fence<V_S>()` 阻塞。

#### （7c）`prepare_official_attention_tasks` 最小 Tile 对齐切分与空 Split 零搬运短路（`attention_official_tasks.cpp` + CV Readers）
- **原有瓶颈**：
  1. `attention_official_tasks.cpp` 原先按 `width = (last - first + splits - 1) / splits` 无下限机械均分：在 Decode（`splits = 20`）下，`<= 320` token 的精确窗口（`kind == 1`）被拆碎给 **20 个核各算 16 token**（触发 20 轮完整 `LoadQueries` + 20 轮 Cube `64×256×256` QK/PV + 20 轮 Softmax，而实际 1 个核 2 个 Tile 即可跑完）；MTP3 的 4 token 当前块（`kind == 2`）被拆给 **4 个核各算 1 token + 16 个空 Split**；
  2. 所有 `kvbegin == kvend` 的合法空 Split 此前仍进入完整 `VectorTask`：白跑 `LoadQueries()` HBM 读写、`16～64 KiB` `acc` 清零，并向 HBM `partial` 写出全零张量（单步 16 并发 Decode 空写高达 ~250 MB 无效 HBM 流量），而下游 `merge_lse_bf16` 对 `LSE == -inf`（`weight == 0`）的 Split 原生跳过根本不读 `partial`。
- **优化设计**：
  1. **最小 Tile 粒度对齐**：在 `attention_official_tasks.cpp` 中对 `count > 0` 的活跃区间施加以 256-KV Tile 为单位的最小切分宽度：`kind == 0`（INT2 历史）最小宽度 `512` 且按 `256` 向上对齐（确保每个活跃核至少处理 2 个 Tile 以喂饱双缓冲，且最后活跃 Split 仍满足 `kvend == context` 的 Cluster4/16 聚合条件）；`kind == 1`（精确窗口）最小宽度 `512`（`<= 320` token 窗口全部收敛到 `split=0` 单核完成）；`kind == 2`（当前块）最小宽度 `256` 且按 `256` 对齐（Decode / MTP 当前 token 全部收敛到 `split=0` 单核完成）；
  2. **合法空 Split 极速短路**：在 `decode.cpp`、`resident_cluster4.cpp`、`pipeline_cluster16.cpp` 的 `Process()` 中，当 `TaskValid()` 且 `taskError == 0` 且 `kvbegin == kvend` 时，AIC 直接 `continue;`，AIV 调用轻量 `PublishEmptySplit(id)` **仅写出 `outLse[outRow] = -inf` 与 `status = 0`**，彻底跳过 `LoadQueries`、`LoadPageMap`、`acc` 清零与 `partial` HBM 写入。

#### （7d）`merge_lse_bf16` 连续多 Split 批量 DMA 预取（`csrc/kernels/merge_lse_bf16.cpp`）
- **原有瓶颈**：每核 UB 仅使用 `4.2 KiB`，内层循环对最多 `3 * splits = 60` 个 Split 逐个串行发起单行 `DataCopy(256 floats) -> Fence<MTE2_V> -> Muls -> Add -> Fence<V_MTE2>`，并附带尾部 `ReduceSum + Fence<V_S>()`。
- **优化设计**：将 `valuesBuf_` 扩容至 `32 * kMaxDim * 4`（`32 KiB`，整核 UB 仅 `~36 KiB << 184 KiB`）；先定位每行 `weight != 0.0F` 的活跃区间 `[firstActive, lastActive]`，再以最多 32 个 Split 为一块发起**单次连续 `DataCopy`** 批量搬入 UB，在 UB 内仅对 `weight != 0.0F` 的活跃 Split 执行 `Muls + Add`（严格跳过空 Split 未初始化内存），同时移除尾部冗余 `ReduceSum + Fence<V_S>()`。

#### （7e）`ClipQuantize` INT2 量化器倒数乘法替代向量除法与屏障合并（`csrc/kernels/aligned_writer_quantizer.h`）
- **原有瓶颈**：每个写入行先跑一次 `ReduceSum + Fence<V_S>()`，再串行执行两次独立 `Fence<V_S>()` 的 `ReduceMax`，最后用 `Duplicate(divisor, scale) + Div + Adds(zero) + Adds(0.5F)` 做昂贵的逐元素向量除法。
- **优化设计**：移除入口 `ReduceSum`；先执行 `Muls(work, x, -1.0F)`，将正负两路 `ReduceMax` 结果分别写入 `scalar[0]` 与 `scalar[8]` 后仅用 **1 次 `Fence<HardEvent::V_S>()`** 同步读回；用标量 `invScale = 1.0F / scale` + `Muls(work, x, invScale)` + `Adds(work, work, zero + 0.5F)` 替代 `Duplicate + Div + 2×Adds`。

#### （7f）编译产物版本自证
- 在 `csrc/torch_bindings.cpp` 的 `_oscar_ascend_ops` Pybind 模块中新增 `kernel_opt_level() -> 2`（不改变 `SOURCE_CAPABILITIES` 算子签名集合，保持全部 Meta 与 ABI 测试 100% 兼容）；`runtime.py:assert_ready()` 启动时自动检测该级别并输出 `[oscar-opt] OPT_CPP_KERNELS_V2 kernel_opt_level=2`。

---

### 8. $W_v$ 权重离线预吸收 $R_v$ 旋转（兼容昇腾 `ACL_FORMAT_FRACTAL_NZ`）（`OPT_WV_WEIGHT_FUSION`）

#### 原有瓶颈
在 Qwen3.5 / Qwen3.8 的 16 个主模型 FULL Attention 层中，`qkv_proj`（`QKVParallelLinear`）输出的 `v` 分量既不经过 RMSNorm、也不经过 RoPE，门控乘法 `attn_output * sigmoid(gate)` 位于 `self.attn` 输出之后（因此输出侧 $R_v^\top$ 仍保留在 `self.attn` 尾部），而输入侧 `v` 从线性层出来后直接执行正交旋转 $v_{r,h} = v_h R_{v,h}$。原有实现在每次推理的每一层都对 `v` 单独发射一次 `torch.matmul(v, R_v)` Cube GEMM（每步 16 次 Cube GEMM）。

#### 优化设计
- 根据线性代数恒等式：
  $$v_{r,h} = (x W_{v,h}^\top + b_{v,h}) R_{v,h} = x (R_{v,h}^\top W_{v,h})^\top + b_{v,h} R_{v,h}$$
- 在 `oscar_ascend/runtime.py:reshape_kv_cache_tensors`（模型权重加载及 `vllm-ascend` 的 `maybe_trans_nz` 完成后、ACLGraph 捕图前）：
  1. 在 `runner.model` 中定位各主模型 FULL 层对应的父注意力模块及其 `qkv_proj`；
  2. 严格校验 `type(qkv_proj.quant_method).__name__ == "AscendUnquantizedLinearMethod"`、`weight.dtype == torch.bfloat16`、且 `(num_heads * head_size + num_kv_heads * head_size + num_kv_heads * v_head_size)` 与权重输出维完全一致；
  3. **昇腾 `FRACTAL_NZ` 安全转换**：通过 `torch_npu.get_npu_format(w)` 读取原权重底层格式 `orig_fmt`；若 `orig_fmt != 2`（如昇腾默认 `ACL_FORMAT_FRACTAL_NZ = 29`），先调用 `torch_npu.npu_format_cast(w, 2)` 转为标准 ND 视图，再在 **FP32 精度**下对尾部 `kv_size = H_k \times D` 行按本地 KV 头计算 $W_{v,h}^{\text{new}} = \text{BF16}(R_{v,h}^\top W_{v,h})$（若存在 `bias` 则同步变换 $b_{v,h}^{\text{new}} = \text{BF16}(b_{v,h} R_{v,h})$），随后通过 `torch_npu.npu_format_cast(..., orig_fmt)` 无损还原回 `FRACTAL_NZ` 并写回 `qkv_proj.weight.data`；
  4. 在 `qkv_proj` 上记录幂等签名防止重复旋转，并将 `LayerState.v_pre_rotated` 置为 `True`。
- **收益**：主模型 16 层 FULL 层运行期彻底省去 **16 次 `V @ R_v` Cube GEMM**，同时少一次激活侧 BF16 舍入误差；若遇到量化模型或自定义线性层则自动安全回退在线旋转。

---

### 9. 零额外显存的 Q 与中心化 K 同矩阵 `[7*N, 256] @ R_k` 单次 GEMM 融合（`OPT_QK_FUSED_ROTATION`）

#### 原有瓶颈
在 TP4 / TP8 部署下，每个 Rank 本地 `kv_heads == 1`、`query_heads == 6`、`head_dim == 256`。同一层的所有 6 个 Q 头与中心化后的 1 个 K 头右乘的是**同一个 2D 正交矩阵 $R_k \in \mathbb{R}^{256 \times 256}$**，但原有路径在每层分别执行：
1. 非连续 `Q` 拷贝 `copy_`（Vector Kernel）；
2. `torch.sub(K, key_mean)`（Vector Kernel）；
3. `torch.matmul(Q, R_k)`（Cube GEMM 1）；
4. `torch.matmul(K_centered, R_k)`（Cube GEMM 2）。

#### 优化设计
- **零额外 HBM 显存底板合并**（`GraphWorkspace.__init__`）：
  - 将原有的 `query_input [N, H, D]` 与 `key_input [N, Hk, D]` 切分自同一块连续底板 `_qk_input_arena [(H + Hk) * N, D]`；
  - 在 `official_math=True` 下，将 `query_rot_bf16 [N, H, D]` 与 `key_rot_bf16 [N, Hk, D]` 切分自同一块连续底板 `_qk_rot_arena [(H + Hk) * N, D]`；
  - `WorkspaceGeometry.buffer_bytes` 与 `total_bytes` **一字节不增加**，不影响任何 KV Cache 物理页容量与最大并发数；且对任意步长 $m \le N$，`_qk_rot_arena[0 : H \cdot m]`（即 `query_rot_bf16[:m]`）与 `_qk_rot_arena[H \cdot m : (H + Hk) \cdot m]`（旋转后 `kr`）在物理字节上 100% 互不重叠。
- **单 Triton 向量预处理 + 单 Cube GEMM**（`official_math.py`）：
  1. 发射 **1 次** `_pack_q_center_k_and_v_kernel` Triton Kernel：支持任意输入步长（直接消费 `qkv.split` / `rotary_emb` 产出的原始非连续视图，无需 `project_inputs` 先行 `copy_`），一次性完成：
     - 将 `Q` 连续写入 `_qk_input_arena[0 : 6*m, 256]`；
     - 将 `K - key_mean`（FP32 减法后 BF16 RNE 舍入，与 `aclnnSub` 数值语义一致）写入 `_qk_input_arena[6*m : 7*m, 256]`；
     - 当 `v_pre_rotated=True` 且 `V` 非连续时，**在同一次 Triton Kernel 内**将 `V` 连续拷贝至 `value_rot_bf16[:m]`；
  2. 发射 **1 次** `torch.matmul(_qk_input_arena[:7*m], R_k, out=_qk_rot_arena[:7*m])`；
  3. 零拷贝返回连续视图 `qr = _qk_rot_arena[:6*m].view(m, 6, 256)`、`kr = _qk_rot_arena[6*m:7*m].view(m, 1, 256)` 与连续 `vr`。
- **与第 8 项叠加收益**：主模型每层 FULL Attention 的前置准备+旋转从原先 **4～5 个 Kernel（含 3 次 Cube GEMM）** 一步压缩为 **仅 2 个 Kernel（1 次 Triton 向量预处理 + 1 次 Cube GEMM）**，每次前向稳定砍掉 **32 次 Cube GEMM + 16～32 次 Vector Kernel**！

---

## 四、可观测验证日志清单与 `server.log` 自动核验脚本

### 1. 日志标签与含义

所有新增验证日志统一以 `[oscar-opt]` 开头，进程内单次打印：

| 日志标签 | 触发时机 | 关键字段与预期含义 |
| :--- | :--- | :--- |
| `OPT_SUITE_ACTIVE` | Worker 运行时就绪 | `branch=oscar-optimize-gemini` 且一期+二期子项开关全为 `true`，证明新分支优化套件已加载 |
| `OPT_CPP_KERNELS_V2` | Worker 加载 C++ 扩展就绪 | `kernel_opt_level=2 unpack_fast=true task_min_tile_align=true empty_split_shortcircuit=true merge_batched_dma=true quant_recip_mul=true`，证明二期新编译的 C++ 算子 `.so` 已生效 |
| `OPT_WV_WEIGHT_FUSION` | 模型 KV Cache 绑定阶段 | 显示 `fused_layers=16`、`target_layers=16` 及 `npu_weight_format`（如 `29` 即 `FRACTAL_NZ`），证明 16 层 $W_v$ 已离线预吸收 $R_v$ |
| `OPT_QK_FUSED_ROTATION` | 主模型 FULL 层首次融合旋转 | 显示 `tokens`、`combined_rows=7*N`、`v_pre_rotated=true`、`backend=triton`，证明单 Triton 预处理 + 单次 `[7*N,256]@R_k` GEMM 已生效 |
| `OPT_BATCH_PAGE_ZERO_READY` | KV Cache 清零器初始化 | 显示 `layers`、`raw_components`（如 68）合并后的 `coalesced_zero_segs`（如 34）、`tag_segs`（如 17）及 `backend=triton` |
| `OPT_BATCH_PAGE_ZERO_EXEC` | 首次分配并清零物理页 | 显示实测 `pages`、`launches=2`、`legacy_launches=68*P` 以及单次省下的 `saved_launches` |
| `OPT_GUARD_COPY_ELIM` | 主模型 FULL 层首次实跑 | `skipped_query_validate_copy=true skipped_output_validate_copy=true skipped_status_guards=true direct_output_inverse=true` |
| `OPT_MTP_IDENTITY_BYPASS` | MTP FULL 层首次实跑 | `skipped_ops=5`（跳过 1 次中心化 + 4 次单位阵乘）及 `direct_output_write=true` |
| `OPT_MTP_FUSED_DISCARD` | MTP `draft_index>=1` 首次构建 | 显示 `backend=triton`、`requests`、`padded_slots`，证明 ~64 个小算子已融合为单 Kernel |
| `OPT_MTP_COMPACT` | MTP `draft_index>=1` 首次压缩 | 显示 `padded_tokens` -> `compacted_tokens`、`dp_size` 及 `skipped_tail_guard=true` |
| `OPT_CURRENT_ONLY_PREPARE_REUSE` | 零历史 Prefill 第 2+ 层首次复用 | `skipped_prepare_kernel=true`，证明跨 16 层 FULL 复用 `(slots, positions)` 生效 |

### 2. 日志过滤与生效核验脚本

提供独立脚本 `tools/check_oscar_opt_logs.py`：
- **默认用法**（自动读取当前目录下的 `server.log`）：
  ```bash
  python tools/check_oscar_opt_logs.py
  ```
- **指定日志路径或 JSON 输出**：
  ```bash
  python tools/check_oscar_opt_logs.py /path/to/server.log
  python tools/check_oscar_opt_logs.py server.log --json
  ```
- 脚本自动从 `server.log` 中过滤全部 `[oscar-opt]` 日志原文，汇总多 Worker（TP/DP 各进程）的触发情况，并逐项输出 `✅ 已生效` / `🟡 已就绪待请求触发` / `❌ 未检测到` 核验结论及累计节省的 Kernel 倍数摘要。
