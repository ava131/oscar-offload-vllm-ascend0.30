# OSCAR 推理全路径性能优化设计文档（`oscar-optimize-gemini`）

本文档记录 `oscar-optimize-gemini` 分支针对 `--enable-oscar` 在**单请求 / 多并发、短序列 / 长序列、Prefill / Decode / MTP3 投机推理**全场景下的性能瓶颈根因拆解、六项核心无损优化设计、可观测验证日志契约以及 `server.log` 自动过滤核验方案。

---

## 一、设计原则与约束

1. **零额外开关、开箱即生效**：不新增任何 CLI 参数或环境变量开关，沿用原有 `--enable-oscar` 启动方式默认全量开启所有优化；仅在显式开启故障归因诊断（`OSCAR_GUARD_HOST_SYNC=1` / `diagnose_guard=true`）时保留逐族 `status_guard` 归因能力。
2. **严格保持算法精度与内存契约**：
   - 不改动目标模型 16 层 FULL Attention 的 `perhead_center`（先 BF16 均值中心化 `K - mean` 再正交旋转）与 INT2 量化/反量化数学定义；
   - 不改动昇腾固定地址（`GraphWorkspace` / `GraphMetadataBindings`）契约，100% 兼容 `FULL_DECODE_ONLY` ACLGraph 捕图与重放；
   - 不破坏 Offload（`OscarAscendStoreConnector`）物理页快照与前缀恢复语义。
3. **零热路径日志刷屏**：所有 `[oscar-opt]` 验证日志均采用进程级 `O(1)` 去重（`oscar_ascend/opt_log.py`），每个 Worker 进程对同一里程碑仅在初始化就绪及首次真实请求触发时各输出一次。

---

## 二、瓶颈根因与六大优化方案设计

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

## 三、可观测验证日志清单与 `server.log` 自动核验脚本

### 1. 日志标签与含义

所有新增验证日志统一以 `[oscar-opt]` 开头，进程内单次打印：

| 日志标签 | 触发时机 | 关键字段与预期含义 |
| :--- | :--- | :--- |
| `OPT_SUITE_ACTIVE` | Worker 运行时就绪 | `branch=oscar-optimize-gemini` 且 6 个子项开关全为 `true`，证明新分支优化套件已加载 |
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
