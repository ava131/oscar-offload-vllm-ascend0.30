# Ascend 910B4 上 Qwen3.8-27B 的前缀复用与全注意力计算

在 233 条 GSM8K 长请求上，原生 vLLM 从 v0.23 升到 v0.30 后缩短的整轮时间更多，OSCAR v0.30 仍最先完成。前缀匹配决定一条请求还剩多少输入 token 需要计算，调度器决定其中多少个进入本步。对于同样一批新 token，原生全注意力层（FULL attention）读取 BF16 页，OSCAR 则读取 INT2 历史并在计算时重建 K/V。

[233 条实测与批量](#gsm8k-233-source-audit) · [5,000 token 重放与 32K 命中算例](#prefix-steps) · [一次 FULL 层的读写](#attention-terms) · [补齐行、负 slot 与写核](#current-suffix-slots) · [四项上游改动](#gsm8k-233-commits) · [请求类型与实现选择](#deployment-choice) · [可移植的优化](#native-ideas-for-oscar)

<a id="gsm8k-233-source-audit"></a>

## 233 条请求的实测对照

四次 AISBench 测试均成功完成 233 条请求，输入合计 8,530,103 token，单条 32,329–41,692 token，每条生成 512 token。四组均在 910B4 上采用 PD 合部、TP4、BF16、MTP3、前缀缓存和分块 prefill，每步预算为 16,384 token，客户端并发上限为 32。下表用 119,296 个输出 token 除以各自的 `Benchmark Duration`。两种服务升级前后的吞吐增幅相差 **22.29 个百分点**，OSCAR v0.30 比原生 v0.30 早 85.74 秒完成。

| 服务 | v0.23 整轮耗时（s） | v0.30 整轮耗时（s） | v0.23 → v0.30 输出吞吐（token/s） | 吞吐提升 |
|---|---:|---:|---:|---:|
| 原生 | 2,116.98 | 1,585.23 | 56.35 → 75.25 | **33.54%** |
| OSCAR | 1,668.28 | 1,499.49 | 71.51 → 79.56 | **11.26%** |

### 原生的批量为什么能变大？页内 padding 起什么作用？

客户端并发上限始终为 32，引擎配置的 `max_num_seqs` 始终为 128。变化出现在服务端驻留的请求数。引擎按约 10 秒采样，原生的平均 Running 从 **13.67 升到 14.58**，OSCAR 为 **26.33 和 26.35**。Running 包含处于 prefill 和生成阶段的请求。一次验证步实际执行了多少行，还取决于本步调度了哪些请求、每个请求分到多少 token。

按该模型配置推算，原生混合缓存的单页预算从 798 KiB 降到 512 KiB，两版每页的有效 GDN 状态均占 414 KiB，页内余量从 384 KiB 降到 98 KiB。启动日志中的 3.76% 和 23.67% 使用不同分母。统一按页内余量除以整页大小计算，分别为 384/798（48.12%）和 98/512（19.14%）。原生引擎报告的 KV 容量从 625,620 增至 645,162 token，较大的池容量和共享前缀都可能允许更多请求同时驻留。OSCAR 两版为了存放压缩历史和精确窗口都采用 798 KiB 的页预算，报告的 KV 容量从 1,615,538 变为 1,574,896 token。这里的 padding 以**每页字节**计。写核的批尾补齐量用**本步 token 行数**表示。[旧版页预算](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_config.py#L94) · [新版页预算](../references/vllm-v0.30.0/vllm/platforms/interface.py#L923) · [OSCAR 物理布局](../README.md#物理页与精确窗口)

<a id="gsm8k-233-serving"></a>

### 实测前缀复用

这组引擎日志的滚动命中率时间均值为原生 **0.53% → 9.0%**、OSCAR **30.0% → 43.2%**。OSCAR 完成请求统计中，0.23 版的本地命中 token 占比为 39.4%（233 个完成请求中有 181 个纳入统计），0.30 版为 45.0%（最后记录的 223 个完成请求中有 164 个纳入统计）。两个子集中新算 token 分别占 60.6% 和 55.0%。整轮少算多少 token，需要同一批请求的累计命中数与查询数。[OSCAR 的统计分母](../oscar_ascend/integration/serving_stats.py#L310) · [引擎滚动窗口](../references/vllm-v0.30.0/vllm/v1/metrics/stats.py#L35)

<a id="prefix-steps"></a>

## 前缀命中如何改变本步的工作量？

### 同一个 5,000-token 输入，为什么 v0.30 能多复用一段？

假设第一次请求已经完成 prefill，第二次在同一实例重放完全相同的 5,000 个 token，开启前缀缓存、MTP3 和 GDN align。一次命中要求对应的 FULL 页和边界处的 GDN 状态都还在。引擎保留最后一个输入 token 计算 logits，最多查前 4,999 个 token。按配置取整，原生的 768-token 旧块、512-token 新块和 OSCAR 的 2,304-token 联合页，在这个例子里最后一个完整边界恰好都是 4,608。

v0.23 的 MTP 路径在恢复时回退一个完整匹配块，原生最多复用 3,840 个 token，OSCAR 最多复用 2,304 个。v0.30 单机本地路径允许保留已验证的最后一块，两侧都可复用 4,608 个，只需新算 392 个。写入 checkpoint 与查找页共同约束同一个恢复位置。这个例子即使没有淘汰也能得到上述差异。缓存有压力时，回收顺序还会影响下一次查找时哪些页驻留。v0.30 优先重新分配没有哈希的空闲页。[完整推导与两版调用点](qwen27b_v023_v030_aisbench_qa.md#prefix-replay-5000) · [空闲页回收顺序](../references/vllm-v0.30.0/vllm/v1/core/block_pool.py#L770)

<a id="workload-32k"></a>

### 32K 输入中，六成请求各命中八成前缀，整组命中率是多少？

取 100 条等长请求，每条输入 32,768 token、输出 512 token。假设其中 60 条能从已缓存的连续前缀恢复约 80% 的输入。下表按**实际复用的 token 数**计算。这个分布用于讲解，与 233 条实测请求分别统计。

| 请求分布 | 60 条深度命中请求，每条复用 / 新算 | 其余 40 条，每条复用 / 新算 | 全组复用 / 新算 token | 全组 token 命中率 |
|---|---:|---:|---:|---:|
| 其余请求全冷 | 26,214 / 6,554 | 0 / 32,768 | 1,572,840 / 1,703,960 | **48.00%** |
| 其余请求也有短前缀命中 | 26,214 / 6,554 | 1,639 / 31,129 | 1,638,400 / 1,638,400 | **50.00%** |

两种分布都有 60% 的请求深度命中。第一种分布有 60% 的请求命中至少一个 token，整组命中率约为 `60% × 80% = 48%`。要让整组严格达到 50%，其余 40 条平均还需复用约 5% 的输入。第二行给出一种整数解，全组都有命中。两行的分母都是 3,276,800 个输入 token。引擎滚动百分比的时间均值使用不同的统计口径。

### 命中省掉哪些计算？

设输入长为 `L`，实际复用前 `H` 个 token，剩余 `R = L − H` 个 query 行。两侧都跳过前 `H` 行的前向和 KV 写入。剩余每一行仍要访问整个已命中前缀，以及后缀中它能看到的位置。对一个因果 FULL 层的一个 query head，可以直接数出有效的 Q–K 位置对。

```text
全冷 prefill           L × (L + 1) / 2
复用 H 后的 prefill    R × H + R × (R + 1) / 2
```

- **一条深度命中请求。** 新算 6,554 行，仅占输入的 20%。这些 query 对前缀仍有 171,806,556 个位置对，后缀内部还有 21,480,735 个，总计 193,287,291 个，约占全冷时 536,887,296 个的 **36.00%**。
- **整组 prefill。** 60 条深度命中、40 条全冷时，仍保留 **61.60%** 的有效位置对。按表中严格 50% 的分布，则保留 **61.50%**。若让每条请求都恰好命中一半，同为 50% 的 token 命中率，却会保留 **75.00%** 的位置对。位置对数衡量数学工作量，实际步时还受访存、分块和并行度影响。
- **生成 512 个 token。** 新生成的 query 仍能看到原有 32K 输入。原生 FULL 从 BF16 页读取 K/V。OSCAR 从压缩历史页按 tile 取码并重建，另读精确窗口和本步 K/V。共享页可以避免重复存储，后续步再次访问同一页仍需解包。MTP3 会改变实际验证步和草稿步数。

### 80% 相同文本能形成多长的可读前缀？

若 26,214 指两条请求从开头连续相同的 **token 数**，还要看可读页和 GDN 状态。以下假设匹配页仍驻留，边界处能恢复 GDN 状态。原生按本次记录的 512-token 联合边界举例，OSCAR 按 2,304-token 联合边界计算。表中演示按整页匹配的情形，原生实际 hash 粒度还取决于配置。上表若已采用实测命中 token，就直接使用该计数。

| v0.30 整页示例 | 一条深度命中请求可复用 | 剩余新算行 | 其余 40 条全冷时，全组 token 命中率 |
|---|---:|---:|---:|
| 原生 | 51 × 512 = 26,112 | 6,656 | 47.81% |
| OSCAR | 11 × 2,304 = 25,344 | 7,424 | 46.41% |

同一共享前缀在此例相差 768 行。OSCAR 单独处理这 7,424 行时，单次 query 长度低于 C16 的 8,192 门槛。若混批的同一分段还含一个更长的 query，分派器会按分段的最大 query 长度选核。每步最多调度 16,384 个 token，一条全冷的 32K 请求至少需要两个 prefill 步。页边界和同批其他请求会影响实际步数。[原生匹配边界](../references/vllm-ascend-v0.30.0/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L247) · [OSCAR 联合页](../oscar_ascend/integration/prefix_checkpoint.py#L134) · [C4/C16 分派](../oscar_ascend/ops/cv_dispatch.py#L238)

<a id="attention-terms"></a>

## 一步推理中，谁准备数据，谁计算 attention？

沿用实际命中 26,214 个 token 的 32K 算例。假设一次 prefill 步能调度剩下的 6,554 行，runner 就为这些行准备输入。FULL 层为每行生成查询向量 Q、键向量 K 和值向量 V。每个新位置用自己的 Q 与可见位置的 K 计算分数，再按 softmax 权重汇总相应的 V。

**这一步的读写顺序有何不同？** 原生先把新 K/V 写进 BF16 页，再让分页 FIA 读取所需的新旧位置。OSCAR 先从 INT2 页取压缩历史，按块解包、反量化，同时读取 BF16 精确窗口和本步尚未压缩的 K/V。它合并三部分的注意力结果后，再把新 K/V 量化、打包并写回。这个顺序让本步的 query 读完旧窗口后，新行才覆盖对应的环形槽。下一步生成时，同一段前缀仍然可见。[原生先写后读](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1319) · [OSCAR 合并与写回](../oscar_ascend/integration/impl.py#L298)

| 术语 | 在这一步做什么 |
|---|---|
| **Model runner（模型执行器）** | 调度器决定本步处理哪些请求、每个请求算多少个新 token。每个 TP rank 上的 runner 接收调度结果，把 token、位置、真实长度、页表和写入槽位整理成张量，再运行模型或回放已捕获的图。页表告诉读核去哪里找已有 K/V，槽位告诉写核把新 K/V 放在哪里。[调度结果](../references/vllm-v0.30.0/vllm/v1/core/sched/scheduler.py#L1401) · [Ascend runner 准备输入](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L1279) |
| **FIA（Fused Infer Attention Score，融合推理注意力算子）** | 对一个新 query，FIA 计算它与可见 K 的点积、缩放并按因果掩码做 softmax，再用这些权重对 V 求和。输出是这个位置的向量。普通原生 FULL 层可把 BF16 缓存页和页表传给 FIA V1（算子接口版本），写入新 K/V 另有 scatter 算子。OSCAR 可在符合条件的零历史批尾对本步 K/V 调用 FIA。例中第一个新 query 能看到 26,214 个历史位置和自己，最后一个能看到全部 32,768 个位置。OSCAR 对这样的后缀走带历史的路径。[原生 FIA 入参](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L831) · [OSCAR 对当前 K/V 的 FIA 调用](../oscar_ascend/integration/current_attention.py#L167) |
| **KV clip（数值限幅）** | OSCAR 在历史写入端，对每个 token、每个 KV 头的旋转域 K 和 V 分别取 256 个分量，按绝对值选阈值 T，将超界值截到 +T 或 −T，再量化为 0、1、2、3 四档。本候选 K 的 0.96 对应第 246 小的绝对值，V 的 0.92 对应第 236 小。限幅减轻极端值对量化范围的影响，同时损失极端值的幅度。全部 256 个分量仍参与编码。精确窗口另存限幅前的旋转域 BF16 值。[阈值与量化](../csrc/kernels/store_aligned_int2.cpp#L38) · [候选参数](../configs/target.json#L77) · [窗口输入](../oscar_ascend/integration/official_math.py#L66) |
| **Crop（按有效行裁切）** | Crop 沿 token 轴取有效切片。例如一个批次的缓冲有 6,560 行，本步只有前 6,554 行有效，写核只需接收这 6,554 行。切片保留行内所有数值，也保留 26,214 个已命中的历史位置。原生普通 decoder 对 K、V、slot 一起切片。OSCAR 的零历史尾段也会切片，通用写核则可能收到 padding 行。[原生有效行切片](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1188) · [OSCAR 尾段切片](../oscar_ascend/integration/current_only_dispatch.py#L66) |
| **Tile（计算分块）** | OSCAR 历史核把一组 query 对一段 K/V 的计算分块执行，KV 轴上每个 tile 最多 256 个位置。核为当前 tile 取数、解包、计算，再累计到同一组 query 的结果。页决定数据存放和共享的位置，tile 决定本轮取多少数据参与计算。页表按 128 个 token 寻址，一个 256 位置的 tile 可能需要查多个表项。一个核可以依次处理多个 tile。[KV tile 大小](../csrc/include/oscar_attention_launch.h#L12) · [页表寻址](../csrc/kernels/attention_cv_official_decode.cpp#L285) · [逐 tile 计算](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L552) |

<a id="kv-memory-layout"></a>

### 同一层的 K/V 在设备内存里怎样排列？

下图从左到右表示地址递增。原生示例采用 v0.30 支持的块间交错 BF16 布局。OSCAR 示意当前 candidate 的共享混合缓存，`p` 是同一个物理页号。[原生跨步视图](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5891) · [OSCAR 压缩区视图](../oscar_ascend/integration/specs.py#L175) · [窗口与标签视图](../oscar_ascend/lifecycle.py#L92)

```text
原生 BF16    [K 块0][V 块0][K 块1][V 块1] …
             K 块内的每个 token、每个 KV 头占 256 × 2 B，V 同样占 512 B。

OSCAR 层区间 [各页的 conv 区][各页的 SSM 区]              [各页的对齐保留区]
                             └─ FULL 页 p 的压缩历史记录   └─ 页 p 的窗口 K、窗口 V、位置标签

一条 INT2 历史记录（一个 token、一个 KV 头，共 144 B，偏移区间含左端、不含右端）
  [0,64)    K 压缩码      [64,128)   V 压缩码
  [128,132) K scale       [132,136)  K zero
  [136,140) V scale       [140,144)  V zero
```

原生的 K 视图按步长从 K 块 0 读到 K 块 1。OSCAR 写入时，对每个分量**量化**得到 0 到 3 的整数编码，再把四个 2 位编码**打包**进一个字节。读取时先**解包**取出编码，再用各自的 `(code − zero) × scale` **反量化**，重建供注意力计算使用的近似值。精确窗口直接提供 BF16 值，窗口标签用来核对环形槽中保存的位置。图中 conv、SSM 是混合缓存规划器的区域名称。某个块号归 FULL 组使用时，OSCAR 可在对应的 SSM 区间存放压缩历史。[历史记录与窗口写入](../csrc/kernels/store_aligned_int2.cpp#L147) · [解包与重建](../csrc/kernels/attention_aligned_unpack.h#L77)

<a id="current-suffix-slots"></a>

## 从本步输入到写核，哪些行会写入 KV？

一条请求的**可读历史长度**决定新 query 能看见哪些旧 K/V。一批请求的**本步有效行数**等于这一步各请求新算 token 数之和。runner 有时为回放固定形状的图，在有效行之后再加几行占位，这些行就是**批尾 padding 行**。它们没有对应的请求或 token。判断其开销，需要看写核最终收到哪段 K/V。

### 为什么零历史尾段要裁切？

这里的“尾段”指**批次末尾连续排列的零历史请求**。新请求的首个冷 prefill 块可以满足条件。同一请求进入第二块时，第一块已经产生了历史 KV。深度命中的 32K 请求也已有可读历史，剩余的 6,554 行走带历史的 attention 路径。[尾段判定](../oscar_ascend/integration/current_only_plan.py#L21)

回归测试用 16 行输入缓冲举例，其中 14 行属于本步的真实 token。下表的行号从 0 开始，右端不含在切片内。[测试输入及预期输出](../tests/test_current_only_dispatch.py#L19)

| 本批行号 | 行的来源 | 执行方式 |
|---|---|---|
| `[0:4]` | 请求 A 续算 4 行，此前已有 96 行 KV | A 走带历史的 OSCAR 路径。 |
| `[4:14]` | 请求 B 首次计算 10 行，此前没有 KV | 从 Q、K、V 和 slot 中取这 10 行。FIA 计算 B 的注意力，随后 OSCAR 按这 10 个 slot 写回。 |
| `[14:16]` | 为批形状补齐的 2 行，slot 均为 `-1` | 检查补齐标记，将对应输出置零。 |

这里 `cut=4` 是 B 的起始行，`actual=14` 是全批真实行数。零历史 FIA 根据本段各请求的累计长度划分 Q/K/V，本例中累计长度的末值是 10。这个调用不接收 slot 参数。若传 `[4:16]`，长度检查会发现输入有 12 行，与声明的 10 行不符。`[4:14]` 同时排除了已交给另一条路径的 A 和末尾 padding，保留了两个请求的全部有效行。若全批都是零历史请求且没有 padding，这个切片就是整个批次。[分段与裁切](../oscar_ascend/integration/current_only_dispatch.py#L36) · [FIA 长度检查](../oscar_ascend/integration/current_attention.py#L148)

### 哪些行会得到负 slot？

`slot_mapping[i]` 是第 i 行新 K/V 的物理写入槽号。**0 是合法槽号，−1 表示本行没有可写槽位。** 负 slot 可以出现在三个位置。

- **批尾补齐。** runner 对齐批形状时，把真实 token 之后的槽号填成 −1。上例的分段代码在调用写核前就裁掉了最后两行。[原生补齐逻辑](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L3586) · [零历史尾段裁切](../oscar_ascend/integration/current_only_dispatch.py#L66)
- **后续 MTP 草稿。** 例如长 prompt 还在处理中间的 prefill 块，本步不应为它采样。OSCAR 根据原生的 `discard_request_mask`，只把该请求对应的后续草稿行标为 −1，本步正常 prefill 行照常写入。原生也会屏蔽草稿位置达到模型长度上限的行。[不采样请求的判定](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L1481) · [OSCAR 草稿行标记](../oscar_ascend/integration/draft_discard.py#L160) · [草稿位置上限](../references/vllm-ascend-v0.30.0/vllm_ascend/spec_decode/llm_base_proposer.py#L2136)
- **图捕获的合成输入。** OSCAR 在建立捕获元数据时把模拟行设为 −1，避免写入真实 KV。上面的零历史裁切用于真实执行。[捕获用 slot](../oscar_ascend/integration/backend.py#L116)

命中的历史 token 留在旧页里，本步只为新行准备写槽。上例若 B 的 10 个有效槽号中出现负值，或最后两个补齐槽中出现非负值，OSCAR 会在进入 FIA 前报错。后续草稿中被屏蔽的请求行则可能位于有效请求范围内，即使裁掉批尾也会保留。[有效区与补齐区校验](../oscar_ascend/integration/current_only_dispatch.py#L86) · [后续草稿的行裁切](../oscar_ascend/integration/compact_later_mtp.py#L178)

### 什么情况下 padding 行会进入 OSCAR 写核？“两次量化”指什么？

主模型回放固定大小的 decode 图时，通用路径会把整块 K/V 传给写核。例如，5 个请求各验证 4 个 token，实际共 20 行。这个验证步若选中 24 行图，runner 就把批尾 4 行的 slot 填为 −1。这 4 行随有效行进入同一次写核调用。若有 6 个请求各验证 4 个 token，同一张图恰好用满 24 行。[图规格配置](../configs/target.json#L23) · [图大小选择](../references/vllm-v0.30.0/vllm/v1/cudagraph_dispatcher.py#L81) · [通用路径传入的行数](../oscar_ascend/integration/impl.py#L196)

“两次量化”指同一 token、同一 KV 头的 **K 向量量化一次，V 向量量化一次**。写核从内存读入 BF16 值，转为 FP32，对 K 和 V 各自限幅、计算量化参数，再把每个分量编码为 2 位并打包。它到写回时才检查 slot。在 20 行补到 24 行的例子中，每个 KV 头多处理 4 个 K 向量和 4 个 V 向量。因为这 4 个 token 槽号都是 −1，缓存页和精确窗口都跳过写回。多余的搬运与编码发生在同一次写核调用内部。[量化与打包](../csrc/kernels/store_aligned_int2.cpp#L32) · [slot 检查与写回](../csrc/kernels/store_aligned_int2.cpp#L153)

零历史尾段和已拆开的长短混批按有效行切片，两条子路径都能在写核前去掉批尾。后续 eager 草稿在满足压缩条件时也会先裁尾。判断现场有多少无效编码，需要逐次核对传给写核的张量行数和本次调用中的批尾行数。整组前缀命中率无法给出这个数字。[混批拆分](../oscar_ascend/integration/mixed_decode_split.py#L108) · [后续草稿行压缩](../oscar_ascend/integration/compact_later_mtp.py#L178)

<a id="gsm8k-233-commits"></a>

## 原生 v0.30 的四项改动分别影响哪一步？OSCAR 是否用到了？

vLLM v0.23.0、v0.30.0 的提交为 `0fc695fc`、`ced6857a`，vLLM-Ascend 对应 `5cb98caa`、`c09d3e20`。以下对照 910B4 上 D256、无可学习 sink 的 Qwen FULL 层。OSCAR perf 版 `79c5461e` 与当前候选基线 `a8b6485` 的 `csrc/` Git 树相同（`4b87dcd9`）。[参考版本](reference_manifest.md)

**比较用的是哪条服务和算子路径？** 安装 candidate 会注册外部插件，candidate 服务及其 worker 用 `OSCAR_ENABLED=1` 启用钩子。独立原生入口 `bash scripts/serve_direct.sh --native` 在加载 vLLM 前关闭 OSCAR。当前 candidate 已回退到方案 C 之前的实现，符合条件的零历史尾段用 torch-npu 的 FIA V1。自定义 q1/q4、C4、C16 核内部调用的 `SoftmaxFlashV2` 属于 Ascend C 接口。vLLM V1 runner、FIA 算子版本和 OSCAR 扩展的 ABI 各有自己的版本号。此前的方案 C 已在四张 910B4 卡上通过接口和数值验证。判断当前版本的整轮吞吐，应以方案 C 之前的调用路径为依据。[原生启动入口](../tools/target_cli.py#L136) · [插件启用条件](../oscar_ascend/plugin.py#L1006) · [逐项 V1/V2 对照](qwen27b_v023_v030_aisbench_qa.md#operator-interfaces)

历史方案 A、B、C、D 只涉及**零历史尾段**的 FIA 调用。A 按连续等长请求分组，每组调用一次 V2。B 对等长组用 V2，变长组沿用 V1。C 用一次 V2 调用处理变长组，直接写预分配的输出和 LSE（每行注意力分数先取指数、求和，再取对数）。D 把请求补到组内最长长度，再用掩码屏蔽补位。对已经命中 80% 的 32K 请求，剩余后缀必须读取历史，这四个方案都用不到。若同一批尾内有长度不同的冷首块，B 调用 V1，C 调用一次变长 V2。全都等长时两者都可用 V2，B 使用带批次维度的布局，C 按 token 行排列。在仓库中运行 `git show 23ed471:README.md` 可查看当时的四卡资格记录与整轮对照方法。

### 1. 新生成的 K/V 怎样写入缓存？

**原生。** v0.23 和 v0.30 都在 attention 前写缓存。每个新 token 对应一个目标槽位 `slot = 块号 × 块长 + 块内偏移`。普通 decoder 取前 `num_actual_tokens` 行 K、V 和 slot。v0.23 调用 `_npu_reshape_and_cache`，v0.30 在 910B4 默认路径上将这三项输入整理为连续视图或张量，调用 `npu_scatter_pa_kv_cache(cache_mode="Norm")`，把 BF16 K/V 写入已有缓存的相应槽位。槽位 0 是有效位置，−1 表示跳过。更换算子后，每个有效槽位保存的 BF16 字节数相同。[原生写入顺序](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1319) · [有效行裁切](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1188) · [scatter 实现](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L165) · [Ascend #11713 · af672dd6](https://github.com/vllm-project/vllm-ascend/commit/af672dd6e83812ea7c32e048cf94b8089c690e56)

**OSCAR。** 有历史时，当前块读取压缩历史、旧窗口和本步 K/V，完成 attention，再调用 `store_aligned_int2_out` 写新行。这样，即使长块写满环形窗口，也能先读完本步所需的旧行。写核对已旋转的 K、V 分别裁剪、量化和打包，按 slot 找到物理页与页内位置。精确窗口另存未裁剪的旋转域 BF16 值和位置标签。符合条件的零历史尾段调用原生 FIA 计算，随后也由 OSCAR 写回。[先读后写](../oscar_ascend/integration/impl.py#L347) · [复用旋转结果](../oscar_ascend/integration/official_math.py#L55) · [写入压缩记录和窗口](../csrc/kernels/store_aligned_int2.cpp#L156)

**32K 算例。** 固定两侧都实际复用 26,214 行，只比较剩余 6,554 行。在一层、一个 D256 KV 头上，原生保存 `6,554 × 1,024 = 6,711,296 B` 的新 K/V。OSCAR 写入 `6,554 × 144 = 943,776 B` 的历史记录，每行含 K、V 各 64 B 压缩码及 16 B 量化参数，窗口另计。两侧都跳过命中行的写入。这里计算记录大小，写入耗时还取决于量化、访存及实际送入写核的行数。

### 2. 启动时怎样把各层的页放进设备内存？

**原生。** v0.23 用 `size` 和 `shared_by` 指定缓冲区大小以及哪些层共享它。v0.30 的规划器给出层名列表、起始偏移和两个字节步长。第 `i` 层中第 `b` 个块的起点为 `base + offset + i × layer_stride + b × block_stride`。Ascend runner 在布局满足紧密排列等条件时，分配一块底层内存，再切出各层视图。同一个块号在同一时刻只归一个缓存组使用，因此不同组可以安全地复用规划器指定的重叠区间。[描述符与地址公式](../references/vllm-v0.30.0/vllm/v1/kv_cache_interface.py#L1361) · [Ascend 分配与切片](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5161) · [vLLM #51718 · 8bdc70ec](https://github.com/vllm-project/vllm/commit/8bdc70ec7b379279ec0152343239c2d50aced687)

**OSCAR。** 插件读取同一份描述符，要求 `block_stride = 每页字节数`、`layer_stride = 块数 × 每页字节数`。它分配一块按字节寻址的设备内存，用 `narrow` 切出各层区间，起点相同的层复用同一个视图。GDN 在指定区间建立原生状态视图，FULL 层在自己的区间定位 INT2 历史、BF16 窗口和标签。第 2 项是两侧共同采用的启动期改动。服务处理 6,554 行后缀时沿用已分配的缓存，第 1、3 项才进入逐步读写路径。[OSCAR 描述符校验与视图](../oscar_ascend/integration/cache_release.py#L43) · [GDN 与 FULL 视图分派](../oscar_ascend/runtime.py#L870)

### 3. 已命中的历史页怎样进入 attention？

**原生。** 第 2 项确定某层占用哪个区间，第 3 项确定 FIA 怎样读取该区间里的 K 和 V。v0.23 的普通混合布局可将 K 块集中存放、V 块集中存放。v0.30 对符合条件的共用缓冲区用 `as_strided` 建立视图。例如物理顺序为 `K0, V0, K1, V1` 时，K 视图跨过 V0 访问 K1，V 视图按相同步长访问 V1。这个分支要求逻辑形状为五维、首维为 2，缓冲区元素数与形状匹配。带页表的 FIA V1 接收 K/V 视图、页号和真实长度，可直接寻址各块。无页表的冷首块用本步 K/V，#17925 在该分支保留连续输入要求。旧版输入本来连续时，`.contiguous()` 也不会复制数据。[构造页视图](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5891) · [按阶段选择页表与 K/V](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L831) · [FIA 连续性条件](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L209) · [Ascend #14340 · 5fa57c55](https://github.com/vllm-project/vllm-ascend/commit/5fa57c55bb37861d3da0274fbf7a28d15d745b87) · [#17925 · cfb01b1c](https://github.com/vllm-project/vllm-ascend/commit/cfb01b1c83924a470d6a135e92326c7eb54eb546)

**OSCAR。** 自定义核收到同一套逻辑页号。读取历史位置 `p` 时，先查该请求的 `block_table[p // 128]`，再把表项换算成物理页号和页内行。核按 KV 头读压缩记录，逐 tile 解包，以 FP32 的 `(code − zero) × scale` 重建 K/V，再转为 BF16 供矩阵乘使用。精确窗口直接读 BF16，本步 K/V 直接从输入取，三部分的 attention 结果用 FP32 合并。对那 6,554 个新 query，已复用的前缀仍是可见历史。原生分页 FIA 可以省去把跨步视图复制为连续张量的开销。OSCAR 直接读取压缩 tile，每行占用较少字节，每次访问仍须解包。同一请求的 query 满足成簇条件时可共享一次重建。[页号换算与压缩行读取](../csrc/kernels/attention_cv_official_decode.cpp#L285) · [历史解包](../csrc/kernels/attention_aligned_unpack.h#L77) · [簇内复用](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L548) · [三源计算与合并](../oscar_ascend/integration/impl.py#L298)

233 条请求的原生启动日志记录了 attention block 从 768 变为 512 token，KV 容量从 625,620 变为 645,162 token。判断第 3 项节省了多少复制，还需要实际的 K/V 步长和复制耗时。#14340 单独比较过非连续 **GDN 状态**的读写方式，那个对照衡量的是 GDN 的 gather/scatter。[上游测试条件](https://github.com/vllm-project/vllm-ascend/commit/5fa57c55bb37861d3da0274fbf7a28d15d745b87)

### 4. decode 图怎样使用本步的长度和页表？

**原生。** v0.23 已经能捕获 FIA V1，按 token 数保存任务参数、句柄和事件，并在回放时更新。v0.30 把原先由 attention 后端逐层维护的更新逻辑放入 `UpdatableGraph`。捕获时，runner 登记每层的 `FIA V1.out`、工作区、输出、任务句柄及事件。回放同一形状的图时，请求和序列长度可以变化。`FIAParamProvider` 从该层本步元数据取出累计 query 长度、各请求 KV 长度和页表，更新流把参数绑定到已捕获任务，事件协调更新与执行。这样可以复用图并让 FIA 读到本步请求的数据。这项重构在目标 910B4 上的耗时变化尚无分项实测。[v0.23 任务更新](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/attention/attention_v1.py#L764) · [v0.30 任务注册](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L687) · [动态字段](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L487) · [更新流与事件](../references/vllm-ascend-v0.30.0/vllm_ascend/compilation/updatable_graph.py#L72) · [Ascend #16798 · 34bb51f9](https://github.com/vllm-project/vllm-ascend/commit/34bb51f93724c565362f5108f5226303e1b56cad)

**OSCAR。** 目标模型的均匀 q4 验证步可捕获自定义 attention 核。runner 把本步的 query 起点、序列长度、页表和 slot 写入同一组设备缓冲。OSCAR 按捕获的形状核对缓冲的地址、步长及数据类型。核回放时从这些地址读新值，无需向 FIA 重绑主机长度参数。32K 请求的后缀 prefill 在本次 `FULL_DECODE_ONLY` 配置下不走目标 decode 图，后续 q1 草稿由 `enforce_eager=true` 直接执行。[OSCAR 图元数据绑定](../oscar_ascend/integration/metadata.py#L184) · [自定义后端的更新入口](../oscar_ascend/integration/impl.py#L55) · [目标图与草稿配置](../configs/target.json#L59)

### 哪些上游改动两侧共用？

| 上游改动 | 原生 910B4 的执行条件及可能收益 | OSCAR v0.30 的执行路径 | 提交 |
|---|---|---|---|
| 保留可复用的末个本地前缀块 | 单实例未配置 KV 连接器时，混合模型可以保留已验证 prompt 的末个完整匹配块，减少下次匹配后需执行的 query 行。实际收益取决于共同前缀长度和页驻留。 | **两侧都采用。** OSCAR 按自身联合页边界保存精确窗口和可读状态，两侧从同一规则获得的命中 token 数可以不同。 | [Ascend #16449 · 7f6c984b](https://github.com/vllm-project/vllm-ascend/commit/7f6c984b1204a3e2f11bf018f881193a6d7203b7) |
| GDN 线性注意力预打包卷积权重 | 权重加载后准备卷积核所需排列，后续 GDN forward 可复用，省去每步重复整理权重。 | **两侧都采用。** GDN 调用原生实现。该提交处理静态模型权重，OSCAR 的 FULL 层仍须逐步打包新产生的 K/V。 | [Ascend #15590 · 3db3f931](https://github.com/vllm-project/vllm-ascend/commit/3db3f931e155da9b496febe8a42d9bd7d9f52849) |
| GDN 的 Q/K/V 布局复制 | 对 K、V 头维相等且为 16 的倍数等适用形状，prefill 可从按头排列的卷积输出直接取得 Q/K/V 视图。decode 分别整理各分量，单 token 可省去复制。具体分支取决于本步元数据。 | **两侧都采用。** OSCAR 的 FULL 替换点位于 GDN 之外，GDN 仍执行 v0.30 的前向。两边触发各分支的次数取决于批形状。 | [Ascend #18727 · 9a137234](https://github.com/vllm-project/vllm-ascend/commit/9a137234427cb23c20dce994e896ae1487d4c557) |
| 拆分同一步中的短 decode 与长 prefill | #11948 引入按阶段拆分 FIA，#14949 补充显式 batch-invariant 路径。普通 910B4 默认配置不满足 A5 硬件条件，摘要也未报告显式开启 batch-invariant。 | **OSCAR 使用自己的长短行分派。** 短行须在批首连续排列，每行最多 4 个 query，短段合计最多 128 个，后段须达到选核阈值。 | [Ascend #11948 · a7e05750](https://github.com/vllm-project/vllm-ascend/commit/a7e0575095585f7164d0df34a31b7014e339af03) · [#14949 · 923e372b](https://github.com/vllm-project/vllm-ascend/commit/923e372b9a40e70cc851a59e937b0c2aa38cd9ee) |

<a id="deployment-choice"></a>

## 哪些请求更适合原生，哪些更可能受益于 OSCAR？

| 请求与负载条件 | 原生 v0.30 的适用点 | OSCAR 当前实现的适用点 |
|---|---|---|
| 冷首块，新 K/V 写入多，原生缓存有余量 | 原生用 BF16 scatter 写新行，避免逐行裁剪、量化和打包。如果主要开销在写入，优先原生。 | 符合条件的零历史批尾也用原生 FIA，随后仍须压缩写回。若后续有大量长请求需驻留，这次写入为后续步骤节省容量。 |
| 全冷 32K 请求继续 prefill，已有历史，剩余 query 较长 | 后续块的 query 会读取前一块的 BF16 页。分页 FIA 可直接使用符合布局条件的 K/V 视图。 | 同一请求有多组 query 访问同一历史 tile 时，C4/C16 可在簇内复用解包结果。长后缀给这种复用提供了机会，实际覆盖取决于本步分块及查询组排列。 |
| 已命中约 80%，只剩一段较短的后缀 | 原生按页读 BF16 历史。假设原生能保留相同前缀，较少的新 query 难以摊薄 OSCAR 的解包成本时，原生更合适。较细的可读边界还可能多复用部分 token。 | 命中部分直接复用压缩页，只编码新行。若同批有足够的同请求查询组，C4/C16 可共享一次历史 tile 重建。其余查询组各自重建。 |
| 多条不同长文档或会话交错到达，原生 KV 池容量限制准入或导致前缀淘汰 | 原生也能共享相同前缀。如果请求主要重复一个模板，缓存只需保留一份共享页，BF16 池可能已够用。 | 多个独立前缀同时驻留时，压缩可多保留历史页，减少后续重算。233 条负载的 v0.30 引擎报告了约 157.49 万个 KV token 的 OSCAR 容量，原生约 64.52 万个。实际能驻留多少请求取决于同时活跃的不同页数。 |
| 长上下文的 q4 验证、q1 草稿或持续生成 | 每个短 query 直接使用 BF16 K/V，适合原生能容纳工作集且解包开销主导的情况。目标模型捕获的 decode 图还可用新版 FIA 参数更新。 | 若读取长历史的带宽或容量限制吞吐，压缩历史行可减少读入的数据。D256 下，32K 个原生 BF16 K/V 记录的大小为 32 MiB，OSCAR INT2 记录及量化参数为 4.5 MiB（每 FULL 层、每 KV head）。实际流量另含窗口、重复访问和重建后的 BF16 工作区。 |

以同时活跃的 30 条 32K 请求为例。18 条各命中 26,214 token，12 条全冷，各条后缀均不同。如果这 18 条共享同一个模板，按共享前缀只存一份计算，独立 KV 位置约有 `30 × 32,768 − 17 × 26,214 = 537,402` 个。如果这 18 条分别复用 18 份互不相同的文档，就需要约 `30 × 32,768 = 983,040` 个位置。两组的 token 命中率都约为 48%。这里按 prompt 的逻辑位置估算，实际准入还受页取整、输出预留及其他驻留页影响。

与现场两组 v0.30 容量对照，53.74 万个位置低于原生报告的 64.52 万，98.30 万则介于原生与 OSCAR 的容量之间。单模板且原生缓存够用时，应在相同命中长度和批形状下比较 attention 步时。多文档并发导致原生淘汰历史页或推迟准入时，OSCAR 更有机会提高整轮输出吞吐。

<a id="native-ideas-for-oscar"></a>

## 哪些原生做法值得移植到 OSCAR？

对前述 32K 深度命中请求，只有新行需要写回，读核仍会在后缀 prefill 和后续生成中多次访问长历史。表中“OSCAR 现状”取移植前的实现。当前 candidate 已接入表中第 2、3、4 行。左栏括号内的上游提交编号与表格行号分别计数。

| 原生做法 | OSCAR 现状 | OSCAR 的不足 | 建议改法 | 适用场景与验证指标 |
|---|---|---|---|---|
| **按页号和步长读取历史**（上游第 3 项）。原生把 BF16 缓存视图、页表、块长和实际长度交给分页 FIA。[读页算例](#oscar-paged-read-example) | OSCAR 的 C4、C16 和短 query 核按子段读 INT2 记录。`Physical()` 先取出表项，换算物理页与页内行，再按步长搬运一段记录。 | 同一任务中落在同一逻辑块的两个子段，可能各读取一次相同的 4 B 表项，并各等待一次。 | 在当前执行单元内复用同一请求、同一逻辑列已校验的地址。换列时查新表项。 | 按读核和历史长度统计重复查表、等待及整步耗时。 |
| **第 3 项：直接消费跨步视图** | `workspace.projection()` 将 Q/K/V 视为三维张量。视图连续时直接返回，否则先复制到预分配的连续工作区，再进行中心化或旋转。[投影输入](../oscar_ascend/runtime.py#L255) · [旋转](../oscar_ascend/integration/official_math.py#L36) | 对下游算子本可直接读取的非连续视图，这次复制增加一次设备读写。连续输入已跳过复制。 | 对已验证可直接读取且无重叠的步长，让中心化或旋转算子接收原视图，结果仍写入现有连续 BF16 缓冲。其他步长沿用现有路径。 | 对实际触发复制的 prefill 或 decode，核对显式复制是否消失、后端是否新增格式转换，以及整步耗时。 |
| **第 1 项：只处理有效写入行**（两版原生均已裁切，#11713 更换写算子） | 零历史尾段在调用写核前已裁到有效行。通用路径按 K/V 张量的行数调用写核，可能把批尾补齐行一起传入。[尾段裁切](../oscar_ascend/integration/current_only_dispatch.py#L66) · [通用路径](../oscar_ascend/integration/impl.py#L196) | 写核在量化后才检查 slot。对传入的补齐行，它也读取 K、V，分别转为 FP32、排序限幅、量化和打包，随后因 slot 为 −1 跳过写回。这些行内操作消耗带宽和算力。[写核执行顺序](../csrc/kernels/store_aligned_int2.cpp#L137) | 调用方能按有效行数切片时，先裁掉批尾补齐行。图回放需要固定形状时，可在核内提前检查 slot，让补齐行跳过量化和打包，保留现有状态语义和有效行检查。 | 按写核实际收到的补齐行数分组，对比写核耗时和整步耗时，并检查无补齐时提前读 slot 的成本。 |
| **按目标槽位组织写入**（上游第 1 项）。原生对每层本步的有效 K、V 和槽号调用一次 BF16 scatter。[写入算例](#oscar-slot-write-example) | OSCAR 也按批调用写核。核内把每个 token、每个 KV 头的 K/V 编成一条 144 B 记录，逐条写回，另行更新精确窗口和标签。 | 同页相邻记录仍逐条搬运和等待。片上行距为 160 B，目标行距为 144 B。 | 在同一写任务内按目标地址合并连续的有效记录，搬运时排除片上行间的 16 B 填充。 | 比较长后缀和离散 q1 槽位的连续段长度、历史记录搬运次数、写核及整步耗时。 |

<a id="attention-port-233-results"></a>

### 可移植优化第 2、3、4 项的实测汇总（910B4，233 条 GSM8K）

用户提供的 12 月 8 日日志摘要将客户端、服务和计数配对到同一轮，`run_id=9ca11d120154459996099926c54e84b3`，`benchmark_id=33166757-089d-434a-9434-9d58f2f42f09`。三项均开启，TP rank 0 的主模型 FULL 层 `language_model.model.layers.3.self_attn.attn` 三项覆盖均为 `complete`。下表采用该轮服务日志第 2136–2139 行及对应的 `attention-summary.json` 计数。

| 可移植表行号与优化 | 采样层实测 | 对本轮的解释 |
|---|---|---|
| 2．直接读取跨步投影 | 2,755 次投影中，Q、K、V 每次都已连续。三者的 `bypass` 和 `copied` 均为 0，省去的显式复制为 **0 B**。 | 旧路径本来就能直接用这些连续输入。这个布局与上游融合 MRoPE 算子的输出相符，计数只记录到达 OSCAR 时的布局。[上游 Q/K/V 分配](../references/vllm-ascend-v0.30.0/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py#L322) |
| 3．提前跳过无效行 | 调用前额外裁掉 **0 行**。写核内跳过 **3,536 条负槽记录**，每条各省一次 K 和 V 量化，共 **7,072 次**。 | 本轮节省来自核内分支。结合至少 5,063,714 条成功写入的记录，负槽占写核访问记录的比例最多约 **0.070%**。[计数口径](../oscar_ascend/attention_observation.py#L90) |
| 4．按段写压缩历史 | 5,063,714 条有效记录用了 659,075 次历史写 DMA。与本轮相同记录逐条写入相比，少发 **4,404,639 次（86.98%）**。 | 每次 DMA 平均写 **7.68 条**，当前每个 tile 最多合并 8 条。两种写法都写入 729,174,816 B 有效历史数据（每条 144 B）。精确窗口、标签写入另计。[写核的合并条件和计数](../csrc/kernels/store_aligned_int2_runs.cpp#L75) |

**整轮耗时。** 新旧 O30 均使用 CANN 9.2.1、torch_npu 2.10.0.post7 和 TP4，均成功完成 233 条请求，输入 8,530,103 个 token，输出 119,296 个 token。AISBench 用时从 **1499.4877 秒**降至 **1482.9611 秒**，单轮差 **16.53 秒（1.102%）**。整轮输出吞吐从 **79.5578** 升至 **80.4445 token/s**。来源为用户摘录的旧、新客户端日志第 39、54 行及新轮摘要。

每 8 条记录合成一次 DMA，历史写指令数最多可减少 87.5%。第 4 项在采样层已接近这个上限。写核仍要逐条量化、打包有效记录，后续 attention 仍要读取历史、解包、反量化并计算。日志没有给出历史写 DMA 在端到端关键路径上的耗时占比。滚动前缀命中率的时间均值从 43.24% 变为 42.06%，平均 Running 从 26.35 变为 25.49。累计 local 统计在旧轮覆盖 223 条请求，在新轮覆盖全部 233 条。新旧实现各一次的耗时无法分离这些差异、轮间波动和各项优化的贡献。若已有相同负载的 `2,3` 和 `2,3,4` 数据，可用这两组的耗时差估计第 4 项在前两项开启时的增量。

### 哪些 FULL attention 计算可以省去？

在 FULL 层的现有实现中，可以尝试消除重复的页表读取、下游算子能够直接读取时的张量复制，以及补齐行的 K/V 编码。连续槽位合并写入还可以减少搬运次数。对真实新 query，QK 点积、softmax 和对 V 的加权求和都要执行。采用 INT2 布局时，参与计算的历史分量也要解包、反量化。多个 query 共享一次 tile 重建才能减少重复的解包。上游第 2 项的页描述符和第 4 项的图参数更新解决的是内存定位和回放传参。[簇内重建](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L548) · [缓存分配](../oscar_ascend/integration/cache_release.py#L43) · [图参数更新入口](../oscar_ascend/integration/impl.py#L55)

验证上述候选时，先固定输入、命中页、批形状和物理槽位，对比压缩记录、精确窗口、标签、错误状态和 attention 输出。再分别看带历史 prefill、q4 和 q1 的设备步时。最后用相同请求集的 PD 合部整轮输出吞吐判断净收益。普通服务日志能报告负载和吞吐，区分查页、复制和写核所占的时间需要设备 trace。

<a id="attention-port-run"></a>

### 第 2、3、4 行在 candidate 中如何执行和计数

| 行 | 何时生效 | 本轮可以从服务日志读出什么 |
|---|---|---|
| 2．直接读取跨步投影 | 旋转可读取行内连续、行距和起始偏移满足对齐要求的独立 BF16 D256 单头视图。例如 TP4 的 V 在一行 3,584 个元素的融合 QKV 中占最后 256 个元素。多头 Q 和不支持的视图按原路径复制。融合算子已经给出连续 Q/K/V 时，原路径也无需复制。 | Q/K/V 各自的 `contiguous`、`bypass`、`copied` 次数；`avoided_explicit_copy_bytes` 统计绕过显式复制的张量字节数。后端隐式格式转换另需设备 trace 判定。 |
| 3．提前跳过无效行 | 通用 eager 主模型 prefill 用已经核实的有效 token 数裁掉批尾，设备状态检查仍会发现尾部误放的有效槽。固定形状的图在回放时读取当前 slot，负槽跳过 K、V 的量化和打包。全负 tile 还能跳过输入搬入和转换。零历史尾段原本就已裁切。 | `cropped_token_rows` 统计新增裁掉的 token 行，`skipped_negative_records` 统计写核跳过的 token/head 记录，包含明确丢弃的负槽。`avoided_kv_quant_calls` 等于两倍的“裁掉行数 × 本地 KV 头数 + 核内跳过记录数”。 |
| 4．按段写历史记录 | 同一核、同一 tile 内相邻的有效记录落入同一物理页，且相邻目标地址相差 144 B 时，写核用一条多行 DMA 写入整段。源行距为 160 B，设备按每行 144 B 写入。页边界、地址跳跃、负槽或错误行均会截断连续段。 | `history_records` 统计成功写入的记录，`history_dma` 统计历史区的搬运指令，两者之差为 `avoided_history_dma`。精确窗口和位置标签单独写入。 |

例如一次固定形状的图回放传入 12 行，前 8 行有效且目标连续，后 4 行是负槽，本地只有一个 KV 头。K、V 若都来自符合条件的跨步视图，第 2 项可省 12 × 256 × 2 B × 2 = 12,288 B 的显式复制。第 3 项可少做 8 次量化。前 8 条记录若在同一 tile、同一页内，第 4 项可把 8 次历史搬运合为 1 次，写入量仍为 1,152 B。前缀命中率本身无法给出这三个数。

**单轮运行。** 服务使用原 candidate 命令。默认选择 `--attention-opts 2,3,4`；同一 candidate 也接受 `--attention-opts 2,4` 等子集或 `--attention-opts none`。服务与客户端共用目录。服务健康后，在客户端用包装器运行原 AISBench 命令一次。将两个占位符分别替换为启动日志 `ATTENTION_RUN` 中的实际目录、原 AISBench 可执行命令及参数。

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
# 在客户端执行
python -m tools.attention_benchmark --run-dir <共享的本次服务日志目录> -- <原AISBench命令及参数>
```

包装器在发送请求前取得服务确认，运行结束后从 AISBench 的 Common Metric 表读取 `Benchmark Duration`。服务在 `serve.log` 输出三行 `attention_opt=` 和一行 `attention_aisbench`，并把计数写入同目录的 `attention-summary.json`。客户端日志为 `aisbench-<benchmark_id>.log`。一次窗口对应一个 AISBench 任务和一个空闲的单前端服务；其他推理流量、预热或重试可能导致服务接收数和客户端成功数不同。此时查 `coverage_errors`。也可以沿用原 AISBench 命令直接测试；包装器负责将三项计数与该次客户端测量配对。

三项计数只覆盖日志中标明的 **TP rank 0、目标模型的一个 FULL 层**。同一轮用 `run_id` 和 `benchmark_id` 配对。完整窗口中的 0 表示该层实际省下的对应工作量为零；`unavailable` 表示观测不完整。新旧负载可比时可以计算组合改动的实测整轮差值。单轮全开只提供这一组耗时，逐项 E2E 秒数记为 `unmeasured`。

**采样修复前的记录。** 12 月 8 日首份摘要（`feb16c6d…`）记录了 233 条请求和 1492.3685 秒耗时。该轮 `layer=null`，三项覆盖均为 `unavailable`，所附服务日志属于另一轮（`95c7d51f…`）。

**计数缺失的原因和修复。** vLLM 0.30 默认关闭微批，此时 `use_ubatching=False`、`num_ubatches=0`。旧采样代码仅在 `num_ubatches == 1` 时给 TP0 绑定 FULL 层。按上游默认配置可以复现 `sample_layer_unavailable`。修复后的代码按 `use_ubatching` 判断。在客户端从其他目录运行 AISBench 时，同一个包装器会在首个请求前打印 `AISBENCH_OBSERVATION`，给出采样层、TP rank 和对应的 `serve_log` 路径。采样不可用时，该行显示具体原因，客户端继续测量整轮耗时。[上游微批定义](../references/vllm-v0.30.0/vllm/config/parallel.py#L596) · [采样层绑定](../oscar_ascend/runtime.py#L781)

<a id="attention-port-prompt"></a>

### 交给本地 DeepSeek 的增量比较提示词

```text
请读取本地工作目录中的新旧 OSCAR v0.30 服务日志和 AISBench 客户端日志；如果有 attention-summary.json，也一起读取。只比较本次三项改动前后的同一批 233 条 GSM8K 长请求。先用日志验证身份和工作量；如新数据集不同，单列并只和相同数据集的旧日志配对。排除以前的 228 条实验。有同负载原生 vLLM 日志时另列参考，版本升级收益与本次三项合并收益分别计算。每个关键数字附文件名和行号，JSON 附字段路径。缺失填“未记录”。

1. 列出各次运行的日期、软件/算子版本、开关、PD 合部、TP、前缀缓存、MTP、token 预算、并发、请求/成功/失败数、输入和输出 token、预热及可核实的请求顺序。用客户端 AISBENCH_BEGIN 或 AISBENCH_OBSERVATION 的 run_id 对齐服务 ATTENTION_RUN，用 benchmark_id 对齐本轮摘要。服务 ID 不同时，单列该服务的运行记录，本次负载的前缀命中率、Running、Waiting 和 MTP 只引用匹配目录里的日志。
2. 用 Common Metric 的 Benchmark Duration 统一换算秒。表列旧/新耗时、旧减新节省秒数、耗时降幅、旧/新加速比和整轮输出 token/s，并用生成 token 总数除以总秒数复算吞吐。历史 OSCAR v0.30 的 233 条结果约为 1499.49 s、119296 个输出 token；只有在旧文件中核对后才用作基线。PD 合部的 TTFT、TPOT 只作背景。
3. 各用一行解释 attention_opt=2/3/4。第 2 项列 Q/K/V 的 contiguous、bypass、copied 和省去的显式复制字节。第 3 项列调用前裁掉的 token 行、核内跳过的负槽记录和省掉的 K/V 量化次数。第 4 项列历史记录数、实际 DMA 数、两者之差及减少比例。注明层名与 rank，区分 enabled、实测 0、coverage=unavailable。旧日志缺计数时保留空值。不要把次数或字节换算成秒，不要乘以层数或 TP 数。
4. 对比两轮可取得的前缀复用统计。累计本地命中/查询 token 与每 10 s 的滚动命中率分开列，注明时间或请求覆盖率。必要时附 Running、Waiting 与 MTP 接受率，用于识别负载差异。
5. 最后三句话分别说明整轮耗时差、采样层各项减少的工作量，以及尚无法归因的因素。各一次的旧版与新版全开对照写“单轮耗时差”，逐项节省秒数写“未测”。输出限两张表和三句结论。
```

<a id="oscar-paged-read-example"></a>

### 第一行的读页优化如何减少重复寻址？

**原生怎样读。** 一个 32K 请求命中前缀后，新 query 仍要访问前缀里的 K/V。原生为每个请求保留一行页表，每列对应 128 个 token。在本例配置下，每个 512-token 分配页拆成 4 个内核块。runner 为符合条件的合并缓冲建立交错视图，内存顺序为 `K块0、V块0、K块1、V块1…`。在 D256、每个 rank 一个 KV 头时，一个 K 块占 `128 × 256 × 2 B = 64 KiB`，从一个 K 块到下一个 K 块的步长为 128 KiB。带历史的分页 FIA 接收这些视图、页表和实际长度，直接按块寻址，调用方无需将历史页重新拼成连续张量。冷首块直接使用本步 K/V。[物理页展开](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/block_table.py#L305) · [交错视图及步长](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5891) · [FIA 按阶段取参](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L831) · [分页调用](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L209)

**OSCAR 怎样读。** 假设两套服务各自将这条请求的第一个物理页分配为 7，取请求内从 0 开始的历史位置 130。两侧都查页表第 `130 // 128 = 1` 列，块内行都是 2。区别在于怎样用表项取数。

| 实现 | 页表第 1 列存什么 | 怎样定位第 130 行 |
|---|---|---|
| 原生 BF16 | `7 × 4 + 1 = 29` | 按 K 视图的块步长到内核块 29，再按行步长到第 2 行。V 用自己的视图做相同寻址。 |
| OSCAR INT2 | 一个 2,304-token 物理页展开为 18 个内核块，表项为 `7 × 18 + 1 = 127` | `Physical()` 从设备内存读取并校验表项，算出物理页 `127 // 18 = 7`、页内行 `(127 % 18) × 128 + 2 = 130`。在当前单 KV 头配置下，记录地址为该页压缩历史区起点加 `130 × 144 B`。 |

**“4 B 表项搬运”搬的是什么？** 页表的一个格子存一个 32 位整数，占 4 字节，值是内核块号。读位置 `p` 时，`Physical()` 用 `p // 128` 选列，将该请求这一列的块号从 NPU 全局内存（GM）复制到当前核的片上缓冲（UB）。标量单元等复制完成，再取出块号，校验并计算压缩 K/V 的地址。4 B 是这条指令指定的有效数据量，硬件实际传输了多少字节、花了多久，需要设备计数或计时。[表项搬运、等待和地址换算](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L695)

**为什么会重复？** 沿用首个物理页号为 7 的例子，页表第 0 列的值是 `7 × 18 = 126`。在长历史任务里，第 0–63 行由精确窗口提供。C16 读取其后的压缩历史时，同一个向量执行单元依次处理第 64–79 行和第 96–111 行。`64 // 128` 和 `96 // 128` 都等于 0，当前实现为两段各取一次整数 126、各等一次。拿到地址后，每段还要读自己的 16 条压缩记录，每个 KV 头的有效数据量为 `16 × 144 = 2,304 B`。复用块号可省第二次查表和相应的等待，两段 K/V 仍分别读取。[历史任务起点](../csrc/kernels/attention_official_tasks.cpp#L150) · [分段取数](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L713) · [同一份记录分别解包 K/V](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L548)

**两段历史跨块时还能省查表吗？** 可移植的做法是在同一请求、同一读任务的同一执行单元内，保留最近一次校验通过的页表列和块基址。下一段仍在该列时，读核可以直接用基址加行偏移。若第一段从位置 96 开始，第二段从位置 128 开始，读核就从第 0 列切换到第 1 列。两段虽然都在物理页 7 内，按上述映射却分别需要块号 126 和 127，第二段仍须查表。这里判断是否跨块，用的是每列 **128 个 token** 的逻辑块边界。[块号与页内偏移换算](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L694)

把第 0、1 列分别记作 A、B。沿用前面的 C16 例子，历史足够长时，同一执行单元接连处理的四段从位置 64、96、128、160 开始，对应 A、A、B、B。下表从第一段尚无可复用表项时开始计数，并用交替访问作对照。[C16 子段起点](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L548) · [子段内的行号](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L713)

| 四段历史的访问顺序 | 当前查表次数 | 候选查表次数 | 原因 |
|---|---:|---:|---|
| A → A → B → B | 4 | 2 | 第一次访问 A、B 时各查一次，各自的下一段沿用块基址。 |
| A → B → A → B | 4 | 4 | 每段都换列。回到 A 时，执行单元保存的已经是 B。 |

换请求或任务后需要重新查表。若实际访问频繁换列，新增的列号判断也有成本。评估时应按读核统计同一执行单元连续访问同列的次数，再比较相同批形状下的设备步时。上表推算的是 OSCAR 候选的查表次数，原生 FIA 的内部查表次数仍需设备数据。[短 query 核的分段方式](../csrc/kernels/attention_cv_official_decode.cpp#L298)

**跨块后，INT2 的容量优势仍然存在。** 在 D256 下，每个历史 token、每个 KV 头的原生 BF16 K/V 共占 `2 × 256 × 2 = 1,024 B`。OSCAR 的 INT2 历史记录占 144 B，含 128 B 压缩码和 16 B 量化参数，BF16 精确窗口另计。访问 A、B 的顺序不影响单条记录的大小。读核仍要搬运并解包所需记录，实际吞吐取决于减少的数据搬运能否抵消解包和反量化开销。[K/V 内存布局](#kv-memory-layout)

<a id="oscar-slot-write-example"></a>

### 第四行的写入优化如何利用连续槽位？

**原生怎样写。** 在本配置下，runner 按请求取一段页表，用各 token 的位置从中选出内核块号，预先算出 `slot = 内核块号 × 块长 + 块内行`。普通 decoder 在 attention 前裁出本步有效的 K、V、slot 数组。v0.23 调用 `_npu_reshape_and_cache`，v0.30 的 910B4 默认路径将这三个输入整理为连续张量，对本层调用一次 `npu_scatter_pa_kv_cache(cache_mode="Norm")`。数组第 i 项指定第 i 行的目的槽，目标为已有的 K、V 缓存，每个 D256 BF16 向量各占 512 B。上游测试用槽号 `[0, -1, 3]` 核对第 0、3 槽按输入更新，中间行跳过。一次 scatter 能提交多个连续或离散槽位。调用接口和测试给出的是写入语义，底层 DMA 怎样分组需设备证据。[生成槽号](../references/vllm-ascend-v0.30.0/vllm_ascend/ops/triton/compute_slot_mapping.py#L84) · [裁切并提交本层输入](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1188) · [默认 Norm scatter](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L165) · [槽号测试](../references/vllm-ascend-v0.30.0/tests/e2e/nightly/single_node/ops/singlecard_ops/test_pa_kv_cache_ops.py#L24)

**OSCAR 怎样写。** OSCAR 先读完旧精确窗口并完成 attention，再把本层 K/V 和槽号交给一次自定义写核调用。核内每组最多处理 8 条记录，每条对应一个 token 的一个 KV 头。它分别量化并打包 K 和 V，检查槽号、位置和两次量化的状态。通过检查后，每条记录把 128 B 压缩码和 16 B 量化参数一起写到物理页，对这 144 B 发起一次 `DataCopyPad`，等待完成，再处理后续写入。命中 sink 或需要保留的 recent 位置还会另写 BF16 窗口和位置标签。[先读后写](../oscar_ascend/integration/impl.py#L347) · [分组与量化](../csrc/kernels/store_aligned_int2.cpp#L133) · [逐条搬运、窗口和标签](../csrc/kernels/store_aligned_int2.cpp#L153)

**四条新记录的例子。** 在每 rank 一个 KV 头的配置下，假设同一写核工作组有四条有效记录，槽号按输入顺序为 `[2314, 2315, 2316, 6932]`。按 OSCAR 每页 2,304 个槽计算，前三条落在物理页 1 的第 10、11、12 行，最后一条落在页 3 的第 20 行。原写核发起四次历史记录搬运。前三条在目标页上连续，共 432 B，但在片上暂存区的起点为 0、160、320 B，目标区内的相对起点为 0、144、288 B。若直接从片上起点复制 432 B，就会把行间填充写入下一条记录。

**第 4 行启用后。** 新写核识别同一 tile 内的连续目标地址，用多行 `DataCopyPad` 按 160 B 源行距读取前三条记录，按 144 B 目标行距写入 432 B。第四条单独搬运 144 B。这个例子从四次搬运降为两次。多请求 q1 若各自只写一个离散槽，写核仍逐条搬运。长后缀连续写入同一页时，日志中的 `avoided_history_dma` 会记录省去的搬运指令数。[新写核](../csrc/kernels/store_aligned_int2_runs.cpp)

## 为什么这组请求上原生的吞吐提升比例更大？

PD 合部让 prefill、MTP 验证和生成共享设备与调度预算。整轮输出 token 固定，判断吞吐用总输出除以总耗时。TTFT 包含排队和首段计算，TPOT 也受到同批 prefill 的影响，单独比较两项无法给 FULL 算子计时。

原生 v0.23 的驻留请求少、前缀复用少，v0.30 的 KV token 容量和滚动前缀命中率都提高了。OSCAR v0.23 已能容纳更多长请求，v0.30 进一步提高命中率，但平均驻留数几乎持平。对于两侧都必须执行的带历史步骤，原生走新版 BF16 scatter 和分页 FIA，OSCAR 仍要压缩新 K/V、按 tile 重建旧 K/V，再合并历史、窗口和当前块的注意力结果。相同形状下，原生分页读写可能受益于上游优化，OSCAR 的增幅则取决于自定义读写核占用的步时。两侧调用相同的 FFN 和原生 GDN 实现。[四项上游改动与 OSCAR 路径](#gsm8k-233-commits)

原生在中、后段的生成吞吐从 48.9、48.6 升至 73.3、74.9 token/s。OSCAR 在 Running 24–28 区间内，每个驻留请求分摊的生成速率由 2.03 升至 2.23，在 28–33 区间由 3.31 升至 4.30。引擎按区间统计生成吞吐，Running 取末次调度快照，同一取值可对应不同数量的长、短 query。OSCAR 的 CANN 从 9.1.0 升到 9.2.1，torch-npu 从 2.10.0.post4 升到 post7。原生日志没有记录这两项版本。四组都缺少每步形状和设备计时，无法从原生节省的 531.75 秒中分出前缀复用、运行时或各项算子改动的贡献。

从本地日志提取四组指标可使用已有的中文提示词。核对设备 trace 时，按相同的**新算 query 行数、历史长度、同批 decode 行数及 TP rank**配对四组运行。先比较各类步数、累计命中 token 和实际新算 token，确定前缀复用减少的工作量。再比较原生 scatter 和分页 FIA 的耗时，以及 OSCAR 每个有效写入行的 store 耗时、实际 writer 行数、共享与独立读取的历史 tile 数和 FP32 合并耗时。若原生在相同形状下缩短了设备步时，而 OSCAR 的历史 tile 重建或写入仍占用混批步，才有依据把相应差距归到这段 attention 路径。[历史 tile 计数](../tools/probe_history_reuse.py#L36) · [本地日志提取提示词](qwen27b_v023_v030_aisbench_qa.md#log-prompt) · [设备分项定义](../oscar_ascend/internal_breakdown_schema.py#L10)

<a id="gsm8k-233-codec"></a>

### 哪些 attention 成本最值得查？

1. **统计每次重建服务的 query 数。** C4/C16 在同请求、同 KV 头、同历史范围且查询组齐全时共享一个 256 位置的历史 tile。两个请求即便引用同一页，也会各自重建。应分别统计共享 tile 和独立 tile，以分辨相同命中率下的解包次数。[C16 成簇条件](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L472) · [q4/q1 流水](../csrc/kernels/attention_cv_official_decode.cpp#L753)
2. **统计写核实际处理的批尾补齐行。** 每次调用都记录写核收到的总行数及其中的批尾补齐行数。另计有效请求范围内被 MTP 显式屏蔽的草稿行。按补齐行数对比设备耗时，判断这些操作对整步耗时的影响。[写核](../csrc/kernels/store_aligned_int2.cpp#L137) · [MTP 草稿行标记](../oscar_ascend/integration/draft_discard.py#L160)
3. **区分三路合并和零历史分支。** 通用路径把历史、窗口和本步 K/V 的 partial、LSE 用 FP32 合并，再舍入、逆旋转。符合条件的批尾零历史后缀可直接用当前 K/V 调用 FIA。比较设备耗时时应保留这两类步各自的次数。[任务范围](../csrc/kernels/attention_official_tasks.cpp#L145) · [合并与写回](../oscar_ascend/integration/impl.py#L324) · [混批分派](../oscar_ascend/integration/mixed_decode_split.py#L31)
