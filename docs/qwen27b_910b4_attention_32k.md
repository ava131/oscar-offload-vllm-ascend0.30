# Qwen3.8-27B 在 910B4 上的 FULL attention：原生 vLLM 与 OSCAR

Qwen 的全注意力层（FULL attention）用每个新位置的 query 与可见位置的 K 计算分数，再按权重汇总 V。原生 v0.30 更新了分页 BF16 K/V 的写入和读取。OSCAR 使用同一版页分配接口，FULL 层继续把历史 K/V 压成 INT2 存储，计算时按需重建。

<a id="attention-terms"></a>

## 一步推理中，谁准备数据，谁计算 attention？

以 32,768 个输入 token、实际复用前 26,214 个为例。剩余 6,554 个位置需要产生新的 Q、K、V。Q 表示当前位置查什么，K 用于与 Q 匹配，V 保存按匹配权重取回的内容。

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

原生的 K 视图按步长从 K 块 0 读到 K 块 1。OSCAR 用页表定位压缩记录，读取 128 B 压缩码和 16 B FP32 量化参数。K 和 V 各有自己的步长 scale 和零点 zero，读核按 `(code − zero) × scale` 重建数值。窗口标签用于核对环形槽里保存的页内位置。图中的 conv、SSM 是混合缓存规划器对内存区的命名。一个块号归 FULL 组使用时，OSCAR 可以在对应的 SSM 区间存放压缩历史。[记录写入与窗口标签](../csrc/kernels/store_aligned_int2.cpp#L147) · [从压缩码重建](../csrc/kernels/attention_aligned_unpack.h#L77)

<a id="workload-32k"></a>

## 32K 算例：六成请求各命中八成前缀

取 100 条等长请求，每条输入 32,768 token、输出 512 token。假设其中 60 条能从已缓存的连续前缀恢复约 80% 的输入。下表按**实际复用的 token 数**计算。233 条实测请求的长度和命中统计见后文。

| 请求分布 | 60 条深度命中请求，每条复用 / 新算 | 其余 40 条，每条复用 / 新算 | 全组复用 / 新算 token | 全组 token 命中率 |
|---|---:|---:|---:|---:|
| 其余请求全冷 | 26,214 / 6,554 | 0 / 32,768 | 1,572,840 / 1,703,960 | **48.00%** |
| 其余请求也有短前缀命中 | 26,214 / 6,554 | 1,639 / 31,129 | 1,638,400 / 1,638,400 | **50.00%** |

两种分布都有 60% 的请求深度命中。第一种分布有 60% 的请求命中至少一个 token，整组命中率约为 `60% × 80% = 48%`。要让整组严格达到 50%，其余 40 条平均还需复用约 5% 的输入。第二行给出一种整数解，全组都有命中。两行的分母都是 3,276,800 个输入 token。引擎滚动百分比的时间均值使用不同的统计口径。

### 命中省掉哪些计算？

设输入长为 `L`，实际复用前 `H` 个 token，剩余 `R = L − H` 个 query 行。两侧都跳过前 `H` 行的前向和 KV 写入。剩余每一行仍要访问整个已命中前缀，以及后缀中它能看到的位置。一个因果 FULL 层、一个 query head 的有效 Q–K 位置对数为：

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

<a id="deployment-choice"></a>

## 哪些请求更适合原生，哪些更可能受益于 OSCAR？

| 请求与负载条件 | 原生 v0.30 的适用点 | OSCAR 当前实现的适用点 |
|---|---|---|
| 冷首块，新 K/V 写入多，原生缓存有余量 | 原生用 BF16 scatter 写新行，避免逐行裁剪、量化和打包。如果主要开销在写入，优先原生。 | 符合条件的零历史批尾也用原生 FIA，随后仍须压缩写回。若后续有大量长请求需驻留，这次写入为后续步骤节省容量。 |
| 全冷 32K 请求继续 prefill，已有历史，剩余 query 较长 | 后续块的 query 会读取前一块的 BF16 页。分页 FIA 可直接使用符合布局条件的 K/V 视图。 | 同一请求有多组 query 访问同一历史 tile 时，C4/C16 可在簇内复用解包结果。长后缀给这种复用提供了机会，实际覆盖取决于本步分块及查询组排列。 |
| 已命中约 80%，只剩一段较短的后缀 | 原生按页读 BF16 历史。假设原生能保留相同前缀，较少的新 query 难以摊薄 OSCAR 的解包成本时，原生更合适。较细的可读边界还可能多复用部分 token。 | 命中部分直接复用压缩页，只编码新行。若同批有足够的同请求查询组，C4/C16 可共享一次历史 tile 重建；不满足成簇条件时，共享机会减少。 |
| 多条不同长文档或会话交错到达，原生 KV 池容量限制准入或导致前缀淘汰 | 原生也能共享相同前缀。如果请求主要重复一个模板，缓存只需保留一份共享页，BF16 池可能已够用。 | 多个独立前缀同时驻留时，压缩可多保留历史页，减少后续重算。233 条负载的 v0.30 引擎报告了约 157.49 万个 KV token 的 OSCAR 容量，原生约 64.52 万个。实际能驻留多少请求取决于同时活跃的不同页数。 |
| 长上下文的 q4 验证、q1 草稿或持续生成 | 每个短 query 直接使用 BF16 K/V，适合原生能容纳工作集且解包开销主导的情况。目标模型捕获的 decode 图还可用新版 FIA 参数更新。 | 若读取长历史的带宽或容量限制吞吐，压缩历史行可减少读入的数据。D256 下，32K 个原生 BF16 K/V 记录的大小为 32 MiB，OSCAR INT2 记录及量化参数为 4.5 MiB（每 FULL 层、每 KV head）。实际流量另含窗口、重复访问和重建后的 BF16 工作区。 |

以同时活跃的 30 条 32K 请求为例。18 条各命中 26,214 token，12 条全冷，各条后缀均不同。如果这 18 条共享同一个模板，按共享前缀只存一份计算，独立 KV 位置约有 `30 × 32,768 − 17 × 26,214 = 537,402` 个。如果这 18 条分别复用 18 份互不相同的文档，就需要约 `30 × 32,768 = 983,040` 个位置。两组的 token 命中率都约为 48%。这里按 prompt 的逻辑位置估算，实际准入还受页取整、输出预留及其他驻留页影响。

与现场两组 v0.30 容量对照，53.74 万个位置低于原生报告的 64.52 万，98.30 万则介于原生与 OSCAR 的容量之间。单模板且原生缓存够用时，应在相同命中长度和批形状下比较 attention 步时。多文档并发导致原生淘汰历史页或推迟准入时，OSCAR 更有机会提高整轮输出吞吐。

<a id="gsm8k-233-commits"></a>

### 哪些上游提交可能提高原生吞吐？OSCAR 用到了哪些改动？

vLLM v0.23.0、v0.30.0 的提交为 `0fc695fc`、`ced6857a`，vLLM-Ascend 对应 `5cb98caa`、`c09d3e20`。以下对照 910B4 上普通 D256、无可学习 sink 的 Qwen FULL 层。OSCAR perf 版 `79c5461e` 与当前候选基线 `a8b6485` 的 `csrc/` Git 树相同（`4b87dcd9`）。[参考版本](reference_manifest.md)

#### 1. 新生成的 K/V 怎样写入缓存？

**原生。** v0.23 和 v0.30 都在 attention 前写缓存。每个新 token 对应一个目标槽位 `slot = 块号 × 块长 + 块内偏移`。普通 decoder 取前 `num_actual_tokens` 行 K、V 和 slot。v0.23 调用 `_npu_reshape_and_cache`，v0.30 在 910B4 默认路径上将这三项输入整理为连续视图或张量，调用 `npu_scatter_pa_kv_cache(cache_mode="Norm")`，把 BF16 K/V 写入已有缓存的相应槽位。槽位 0 是有效位置，−1 表示跳过。更换算子后，每个有效槽位保存的 BF16 字节数相同。[原生写入顺序](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1319) · [有效行裁切](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1188) · [scatter 实现](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L165) · [Ascend #11713 · af672dd6](https://github.com/vllm-project/vllm-ascend/commit/af672dd6e83812ea7c32e048cf94b8089c690e56)

**OSCAR。** 有历史时，当前块读取压缩历史、旧窗口和本步 K/V，完成 attention，再调用 `store_aligned_int2_out` 写新行。这样，即使长块写满环形窗口，也能先读完本步所需的旧行。写核对已旋转的 K、V 分别裁剪、量化和打包，按 slot 找到物理页与页内位置。精确窗口另存未裁剪的旋转域 BF16 值和位置标签。符合条件的零历史尾段调用原生 FIA 计算，随后也由 OSCAR 写回。[先读后写](../oscar_ascend/integration/impl.py#L347) · [复用旋转结果](../oscar_ascend/integration/official_math.py#L55) · [写入压缩记录和窗口](../csrc/kernels/store_aligned_int2.cpp#L156)

**32K 算例。** 固定两侧都实际复用 26,214 行，只比较剩余 6,554 行。在一层、一个 D256 KV 头上，原生保存 `6,554 × 1,024 = 6,711,296 B` 的新 K/V。OSCAR 写入 `6,554 × 144 = 943,776 B` 的历史记录，每行含 K、V 各 64 B 压缩码及 16 B 量化参数，窗口另计。两侧都跳过命中行的写入。这里计算记录大小，写入耗时还取决于量化、访存及实际送入写核的行数。

#### 2. 启动时怎样把各层的页放进设备内存？

**原生。** v0.23 用 `size` 和 `shared_by` 指定缓冲区大小以及哪些层共享它。v0.30 的规划器给出层名列表、起始偏移和两个字节步长。第 `i` 层中第 `b` 个块的起点为 `base + offset + i × layer_stride + b × block_stride`。Ascend runner 在布局满足紧密排列等条件时，分配一块底层内存，再切出各层视图。同一个块号在同一时刻只归一个缓存组使用，因此不同组可以安全地复用规划器指定的重叠区间。[描述符与地址公式](../references/vllm-v0.30.0/vllm/v1/kv_cache_interface.py#L1361) · [Ascend 分配与切片](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5161) · [vLLM #51718 · 8bdc70ec](https://github.com/vllm-project/vllm/commit/8bdc70ec7b379279ec0152343239c2d50aced687)

**OSCAR。** 插件读取同一份描述符，要求 `block_stride = 每页字节数`、`layer_stride = 块数 × 每页字节数`。它分配一块按字节寻址的设备内存，用 `narrow` 切出各层区间，起点相同的层复用同一个视图。GDN 在指定区间建立原生状态视图，FULL 层在自己的区间定位 INT2 历史、BF16 窗口和标签。第 2 项是两侧共同采用的启动期改动。服务处理 6,554 行后缀时沿用已分配的缓存，第 1、3 项才进入逐步读写路径。[OSCAR 描述符校验与视图](../oscar_ascend/integration/cache_release.py#L43) · [GDN 与 FULL 视图分派](../oscar_ascend/runtime.py#L870)

#### 3. 已命中的历史页怎样进入 attention？

**原生。** 第 2 项确定某层占用哪个区间，第 3 项确定 FIA 怎样读取该区间里的 K 和 V。v0.23 的普通混合布局可将 K 块集中存放、V 块集中存放。v0.30 对符合条件的共用缓冲区用 `as_strided` 建立视图。例如物理顺序为 `K0, V0, K1, V1` 时，K 视图跨过 V0 访问 K1，V 视图按相同步长访问 V1。这个分支要求逻辑形状为五维、首维为 2，缓冲区元素数与形状匹配。带页表的 FIA V1 接收 K/V 视图、页号和真实长度，可直接寻址各块。无页表的冷首块用本步 K/V，#17925 在该分支保留连续输入要求。旧版输入本来连续时，`.contiguous()` 也不会复制数据。[构造页视图](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5891) · [按阶段选择页表与 K/V](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L831) · [FIA 连续性条件](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L209) · [Ascend #14340 · 5fa57c55](https://github.com/vllm-project/vllm-ascend/commit/5fa57c55bb37861d3da0274fbf7a28d15d745b87) · [#17925 · cfb01b1c](https://github.com/vllm-project/vllm-ascend/commit/cfb01b1c83924a470d6a135e92326c7eb54eb546)

**OSCAR。** 自定义核收到同一套逻辑页号。读取历史位置 `p` 时，先查该请求的 `block_table[p // 128]`，再把表项换算成物理页号和页内行。核按 KV 头读压缩记录，逐 tile 解包，以 FP32 的 `(code − zero) × scale` 重建 K/V，再转为 BF16 供矩阵乘使用。精确窗口直接读 BF16，本步 K/V 直接从输入取，三部分的 attention 结果用 FP32 合并。对那 6,554 个新 query，已复用的前缀仍是可见历史。原生分页 FIA 可以省去把跨步视图复制为连续张量的开销。OSCAR 直接读取压缩 tile，每行占用较少字节，每次访问仍须解包。同一请求的 query 满足成簇条件时可共享一次重建。[页号换算与压缩行读取](../csrc/kernels/attention_cv_official_decode.cpp#L285) · [历史解包](../csrc/kernels/attention_aligned_unpack.h#L77) · [簇内复用](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L548) · [三源计算与合并](../oscar_ascend/integration/impl.py#L298)

233 条请求的原生启动日志记录了 attention block 从 768 变为 512 token，KV 容量从 625,620 变为 645,162 token。判断第 3 项节省了多少复制，还需要实际的 K/V 步长和复制耗时。#14340 单独比较过非连续 **GDN 状态**的读写方式，那个对照衡量的是 GDN 的 gather/scatter。[上游测试条件](https://github.com/vllm-project/vllm-ascend/commit/5fa57c55bb37861d3da0274fbf7a28d15d745b87)

#### 4. decode 图怎样使用本步的长度和页表？

**原生。** v0.23 已经能捕获 FIA V1，按 token 数保存任务参数、句柄和事件，并在回放时更新。v0.30 把原先由 attention 后端逐层维护的更新逻辑放入 `UpdatableGraph`。捕获时，runner 登记每层的 `FIA V1.out`、工作区、输出、任务句柄及事件。回放同一形状的图时，请求和序列长度可以变化。`FIAParamProvider` 从该层本步元数据取出累计 query 长度、各请求 KV 长度和页表，更新流把参数绑定到已捕获任务，事件协调更新与执行。这样可以复用图并让 FIA 读到本步请求的数据。这项重构在目标 910B4 上的耗时变化尚无分项实测。[v0.23 任务更新](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/attention/attention_v1.py#L764) · [v0.30 任务注册](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L687) · [动态字段](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L487) · [更新流与事件](../references/vllm-ascend-v0.30.0/vllm_ascend/compilation/updatable_graph.py#L72) · [Ascend #16798 · 34bb51f9](https://github.com/vllm-project/vllm-ascend/commit/34bb51f93724c565362f5108f5226303e1b56cad)

**OSCAR。** 目标模型的均匀 q4 验证步可捕获自定义 attention 核。runner 把本步的 query 起点、序列长度、页表和 slot 写入同一组设备缓冲。OSCAR 按捕获的形状核对缓冲的地址、步长及数据类型。核回放时从这些地址读新值，无需向 FIA 重绑主机长度参数。32K 请求的后缀 prefill 在本次 `FULL_DECODE_ONLY` 配置下不走目标 decode 图，后续 q1 草稿由 `enforce_eager=true` 直接执行。[OSCAR 图元数据绑定](../oscar_ascend/integration/metadata.py#L184) · [自定义后端的更新入口](../oscar_ascend/integration/impl.py#L55) · [目标图与草稿配置](../configs/target.json#L59)

#### 其他相关提交

| 上游改动 | 原生 910B4 的执行条件及可能收益 | OSCAR v0.30 的执行路径 | 提交 |
|---|---|---|---|
| 保留可复用的末个本地前缀块 | 单实例未配置 KV 连接器时，混合模型可以保留已验证 prompt 的末个完整匹配块，减少下次匹配后需执行的 query 行。实际收益取决于共同前缀长度和页驻留。 | **两侧都采用。** OSCAR 按自身联合页边界保存精确窗口和可读状态，两侧从同一规则获得的命中 token 数可以不同。 | [Ascend #16449 · 7f6c984b](https://github.com/vllm-project/vllm-ascend/commit/7f6c984b1204a3e2f11bf018f881193a6d7203b7) |
| GDN 线性注意力预打包卷积权重 | 权重加载后准备卷积核所需排列，后续 GDN forward 可复用，省去每步重复整理权重。 | **两侧都采用。** GDN 调用原生实现。该提交处理静态模型权重，OSCAR 的 FULL 层仍须逐步打包新产生的 K/V。 | [Ascend #15590 · 3db3f931](https://github.com/vllm-project/vllm-ascend/commit/3db3f931e155da9b496febe8a42d9bd7d9f52849) |
| GDN 的 Q/K/V 布局复制 | 对 K、V 头维相等且为 16 的倍数等适用形状，prefill 可从按头排列的卷积输出直接取得 Q/K/V 视图。decode 分别整理各分量，单 token 可省去复制。具体分支取决于本步元数据。 | **两侧都采用。** OSCAR 的 FULL 替换点位于 GDN 之外，GDN 仍执行 v0.30 的前向。两边触发各分支的次数取决于批形状。 | [Ascend #18727 · 9a137234](https://github.com/vllm-project/vllm-ascend/commit/9a137234427cb23c20dce994e896ae1487d4c557) |
| 拆分同一步中的短 decode 与长 prefill | #11948 引入按阶段拆分 FIA，#14949 补充显式 batch-invariant 路径。普通 910B4 默认配置不满足 A5 硬件条件，摘要也未报告显式开启 batch-invariant。 | **OSCAR 使用自己的长短行分派。** 短行须在批首连续排列，每行最多 4 个 query，短段合计最多 128 个，后段须达到选核阈值。 | [Ascend #11948 · a7e05750](https://github.com/vllm-project/vllm-ascend/commit/a7e0575095585f7164d0df34a31b7014e339af03) · [#14949 · 923e372b](https://github.com/vllm-project/vllm-ascend/commit/923e372b9a40e70cc851a59e937b0c2aa38cd9ee) |

<a id="native-ideas-for-oscar"></a>

### 哪些原生做法值得移植到 OSCAR？

对前述 32K 深度命中请求，只有新行需要写回，读核仍会在后缀 prefill 和后续生成中多次访问长历史。可先查读核是否反复等待同一页表项，再根据写核实际收到的 padding 行数和连续槽位长度，决定写端的优先级。下表列出基于现有源码的改法，收益需按设备步时验证。

| 原生做法 | OSCAR 现状 | OSCAR 的不足 | 建议改法 | 适用场景与验证指标 |
|---|---|---|---|---|
| **第 3 项：按页号和步长读取历史** | C4、C16 和短 query 读核按子段读取 INT2 历史。每个子段调用 `Physical()` 取得并校验页表项，再计算页内偏移。[C4](../csrc/kernels/attention_cv_official_resident_cluster4.cpp#L677) · [C16](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L695) · [短 query](../csrc/kernels/attention_cv_official_decode.cpp#L286) | 同一个读任务内，多个子段可能落在同一个 128-token 逻辑块。每次调用仍会读取同一个 4 B 表项，并等待它返回后才搬运压缩数据。 | 在当前请求的读任务内保留上一次校验通过的逻辑块号和物理地址。块号相同时只算行偏移，换块时重新查表，任务结束即丢弃。 | 后缀 prefill 和生成步反复访问长历史时，对比每个历史 tile 的查表次数、等待时间和整步耗时。 |
| **第 3 项：直接消费跨步视图** | `workspace.projection()` 将 Q/K/V 视为三维张量。视图连续时直接返回，否则先复制到预分配的连续工作区，再进行中心化或旋转。[投影输入](../oscar_ascend/runtime.py#L255) · [旋转](../oscar_ascend/integration/official_math.py#L36) | 对下游算子本可直接读取的非连续视图，这次复制增加一次设备读写。连续输入已跳过复制。 | 对已验证可直接读取且无重叠的步长，让中心化或旋转算子接收原视图，结果仍写入现有连续 BF16 缓冲。其他步长沿用现有路径。 | 对实际触发复制的 prefill 或 decode，核对显式复制是否消失、后端是否新增格式转换，以及整步耗时。 |
| **第 1 项：只处理有效写入行**（两版原生均已裁切，#11713 更换写算子） | 零历史尾段在调用写核前已裁到有效行。通用路径按 K/V 张量的行数调用写核，可能把批尾补齐行一起传入。[尾段裁切](../oscar_ascend/integration/current_only_dispatch.py#L66) · [通用路径](../oscar_ascend/integration/impl.py#L196) | 写核在量化后才检查 slot。对传入的补齐行，它也读取 K、V，分别转为 FP32、排序限幅、量化和打包，随后因 slot 为 −1 跳过写回。这些行内操作消耗带宽和算力。[写核执行顺序](../csrc/kernels/store_aligned_int2.cpp#L137) | 能确定有效尾界时，在调用写核前裁掉批尾。图回放需要固定形状时，可在核内提前检查 slot，让补齐行跳过量化和打包，保留现有状态语义和有效行检查。 | 按写核实际收到的补齐行数分组，对比写核耗时和整步耗时，并检查无补齐时提前读 slot 的成本。 |
| **第 1 项：按目标槽位组织写入** | 写核计算各行的物理目标地址。K 和 V 量化均成功后，按“一个 token、一个 KV 头”写一条 144 B 历史记录，每次搬运后等待完成。窗口和标签另行更新。[记录与窗口写回](../csrc/kernels/store_aligned_int2.cpp#L156) | 即使同页内多条记录的目标地址连续，仍要逐条发起并等待搬运。片上暂存的行距为 160 B，直接把整段原样复制会把填充字节写入历史区。 | 在同一写任务内合并同页、目标连续且量化成功的记录，用支持行距的搬运或紧密打包排除填充。遇到断点就结束该段。保留窗口和标签的覆盖顺序。 | 长后缀或冷请求中，先统计连续写入段长度，再对比每个有效行的搬运次数、写核耗时和整步耗时。离散 q1 槽位可合并的机会较少。 |

**第 2 项决定缓存放在哪里，第 4 项决定回放时怎样取得本步参数。** OSCAR 在启动时已按第 2 项的描述符为各层建立缓存视图。第 4 项让原生 FIA 在图回放时取得最新的序列长度和页表。OSCAR 的 q4 验证核直接从固定的设备地址读取这些值，q1 草稿按 eager 执行。对每个新 query，两侧仍需计算 Q 与可见 K 的分数，做 softmax，再按权重汇总 V。采用这两项改动都不会减少这些运算。[缓存分配](../oscar_ascend/integration/cache_release.py#L43) · [OSCAR 图参数更新入口](../oscar_ascend/integration/impl.py#L55)

验证上述候选时，先固定输入、命中页、批形状和物理槽位，对比压缩记录、精确窗口、标签、错误状态和 attention 输出。再分别看带历史 prefill、q4 和 q1 的设备步时。最后用相同请求集的 PD 合部整轮输出吞吐判断净收益。普通服务日志能报告负载和吞吐，区分查页、复制和写核所占的时间需要设备 trace。


<a id="current-suffix-slots"></a>

#### 为什么零历史尾段要裁切？什么时候会出现负 slot？

这里的“尾段”指**批次末尾连续排列的请求**。对其中每个请求，本步开始前的历史 KV 长度都是 0。比如一个新请求的首个 prefill 块可以满足条件。32K 请求若已复用 26,214 个历史 token，剩下的 6,554 行也要读这段历史，会走带历史的 attention 路径。[尾段判定](../oscar_ascend/integration/current_only_plan.py#L21)

回归测试用 16 行输入缓冲举例，其中 14 行属于本步的真实 token。下表的行号从 0 开始，右端不含在切片内。[测试输入及预期输出](../tests/test_current_only_dispatch.py#L19)

| 本批行号 | 行的来源 | 执行方式 |
|---|---|---|
| `[0:4]` | 请求 A 续算 4 行，此前已有 96 行 KV | A 走带历史的 OSCAR 路径。 |
| `[4:14]` | 请求 B 首次计算 10 行，此前没有 KV | 从 Q、K、V 和 slot 中取这 10 行。FIA 计算 B 的注意力，随后 OSCAR 按这 10 个 slot 写回。 |
| `[14:16]` | 为批形状补齐的 2 行，slot 均为 `-1` | 检查补齐标记，将对应输出置零。 |

这里 `cut=4` 是 B 的起始行，`actual=14` 是全批真实行数。零历史 FIA 根据本段各请求的累计长度划分 Q/K/V，本例中累计长度的末值是 10。这个调用不接收 slot 参数。若传 `[4:16]`，长度检查会发现输入有 12 行，与声明的 10 行不符。`[4:14]` 同时排除了已交给另一条路径的 A 和末尾 padding，保留了两个请求的全部有效行。若全批都是零历史请求且没有 padding，这个切片就是整个批次。[分段与裁切](../oscar_ascend/integration/current_only_dispatch.py#L36) · [FIA 长度检查](../oscar_ascend/integration/current_attention.py#L148)

`slot_mapping[i]` 是第 i 行新 K/V 的物理写入槽号。**0 是合法槽号，约定值 −1 表示本行没有可写槽位。** 常见来源有三类。

- **批尾补齐。** runner 对齐批形状时，把真实 token 之后的槽号填成 −1。上例的分段代码在调用写核前就裁掉了最后两行。[原生补齐逻辑](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L3586) · [零历史尾段裁切](../oscar_ascend/integration/current_only_dispatch.py#L66)
- **后续 MTP 草稿。** 例如长 prompt 还在处理中间的 prefill 块，本步不应为它采样。OSCAR 根据原生的 `discard_request_mask`，只把该请求对应的后续草稿行标为 −1，本步正常 prefill 行照常写入。原生也会屏蔽草稿位置达到模型长度上限的行。[不采样请求的判定](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L1481) · [OSCAR 草稿行标记](../oscar_ascend/integration/draft_discard.py#L160) · [草稿位置上限](../references/vllm-ascend-v0.30.0/vllm_ascend/spec_decode/llm_base_proposer.py#L2136)
- **图捕获的合成输入。** OSCAR 在建立捕获元数据时把模拟行设为 −1，避免写入真实 KV。上面的零历史裁切用于真实执行。[捕获用 slot](../oscar_ascend/integration/backend.py#L116)

前缀缓存命中会让引擎跳过已缓存的 token，只为本步的新行准备写槽。上例若 B 的 10 个有效槽号中出现负值，或最后两个补齐槽中出现非负值，OSCAR 会在进入 FIA 前报错。通用写核对负 slot 跳过写回的行为已列在上表。[有效区与补齐区校验](../oscar_ascend/integration/current_only_dispatch.py#L86)

#### 什么情况下 padding 行会进入 OSCAR 写核？

主模型回放固定大小的 decode 图时，通用路径会把整块 K/V 传给写核。例如，5 个请求各验证 4 个 token，实际共 20 行。这个验证步若选中 24 行图，runner 就把批尾 4 行的 slot 填为 −1。这 4 行随有效行进入同一次写核调用。若有 6 个请求各验证 4 个 token，同一张图恰好用满 24 行。[图规格配置](../configs/target.json#L23) · [图大小选择](../references/vllm-v0.30.0/vllm/v1/cudagraph_dispatcher.py#L81) · [通用路径传入的行数](../oscar_ascend/integration/impl.py#L196)

在 20 行补到 24 行的例子中，每个 KV 头多处理了 4 行 K 和 4 行 V。写核读取这些值，分别转换、限幅、量化和打包，到写回时才检查 slot。末尾 4 行没有缓存槽位，生成的压缩记录全部丢弃。额外开销发生在这次调用内部。提前检查 slot 即使仍让写核接收 24 行，也可以省去补齐行的量化和打包。[量化与打包](../csrc/kernels/store_aligned_int2.cpp#L32) · [slot 检查与写回](../csrc/kernels/store_aligned_int2.cpp#L153)

<a id="gsm8k-233-codec"></a>

### 哪些 attention 成本最值得查？

1. **统计每次重建服务的 query 数。** C4/C16 在同请求、同 KV 头、同历史范围且查询组齐全时共享一个 256 位置的历史 tile。两个请求即便引用同一页，也会各自重建。应分别统计共享 tile 和独立 tile，以分辨相同命中率下的解包次数。[C16 成簇条件](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L472) · [q4/q1 流水](../csrc/kernels/attention_cv_official_decode.cpp#L753)
2. **统计写核实际处理的批尾补齐行。** 每次调用都记录写核收到的总行数及其中的批尾补齐行数。另计有效请求范围内被 MTP 显式屏蔽的草稿行。按补齐行数对比设备耗时，判断这些操作对整步耗时的影响。[写核](../csrc/kernels/store_aligned_int2.cpp#L137) · [MTP 草稿行标记](../oscar_ascend/integration/draft_discard.py#L160)
3. **区分三路合并和零历史分支。** 通用路径把历史、窗口和本步 K/V 的 partial、LSE 用 FP32 合并，再舍入、逆旋转。符合条件的批尾零历史后缀可直接用当前 K/V 调用 FIA。比较设备耗时时应保留这两类步各自的次数。[任务范围](../csrc/kernels/attention_official_tasks.cpp#L145) · [合并与写回](../oscar_ascend/integration/impl.py#L324) · [混批分派](../oscar_ascend/integration/mixed_decode_split.py#L31)

<a id="gsm8k-233-source-audit"></a>

## 233 条请求的实测对照

四次 AISBench 测试均成功完成 233 条请求，输入合计 8,530,103 token，单条 32,329–41,692 token，每条生成 512 token。四组均在 910B4 上采用 PD 合部、TP4、BF16、MTP3、前缀缓存和分块 prefill，每步预算为 16,384 token，客户端并发上限为 32。下表用 119,296 个输出 token 除以各自的 `Benchmark Duration`。两种服务升级前后的吞吐增幅相差 **22.29 个百分点**，OSCAR v0.30 比原生 v0.30 早 85.74 秒完成。

| 服务 | v0.23 整轮耗时（s） | v0.30 整轮耗时（s） | v0.23 → v0.30 输出吞吐（token/s） | 吞吐提升 |
|---|---:|---:|---:|---:|
| 原生 | 2,116.98 | 1,585.23 | 56.35 → 75.25 | **33.54%** |
| OSCAR | 1,668.28 | 1,499.49 | 71.51 → 79.56 | **11.26%** |

<a id="gsm8k-233-serving"></a>

### 实测前缀复用

这组引擎日志的滚动命中率时间均值为原生 **0.53% → 9.0%**、OSCAR **30.0% → 43.2%**。OSCAR 完成请求统计中，0.23 版的本地命中 token 占比为 39.4%（233 个完成请求中有 181 个纳入统计），0.30 版为 45.0%（最后记录的 223 个完成请求中有 164 个纳入统计）。两个子集中新算 token 分别占 60.6% 和 55.0%。整轮少算多少 token，需要同一批请求的累计命中数与查询数。[OSCAR 的统计分母](../oscar_ascend/integration/serving_stats.py#L310) · [引擎滚动窗口](../references/vllm-v0.30.0/vllm/v1/metrics/stats.py#L35)

### 这组日志能确定哪些贡献？

PD 合部把 prefill 和生成放在同一组设备上。原生的分页写入和 FIA 读页优化可以作用于带历史的混批步。OSCAR 在这些步执行自定义核。更高的命中率能减少新行的量化和写入，同一份压缩历史在后续验证和生成时仍需反复解包。这使原生分页优化覆盖的工作与 OSCAR 实际执行的工作不同，各项耗时还需设备数据定量。

原生在中、后段的生成吞吐从 48.9、48.6 升至 73.3、74.9 token/s。OSCAR 在 Running 24–28 区间内，每个驻留请求分摊的生成速率由 2.03 升至 2.23，在 28–33 区间由 3.31 升至 4.30。引擎按区间统计生成吞吐，Running 取末次调度快照，同一取值可对应不同数量的长、短 query。原生日志没有记录两次运行的 torch-npu 和 CANN 版本，也缺少每步形状及设备计时，无法从原生节省的 531.75 秒中分出各提交的贡献。

核对已有设备 trace 时，按相同的**新算 query 行数、历史长度、同批 decode 行数及 TP rank**配对四组运行。先比较各类步数、累计命中 token 和实际新算 token，确定前缀复用减少的工作量。再比较原生 scatter 和分页 FIA 的耗时，以及 OSCAR 每个有效写入行的 store 耗时、实际 writer 行数、共享与独立读取的历史 tile 数和 FP32 合并耗时。若原生在相同形状下缩短了设备步时，而 OSCAR 的历史 tile 重建或写入仍占用混批步，才有依据把相应差距归到这段 attention 路径。[历史 tile 计数](../tools/probe_history_reuse.py#L36) · [设备分项定义](../oscar_ascend/internal_breakdown_schema.py#L10)
