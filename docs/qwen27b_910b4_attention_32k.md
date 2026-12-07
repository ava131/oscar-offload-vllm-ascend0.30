# Qwen3.8-27B 在 910B4 上的 FULL attention：原生 vLLM 与 OSCAR

Qwen 的全注意力层（FULL attention）用每个新位置的 query 与可见位置的 K 计算分数，再按权重汇总 V。原生 v0.30 更新了分页 BF16 K/V 的写入和读取。OSCAR 使用同一版页分配接口，FULL 层继续把历史 K/V 压成 INT2 存储，计算时按需重建。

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

vLLM v0.23.0、v0.30.0 两个标签对应的提交为 `0fc695fc`、`ced6857a`，vLLM-Ascend 的对应提交为 `5cb98caa`、`c09d3e20`。下表按提交差异和 v0.30 最终调用点核对普通 D256、无可学习 sink 的 Qwen FULL attention。OSCAR 对照版本为 perf `79c5461e` 和回退点 `a8b6485`。两版的 `csrc/` Git 树均为 `4b87dcd9c55a9b4175dee76ff2983f6aeba7333d`。[参考版本](reference_manifest.md)

| 上游改动 | 原生 910B4 的执行条件及可能收益 | OSCAR v0.30 的执行路径 | 提交 |
|---|---|---|---|
| 替换分页 KV 写算子 | 普通 BF16 写入从 `_npu_reshape_and_cache` 改为 `npu_scatter_pa_kv_cache(cache_mode="Norm")`。新 prefill 行、decode 行和验证行均会产生 K/V，写入时间直接影响这些步。两版普通 decoder 在调用写算子前都已按 `num_actual_tokens` 裁切 K/V 和 slot。 | **FULL 写端独立。** `store_aligned_int2_out` 写压缩码、量化参数、精确窗口和位置标签。冷首块使用原生 FIA 时也要走此写端。 | [Ascend #11713 · af672dd6](https://github.com/vllm-project/vllm-ascend/commit/af672dd6e83812ea7c32e048cf94b8089c690e56) |
| 统一页分配描述符 | vLLM core 用层名、偏移、层步长和块步长描述底层存储。设备后端据此建立页视图。 | **继承描述符。** OSCAR 读取这些字段并分配空间，同时保留 INT2 历史区和 BF16 窗口区。 | [vLLM #51718 · 8bdc70ec](https://github.com/vllm-project/vllm/commit/8bdc70ec7b379279ec0152343239c2d50aced687) |
| 混合模型分页视图及 FIA 读取 | #14340 支持跨步 K/V 视图，#17925 在无页表的 FIA 分支恢复了 `.contiguous()`。有页表时，FIA 可直接读取跨步视图。构造 block-first 视图要求 K/V 共用存储，张量有五个维度且首维为 2，缓冲区元素数与形状匹配。旧版张量已连续时，`.contiguous()` 也不会复制数据。原生启动记录的 attention block 从 768 降至 512，KV token 容量从 625,620 升到 645,162。记录未给出各层实际 stride。 | **FULL 历史读取独立。** 原生按页组织 BF16 K/V。OSCAR 从压缩页解包历史，单独读精确窗口，保留 2,304-token 联合边界。两版原生的普通分页 FULL 仍调用 FIA V1。 | [Ascend #14340 · 5fa57c55](https://github.com/vllm-project/vllm-ascend/commit/5fa57c55bb37861d3da0274fbf7a28d15d745b87) · [#17925 · cfb01b1c](https://github.com/vllm-project/vllm-ascend/commit/cfb01b1c83924a470d6a135e92326c7eb54eb546) |
| 更新 decode 图中的 FIA 参数 | v0.23 已支持 `FIA V1.out` 捕获。v0.30 由 `FIAParamProvider` 和 `UpdatableGraph` 更新长度、页表等参数。影响范围是实际回放的目标模型 decode 图，草稿配置为 eager。 | **继承 runner 的图调度。** OSCAR 的 q4 验证和后续 q1 使用自定义 CV 核与固定地址元数据，绕过原生 FULL FIA 的任务更新。 | [Ascend #16798 · 34bb51f9](https://github.com/vllm-project/vllm-ascend/commit/34bb51f93724c565362f5108f5226303e1b56cad) |
| 保留可复用的末个本地前缀块 | 单实例未配置 KV 连接器时，混合模型可以保留已验证 prompt 的末个完整匹配块，减少下次匹配后需执行的 query 行。实际收益取决于共同前缀长度和页驻留。 | **两侧都采用。** OSCAR 按自身联合页边界保存精确窗口和可读状态，两侧从同一规则获得的命中 token 数可以不同。 | [Ascend #16449 · 7f6c984b](https://github.com/vllm-project/vllm-ascend/commit/7f6c984b1204a3e2f11bf018f881193a6d7203b7) |
| GDN 线性注意力预打包卷积权重 | 权重加载后准备卷积核所需排列，后续 GDN forward 可复用，省去每步重复整理权重。 | **两侧都采用。** GDN 调用原生实现。该提交处理静态模型权重，OSCAR 的 FULL 层仍须逐步打包新产生的 K/V。 | [Ascend #15590 · 3db3f931](https://github.com/vllm-project/vllm-ascend/commit/3db3f931e155da9b496febe8a42d9bd7d9f52849) |
| GDN 的 Q/K/V 布局复制 | 对 K、V 头维相等且为 16 的倍数等适用形状，prefill 可从按头排列的卷积输出直接取得 Q/K/V 视图。decode 分别整理各分量，单 token 可省去复制。具体分支取决于本步元数据。 | **两侧都采用。** OSCAR 的 FULL 替换点位于 GDN 之外，GDN 仍执行 v0.30 的前向。两边触发各分支的次数取决于批形状。 | [Ascend #18727 · 9a137234](https://github.com/vllm-project/vllm-ascend/commit/9a137234427cb23c20dce994e896ae1487d4c557) |
| 拆分同一步中的短 decode 与长 prefill | #11948 引入按阶段拆分 FIA，#14949 补充显式 batch-invariant 路径。普通 910B4 默认配置不满足 A5 硬件条件，摘要也未报告显式开启 batch-invariant。 | **OSCAR 使用自己的长短行分派。** 短行须在批首连续排列，每行最多 4 个 query，短段合计最多 128 个，后段须达到选核阈值。 | [Ascend #11948 · a7e05750](https://github.com/vllm-project/vllm-ascend/commit/a7e0575095585f7164d0df34a31b7014e339af03) · [#14949 · 923e372b](https://github.com/vllm-project/vllm-ascend/commit/923e372b9a40e70cc851a59e937b0c2aa38cd9ee) |

正式版本的实现位置见[原生 writer 与 FIA](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L144)、[原生 block-first 页视图](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5891)、[原生图参数注册](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L687)、[OSCAR 的页和状态视图](../oscar_ascend/integration/cache_release.py#L86)及 [OSCAR 混批分派](../oscar_ascend/integration/mixed_decode_split.py#L31)。

<a id="gsm8k-233-codec"></a>

### 哪些 attention 成本最值得查？

1. **历史 K/V 的解包、反量化与 BF16 工作区写入。** 部分命中的第一步、冷请求的后续 chunk、q4 验证和 q1 草稿都会访问历史。OSCAR 按 256 个 KV 位置组织 tile，通过移位和掩码取出 INT2 码，按 FP32 `(code − zero) × scale` 重建 K/V，再转为 BF16 供 Cube 做 QK/PV。C4/C16 只在同请求、同 KV head、同历史范围且查询组齐全时共享本次重建。其他请求即使引用同一压缩页，也会各自重建。原生分页 FIA 直接读取 BF16 页。这一差异同时覆盖带历史的长短 query。[读侧解包](../csrc/kernels/attention_aligned_unpack.h#L77) · [C16 成簇条件](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L472) · [重建与发布](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L548) · [q4/q1 流水](../csrc/kernels/attention_cv_official_decode.cpp#L753)
2. **新行的裁剪、量化、打包和窗口写入。** OSCAR 复用已旋转 K/V，对 K 和 V 分别排序裁剪、求 scale/zero、量化到 0–3 并打包。D256 下，每个 token、每个 KV head 的历史记录由 K 码 64 B、V 码 64 B 和四个 FP32 参数 16 B 组成，共 144 B。原生 BF16 K/V 为 1,024 B。OSCAR 另为符合条件的 sink/recent 行写入精确 BF16 K/V 与位置标签。通用写核先量化再跳过负 slot，padding 成本取决于实际送入 writer 的无效行数。零历史后缀已裁切实际行。两版 OSCAR 都采取上述写法。[已旋转 K/V 的复用](../oscar_ascend/integration/official_math.py#L55) · [量化和落页顺序](../csrc/kernels/store_aligned_int2.cpp#L137) · [零历史后缀](../oscar_ascend/integration/current_only_dispatch.py#L125)
3. **历史、精确窗口与当前 K/V 的合并。** OSCAR 的一般路径分别准备三种来源的任务，在 FP32 中合并 partial 和 LSE，最后舍入、逆旋转并写回。合格的批尾零历史后缀能直接调用原生 FIA，无需读压缩历史。混批中的查询长度和排列决定 C4/C16 能共享多少次解包，也决定各来源实际执行多少任务。[任务范围](../csrc/kernels/attention_official_tasks.cpp#L145) · [合并、逆旋转和写回](../oscar_ascend/integration/impl.py#L324)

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
