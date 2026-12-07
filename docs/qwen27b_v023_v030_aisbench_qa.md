# Qwen3.8-27B 在 Ascend 910B4 上从 v0.23 到 v0.30 的性能问答

**两组负载给出了方向相反的升级结果。** 用户提供的 233 条 GSM8K 请求中，原生升级节省 531.75 秒，OSCAR 节省 168.79 秒。下节按实际执行路径分析两者的差异。在此前的 `32k_228/gsm8k.jsonl` 上，八份现场日志的摘要显示，**OSCAR 节省的整轮时间约为原生的 5.77 倍**。

在这 228 个请求上，原生从 1,833.06 秒降到 1,789.47 秒，节省 **43.59 秒（2.38%，1.024×）**。OSCAR 从 1,775.06 秒降到 1,523.67 秒，节省 **251.39 秒（14.16%，1.165×）**。同为 v0.30，OSCAR 比原生早 265.80 秒完成。原生平均首 token 到达时间缩短 **11.433 秒**，首 token 后的平均时间反而增加 **5.933 秒**。OSCAR 平均请求耗时缩短 **35.379 秒**，其中 **31.730 秒**来自首 token 后。两者的滚动前缀命中率均上升；缺少每请求实际复用量及同形状执行计时，无法判定缓存、调度或算子各贡献了多少秒。

<a id="gsm8k-233-source-audit"></a>

## 233 条 GSM8K 请求：原生升级收益大在哪里？OSCAR 保留了哪些旧路径？

四组客户端表均报告并发峰值 32、233 条成功、0 条失败，输入合计 8,530,103 token（每条 32,329–41,692，平均 36,609.88），输出合计 119,296 token（每条 512）。下表取各次运行的 `Benchmark Duration` 和请求均值。服务端数字来自用户提供的八份日志提取摘要：引擎周期统计位于 bench 文件，启动配置位于 vllm 文件。相同的输入分布支持工作负载可比，摘要未给出请求顺序、预热、初始缓存状态或发送速率。O30 的客户端表在 08:23 输出，当天方案 C 的四卡资格验证在 09:03，下面的源码以方案 C 前的 checkpoint 为准。

| 客户端指标 | 原生 0.23 | 原生 0.30 | OSCAR 0.23 | OSCAR 0.30 |
|---|---:|---:|---:|---:|
| 整轮墙钟（s） | 2,116.985 | 1,585.231 | 1,668.279 | 1,499.488 |
| 平均 E2EL（s/请求） | 281.916 | 211.525 | 226.351 | 202.880 |
| 平均 TTFT（s/请求） | 168.505 | 119.003 | 50.126 | 47.884 |
| 首 token 后耗时，E2EL − TTFT（s/请求） | 113.410 | 92.522 | 176.225 | 154.996 |
| 平均 TPOT（ms） | 221.9 | 181.1 | 344.9 | 303.3 |
| 整轮输出吞吐（token/s） | 56.3519 | 75.2546 | 71.5084 | 79.5578 |

**用户确认这四组在 910B4 上采用 PD 合部。** 长 prompt 的 prefill chunk 和其他请求的 decode 可以共享一个调度步、同一组 TP 卡及 KV 池。一个长 chunk 读历史或写 KV 的时间发生变化，既可能改变别人的 token 间隔，也可能让下一条请求更早获准执行。因此以固定工作量的整轮输出吞吐比较升级：原生从 56.35 到 75.25 token/s（**+33.54%**），OSCAR 从 71.51 到 79.56（**+11.26%**）。同为 v0.30，OSCAR 仍领先 85.74 秒。TTFT 和 TPOT 描述客户端体验；将请求按首 token 前后相减，无法分离设备上的 prefill、decode 或量化耗时。

<a id="gsm8k-233-serving"></a>

### 为什么同样升级到 0.30，OSCAR 的提速比例更小？

| 233 条请求的引擎采样或启动值 | 原生 0.23 | 原生 0.30 | OSCAR 0.23 | OSCAR 0.30 |
|---|---:|---:|---:|---:|
| KV 容量（token） | 625,620 | 645,162 | 1,615,538 | 1,574,896 |
| Running 时间均值 / 峰值 | 13.67 / 19 | 14.58 / 21 | 26.33 / 32 | 26.35 / 32 |
| Waiting 时间均值 | 16.78 | 15.65 | 4.76 | 4.37 |
| Waiting > 0 时的平均 Running | 13.75 | 14.76 | 25.71 | 26.16 |
| 滚动前缀命中率的时间加权均值 | 0.53% | 9.0% | 30.0% | 43.2% |
| 早 / 中 / 后三段生成吞吐（token/s，按各组采样条数三等分） | 74.4 / 48.9 / 48.6 | 75.5 / 73.3 / 74.9 | 61.6 / 74.3 / 78.3 | 95.5 / 64.5 / 91.0 |
| Engine 000 样本数 / 首末样本跨度（s） | 208 / 2,071 | 160 / 1,590 | 167 / 1,660 | 142 / 1,410 |

**1. 两种服务升级前的 KV 容量和运行批量不同。** O23 的 KV token 容量约为 N23 的 2.58 倍。它当时平均已有 26.33 个请求驻留，峰值触及客户端并发 32。升级后原生容量增加 3.12%，在有积压时平均多驻留 1.01 个请求；OSCAR 容量下降 2.52%，全程平均 Running 仅增加 0.02。原生更有机会把容量与前缀共享的改善转化为额外驻留。两版 OSCAR 平均仍有 4–5 个请求等待，峰值不足以证明设备饱和。队列长度还受引擎完成工作速度影响，无法单独给出吞吐提升的原因。O30 引擎采样跨度比客户端墙钟短约 89 秒，整轮吞吐统一采用客户端记录。[引擎吞吐与队列快照的取数](../references/vllm-v0.30.0/vllm/v1/metrics/loggers.py#L242)

**2. 值得追查的是原生为何能维持中后段吞吐，以及混合 prefill/decode 的工作量是否改变。** 原生两版早段都约 75 token/s；到中段，旧版跌到 48.9，新版仍有 73.3，此时平均 Running 仅从 13.5 变到 14.8，KV 占用同在 95% 左右。原生在 Running 12–16 桶的生成吞吐除以平均 Running 也从 3.88 升到 4.95（+27.6%）。OSCAR 在 24–28 桶从 2.03 升到 2.23（+9.9%），在 28–33 桶从 3.31 升到 4.30（+29.9%）。高驻留时 OSCAR 也能取得接近三成的提升。每个点把区间生成吞吐和该区间末次调度快照放在一起，桶内可混有长 prefill 和短 decode。更少的待算 prompt、更少的 prefill 干扰或更快的分页 attention 都能使生成吞吐上升。MTP 接受率四组约 45%，对「接受了更多草稿 token」的解释支持较弱。[吞吐和 Running 的打印口径](../references/vllm-v0.30.0/vllm/v1/metrics/loggers.py#L268)

**3. OSCAR 已经获得前缀复用改善，但命中后仍有工作。** 原生的滚动命中率时间均值升了 8.47 个百分点，OSCAR 升了 13.2 个百分点。OSCAR 自身的完成请求统计也支持复用增加。O23 最后记录 233 个完成请求，其中 181 个纳入缓存统计，79 个有复用，本地命中 token 占这 181 个请求输入的 39.4%。O30 最后一条记录覆盖 223 个完成请求，其中 164 个纳入、76 个有复用，本地 token 占 45.0%。这两个子集的 fresh token 占比分别为 60.6% 和 55.0%，external 均为 0.0%。两份摘要均报 `full-hit=0`，其定义为首次执行时剩余 prompt 为零；命中 checkpoint 后仍有尾部的请求另计。未纳入统计的请求缺少逐条原因。[OSCAR 纳入条件、token 分母与 full-hit 定义](../oscar_ascend/integration/serving_stats.py#L278)

例如，一条 36,864-token 请求若命中 18,432 token（8 个 OSCAR 联合页），仍有 18,432 个新 token。按每步共享的 16,384-token 预算，至少还需两个 prefill 步。命中部分可以沿用页里的压缩码，省去前缀投影、量化和打包。后续每个新 query 在 FULL 层仍要关注可见历史，访问压缩历史的 tile 仍要解包、反量化。这个算例说明，在 PD 合部里，即使命中率提高，历史读端的工作也可随同批请求一起占用设备。

**命中率和软件栈的可比范围。** v0.30 引擎每次打印时报告最近请求窗口的命中 token 数除以查询 token 数，窗口默认按约 1,000 次请求观察成组维护。v0.23 参考实现在查找后记账，v0.30 在准入成功后记账。第一个采样点 N23 为 19.8%、O30 为 32.7%，都无法还原基准开始时的缓存状态。滚动比率的时间均值也不能乘以 8,530,103 推算节省的 token。OSCAR 两版的 CANN 为 9.1.0 / 9.2.1，torch-npu 为 2.10.0.post4 / post7；原生两次对应的包版本未给出。各自命中本机构建缓存只能说明该次构建可复用。仅凭这些记录无法隔离运行库、构建产物以及批形状的影响。[v0.23 计数位置](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L228) · [v0.30 准入记账](../references/vllm-v0.30.0/vllm/v1/core/sched/scheduler.py#L1202) · [滚动窗口实现](../references/vllm-v0.30.0/vllm/v1/metrics/stats.py#L35)

### 哪一条 OSCAR 专有执行路径最值得查？

原生以 vLLM `0fc695fc` 和 Ascend v0.23.0 `5cb98caa` 为旧参考，GDN 另含项目采用的 PR12607。新参考是 v0.30.0 发布标签 `ced6857a` 和 `c09d3e20`。OSCAR 对照是 perf `79c5461e` 与回退目标 `a8b6485`。两个 OSCAR 版本的 **整个 `csrc/` 目录 Git tree 都是 `4b87dcd9c55a9b4175dee76ff2983f6aeba7333d`**，FULL 分派、混合分批和数值合并的核心 Python 源码也一致。release 的适配实际改了页分配描述符、状态视图和 proposer 接口。相同源码仍可能因编译器、运行库或批形状而有不同耗时。[移植参考](reference_manifest.md) · [release 页与状态适配](../oscar_ascend/integration/cache_release.py)

| 请求阶段 | 原生 0.23 → 0.30 | 回退后的 OSCAR 0.30 与性能含义 |
|---|---|---|
| 有命中的首次 prefill，以及冷请求的后续 chunk | 普通因果 Qwen FULL 在两版都调用 FIA V1，传页表和实际 Q/KV 长度。v0.23 的设备封装在调用前对 K/V 一律做 `.contiguous()`，v0.30 仅在没有页表时做。release 能在符合条件的 backing 上直接读取按 block 交错的 K/V 视图，也保留处理带 padding 的布局。旧张量如果已经连续，原调用本来就不会复制。 | 读 INT2 历史、BF16 精确窗口和本步 K/V 的是自定义 Cube/Vector 核。这条路径继续执行任务准备、旋转、三源 FP32 partial/LSE 合并、逆旋转和写回。C16 pipeline、C4 resident 等仍走 perf 实现。它不会因安装新版原生分页 FIA 自动获得相同的读取或内核优化。这是长输入优先比较的路径。 |
| 每个有新 token 的 FULL 层写 KV | 普通 A2 写入由 `_npu_reshape_and_cache` 换成 `npu_scatter_pa_kv_cache(cache_mode="Norm")`。显式 HND/LBHNC 布局还有对应的 NHSD 分支。写端和读端的布局需配套。 | OSCAR 的 `store_aligned_int2_out` 同时写压缩码、量化 metadata、BF16 精确窗口及位置标签，页内每 token/head 为 144 B。直接替换为原生 BF16 scatter 会丢失这套状态。可比较实际写入字节、调用次数和写入时间；接口变化本身没有给出时间差。 |
| 冷请求的首个 chunk | 无历史时可直接用当前 K/V 做 TND FIA。该模型常规 FULL 的 eager 路径在两版均使用 V1，普通分支不要求返回完整 LSE。 | 仅批尾连续、经元数据证明零历史的请求可走 `native_current_partial`。这个后缀也用原生 V1，但显式要求每个 token/head 的完整 LSE，并执行旋转、逆旋转、校验和 INT2 写回。32K–40K 请求在 16,384 token 预算下会有多个 chunk，不能把整条请求都计入这个后缀。 |
| prefill 与短步混排 | v0.30 新增按阶段拆 FIA 的分支，进入条件为支持该优化的硬件（A5），或显式 batch-invariant 模式，并且同批包含两类行。默认 910B4 不能据此推断本次收益。 | OSCAR 延续自己的分段条件，例如短行在前、每行最多 4 个 query token、短段合计最多 128 个，长段也须达到阈值。满足时分别执行两段 forward；长段按本步最大 query 长度和形状选核，达到 8,192 时可选 C16。分段次数及实际 C4/C16 工作量才与这项成本对应。 |

原生读写的版本差异可直接对照 [v0.23 设备封装](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/device/device_op.py#L49)、[v0.30 设备封装](../references/vllm-ascend-v0.30.0/vllm_ascend/device/device_op.py#L144)、[release 的 block-first 视图与布局条件](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L5894) 和 [release 的分页读取与混批条件](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L832)。OSCAR 调用点见 [带历史的 FULL 分派与合并](../oscar_ascend/integration/impl.py#L103)、[零历史后缀](../oscar_ascend/integration/current_only_dispatch.py#L96)、[窗口及 INT2 写回](../oscar_ascend/integration/official_math.py#L55)、[混批准入](../oscar_ascend/integration/mixed_decode_split.py#L31) 和 [按形状选核](../oscar_ascend/ops/cv_dispatch.py#L226)。

**decode 与图回放也有实现差异。** 原生 0.23 已能捕获 `FIA V1.out`，0.30 改成用 `FIAParamProvider` 为捕获的任务提供实际长度和页表，由 `UpdatableGraph` 更新。OSCAR q4 验证和 later-draft q1 使用自己的 CV 核及固定地址元数据，依赖原生 runner 在 replay 前更新缓冲。两版原生都已有 learnable-sink 专用 V2 路径，普通 Qwen FULL 的精确 K/V sink token 与这种可学习权重不同。评估图更新的贡献需要相同实际行数和历史长度的回放计时。[原生 v0.23 图调用](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/attention/attention_v1.py#L958) · [v0.30 注册](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L687) · [图任务更新](../references/vllm-ascend-v0.30.0/vllm_ascend/compilation/updatable_graph.py#L147) · [OSCAR 的地址绑定](../oscar_ascend/integration/metadata.py#L198)

**页边界还会改变交给 FULL 层的批形状。** 233 条的原生启动记录报告 attention block 从 768 变成 512 token，Mamba 页 padding 从 3.76% 增至 23.67%。两版 OSCAR 均打印 `joint=2304, gdn=768`，O30 的 128 是内核 KV 块，2,304 是联合边界。O30 的 attention block 和 padding 百分比没有独立日志。OSCAR 在可达时先把本次 prefill 裁到联合 checkpoint，再交给 release splitter 作最终裁剪。同样的 16,384-token 预算和命中率可能生成不同长短的尾块，改变 C4/C16 选核、同批 decode 工作量及解包复用程度。具体批次分布需要逐步记录。[OSCAR 对齐入口](../oscar_ascend/integration/cache_release.py#L9) · [联合边界裁剪](../oscar_ascend/integration/prefix_checkpoint.py#L142) · [交回原生 splitter](../oscar_ascend/plugin.py#L342)

**GDN 的状态视图也有区别。** 0.23 的原生 GDN 将 conv 和 SSM 各自放在连续区域。0.30 的 runner 在 hybrid 且该层未与其他层共用同一 raw tensor 时，可创建按物理页跨步的状态视图。OSCAR 在 GDN reshape 调用期间显式选择连续布局，以便同一池中保留 INT2 和精确窗口。两端都能执行 0.30 GDN 的按行状态读写，实际 stride 可以不同。发生块的写时复制时，OSCAR 还要复制精确窗口和位置标签。现有客户端日志不能确定这两个差异的成本。[原生状态布局条件](../references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py#L6065) · [OSCAR reshape 与物理复制](../oscar_ascend/integration/cache_release.py#L108) · [按实际 stride 读取状态](../references/vllm-ascend-v0.30.0/vllm_ascend/ops/triton/mamba/state_index.py#L124)

<a id="gsm8k-233-codec"></a>

### OSCAR 的量化、打包、解包和反量化会限制合部吞吐吗？

**会产生原生 BF16 路径没有的工作，影响取决于每步有多少新行要写，以及多少历史 tile 被重复访问。** 两版 OSCAR 的编解码核源码相同。即使共有的模型算子一起提速，只要编解码仍占用混批步的关键路径，OSCAR 整轮就可能获得较小的相对收益。这是可以从代码提出并检验的解释，耗时占比仍需当前负载的设备记录。

| 哪些行触发 | OSCAR 的实际执行 | 对 PD 合部的含义 |
|---|---|---|
| 冷首块、新的后续 chunk、decode/MTP 本步的新 K/V | 当前 K 按头中心化，Q/K/V 在 BF16 旋转域计算。写端复用已经旋转的 K/V。每个 token、每个 KV head 的 K 与 V 各自做幅值排序与裁剪、求 min/max、计算 scale/zero、映射到 0–3，并打包。有效 slot 写码和 FP32 metadata；需要保留的 sink/recent 行额外写入旋转域 BF16 K/V 和位置标签。 | 新算行多时，原生直接写 BF16 KV；OSCAR 多做逐行量化，换取更小的历史记录。D256 下，K、V 各 64 B 码加 16 B metadata 共 144 B，原生一对 BF16 K/V 为 1,024 B。7.11 倍只比较单条历史记录，精确窗口、GDN、工作区及实际 HBM 流量另计。 |
| 传给写核的 padding 行 | `store_aligned_int2` 对一个 tile 的 K、V 做完量化及打包，才检查各行的 `slot < 0` 并跳过落页。原生 0.30 的普通 decoder `reshape_and_cache` 在调用写算子前按 `num_actual_tokens` 裁切 K/V 与 slot。 | 若 OSCAR 通用路径实际传入的 padded 行较多，可能花费向量时间却没有有效写入。OSCAR 零历史后缀也会裁切实际行。需统计**传给 writer 的行数**和有效 slot 数；仅看图捕获尺寸、配置 batch 或 Running 都无法判断这个成本。 |
| 部分命中后的第一步、长 prompt 续算、后续 q4/q1 | 复用已命中页的压缩码。历史路径按 256 个 KV 位置的 tile 组织，取码后移位、掩码，按 FP32 `(code − zero) × scale` 重建 K/V，再舍入为 BF16 操作数，经工作区交给 Cube 做 QK/PV。精确窗口和本步 K/V 直接使用旋转域 BF16。 | 缓存命中省去前缀的重复编码和前向，之后的 query 再次访问同一压缩前缀仍需解包。没有整段 BF16 历史常驻副本，因而同一物理压缩页可跨请求共享，解包后的 tile 仅在当前任务或簇内复用。 |
| 多个 query 组同时读历史 | 满足请求、KV head、split 与历史范围条件时，C16/C4 可让同一簇内的多个 query 组共享一次历史 tile 重建；q4/q1 的同一任务也让多行共用本次 tile。下一步或下一簇再次访问同一段需要重新读取并重建。 | 长连续 query 有机会摊薄解包与发布成本。更多短尾、零散 query 或跨请求访问同一页，可以在命中率上升的同时使每个有效 query 分担更多读侧工作。各类步出现了多少次仍未知。 |

源码入口见[旋转与复用已旋转 K/V](../oscar_ascend/integration/official_math.py#L36)、[裁剪及量化](../csrc/kernels/store_aligned_int2.cpp#L32)、[码打包](../csrc/kernels/striped_store_pack.h#L64)、[量化与 slot 检查的次序](../csrc/kernels/store_aligned_int2.cpp#L137)、[解包与反量化](../csrc/kernels/attention_aligned_unpack.h#L77)、[C16 簇内历史复用](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L1150)、[C4 簇内历史复用](../csrc/kernels/attention_cv_official_resident_cluster4.cpp#L1133)及 [q4/q1 的历史流水](../csrc/kernels/attention_cv_official_decode.cpp#L753)。

写侧 padding 的对照范围可从两个调用点复核。[原生 decoder 写入前裁切](../references/vllm-ascend-v0.30.0/vllm_ascend/attention/attention_v1.py#L1188) · [OSCAR 零历史后缀写入](../oscar_ascend/integration/current_only_dispatch.py#L125)

**旧 910B4 计时给出了量级参照。** 一次关闭 APC 的 32K、BS4 合成负载中，同一个 rank 的暖 prefill 采样窗口记录了 19 次完整 INT2 store，共 27.614 ms；历史/窗口 attention 核共 1,199.604 ms，里面还含 QK/PV、softmax 及数据交接。另一次较早实现的单请求 32K C16 诊断中，四个 rank 各选一个代表 AIV，其 K+V 解包/重建各为 5.413–5.424 ms（约 7%），softmax 为 23.419–23.789 ms（约 30%）。诊断插桩引入约 11% 扰动。这支持将解包与其后的 BF16 发布、softmax、Cube/Vector 交接分别看待。233 条合部负载的命中、并发、核版本和形状都与这些历史窗口不同，不能用 7% 乘这次墙钟。[BS4 设备窗口](../reports/timer_analysis_20261019/user_timer_summary.txt#L96) · [C16 诊断口径与分项](c16_breakdown_analysis_20261020.md)

### FFN 有没有漏掉升级？

**主模型 dense FFN 已使用 v0.30 代码。** Qwen3.8-27B 走 Qwen3.5 dense 家族实现。OSCAR 的替换点是 `self.attn(q, k, v)` 的 FULL backend。前面的 QKV 投影、适用时的 Q/K norm 与 RoPE 融合，以及后面的门控、O 投影和 FFN 都在这个边界之外。0.23 和 0.30 的默认 MLP 都是合并的 gate/up 投影 → SwiGLU → down 投影。0.30 decoder 可直接接收 attention 的返回值，省去旧 wrapper 某些输出复制；OSCAR 也使用这个 wrapper。源码没有显示 OSCAR 主模型保留独立的 0.23 FFN。[0.23 Qwen decoder](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/worker/patch_qwen3_5.py#L104) · [0.30 QKV、FULL 与 O 投影的边界](../references/vllm-ascend-v0.30.0/vllm_ascend/patch/worker/patch_qwen3_5.py#L53) · [OSCAR 的后端选择](../oscar_ascend/plugin.py#L87)

**0.30 新增的 dense FlashComm 序列并行有明确开关。** 开启时，MLP 在 TP 权重上执行 all-gather → gate/up → 激活 → down → reduce-scatter。它要求受支持模型、TP>1、PP=1，且显式打开 `enable_flashcomm1` 或 `VLLM_ASCEND_ENABLE_FLASHCOMM1`。项目默认配置未开启，客户端表也没有给出现场环境变量。两端主模型使用相同选择逻辑。真正不同的是 OSCAR 的 **later MTP**：满足条件时，它裁掉 padding 行、以实际行数调用原生 predictor，并对这个调用设置 `skip_compiled=True`；该裁剪要求普通 TP。因此 FFN *输入行数和执行方式* 可能不同，其权重和 MLP 实现仍来自原生。这一差异适合解释特定草稿步，不能直接外推给主模型长 prefill。[dense SP 条件](../references/vllm-ascend-v0.30.0/vllm_ascend/utils.py#L1008) · [release FFN 两条路径](../references/vllm-ascend-v0.30.0/vllm_ascend/patch/worker/patch_qwen3_5.py#L106) · [OSCAR MTP 准入与 predictor 调用](../oscar_ascend/integration/compact_later_mtp.py#L62)

FFN 的计算可直接对照 [v0.23 的 gate/up、激活与 down](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/model_executor/models/qwen2_moe.py#L90) 和 [v0.30 对应的 dense MLP](../references/vllm-v0.30.0/vllm/model_executor/models/qwen2_moe.py#L88)。在这两份对照源码及默认 BF16 配置中，也未找到一个由原生独占、跨越 `self.attn` 到 dense FFN 的融合图案。[v0.30 Ascend 图融合 pass 注册](../references/vllm-ascend-v0.30.0/vllm_ascend/compilation/graph_fusion_pass_manager.py#L51)

### 怎样判断哪一处贡献最大

已有的服务日志或设备 trace 可用三个问题区分原因。匹配条件是**本步实际新算 prompt token、历史长度、实际与 padded query 行数、同批 decode 行数和相同 TP rank**。冷首块、带历史的混批和纯 decode 分开。各桶先比较 v0.23 → v0.30，再比较原生与 OSCAR 的变化。

1. **每轮执行的工作变了吗？** 按桶统计步数、新算 prompt token、生成 token 及 C4/C16/q4/q1 调用量。若相同形状的步时接近，而步数或形状占比明显变化，首先考虑复用、准入与混排带来的工作量变化。
2. **新 K/V 写入限制了混批步吗？** 原生核对 scatter，OSCAR 核对每个有效写入行的 store 耗时及输入行/有效行比。若有设备内部分项，再看 `quantize`、`pack`、窗口和 tag 写入。较多有效行与较多无效 slot 对应不同的开销来源。
3. **反复读历史限制了混批步吗？** 配对相同历史及 Q 形状，对照原生分页 FIA 与 OSCAR 历史读取、K/V 解包、BF16 发布、softmax 和 merge。若写入行相近、历史越长差距越大，且解包或发布的实测耗时同步增长，读侧假设才更强。若只有融合核总时长，可定位到 FULL 路径，不能全算作反量化。最后检查各项是否拉长同一混批步的设备完成时间；多卡、Cube/Vector 和流水的重叠耗时不能相加成墙钟。[已有设备内分项的定义](../oscar_ascend/internal_breakdown_schema.py#L10)

FFN 可按 `M=本步实际或 padded token 行数`、相同通信模式配对 gate/up 和 down GEMM，并将主模型与 later MTP 分开。233 条的服务端摘要已有驻留、命中和生成吞吐，但缺少逐步形状、编解码分项及设备完成时间。AISBench 的 `Prefill Token Throughput` 又可由平均输入长度除以平均 TTFT 复算。以上数据都不足以给某个核分摊墙钟秒数。

## 228 条请求的四组现场实测

N23、N30 分别指原生 v0.23、v0.30，O23、O30 分别指 OSCAR candidate v0.23、v0.30。下表按本地文件名配对。后文的四个行号均按此顺序排列，便于在原机复核。原始日志保存在现场。

| 代号 | 客户端日志 | 服务端日志 |
|---|---|---|
| N23 | `original 0.23 bench.txt` | `original 0.23 vllm.txt` |
| N30 | `original 0.30 bench.txt` | `original 0.30 vllm.txt` |
| O23 | `oscar 0.23 bench.txt` | `oscar 0.23 vllm.txt` |
| O30 | `oscar 0.30 bench.txt` | `oscar 0.30 vllm.txt` |

四组均使用 `32k_228/gsm8k.jsonl`，客户端并发 32，发送参数 RPS=0、burstiness=1.0，seed=1，预热 0 次，均成功完成 228 个请求。输入共 9,316,977 token，单条范围 34,119–43,234，均值 40,863.93；每条生成 512 token，共 116,736。O23 客户端日志第 1–7 行是先前命令，实际运行从第 8–9 行开始。路径和 token 分布相同，请求内容与准入顺序尚无逐条核对。每组各有一次引擎初始化，首条命中率均为 0.0%；该样本无法标记每个请求的冷暖状态。以下数字只覆盖这组负载的单次运行。

| 客户端指标 | N23 | N30 | O23 | O30 | 客户端行号 |
|---|---:|---:|---:|---:|---|
| Benchmark Duration（整轮秒数） | 1,833.06 | 1,789.47 | 1,775.06 | 1,523.67 | 91 / 106 / 99 / 107 |
| API infer task time elapsed（秒） | 1,835.69 | 1,791.58 | 1,777.68 | 1,525.58 | 55 / 70 / 63 / 71 |
| 输出吞吐（token/s） | 63.68 | 65.23 | 65.76 | 76.62 | 113 / 128 / 121 / 129 |
| TTFT 均值 / p99（秒） | 162.028 / 240.489 | 150.595 / 211.542 | 75.075 / 267.327 | 71.426 / 268.638 | 76 / 91 / 84 / 92 |
| TPOT 均值 / p99（毫秒） | 169.5 / 332.5 | 181.1 / 266.3 | 335.1 / 506.3 | 273.0 / 474.2 | 78 / 93 / 86 / 94 |
| E2EL 均值 / p99（秒） | 248.656 / 342.273 | 243.156 / 324.909 | 246.320 / 484.135 | 210.941 / 428.044 | 74 / 89 / 82 / 90 |
| Prefill token throughput（token/s） | 252.2 | 271.3 | 544.3 | 572.1 | 107 / 122 / 115 / 123 |

四组服务都配置 TP4、BF16、KV dtype=auto、最大上下文 262,144、`max_num_seqs=128`、每步预算 16,384 token，启用分块 prefill、前缀缓存、Mamba align 和 MTP3。目标模型使用 `FULL_DECODE_ONLY`，MTP 草稿使用 eager。固定的并发上限、客户端并发和下表引擎实际驻留的请求数是三个不同的量。

| 服务端指标 | N23 | N30 | O23 | O30 |
|---|---:|---:|---:|---:|
| 可用 KV 内存（GiB） | 11.03 | 10.77 | 10.29 | 10.03 |
| 启动时报告的 KV 容量（token） | 625,620 | 645,162 | 1,615,538 | 1,574,896 |
| Running 峰值 | 13 | 15 | 28 | 28 |
| Waiting > 0 时平均 Running | 11.86 | 12.93 | 23.90 | 22.74 |
| Waiting > 0 时平均生成吞吐（token/s） | 62.47 | 64.08 | 64.14 | 74.76 |
| Waiting > 0 的时长（秒） | 1,801 | 1,751 | 1,720 | 1,460 |
| 滚动前缀命中率的时间加权均值 | 0.04% | 3.52% | 26.97% | 38.29% |
| 滚动前缀命中率末值 | 0.0% | 1.8% | 39.9% | 52.9% |
| MTP 接受 / 草稿 token 合计 | 65,660 / 153,228 | 65,752 / 152,580 | 66,664 / 150,111 | 65,956 / 152,334 |

可用内存见服务端第 394 / 425 / 1282 / 1273 行，容量见第 396 / 434 / 1284 / 1278 行。Running、Waiting、生成吞吐和命中率来自各引擎的 `Engine 000` 约 10 秒采样，共 185 / 180 / 178 / 152 条；对应本地时间段为 07:51:13–08:21:54、03:26:22–03:56:13、07:46:12–08:15:42、02:50:51–03:16:01。MTP 合计单独来自 183 / 179 / 177 / 150 条推测解码统计。滚动百分比的时间加权均值描述服务运行时看到的命中水平，整轮按 token 加权的命中率需要同期累计的命中和查询 token 数。

两版软件栈也有变化。Python 从 3.12.13 升至 3.12.16，torch_npu 从 2.10.0.post4 升至 post7（N23 服务端第 249 行、N30 第 392 行）。OSCAR 的 CANN 从 9.1.0 升至 9.2.1（O23 第 763 行、O30 第 764 行）；两份原生日志未记录 CANN 版本。OSCAR 核库哈希从 `739524f0…` 变为 `5d1bddbe…`（第 780 / 828 行），编译缓存复用从 true 变为 false（第 801 / 848 行），两次复用了相同的旋转产物（第 795 / 842 行）。构建产物的差异不能单独解释基准计时窗口内的执行变化。

## 移植范围与已有验证

工程从 `codex/oscar-perf-profile@79c5461e` 移植到 `vllm-v0.30-release`，移植提交为 `494bd26`。两个只读子模块分别固定到 vLLM v0.30.0（`ced6857afa0e`）和 vLLM-Ascend v0.30.0（`c09d3e20b9c4`）。v0.23 的源码结论以工程保存的历史参考为准，其中 GDN 路径含 PR12607。现场安装版本和补丁以各次服务启动记录为准。[参考版本清单](reference_manifest.md)

| 环节 | 从 perf 到 v0.30 的处理 |
|---|---|
| 启动与调度 | candidate 继续用 V1、TP4、16,384 token 预算、前缀缓存、目标模型 decode 图和三步 MTP 草稿 eager。显式插件白名单补入发行版的模型注册入口。 |
| 缓存与 MTP | 适配新的共享内存描述符、层偏移和步长。原生按需写时复制时，一并复制精确窗口和位置标签。插件沿用 release 的 GDN 分类与拒绝 token 长度修正，并在 Ascend 安装最终调度方法后接入。 |
| 内核与数值 | OSCAR 生产 Ascend C 核源码与 perf 逐字节一致，沿用 q1/q4 decode、C4/C16、BF16 QK/PV、FP32 softmax/LSE、合并后逆旋转，以及 recipe 3、K=.96/V=.92、FP32 metadata。 |
| 构建与验证 | `llm_deploy` 中两组专项回归分别通过 166 和 140 项。另建 Python 3.12、Torch 2.10.0+cpu、torch-npu 2.10.0.post7 环境，发行版专项通过 63 项。本机 CANN 9.3.0 编译、链接了 910B4 核库和扩展，核对了 68 项构建能力。上游镜像使用 CANN 9.2.1。 |

移植时的 `llm_deploy` 全量 pytest 结果为 3,163 通过、158 失败、141 跳过、8 项 setup 错误。逐用例对比，同一环境的 perf 基线也出现了这些失败和错误。主机只有驱动桩。现场日志摘要提供了上述 AISBench 性能结果，模型精度差值仍需质量集结果判定。[README 的移植对照与验收口径](../README.md#验证范围)

## 问一：安装 candidate 会影响另一个原生 vLLM 服务吗？

> after init with `install_serve.sh --variant candidate`, is the native vllm service also modified?

**答：独立启动的原生服务默认仍走原生路径。** 脚本在当前 Python 环境安装可被 vLLM 发现的 OSCAR 插件，给本次服务及其 worker 设置 `OSCAR_ENABLED=1`，在这些进程内安装运行时钩子。上游源码保持原样。在独立进程中，关闭 OSCAR 且未设置统计或诊断开关时，插件注册产生的运行时补丁数为零。

要在同一组卡和端口做对照，先退出 candidate，再从项目根目录执行 `bash scripts/serve_direct.sh --native`。原生入口在加载 vLLM 前设置 `OSCAR_ENABLED=0`。默认配置为 0–3 卡、8989 端口；若比较的是曾用 `--rear-cards` 启动的 candidate，原生入口应通过 `--config` 指向相同卡号和端口的配置。[启动入口](../tools/target_cli.py#L136) · [插件激活条件](../oscar_ascend/plugin.py#L1006)

## 问二：日志不能外传，怎样用本地 DeepSeek 提取判断原因所需的信息？

> compared with 0.23, at 0.30, original qwen3.8-27b increases its running batch size and prefix cache hit rate, resulting in decreasing e2e aisbench benchmark time in perf mode a lot. though oscar 0.30 also decreases its e2e time, but not that huge compared with its 0.23 version. I have both 0.30 and 0.23 benchmark and service logs for oscar and original vllm, but i can't pass them to you directly. give me a prompt so that i can feed into local deepseek 4.1 flash to extract important info from logs to you. i need you check why in 0.30, original vllm increases its batch size and hit rate, and which contributs to its huge e2e time decrease.

**答：先从同一负载四份客户端日志提取 `Benchmark Duration`，再配对服务端日志找原因。** 原问描述的方向已在 233 条请求的四组客户端表中得到验证。较早的 `32k_228` 摘要中 OSCAR 升级收益更大。归因时最有区分度的三项是每个成功请求实际新算的 prompt token、队列有积压时持续驻留的请求数，以及相同执行形状下的步耗时。每个数据集、输入长度和发送并发都应单独配对。[可复制的中文提示词](#log-prompt)

## 问三：原生 v0.30 为什么能跑更大批量？是否减少了块填充？

> can you explain why 0.30 vllm can increase the native batch size, does it decrease the padding of the block?

**答：在本工程的模型几何下，原生 GDN 页的填充从 384 KiB 降到 98 KiB。** 以下全部按每层、每个 TP rank 计算。假设 BF16、TP4、MTP3、一个本地 KV head、head dim 256、内核对齐 128 token，未手动放大块。GDN 卷积状态为 `6 × 2,560 × 2 = 30,720 B`，SSM 状态为 `12 × 128 × 128 × 2 = 393,216 B`，有效状态共 414 KiB。原生 FULL 每 token 的 K 和 V 合计 1,024 B。

| 物理量 | N23 原生 | N30 原生 | O23 / O30 candidate |
|---|---:|---:|---:|
| 混合池每页分配 | 817,152 B（798 KiB） | 524,288 B（512 KiB） | 817,152 B（798 KiB） |
| 分给 GDN 时，页内超出有效状态的字节 | 393,216 B（48.12%） | 100,352 B（19.14%） | 393,216 B（48.12%） |
| align 模式的 GDN 状态块 | 768 token | 512 token | 768 token |
| align 模式的 FULL 物理块 | 768 token | 512 token | 2,304 token |
| FULL 每 token/head | 1,024 B | 1,024 B | 144 B（INT2 和 metadata） |

N23 先把**单独的 K** 对齐到 SSM 大小，再为 K、V 和卷积状态分配公共页。N30 用 **K+V** 容量覆盖全部 GDN 状态，然后向上取到内核支持的块大小。在同一 HBM 预算下，每个驻留 GDN 页少花 286 KiB（35.84%），KV 内存限制准入时可以多容纳请求。对长 FULL 历史，较小的页也装更少 token。例如存 1,536 个原生 FULL token，N23 要两页，共 1,596 KiB；N30 要三页，共 1,536 KiB，只节省 3.76%。因此单页缩小比例不能直接换算为批量增幅。[历史 Ascend 对齐公式](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_config.py#L94) · [v0.30 混合页对齐](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/platforms/interface.py#L923)

现场 N23 服务端第 25–26 行报告 768 token 和 3.76%，N30 第 349–351 行报告内核块 128、attention 块 512 和 23.67%。`Padding mamba page size by ...%` 在两版中的口径不同，上述算例分别算得 `30/798 = 3.76%` 和 `98/414 = 23.67%`。表中的 48.12% 和 19.14% 则统一以**整张分配页**为分母。现场未打印物理页字节和页数。O23 第 829–830 行的 768 和 3.76% 是原生初始化输出。O30 第 1201、1379 行分别报告 KV 块 128 和调度器的 KV LCM 块 2,304。OSCAR 联合 checkpoint 的边界由下文适配代码与回归算例给出，日志未单独打印该值。

在这组负载中，原生可用 KV 内存减少 0.26 GiB，报告的 token 容量仍增大 **3.12%**，有积压时平均 Running 增大 **9.02%**。容量和驻留数的方向与源码推导一致。前缀共享、请求长短与完成次序也会改变即时占用，仅凭这两个百分比无法将多驻留的请求数全部归给页填充。

OSCAR 继续使用 798 KiB 页预算。其 FULL 层在原生池上放置 INT2 历史和 BF16 精确窗口，后者连同位置标签占 333,336 B（64 个 sink 位置 + 256 个 recent 位置 + 3 个推测位置）。align 模式的一张 FULL 页展开为 18 个 128-token 内核块；none 模式为 2,688 token、21 个内核块。128 是计算和槽位映射粒度。前缀命中还须满足下文的 FULL/GDN 联合边界。[OSCAR 页布局与回归](../tests/test_release_cache_bridge.py) · [适配实现](../oscar_ascend/integration/cache_release.py)

## 问四：原生命中率提高，是回收和调度模块改进带来的吗？

> what about prefix cache hit rate? it also increases, is it because of improvements in the free and schedule module?

**答：两条路径都能提高实际复用，另有一项统计口径变化也能改变显示值。** 以下讨论单机、开启前缀缓存、MTP3、GDN align 模式。只有内容相同、驻留的 FULL 前缀和对应 GDN 状态都可用，请求才能从该位置继续计算。

| 变化 | 为什么会体现在命中率上 |
|---|---|
| 最后一个匹配块与预填充切分 | 历史 MTP/EAGLE 路径对相应 FULL 组丢弃最后一个匹配块，调度器也将最终可缓存的 GDN 位置回退一块。v0.30 针对单机的本地已验证前缀取消两处回退，能够在更靠后的位置形成和使用联合 checkpoint。即使没有发生淘汰，再次提交相同 prompt 也可能多命中一块。 |
| 共享前缀的分叉位置 | v0.30 发现 FULL 的匹配比 GDN 更长时，可以在检测到的共享边界切开预填充并形成状态。发现缺口的请求仍要补算；后续具有同一前缀的请求才有机会使用该状态。 |
| 空闲页的再分配顺序 | 两版都允许引用数归零的哈希页继续命中，直到它被重新分配。v0.30 把无哈希页统一放到空闲队列前端，把有哈希页放到末端。v0.23 的部分路径已这样做，但普通请求结束时可以把两种页都放到末端。请求周转、分配压力较高时，新顺序可以让有用的前缀活得更久。 |
| 统计时机 | v0.23 在查找时计数，当次准入失败、稍后重试也可能再次计数。v0.30 在成功分配、准入后计数。日志显示最近约 1,000 个请求更新中“命中 token 总数 / 查询 token 总数”的滚动值。重试样本的变化可使显示值升或降，不能用单个末值推算节省的工作量。 |

原生滚动命中率的时间加权均值从 **0.04% 升到 3.52%**。更细的块边界、更晚的可读 checkpoint、有哈希页驻留更久及准入计数时机都能影响这个值。v0.30 的延迟释放用于可能有重叠写入的 KV 消费端，普通单机即时释放也使用新的空闲队列顺序。现有日志没有淘汰与重用的逐页轨迹，没有证据将这 3.48 个百分点单独归给 `free` 或 scheduler。现场未报告 KV 传输连接器，外部传入量未知。[单机查找规则](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L40) · [Ascend 的切分调整](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py#L69) · [空闲队列](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/block_pool.py#L770) · [旧版查找计数](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L228) · [新版准入计数](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py#L1202)

## 问五：OSCAR 的前缀命中率也提高了，它也受益吗？

> does it also benefit the oscar implementation? since it also increases the prefix cache rate

**答：会。** OSCAR 使用原生 FULL 管理器、共享块池和准入计数器。O30 的插件按原生单机查找规则选择最后可读的联合边界，并将预填充交回原生调度器作最终切分。O23 和 O30 都会在活跃请求期间保留末个可读 prompt checkpoint 的额外引用，减少解码周转时过早失去 GDN 状态的机会。两版 OSCAR 的 FULL 物理页都是 2,304 token，精确窗口要求命中落在联合物理页边界。[管理器注册](../oscar_ascend/integration/specs.py#L108) · [checkpoint 选择与保留](../oscar_ascend/integration/prefix_checkpoint.py#L24) · [调度与释放钩子](../oscar_ascend/plugin.py#L335)

下表算的是**完整重放同一个 prompt 时，第二个请求可复用多少 token**。采用单机、无外部 KV 传输、开启前缀缓存和 MTP3、GDN align 的整页匹配算例。假设首个请求已完成 prefill，所需 FULL 页和对应边界的 GDN 状态仍驻留。表中给出这些条件下的上限。

| 重复 prompt 长度 | N23 | N30 | O23 | O30 |
|---|---:|---:|---:|---:|
| 2,000 token | 768 | 1,536 | 0 | 0 |
| 5,000 token | 3,840 | 4,608 | 2,304 | 4,608 |
| 5,000 token 中仍需新算 | 1,160 | 392 | 2,696 | 392 |

<a id="prefix-replay-5000"></a>

### 同一个 5,000-token 输入，为什么 v0.30 能复用到第 4,608 个 token？

**两版都能在第 4,608 个 token 处对齐。差别在于，第二次请求能否从这个位置继续。** vLLM 需要用最后一个输入 token 计算预测首个输出 token 的 logits，因此完整重放 5,000-token 输入时最多查询前 4,999 个。向下取整后，N23 有 6 个完整的 768-token 块，N30 有 9 个完整的 512-token 块，两版 OSCAR 都有 2 个完整的 2,304-token FULL 页。这三种块大小得到的最后一个完整边界恰好都是 4,608。[vLLM 的查询长度上限](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/kv_cache_manager.py#L290)

| 第二次请求 | v0.23 开启 MTP 时可复用 | v0.30 单机本地可复用 | 比旧版少算 |
|---|---:|---:|---:|
| 原生 | (6 − 1) × 768 = 3,840 | 9 × 512 = 4,608 | 768 token |
| OSCAR | (2 − 1) × 2,304 = 2,304 | 2 × 2,304 = 4,608 | 2,304 token |

回退同时涉及**上一个请求写了什么**和**下一个请求允许读到哪里**。在 v0.23 的 MTP/EAGLE 路径中，FULL 查找会留出最后一个匹配块供重新计算，prefill 调度也会把计划保存 GDN 状态的末端边界提前。读写两侧约束同一次恢复，所以表中只减一块。v0.30 的 Ascend 单机路径能确认共享哈希命中来自本地已验证的 prompt，推测草稿留在请求自己的尾部。于是第一次 prefill 可以在 4,608 处切分并保存 GDN 状态，第二次查找也允许用到最后一个完整匹配块。[v0.23 的 FULL 查找](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/single_type_kv_cache_manager.py#L559) · [v0.23 的 GDN 切分](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L317) · [v0.30 的本地查找条件](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L40) · [v0.30 的 GDN 切分](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py#L69)

对原生，768 和 512 在这个例子里恰好都对齐到 4,608，**多出的 768 token 来自取消旧版回退**。对 OSCAR，4,608 既是第 2 张 FULL 页的末端，也是第 6 个 768-token GDN 块的边界。只要两张 FULL 页和该位置的 GDN 状态可读，O30 就能从第 4,609 个 token 继续，比 O23 少算整整一张 FULL 页。N30 和 O30 剩余的输入都是第 4,609 至 5,000 个，共 **392 token**，其中已包含用于计算 logits 的最后一个 token。[OSCAR 联合边界计算](../oscar_ascend/integration/prefix_checkpoint.py#L24) · [本地查找与切分回归](../tests/test_release_prefix_checkpoint.py#L118)

同样的规则应用到 2,000-token 输入时，N30 可以复用三个 512-token 块，OSCAR 尚未攒够一张联合页。现场 `32k_228` 的 O23→O30 滚动命中率时间加权均值从 **26.97% 升到 38.29%（+11.32 个百分点）**，同时报告的 KV 容量下降约 2.52%。现场没有逐请求命中长度、累计命中与查询 token 数或所引用的 OSCAR 统计 JSONL，无法判断有多少请求实际多命中了这样一页。

## 问六：原生 Qwen3.8-27B 的 E2E 收益，主要来自命中率还是算子？

> what about e2e improvement for native qwen3.8-27b, is it because of the bigger prefix cache hit rate or ops improvement?

**答：要按数据集判断。在 `32k_228` 上，原生每个请求平均快 5.500 秒，可定位到首 token 更早到达。在 233 条 PD 合部负载上，原生完成相同工作量的吞吐提高了 33.54%，超出平均 Running 的增幅。** 要区分复用量变化与算子执行变化，还需各自的新算量和步时。下表仍取同一批 228 个请求，用平均 E2EL 减平均 TTFT 得到首 token 到请求完成的平均时间。各行的变化量按 v0.30 减 v0.23 计算。

| 客户端平均每请求变化（秒） | 原生 | OSCAR |
|---|---:|---:|
| 到首 token（TTFT） | −11.433 | −3.649 |
| 首 token 后（E2EL − TTFT） | 86.628 → 92.561（+5.933） | 171.245 → 139.515（−31.730） |
| 总请求时延（E2EL） | −5.500 | −35.379 |

**原生。** 有排队时平均多驻留 1.07 个请求，生成吞吐从 62.47 升到 64.08 token/s（+2.58%）。在 Running 为 12–16 的采样中，按驻留请求数摊算的生成速率从 5.38 降到 5.12 token/s（154 / 165 个样本），客户端平均 TPOT 也从 169.5 增至 181.1 毫秒。结果支持服务同时容纳了更多请求，首 token 后的平均进度没有加快。前缀复用增加可能让新请求少算，也可能缩短其他请求的等待。滚动命中率和首个采样的 0.0% 均无法量化这种效应，早段的吞吐均值也混有已命中的请求。

**OSCAR。** 有排队时平均 Running 从 23.90 降到 22.74，生成吞吐却从 64.14 升到 74.76 token/s（+16.56%）。平均请求时延改善的 **89.69%** 出现在首 token 后（31.730 / 35.379）。在 Running 为 24–28 的采样中，生成吞吐从 71.2 升到 76.5 token/s，按驻留请求摊算为 2.83 → 3.07 token/s（146 / 70 个样本）。这说明在相近驻留数下生成进度更快。10 秒内仍可交错执行 prefill 和 decode，减少竞争的 prefill 工作、主机调度或设备执行提速都与这种表现相容。四组的 MTP 接受率按总数计算约为 42.85% / 43.09% / 44.41% / 43.30%，O30 的吞吐改善未伴随接受率提高。

**能否定位到某个算子？** 历史 v0.23 参考含 PR12607，已经使用融合的 GDN chunk 算子。v0.30 的一条 GDN prefill 路径可只 gather/scatter 本批选中的状态行，卷积权重的预打包也有变化。现场摘要没有实际选路、每步调度形状、步时或同形状设备计时，也没有逐请求排队时长、抢占或重算计数。因而尚无法比较相同工作量下的算子速度，或给缓存与算子分摊墙钟秒数。[v0.30 GDN 分派](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/gdn.py#L776) · [按行读取状态](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/triton/mamba/state_index.py#L124)

**如何核对三个时间口径。** 用 116,736 除以各组 Benchmark Duration，可复算整轮输出吞吐至表中精度。用 9,316,977 除以 `228 × 平均 TTFT（秒）` 可复算四组 AISBench 的 Prefill token throughput；此值含请求等待，用它判断 NPU prefill 算子速度会把排队改善也计入。用 `228 × 平均 E2EL / Benchmark Duration` 可复算约 30.93 / 30.98 / 31.64 / 31.56 的平均在途请求数。请求并发执行，不能用固定的 7.125 波或用 89.69% 去拆分整轮节省的秒数。

**现有日志还可以提取什么？** v0.30 的服务端 `Avg prompt throughput` 用本引擎上一统计区间的本地 computed prompt token 数除以该区间秒数。若原日志完整，可对每个区间计算 `吞吐 × 实际间隔秒数` 后求和，估算 N30、O30 首次 prefill 的本地新算量。这个计数已扣除本地命中和外部传入，且不含抢占后的重复 prefill。需核对窗口首尾、引擎重启、缺行、空闲日志抑制和打印精度，缺少起点的区间应单列覆盖缺口。当前摘要没有逐区间的 prompt 吞吐，跨版本比较还须核实 v0.23 的计数定义。[v0.30 吞吐累计与区间分母](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/metrics/loggers.py#L149) · [输入 token 分类](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/metrics/stats.py#L405) · [首次 prefill 取数条件](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/sched/scheduler.py#L999)

## 为什么其他数据集上原生可能提升更多？

**前缀能复用多少，首先取决于请求从开头连续共享多少 token。** 在问五的理想重放条件下，同样是升级版本，2,000-token 样例中原生多复用 **768 token**，OSCAR 增量为 **0**；5,000-token 样例中原生仍多复用 **768 token**，OSCAR 增量却达到 **2,304 token**。同样长度的两个请求如果很早就分叉，可共享的前缀仍很短。若某数据集的重复前缀集中在原生能对齐、OSCAR 尚未形成联合 checkpoint 的范围内，原生就有更多机会节省 prefill。到达顺序与两次使用之间的页淘汰也会改变这个机会。以上算例解释了收益有可能反转的机制；其他数据集的实际共享长度分布尚未测得。

**同一份页布局改动，对排队的影响也取决于负载。** 如果 N23 有队列积压且受 KV 容量限制，小幅增加可用 token 容量就可能让它再准入一个长请求。若 O23 在相同到达并发下已有足够容量，再增加驻留数的余地就小。可用同一数据集的 `Waiting > 0` 时长、同期 Running、KV 使用率和实际每步调度数检验这项解释。客户端发送并发较低时，即使配置允许更多序列，也可能观察不到批量收益。

**输入与输出的比例决定哪段改进更能反映到整轮时间。** 对长输入、短输出或排队久的负载，应先比较本地实际新算量与 TTFT。若新算量相近，则检查排队时长和相同 prefill 形状的步时。对生成较长的负载，还应比较首 token 后耗时、上下文长度相近时的 decode 步时及 MTP 接受量。`32k_228` 每条输出固定 512 token，OSCAR 的收益主要出现在首 token 后；其他负载可能把更多时间花在等待和 prefill。

跨数据集应逐个报告两种服务各自的 `T23 − T30`（节省秒数）、`1 − T30/T23`（墙钟降幅）和同版本谁更快。对 233 条 PD 合部负载，区分缓存、批形状及编解码影响要看混批实际工作与设备步时；客户端首 token 前后时延仅描述请求体验。[233 条合部负载的源码和证据](#gsm8k-233-serving)

<a id="operator-interfaces"></a>

## 910B4 上的 OSCAR candidate 哪些算子使用 V1 或 V2？升级有什么收益？

**在 candidate 直接调用的注意力算子中，可评估迁移到 FIA V2 的是零历史 current-only 后缀。** 此处的 FIA 指 torch_npu 的 `npu_fused_infer_attention_score`（下文简称 FIA V1）和带 `_v2` 后缀的接口。OSCAR 混合注意力和 decode 使用自有核，其中处理在线 softmax 的 Ascend C 函数已经是 `SoftmaxFlashV2`。另外，OSCAR 扩展对外报告的 `abi_version() = 1` 是加载时的兼容标识。一个算子可以同时属于扩展 ABI 1、在核内调用 V2 函数。以下按发布分支默认 candidate 的调用点盘点。[candidate 预设](../tools/serving_variants.py#L105) · [扩展注册](../csrc/torch_bindings.cpp#L108) · [加载时的 ABI 检查](../oscar_ascend/ops/loader.py#L131)

### vLLM-Ascend 与 torch_npu 调用层

| 执行位置 | 现在调用什么 | 可否换 FIA V2，收益在哪里 |
|---|---|---|
| 主模型 eager prefill 中经元数据确认无历史的请求后缀 | 旋转后的 BF16 Q/K/V 进入 FIA V1，使用因果 TND、每请求累计长度和完整 LSE。 | **可评估**。如果 V2 在相同 GQA、D256 形状下执行更快，直接缩短这段 current attention；若用 `.out` 直接写入合适的预分配缓冲，还有机会减少临时分配和一次 LSE 拷贝。现有 V1 也有 `.out`，应单独比较缓冲复用和更换算子两个因素。 |
| 符合 current-only 条件的首次 MTP 草稿步骤 | 复用上一行的 FIA V1 调用点。后续草稿、dummy 和 capture 排除在该分支之外。 | **可随同一调用点迁移**。受益范围是实际命中该条件的首次草稿步骤。短步尤其要计入接口调用、参数准备和拷贝的开销；较长 prefill 的收益不能套到这里。 |
| 有历史的混合 prefill、普通 decode 及后续 MTP | 默认数值策略在进入混合路径时设置 `native_current=False`；历史、精确窗口和当前分量交给 OSCAR CV，保留 FP32 分量到合并。源文件也保留了其他配置可用的混合 FIA V1 分支。 | **没有可直接替换的 FIA 调用**。把 current 分量提前舍入成 BF16，或先展开全部 INT2 历史再喂给 FIA，会改变精度或显存读写。升级 current-only 的收益不计入这些步骤。 |
| 原生 GDN prefill、decode 和卷积状态更新 | 由 vLLM-Ascend 分派。prefill 可选 FLA、融合的 chunk gated-delta-rule 或 Triton；decode 使用 recurrent gated-delta-rule，卷积按阶段使用 `causal_conv1d_fn/update`。 | **不适用 FIA V2**。GDN 计算和更新递归状态。release 的部分 prefill 分支只 gather/scatter 本批选中的状态行，可减少状态搬运；这是上游 GDN 路径自身的收益，实际选路和耗时需看设备记录。 |

分支依据见 [current-only 准入与首次草稿](../oscar_ascend/integration/current_only_dispatch.py#L27)、[实际 FIA 参数与返回值校验](../oscar_ascend/integration/current_attention.py#L147)、[默认混合路径的 FP32 约束](../oscar_ascend/integration/impl.py#L103) 和 [release GDN 分派](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/gdn.py#L740)。

作为对照，v0.30 的原生 `attention_v1.py` 在有可学习的 attention sink 权重时有明确的 FIA V2 路径；OSCAR 精确窗口中的 sink 是保留的真实 K/V token。模块名中的 `v1`、vLLM V1 runner 以及 FIA 的版本号各有独立含义。插件当前要求 Ascend V1 runner；评估上述 FIA 调用不需要切换 runner。[原生 V1/V2 分支](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L887) · [OSCAR 对 runner 的要求](../oscar_ascend/plugin.py#L100)

### Ascend C 内核与 OSCAR 自定义算子

| candidate 算子或阶段 | 实际接口 | 迁移判断与逐项收益 |
|---|---|---|
| q1 / q4 decode | 两个入口共用 decode 核源码；在线 softmax 调用 `SoftmaxFlashV2<float,…>`，QK/PV 调用 `matmul::MatmulImpl`。 | softmax **已用 V2**，在 KV 分块间更新 FP32 统计。两种查询宽度都已走此实现，没有再次升级的增益。 |
| C4 resident | 自定义 `attention_cv_official_resident_cluster4_out`；核内同样使用 `SoftmaxFlashV2` 和 `MatmulImpl`。 | softmax **已用 V2**。C4 的 KV 驻留和复用由该核管理，更换上层 FIA 接口不会为这个核减少一次 KV 加载。 |
| C16 pipeline | 自定义 `attention_cv_official_pipeline_cluster16_out`；核内同样使用 `SoftmaxFlashV2` 和 `MatmulImpl`。 | softmax **已用 V2**。C16 的流水与分块由该核管理；没有证据把这部分耗时变化归给 FIA V2。三个核中的 `MatmulImpl` 都没有经本工程验证、在 910B4 上等价的 V2 直接替换项。 |
| Q/K/V 旋转、最终逆旋转 | PyTorch `torch.matmul(..., out=...)` 加 OSCAR 校验；K 还执行 BF16 中心化。 | 调用点没有选择 Matmul V1/V2。替换成某个底层矩阵乘接口，需证明能保留 BF16 舍入次序、既有输出缓冲和图地址，目前无已证实的版本升级收益。 |
| 任务准备 `prepare_official_attention_tasks_out`、INT2 写回 `store_aligned_int2_out` | OSCAR 自定义扩展 ABI 1。前者生成任务与位置，后者写入 INT2、量化 metadata、精确窗口及位置标签。 | 两个算子都无现成的 OSCAR ABI 2 对应项。FIA V2 不生成这套任务，也不实现这套页写入协议。仅提高 ABI 号不会减少准备工作或写入字节数。 |
| LSE 合并 `merge_lse_bf16_out`、复制校验 `copy_validate_bf16_query_out` / `copy_validate_current_out`、`status_guard` | OSCAR 自定义扩展 ABI 1。分别负责多源 FP32 LSE 合并后输出 BF16、查询或结果复制校验、同流错误检查。 | 无对应 V2 替换。FIA 返回的是单次注意力的 LSE，历史、窗口与 current 的多源合并仍需执行。复制校验和错误检查也有独立职责。 |

核内调用可直接核对 [q1/q4](../csrc/kernels/attention_cv_official_decode.cpp#L570)、[C4 resident](../csrc/kernels/attention_cv_official_resident_cluster4.cpp#L1004)、[C16 pipeline](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L1021)。自定义算子调用见[旋转、写回与逆旋转](../oscar_ascend/integration/official_math.py#L36)、[任务准备](../oscar_ascend/integration/impl.py#L209)和[多源合并](../oscar_ascend/integration/impl.py#L334)。

**如何判断 FIA V2 值不值得迁。** 在 910B4 上需要保持 BF16、D256、相同 GQA 头数、TND 累计长度和 `sparse_mode=3`，显式请求 `return_softmax_lse=True`，核对输出和每个有效 token、每个 head 的 LSE。V2 的参数名为 `num_query_heads`、`softmax_scale`、`actual_seq_qlen` 和 `actual_seq_kvlen`。上游有带 LSE 的因果 TND 测试，其 MLA 形状与本模型不同。若比较性能，应分别看主模型 prefill 与首次 MTP 的相同形状，并让 V1/V2 使用相同的缓冲策略。当前四组 AISBench 日志没有这种逐算子对照，无法给出这项迁移的提速比例。[V1 的 workspace 与输出接口](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L667) · [V2 的对应接口](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L739) · [上游 V2 因果 TND 测试](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/tests/e2e/nightly/single_node/ops/singlecard_ops/test_mla_dcp_dim0_stride.py#L151)

<a id="log-prompt"></a>

## 可直接交给本地 DeepSeek 4.1 Flash 的提示词

上下文足够时给模型四组现有日志。文件较大时，每次只处理同一负载的一组客户端与服务端日志，最后合并四份结果。

```text
请用本地现有日志分析 Ascend 910B4 上 Qwen3.8-27B 的 AISBench 性能。
分组为 N23 原生 v0.23、N30 原生 v0.30、O23 OSCAR v0.23、O30 OSCAR v0.30。
先计算原生与 OSCAR 各自升级节省的秒数，判断哪组更多，再分析哪些证据支持前缀复用、持续批量或执行提速。

若有本地文件工具，请用解析器读取所有记录。若我分片粘贴，请等到 END RUN 再汇总。
先按数据集、输入/输出长度和发送并发分组，再分开每次重复、引擎重启、预热和实测。
缺失值写“未知”。关键数据给文件代号、行号或相对时间。不要输出原始 prompt、回复、
请求 ID、主机名、绝对路径。仅用已有数据，无需重新压测。

1. 配对实验。列实际版本、模型与变体、输入子集及顺序/随机种子、预热与缓存清空情况、
   请求并发、发送 RPS/突发度、成功/失败/重试数、实际输入与生成 token 总数及长度分布。
   如无法确认四组请求和顺序相同，请注明。区分请求参数和服务实际生效的配置。
2. 客户端。列 Benchmark Duration、输出 token/s、请求/s、TTFT/TPOT/E2EL 的均值和 p99，
   写明原始单位并统一到秒或毫秒。若只有 Api infer task time elapsed 就单列该值。
   用实际输出 token / Benchmark Duration 核对整轮输出吞吐。若有排队时延也列出。
3. 启动容量。列 TP、模型/KV/GDN dtype、max_model_len、max_num_seqs、max_num_batched_tokens、
   chunked prefill、前缀缓存、Mamba 模式、MTP 宽度、图模式及外部 KV 连接器。
   查可用 KV GiB、池块数、容量 token 数、预估最大并发及其假设序列长度、FULL/GDN 块大小、
   每页字节、prefix_match_unit/hash_block_size、OSCAR 的 joint_tokens/gdn_tokens。
4. 前缀复用。优先用同一测量窗口首尾计数器差值，分别列本地命中 token、查询 token、
   外部传入和实际新算 token。并列每个成功请求的新算量、至少一次命中的请求比例、
   缓存长度 p50/p90 及样本数。可使用已有 REQUEST_COMPLETE、SUMMARY 或 Prometheus 快照。
   仅有滚动百分比时，列首/中/末值、时间加权均值和覆盖区间。缺少累计计数时不要推算命中 token 总量。
   对 v0.30，如有完整的引擎 Avg prompt throughput，用各行速率乘其前一统计区间的实际秒数并求和，
   单列首次 prefill 本地新算 token 的估计值。报告时间缺口、边界和舍入误差，勿把缺失区间补零。
   跨版本使用前先核实 v0.23 统计语义。客户端 Prefill token throughput 使用单独一列。
5. 运行批量。在测量窗口内列采样间隔、覆盖时长、有积压的时长、Running 峰值；
   分别对服务活跃及 Waiting > 0 两种窗口算时间加权平均 Running。分早/中/晚列 Waiting、
   KV 使用率、生成 token/s、抢占/重算。若有逐步数据，列纯 decode 实际批量、步耗时、
   MTP 接受和草稿 token 总数。Running 是驻留请求快照；prompt 吞吐为零不足以判定纯 decode。
   每个引擎去重 TP rank 重复日志，按各自时钟划窗，不用未经校准的跨机时钟相减。
6. 输出。每个负载给一张四列表，原生与 OSCAR 各自计算跨版本节省秒数、降幅及加速倍数，另列同版本绝对耗时。
   对照冷请求与暖请求、同长度请求、同形状 prefill/decode 步，给样本数。列出
   “实测事实”“可解释这些事实的机制”“现有日志不能区分的因素”。
   用平均 E2EL 减平均 TTFT 核对首 token 后的耗时变化，分别报告每请求秒数与整轮秒数。
   若不同数据集的升级收益排序反转，比较其共享前缀长度、首次新算量、KV 压力及输入/输出比例。
   缺少某项时标记未知，不把一个数据集的结果外推给另一个。
   只有聚合日志时，不给缓存或单个算子分摊整轮百分比，也不用四个 rank 的耗时累加。
```
