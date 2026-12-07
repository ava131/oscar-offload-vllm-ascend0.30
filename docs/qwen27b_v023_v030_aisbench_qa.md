# Qwen3.8-27B 在 Ascend 910B4 上从 v0.23 到 v0.30 的性能问答

<a id="gsm8k-233-source-audit"></a>

## 233 条 GSM8K 请求的 PD 合部吞吐

四次 AISBench 测试均成功完成 233 条请求，输入合计 8,530,103 token，单条 32,329–41,692 token，每条生成 512 token。四组都使用 TP4、BF16、MTP3、前缀缓存和分块 prefill，每步预算为 16,384 token，客户端并发上限为 32。下表用 119,296 个输出 token 除以各自的 `Benchmark Duration`。两种服务升级前后的吞吐增幅相差 **22.29 个百分点**，OSCAR v0.30 比原生 v0.30 早 85.74 秒完成。

| 服务 | v0.23 整轮耗时（s） | v0.30 整轮耗时（s） | v0.23 → v0.30 输出吞吐（token/s） | 吞吐提升 |
|---|---:|---:|---:|---:|
| 原生 | 2,116.98 | 1,585.23 | 56.35 → 75.25 | **33.54%** |
| OSCAR | 1,668.28 | 1,499.49 | 71.51 → 79.56 | **11.26%** |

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

<a id="gsm8k-233-serving"></a>

### 前缀命中后还剩多少 attention 工作？

这组引擎日志的滚动命中率时间均值为原生 **0.53% → 9.0%**、OSCAR **30.0% → 43.2%**。OSCAR 完成请求统计中，0.23 版的本地命中 token 占比为 39.4%（233 个完成请求中有 181 个纳入统计），0.30 版为 45.0%（最后记录的 223 个完成请求中有 164 个纳入统计）。两个子集中新算 token 分别占 60.6% 和 55.0%。整轮少算多少 token，需要同一批请求的累计命中数与查询数。[OSCAR 的统计分母](../oscar_ascend/integration/serving_stats.py#L310) · [引擎滚动窗口](../references/vllm-v0.30.0/vllm/v1/metrics/stats.py#L35)

设单个 prompt 长度为 `L`，精确命中前 `H` 个 token，剩余 `R = L − H` 个 query 行。一个因果 FULL 层跳过了前 `H` 行的投影、attention 和 KV 写入。剩余 query 仍需访问前缀与本步可见位置，有效 Q–K 位置对数为 **`R × H + R × (R + 1) / 2`**。例如，36,864-token 请求命中 18,432 token 后，只需新增一半的 K/V 行，但 prefill 仍保留约 **75%** 的可见位置对。后续生成的 512 个 token 仍面对完整 prompt 历史。这个算例描述单请求的数学工作量，设备时间还取决于 tile 复用、访存及批形状。

<a id="gsm8k-233-codec"></a>

### 哪些 attention 成本最值得查？

1. **历史 K/V 的解包、反量化与 BF16 工作区写入。** 部分命中的第一步、冷请求的后续 chunk、q4 验证和 q1 草稿都会访问历史。OSCAR 按 256 个 KV 位置组织 tile，通过移位和掩码取出 INT2 码，按 FP32 `(code − zero) × scale` 重建 K/V，再转为 BF16 供 Cube 做 QK/PV。C4/C16 只在同请求、同 KV head、同历史范围且查询组齐全时共享本次重建。其他请求即使引用同一压缩页，也会各自重建。原生分页 FIA 直接读取 BF16 页。这一差异同时覆盖带历史的长短 query。[读侧解包](../csrc/kernels/attention_aligned_unpack.h#L77) · [C16 成簇条件](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L472) · [重建与发布](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L548) · [q4/q1 流水](../csrc/kernels/attention_cv_official_decode.cpp#L753)
2. **新行的裁剪、量化、打包和窗口写入。** OSCAR 复用已旋转 K/V，对 K 和 V 分别排序裁剪、求 scale/zero、量化到 0–3 并打包。D256 下，每个 token、每个 KV head 的历史记录由 K 码 64 B、V 码 64 B 和四个 FP32 参数 16 B 组成，共 144 B。原生 BF16 K/V 为 1,024 B。OSCAR 另为符合条件的 sink/recent 行写入精确 BF16 K/V 与位置标签。通用写核先量化再跳过负 slot，padding 成本取决于实际送入 writer 的无效行数。零历史后缀已裁切实际行。两版 OSCAR 都采取上述写法。[已旋转 K/V 的复用](../oscar_ascend/integration/official_math.py#L55) · [量化和落页顺序](../csrc/kernels/store_aligned_int2.cpp#L137) · [零历史后缀](../oscar_ascend/integration/current_only_dispatch.py#L125)
3. **历史、精确窗口与当前 K/V 的合并。** OSCAR 的一般路径分别准备三种来源的任务，在 FP32 中合并 partial 和 LSE，最后舍入、逆旋转并写回。合格的批尾零历史后缀能直接调用原生 FIA，无需读压缩历史。混批中的查询长度和排列决定 C4/C16 能共享多少次解包，也决定各来源实际执行多少任务。[任务范围](../csrc/kernels/attention_official_tasks.cpp#L145) · [合并、逆旋转和写回](../oscar_ascend/integration/impl.py#L324)

### 这组日志能确定哪些贡献？

原生在中、后段的生成吞吐从 48.9、48.6 升至 73.3、74.9 token/s。OSCAR 在 Running 24–28 区间内，每个驻留请求分摊的生成速率由 2.03 升至 2.23，在 28–33 区间由 3.31 升至 4.30。引擎按区间统计生成吞吐，Running 取末次调度快照，同一取值可对应不同数量的长、短 query。原生日志没有记录两次运行的 torch-npu 和 CANN 版本，也缺少每步形状及设备计时，无法从原生节省的 531.75 秒中分出各提交的贡献。

核对已有设备 trace 时，按相同的**新算 query 行数、历史长度、同批 decode 行数及 TP rank**配对四组运行。先比较各类步数、累计命中 token 和实际新算 token，确定前缀复用减少的工作量。再比较原生 scatter 和分页 FIA 的耗时，以及 OSCAR 每个有效写入行的 store 耗时、实际 writer 行数、共享与独立读取的历史 tile 数和 FP32 合并耗时。若原生在相同形状下缩短了设备步时，而 OSCAR 的历史 tile 重建或写入仍占用混批步，才有依据把相应差距归到这段 attention 路径。[历史 tile 计数](../tools/probe_history_reuse.py#L36) · [设备分项定义](../oscar_ascend/internal_breakdown_schema.py#L10)

## 228 条请求的四组现场实测

**历史记录。** 下表及问答中的性能数字只对应 `32k_228/gsm8k.jsonl`。N23、N30 为原生 v0.23、v0.30，O23、O30 为 OSCAR 的对应版本。日志保存在现场，四个行号按此顺序排列。在该组内，原生升级节省 43.59 秒（2.38%，1.024×），OSCAR 节省 251.39 秒（14.16%，1.165×）。

| 代号 | 客户端日志 | 服务端日志 |
|---|---|---|
| N23 | `original 0.23 bench.txt` | `original 0.23 vllm.txt` |
| N30 | `original 0.30 bench.txt` | `original 0.30 vllm.txt` |
| O23 | `oscar 0.23 bench.txt` | `oscar 0.23 vllm.txt` |
| O30 | `oscar 0.30 bench.txt` | `oscar 0.30 vllm.txt` |

四组均成功完成 228 个请求。客户端并发 32，RPS=0、burstiness=1.0、seed=1，预热 0 次。输入共 9,316,977 token，单条 34,119–43,234，均值 40,863.93。每条输出 512 token，共 116,736。O23 以客户端日志第 8–9 行的实际命令为准，第 1–7 行是更早的命令。四组输入路径和长度分布相同，请求顺序未知。每组引擎各初始化一次，首条采样命中率均为 0.0%。

| 客户端指标 | N23 | N30 | O23 | O30 | 客户端行号 |
|---|---:|---:|---:|---:|---|
| Benchmark Duration（整轮秒数） | 1,833.06 | 1,789.47 | 1,775.06 | 1,523.67 | 91 / 106 / 99 / 107 |
| API infer task time elapsed（秒） | 1,835.69 | 1,791.58 | 1,777.68 | 1,525.58 | 55 / 70 / 63 / 71 |
| 输出吞吐（token/s） | 63.68 | 65.23 | 65.76 | 76.62 | 113 / 128 / 121 / 129 |
| TTFT 均值 / p99（秒） | 162.028 / 240.489 | 150.595 / 211.542 | 75.075 / 267.327 | 71.426 / 268.638 | 76 / 91 / 84 / 92 |
| TPOT 均值 / p99（毫秒） | 169.5 / 332.5 | 181.1 / 266.3 | 335.1 / 506.3 | 273.0 / 474.2 | 78 / 93 / 86 / 94 |
| E2EL 均值 / p99（秒） | 248.656 / 342.273 | 243.156 / 324.909 | 246.320 / 484.135 | 210.941 / 428.044 | 74 / 89 / 82 / 90 |
| Prefill token throughput（token/s） | 252.2 | 271.3 | 544.3 | 572.1 | 107 / 122 / 115 / 123 |

四组均为 TP4、BF16、KV dtype=auto、最大上下文 262,144、`max_num_seqs=128`、每步预算 16,384 token，启用分块 prefill、前缀缓存、Mamba align 和 MTP3。主模型使用 `FULL_DECODE_ONLY`，MTP 草稿使用 eager。下表 Running 表示引擎实际驻留的请求数。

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

可用内存见服务端第 394 / 425 / 1282 / 1273 行，容量见第 396 / 434 / 1284 / 1278 行。`Engine 000` 约每 10 秒采样，共 185 / 180 / 178 / 152 条，覆盖 07:51:13–08:21:54、03:26:22–03:56:13、07:46:12–08:15:42、02:50:51–03:16:01。MTP 单独取 183 / 179 / 177 / 150 条推测解码统计。命中率一栏按时间对滚动百分比加权；整轮 token 命中率另需同期命中和查询 token 总数。

Python 由 3.12.13 升至 3.12.16，torch_npu 由 2.10.0.post4 升至 post7（N23 服务端第 249 行、N30 第 392 行）。OSCAR 的 CANN 由 9.1.0 升至 9.2.1（O23 第 763 行、O30 第 764 行），原生 CANN 版本未知。OSCAR 核库哈希分别为 `739524f0…` 和 `5d1bddbe…`（第 780 / 828 行），编译缓存复用分别为 true、false（第 801 / 848 行）。两版复用了相同的旋转产物（第 795 / 842 行）。

## 移植范围与已有验证

工程从 `codex/oscar-perf-profile@79c5461e` 移植到 `vllm-v0.30-release`，移植提交为 `494bd26`。两个只读子模块分别固定到 vLLM v0.30.0（`ced6857afa0e`）和 vLLM-Ascend v0.30.0（`c09d3e20b9c4`）。v0.23 的源码结论以工程保存的历史参考为准，其中 GDN 路径含 PR12607。现场安装版本和补丁以各次服务启动记录为准。[参考版本清单](reference_manifest.md)

| 环节 | 从 perf 到 v0.30 的处理 |
|---|---|
| 启动与调度 | candidate 继续用 V1、TP4、16,384 token 预算、前缀缓存、目标模型 decode 图和三步 MTP 草稿 eager。显式插件白名单补入发行版的模型注册入口。 |
| 缓存与 MTP | 适配新的共享内存描述符、层偏移和步长。原生按需写时复制时，一并复制精确窗口和位置标签。插件沿用 release 的 GDN 分类与拒绝 token 长度修正，并在 Ascend 安装最终调度方法后接入。 |
| 内核与数值 | OSCAR 生产 Ascend C 核源码与 perf 逐字节一致，沿用 q1/q4 decode、C4/C16、BF16 QK/PV、FP32 softmax/LSE、合并后逆旋转，以及 recipe 3、K=.96/V=.92、FP32 metadata。 |
| 构建与验证 | `llm_deploy` 中两组专项回归分别通过 166 和 140 项。另建 Python 3.12、Torch 2.10.0+cpu、torch-npu 2.10.0.post7 环境，发行版专项通过 63 项。本机 CANN 9.3.0 编译、链接了 910B4 核库和扩展，核对了 68 项构建能力。上游镜像使用 CANN 9.2.1。 |

移植时，`llm_deploy` 全量 pytest 有 3,163 项通过、158 项失败、141 项跳过和 8 项 setup 错误。perf 基线在同一环境复现了相同的失败和错误。主机使用驱动桩，模型精度需按质量集结果判断。[README 的移植对照与验收口径](../README.md#验证范围)

## 问一：安装 candidate 会影响另一个原生 vLLM 服务吗？

> after init with `install_serve.sh --variant candidate`, is the native vllm service also modified?

**独立启动的原生服务默认走原生路径。** 安装脚本在当前 Python 环境注册 OSCAR 插件，并为 candidate 服务及其 worker 设置 `OSCAR_ENABLED=1`。插件在这些进程中安装钩子。独立进程关闭 OSCAR、统计和诊断开关后，运行时补丁数为零。

要在同一组卡和端口做对照，先退出 candidate，再从项目根目录执行 `bash scripts/serve_direct.sh --native`。原生入口在加载 vLLM 前设置 `OSCAR_ENABLED=0`。默认配置为 0–3 卡、8989 端口；若比较的是曾用 `--rear-cards` 启动的 candidate，原生入口应通过 `--config` 指向相同卡号和端口的配置。[启动入口](../tools/target_cli.py#L136) · [插件激活条件](../oscar_ascend/plugin.py#L1006)

## 问二：日志不能外传，怎样用本地 DeepSeek 提取判断原因所需的信息？

> compared with 0.23, at 0.30, original qwen3.8-27b increases its running batch size and prefix cache hit rate, resulting in decreasing e2e aisbench benchmark time in perf mode a lot. though oscar 0.30 also decreases its e2e time, but not that huge compared with its 0.23 version. I have both 0.30 and 0.23 benchmark and service logs for oscar and original vllm, but i can't pass them to you directly. give me a prompt so that i can feed into local deepseek 4.1 flash to extract important info from logs to you. i need you check why in 0.30, original vllm increases its batch size and hit rate, and which contributs to its huge e2e time decrease.

将同一负载的四份客户端日志分别与服务端日志配对，提取整轮墙钟、实际新算的 prompt token、队列有积压时的 Running，以及相同形状的步耗时。各发送并发和输入长度分别汇总。[可复制的中文提示词](#log-prompt)

## 问三：原生 v0.30 为什么能跑更大批量？是否减少了块填充？

> can you explain why 0.30 vllm can increase the native batch size, does it decrease the padding of the block?

**在这个模型的配置下，原生每个 GDN 页的空余空间由 384 KiB 降至 98 KiB。** 按 BF16、TP4、MTP3、每个 rank 一个 KV head、D256、内核按 128 token 对齐计算，块大小取默认值。每层每 rank 的 GDN 卷积状态为 `6 × 2,560 × 2 = 30,720 B`，SSM 状态为 `12 × 128 × 128 × 2 = 393,216 B`，有效状态合计 414 KiB。原生 FULL 每对 K、V 占 1,024 B/token。

| 物理量 | N23 原生 | N30 原生 | O23 / O30 candidate |
|---|---:|---:|---:|
| 混合池每页分配 | 817,152 B（798 KiB） | 524,288 B（512 KiB） | 817,152 B（798 KiB） |
| 分给 GDN 时，页内超出有效状态的字节 | 393,216 B（48.12%） | 100,352 B（19.14%） | 393,216 B（48.12%） |
| align 模式的 GDN 状态块 | 768 token | 512 token | 768 token |
| align 模式的 FULL 物理块 | 768 token | 512 token | 2,304 token |
| FULL 每 token/head | 1,024 B | 1,024 B | 144 B（INT2 和 metadata） |

N23 先将单独的 K 对齐到 SSM 大小，再为 K、V 和卷积状态分配公共页。N30 以 K+V 容量覆盖 GDN 状态，再向上对齐到内核块。每个驻留 GDN 页少用 286 KiB（35.84%）。同样 1,536 个原生 FULL token 则需两张旧页或三张新页，分别为 1,596 和 1,536 KiB，节省 3.76%。[历史 Ascend 对齐公式](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_config.py#L94) · [v0.30 混合页对齐](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/platforms/interface.py#L923)

现场 N23 服务端第 25–26 行报告 768 token 和 3.76%，N30 第 349–351 行报告内核块 128、attention 块 512 和 23.67%。`Padding mamba page size by ...%` 在两版中的口径不同，上述算例分别算得 `30/798 = 3.76%` 和 `98/414 = 23.67%`。表中的 48.12% 和 19.14% 则统一以**整张分配页**为分母。现场未打印物理页字节和页数。O23 第 829–830 行的 768 和 3.76% 是原生初始化输出。O30 第 1201、1379 行分别报告 KV 块 128 和调度器的 KV LCM 块 2,304。OSCAR 联合 checkpoint 的边界由下文适配代码与回归算例给出，日志未单独打印该值。

该负载的原生可用 KV 内存减少 0.26 GiB，token 容量增加 3.12%，有积压时平均 Running 增加 9.02%。前缀共享和请求完成次序也影响驻留数，这两项采样无法分离页填充的贡献。

OSCAR 继续使用 798 KiB 页预算。其 FULL 层在原生池上放置 INT2 历史和 BF16 精确窗口，后者连同位置标签占 333,336 B（64 个 sink 位置 + 256 个 recent 位置 + 3 个推测位置）。align 模式的一张 FULL 页展开为 18 个 128-token 内核块；none 模式为 2,688 token、21 个内核块。128 是计算和槽位映射粒度。前缀命中还须满足下文的 FULL/GDN 联合边界。[OSCAR 页布局与回归](../tests/test_release_cache_bridge.py) · [适配实现](../oscar_ascend/integration/cache_release.py)

## 问四：原生命中率提高，是回收和调度模块改进带来的吗？

> what about prefix cache hit rate? it also increases, is it because of improvements in the free and schedule module?

单机开启前缀缓存、MTP3 和 GDN align 时，要复用一个前缀，该位置的 FULL 页与 GDN 状态都须匹配且仍在缓存中。页保留、checkpoint 切分和计数时机分别影响以下指标。

| 变化 | 为什么会体现在命中率上 |
|---|---|
| 最后一个匹配块与预填充切分 | 历史 MTP/EAGLE 路径对相应 FULL 组丢弃最后一个匹配块，调度器也将最终可缓存的 GDN 位置回退一块。v0.30 针对单机的本地已验证前缀取消两处回退，能够在更靠后的位置形成和使用联合 checkpoint。即使没有发生淘汰，再次提交相同 prompt 也可能多命中一块。 |
| 共享前缀的分叉位置 | v0.30 发现 FULL 的匹配比 GDN 更长时，可以在检测到的共享边界切开预填充并形成状态。发现缺口的请求仍要补算；后续具有同一前缀的请求才有机会使用该状态。 |
| 空闲页的再分配顺序 | 两版都允许引用数归零的哈希页继续命中，直到它被重新分配。v0.30 把无哈希页统一放到空闲队列前端，把有哈希页放到末端。v0.23 的部分路径已这样做，但普通请求结束时可以把两种页都放到末端。请求周转、分配压力较高时，新顺序可以让有用的前缀活得更久。 |
| 统计时机 | v0.23 在查找时计数，当次准入失败、稍后重试也可能再次计数。v0.30 在成功分配、准入后计数。日志显示最近约 1,000 个请求更新中“命中 token 总数 / 查询 token 总数”的滚动值。重试样本的变化可使显示值升或降，不能用单个末值推算节省的工作量。 |

本组原生滚动命中率的时间均值由 0.04% 升至 3.52%（+3.48 个百分点）。普通单机即时释放沿用新的空闲队列顺序；延迟释放用于可能有重叠写入的 KV 消费端。日志缺少逐页淘汰和重用轨迹，无法区分回收、可读边界和计数时机的影响。现场未记录 KV 传输连接器。[单机查找规则](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L40) · [Ascend 的切分调整](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py#L69) · [空闲队列](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/block_pool.py#L770) · [旧版查找计数](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L228) · [新版准入计数](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py#L1202)

## 问五：OSCAR 的前缀命中率也提高了，它也受益吗？

> does it also benefit the oscar implementation? since it also increases the prefix cache rate

**OSCAR 也可复用更多前缀。** 两版使用原生 FULL 管理器和共享块池，在活跃请求期间额外持有最后一个可读 prompt checkpoint 的引用。O30 按原生单机规则选择可读边界、交回原生 splitter，并在准入时计数。两版的 FULL 物理页都是 2,304 token，精确窗口要求命中落在联合页边界。[管理器注册](../oscar_ascend/integration/specs.py#L108) · [checkpoint 选择与保留](../oscar_ascend/integration/prefix_checkpoint.py#L24) · [调度与释放钩子](../oscar_ascend/plugin.py#L335)

下表给出完整重放同一 prompt 时，第二次请求的可复用上限。算例为单机整页匹配、前缀缓存开启、MTP3、GDN align，无外部 KV 传输。假定第一次 prefill 已完成，对应的 FULL 页和 GDN 状态仍驻留。

| 重复 prompt 长度 | N23 | N30 | O23 | O30 |
|---|---:|---:|---:|---:|
| 2,000 token | 768 | 1,536 | 0 | 0 |
| 5,000 token | 3,840 | 4,608 | 2,304 | 4,608 |
| 5,000 token 中仍需新算 | 1,160 | 392 | 2,696 | 392 |

<a id="prefix-replay-5000"></a>

### 同一个 5,000-token 输入，为什么 v0.30 能复用到第 4,608 个 token？

完整重放时，最后一个输入 token 用于计算首个输出 token 的 logits，最多查询前 4,999 个。N23 含 6 个完整的 768-token 块，N30 含 9 个 512-token 块，两版 OSCAR 都含 2 个 2,304-token FULL 页。三者的最后一个完整边界都是 4,608。[vLLM 的查询长度上限](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/kv_cache_manager.py#L290)

| 第二次请求 | v0.23 开启 MTP 时可复用 | v0.30 单机本地可复用 | 比旧版少算 |
|---|---:|---:|---:|
| 原生 | (6 − 1) × 768 = 3,840 | 9 × 512 = 4,608 | 768 token |
| OSCAR | (2 − 1) × 2,304 = 2,304 | 2 × 2,304 = 4,608 | 2,304 token |

v0.23 的 MTP/EAGLE 查找会留出最后一个匹配块，prefill 调度也提前一块保存末个可读 GDN 状态。写入和查找共同限制同一恢复位置，表中只扣一次。v0.30 的 Ascend 单机路径允许保留本地已验证的 prompt 块，推测草稿位于请求自己的尾部。第一次请求可在 4,608 处切分并保存 GDN 状态，第二次可从该边界继续。[v0.23 的 FULL 查找](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/single_type_kv_cache_manager.py#L559) · [v0.23 的 GDN 切分](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L317) · [v0.30 的本地查找条件](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L40) · [v0.30 的 GDN 切分](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py#L69)

原生因此多复用 768 token。对 OSCAR，4,608 是第 2 张 FULL 页和第 6 个 768-token GDN 块的末端，多复用 2,304 token。两者在 v0.30 均需计算第 4,609 至 5,000 个 token，共 392 个，含最后一个 logits 输入。[OSCAR 联合边界计算](../oscar_ascend/integration/prefix_checkpoint.py#L24) · [本地查找与切分回归](../tests/test_release_prefix_checkpoint.py#L118)

在 2,000-token 算例中，N30 可复用三个 512-token 块，OSCAR 还未形成完整联合页。228 条现场请求中，OSCAR 的滚动命中率时间均值由 26.97% 升至 38.29%（+11.32 个百分点），KV 容量下降约 2.52%。这批日志缺少逐请求命中长度和所引用的统计 JSONL。

## 问六：原生 Qwen3.8-27B 的 E2E 收益，主要来自命中率还是算子？

> what about e2e improvement for native qwen3.8-27b, is it because of the bigger prefix cache hit rate or ops improvement?

**228 条请求的摘要不足以分摊缓存和算子的收益。** 原生平均 E2EL 缩短 5.500 秒，OSCAR 缩短 35.379 秒。下表按 v0.30 减 v0.23，列出客户端感知的变化。

| 客户端平均每请求变化（秒） | 原生 | OSCAR |
|---|---:|---:|
| 到首 token（TTFT） | −11.433 | −3.649 |
| 首 token 后（E2EL − TTFT） | 86.628 → 92.561（+5.933） | 171.245 → 139.515（−31.730） |
| 总请求时延（E2EL） | −5.500 | −35.379 |

原生有积压时平均多驻留 1.07 个请求，生成吞吐由 62.47 升至 64.08 token/s（+2.58%）。在 Running 12–16 桶中，按驻留请求摊算的生成吞吐由 5.38 降至 5.12 token/s（154 / 165 个样本）。平均 TPOT 由 169.5 升至 181.1 毫秒。

OSCAR 有积压时的平均 Running 由 23.90 降至 22.74，生成吞吐由 64.14 升至 74.76 token/s（+16.56%）。在 Running 24–28 桶中，吞吐由 71.2 升至 76.5 token/s，按驻留请求摊算为 2.83 → 3.07 token/s（146 / 70 个样本）。首 token 后缩短的 31.730 秒占平均请求时延降幅的 89.69%。每个 10 秒区间可交错执行 prefill 和 decode，采样不足以区分新算量和步时。四组 MTP 接受率分别为 42.85% / 43.09% / 44.41% / 43.30%。

旧参考 PR12607 已采用融合 GDN chunk 算子。v0.30 的部分 prefill 路径只读取、写回本批选中的状态行，也调整了卷积权重预打包。现场缺少实际选路、步形状、设备计时和逐请求排队、抢占或重算记录。[v0.30 GDN 分派](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/gdn.py#L776) · [按行读取状态](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/triton/mamba/state_index.py#L124)

三个客户端指标可从总量复算。整轮输出吞吐为 `116,736 / Benchmark Duration`，AISBench prefill token throughput 为 `9,316,977 / (228 × 平均 TTFT 秒数)`，包含请求等待。用 `228 × 平均 E2EL / Benchmark Duration` 可得平均在途请求约 30.93 / 30.98 / 31.64 / 31.56。请求时间相互重叠。`228 / 32 = 7.125` 只反映请求数与并发上限的比值。

若保留逐区间日志，v0.30 服务端 `Avg prompt throughput × 区间秒数` 的和可估算首次 prefill 的本地新算 token。该计数扣除本地命中和外部传入，不含抢占后的重复 prefill。计算时核对区间首尾、引擎重启、缺行、空闲日志抑制和舍入，另记覆盖缺口。跨版本对比还需核实 v0.23 的统计定义。[v0.30 吞吐累计与区间分母](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/metrics/loggers.py#L149) · [输入 token 分类](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/metrics/stats.py#L405) · [首次 prefill 取数条件](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/sched/scheduler.py#L999)

## 为什么其他数据集上原生可能提升更多？

数据集的共享前缀长度、复用间隔、实际新算量、输入/输出长度和到达并发决定了可利用的缓存和批量。同长度请求也可能在很早的位置分叉。按每个负载分别报告 `T23 − T30`、`1 − T30/T23` 和同版本墙钟，可保留这些差异。

<a id="operator-interfaces"></a>

## 910B4 上的 OSCAR candidate 哪些算子使用 V1 或 V2？升级有什么收益？

candidate 的零历史后缀使用 torch_npu 的 `npu_fused_infer_attention_score`（FIA V1），可在同形状下与 `_v2` 比较。混合注意力和 decode 使用 OSCAR 自定义核，内部调用 Ascend C `SoftmaxFlashV2`。扩展的 `abi_version() = 1` 则标记加载协议。这三个版本号各有独立含义。[candidate 预设](../tools/serving_variants.py#L105) · [扩展注册](../csrc/torch_bindings.cpp#L108) · [加载时的 ABI 检查](../oscar_ascend/ops/loader.py#L131)

### vLLM-Ascend 与 torch_npu 调用层

| 执行位置 | 现在调用什么 | 可否换 FIA V2，收益在哪里 |
|---|---|---|
| 主模型 eager prefill 的零历史请求后缀 | 旋转后的 BF16 Q/K/V 进入 FIA V1，使用因果 TND、累计序列长度和完整 LSE。 | 可比较同 GQA、D256 下的 FIA V2。V1 和 V2 都有 `.out`；相同输出缓冲可隔离算子差异，单独更换缓冲策略可评估临时分配及 LSE 拷贝。 |
| 符合 current-only 条件的首次 MTP 草稿步 | 复用上述 FIA V1 调用点；后续草稿、dummy 和 capture 走其他路径。 | 同一处迁移可覆盖满足条件的首次草稿步，短步应计入参数准备、调用及拷贝耗时。 |
| 带历史的混合 prefill、普通 decode 及后续 MTP | 默认 `native_current=False`，由 OSCAR CV 保留历史、精确窗口和当前 K/V 的 FP32 分量至合并。 | 这条路径没有可替换的 FIA 调用。迁移需保留多源合并精度和压缩历史的分块读取。 |
| 原生 GDN prefill、decode 和卷积状态更新 | prefill 可选 FLA、融合 chunk gated-delta-rule 或 Triton，decode 使用 recurrent gated-delta-rule，卷积使用 `causal_conv1d_fn/update`。 | GDN 更新递归状态。部分 release prefill 分支按本批选择状态行读写，实际路径和耗时由设备记录确认。 |

分支依据见 [current-only 准入与首次草稿](../oscar_ascend/integration/current_only_dispatch.py#L27)、[实际 FIA 参数与返回值校验](../oscar_ascend/integration/current_attention.py#L147)、[默认混合路径的 FP32 约束](../oscar_ascend/integration/impl.py#L103) 和 [release GDN 分派](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/gdn.py#L740)。

原生 `attention_v1.py` 的 FIA V2 分支用于可学习的 sink 权重。OSCAR 的 sink 保存真实 K/V token。candidate 依赖 Ascend V1 runner，FIA 版本选择发生在算子调用层。[原生 V1/V2 分支](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L887) · [OSCAR 对 runner 的要求](../oscar_ascend/plugin.py#L100)

### Ascend C 内核与 OSCAR 自定义算子

| candidate 算子或阶段 | 实际接口 | 迁移判断与逐项收益 |
|---|---|---|
| q1 / q4 decode | 两个入口共用 decode 核，在线 softmax 使用 `SoftmaxFlashV2<float,…>`，QK/PV 使用 `matmul::MatmulImpl`。 | 两种宽度均用 V2 在 KV 分块间更新 FP32 统计。 |
| C4 resident | `attention_cv_official_resident_cluster4_out`，内部使用 `SoftmaxFlashV2` 和 `MatmulImpl`。 | softmax 已用 V2。C4 自行控制 KV 驻留及簇内加载。 |
| C16 pipeline | `attention_cv_official_pipeline_cluster16_out`，内部使用 `SoftmaxFlashV2` 和 `MatmulImpl`。 | softmax 已用 V2。流水和分块由 C16 管理；三个核的 `MatmulImpl` 均无本工程已验证的 910B4 等价 V2 替换。 |
| Q/K/V 旋转、最终逆旋转 | PyTorch `torch.matmul(..., out=...)` 和 OSCAR 校验，K 另做 BF16 中心化。 | 调用点未选择 Matmul V1/V2。底层接口替换须保留舍入次序、预分配输出和图地址。 |
| `prepare_official_attention_tasks_out`、`store_aligned_int2_out` | 自定义扩展 ABI 1，分别准备任务、位置及写入 INT2、metadata、精确窗口和位置标签。 | 两者均无现成 ABI 2 对应项。迁移须实现原任务描述和页写入协议。 |
| `merge_lse_bf16_out`、`copy_validate_bf16_query_out` / `copy_validate_current_out`、`status_guard` | 自定义扩展 ABI 1，分别执行 FP32 多源 LSE 合并及 BF16 输出、复制校验和同流错误检查。 | 这些功能均无对应 V2 替换，多源合并需使用历史、窗口及 current 的分量。 |

核内调用可直接核对 [q1/q4](../csrc/kernels/attention_cv_official_decode.cpp#L570)、[C4 resident](../csrc/kernels/attention_cv_official_resident_cluster4.cpp#L1004)、[C16 pipeline](../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L1021)。自定义算子调用见[旋转、写回与逆旋转](../oscar_ascend/integration/official_math.py#L36)、[任务准备](../oscar_ascend/integration/impl.py#L209)和[多源合并](../oscar_ascend/integration/impl.py#L334)。

**FIA V2 的验证条件。** 在 910B4 上使用相同的 BF16、D256、GQA 头数、TND 累计长度和 `sparse_mode=3`，显式传入 `return_softmax_lse=True`，逐有效 token/head 核对输出与 LSE。V2 使用 `num_query_heads`、`softmax_scale`、`actual_seq_qlen`、`actual_seq_kvlen`。上游因果 TND 测试采用 MLA 形状。性能对照应分别使用主模型 prefill 和首次 MTP 的实际形状，统一两种 FIA 的缓冲策略。[V1 的 workspace 与输出接口](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L667) · [V2 的对应接口](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L739) · [上游 V2 因果 TND 测试](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/tests/e2e/nightly/single_node/ops/singlecard_ops/test_mla_dcp_dim0_stride.py#L151)

<a id="log-prompt"></a>

## 可直接交给本地 DeepSeek 4.1 Flash 的提示词

提供同一负载的四组客户端、服务端日志。文件较大时可按运行分批输入，最后合并结果。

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
