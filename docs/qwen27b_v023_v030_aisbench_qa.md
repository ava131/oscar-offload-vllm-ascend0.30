# Qwen3.8-27B 在 Ascend 910B4 上从 v0.23 到 v0.30 的性能问答

**不同数据集给出了两种升级结果。** 用户在其他数据集上观察到，原生 vLLM 从 v0.23 升到 v0.30 的 E2E 提升大于 OSCAR。对于这些数据集，已有现场观察，尚无逐组耗时、命中计数或执行计时。在 `32k_228/gsm8k.jsonl` 上，用户从八份现场日志提取的脱敏摘要则显示，**OSCAR 节省的整轮时间约为原生的 5.77 倍**。

在这 228 个请求上，原生从 1,833.06 秒降到 1,789.47 秒，节省 **43.59 秒（2.38%，1.024×）**。OSCAR 从 1,775.06 秒降到 1,523.67 秒，节省 **251.39 秒（14.16%，1.165×）**。同为 v0.30，OSCAR 比原生早 265.80 秒完成。原生平均首 token 到达时间缩短 **11.433 秒**，首 token 后的平均时间反而增加 **5.933 秒**。OSCAR 平均请求耗时缩短 **35.379 秒**，其中 **31.730 秒**来自首 token 后。两者的滚动前缀命中率均上升；缺少每请求实际复用量及同形状执行计时，无法判定缓存、调度或算子各贡献了多少秒。

## 四组现场实测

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

**答：先从同一负载四份客户端日志提取 `Benchmark Duration`，再配对服务端日志找原因。** 原问描述的方向在其他数据集有现场反馈。这次提供的 `32k_228` 摘要中 OSCAR 升级收益更大。归因时最有区分度的三项是每个成功请求实际新算的 prompt token、队列有积压时持续驻留的请求数，以及相同执行形状下的步耗时。每个数据集、输入长度和发送并发都应单独配对。[可复制的中文提示词](#log-prompt)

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

下表算的是**相同 prompt 再请求一次时，第二个请求的可复用 token 上限**。假设首个请求已完成相应预填充，所需页面和状态仍驻留，没有外部 KV 传输。为得到 logits，两版最多查询到 prompt 长度减一，再应用块边界和上述 MTP 规则。

| 重复 prompt 长度 | N23 | N30 | O23 | O30 |
|---|---:|---:|---:|---:|
| 2,000 token | 768 | 1,536 | 0 | 0 |
| 5,000 token | 3,840 | 4,608 | 2,304 | 4,608 |
| 5,000 token 中仍需新算 | 1,160 | 392 | 2,696 | 392 |

5,000 的例子中，O23 的上限为 `(floor(4,999/2,304) − 1) × 2,304`，O30 可用两张完整页。2,000 的例子中，N30 可以复用三个 512-token 块，OSCAR 尚未攒够一张联合页。现场 O23→O30 的滚动命中率时间加权均值从 **26.97% 升到 38.29%（+11.32 个百分点）**，同时报告的 KV 容量下降约 2.52%。这与同样的 2,304-token FULL 页能复用更靠后的边界相容。现场没有逐请求命中长度、命中/查询 token 累计量或所引用的 OSCAR 统计 JSONL，无法从该均值换算少算的 token 数。[可读边界与原生切分回归](../tests/test_release_prefix_checkpoint.py#L118)

## 问六：原生 Qwen3.8-27B 的 E2E 收益，主要来自命中率还是算子？

> what about e2e improvement for native qwen3.8-27b, is it because of the bigger prefix cache hit rate or ops improvement?

**答：要按数据集判断。在 `32k_228` 上，原生每个请求平均快 5.500 秒，可定位到首 token 更早到达。其他数据集上原生改善更大，仍需各自的 TTFT、命中量和步耗时才能区分原因。** 对同一批 228 个请求，用平均 E2EL 减平均 TTFT，可以得到首 token 到请求完成的平均时间。各行的变化量均按 v0.30 减 v0.23 计算。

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

跨数据集应逐个报告两种服务各自的 `T23 − T30`（节省秒数）和 `1 − T30/T23`（降幅），再单列同版本谁更快。三项回答的是不同问题。某数据集上原生升级降幅更大，单凭这一点还无法判断其 v0.30 绝对耗时或某个算子的速度。现有其他数据集的观察只确定了升级收益的方向，尚不足以给这些机制排序。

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
