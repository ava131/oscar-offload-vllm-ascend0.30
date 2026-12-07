# Qwen3.8-27B 在 Ascend 910B4 上从 v0.23 到 v0.30 的性能问答

**现场观察。** 据用户反馈，升级 v0.30 后，原生 vLLM-Ascend 的运行批量和前缀缓存命中率提高，AISBench 整轮耗时明显下降。OSCAR 的命中率也提高，耗时也缩短，但相对其 v0.23 的降幅较小。四组客户端与服务端原始日志均保存在现场，本文尚未取得各组的耗时和计数器读数。

**目前能解释什么。** 原生 v0.30 的混合缓存页更小，同样的 GDN 状态占用更少空间。原生和 OSCAR 都能受益于 v0.30 对前缀查找、预填充切分和空闲页回收的改动。两者可复用前缀的粒度不同。上游算子执行路径也有变化。要判断哪项对现场提速贡献最大，需要把“少算了多少输入 token”“每步同时服务多少请求”和“相同工作量的一步快了多少”分别量出来。

## 移植范围与已有验证

工程从 `codex/oscar-perf-profile@79c5461e` 移植到 `vllm-v0.30-release`，移植提交为 `494bd26`。两个只读子模块分别固定到 vLLM v0.30.0（`ced6857afa0e`）和 vLLM-Ascend v0.30.0（`c09d3e20b9c4`）。下文把原生两版记为 **N23、N30**，把 OSCAR candidate 两版记为 **O23、O30**。v0.23 的源码结论以工程保存的历史参考为准，其中 GDN 路径含 PR12607；现场安装版本和补丁以各次服务启动记录为准。[参考版本清单](reference_manifest.md)

| 环节 | 从 perf 到 v0.30 的处理 |
|---|---|
| 启动与调度 | candidate 继续用 V1、TP4、16,384 token 预算、前缀缓存、目标模型 decode 图和三步 MTP 草稿 eager。显式插件白名单补入发行版的模型注册入口。 |
| 缓存与 MTP | 适配新的共享内存描述符、层偏移和步长。原生按需写时复制时，一并复制精确窗口和位置标签。插件沿用 release 的 GDN 分类与拒绝 token 长度修正，并在 Ascend 安装最终调度方法后接入。 |
| 内核与数值 | OSCAR 生产 Ascend C 核源码与 perf 逐字节一致，沿用 q1/q4 decode、C4/C16、BF16 QK/PV、FP32 softmax/LSE、合并后逆旋转，以及 recipe 3、K=.96/V=.92、FP32 metadata。 |
| 构建与验证 | `llm_deploy` 中两组专项回归分别通过 166 和 140 项。另建 Python 3.12、Torch 2.10.0+cpu、torch-npu 2.10.0.post7 环境，发行版专项通过 63 项。本机 CANN 9.3.0 编译、链接了 910B4 核库和扩展，核对了 68 项构建能力。上游镜像使用 CANN 9.2.1。 |

移植时的 `llm_deploy` 全量 pytest 结果为 3,163 通过、158 失败、141 跳过、8 项 setup 错误。逐用例对比，同一环境的 perf 基线也出现了这些失败和错误。主机只有驱动桩。上表是移植与主机验证记录；本文的现场性能判断只使用用户反馈的方向，尚无日志可核验 910B4 端到端收益或模型精度差值。[README 的移植对照与验收口径](../README.md#验证范围)

## 问一：安装 candidate 会影响另一个原生 vLLM 服务吗？

> after init with `install_serve.sh --variant candidate`, is the native vllm service also modified?

**答：独立启动的原生服务默认仍走原生路径。** 脚本在当前 Python 环境安装可被 vLLM 发现的 OSCAR 插件，给本次服务及其 worker 设置 `OSCAR_ENABLED=1`，在这些进程内安装运行时钩子。上游源码保持原样。在独立进程中，关闭 OSCAR 且未设置统计或诊断开关时，插件注册产生的运行时补丁数为零。

要在同一组卡和端口做对照，先退出 candidate，再从项目根目录执行 `bash scripts/serve_direct.sh --native`。原生入口在加载 vLLM 前设置 `OSCAR_ENABLED=0`。默认配置为 0–3 卡、8989 端口；若比较的是曾用 `--rear-cards` 启动的 candidate，原生入口应通过 `--config` 指向相同卡号和端口的配置。[启动入口](../tools/target_cli.py#L136) · [插件激活条件](../oscar_ascend/plugin.py#L1006)

## 问二：日志不能外传，怎样用本地 DeepSeek 提取判断原因所需的信息？

> compared with 0.23, at 0.30, original qwen3.8-27b increases its running batch size and prefix cache hit rate, resulting in decreasing e2e aisbench benchmark time in perf mode a lot. though oscar 0.30 also decreases its e2e time, but not that huge compared with its 0.23 version. I have both 0.30 and 0.23 benchmark and service logs for oscar and original vllm, but i can't pass them to you directly. give me a prompt so that i can feed into local deepseek 4.1 flash to extract important info from logs to you. i need you check why in 0.30, original vllm increases its batch size and hit rate, and which contributs to its huge e2e time decrease.

**答：先让本地模型配对每次运行的客户端和服务端日志。** 最有区分度的三项是每个成功请求实际新算的 prompt token、队列有积压时持续运行的请求数，以及在相同批量和上下文长度下的执行耗时。32K、64K 各自比较 N23/N30/O23/O30。实际输入输出量、请求顺序、预热和并发条件也要随表返回。文末附有[可复制的中文提示词](#log-prompt)，只需要回传脱敏汇总。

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

日志里的 `Padding mamba page size by ...%` 在两版中分母不同。该算例 N23 打印 `30/798 = 3.76%`，N30 打印 `98/414 = 23.67%`。表中的 48.12% 和 19.14% 统一以**整张分配页**为分母。比较现场配置时，优先取页字节数和实际状态字节数。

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

v0.30 的延迟释放针对可能有重叠写入的 KV 消费端；普通单机服务在即时释放路径上就能受益于上表的空闲队列顺序。要在日志中区分原因，可以对相同 prompt 比较两种情况。紧接前次请求就多命中，支持可读边界扩大；中间穿插许多其他请求后才出现优势，支持前缀在分配压力下驻留更久。[单机查找规则](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L40) · [Ascend 的切分调整](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py#L69) · [空闲队列](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/block_pool.py#L770) · [旧版查找计数](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L228) · [新版准入计数](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py#L1202)

## 问五：OSCAR 的前缀命中率也提高了，它也受益吗？

> does it also benefit the oscar implementation? since it also increases the prefix cache rate

**答：会。** OSCAR 使用原生 FULL 管理器、共享块池和准入计数器。O30 的插件按原生单机查找规则选择最后可读的联合边界，并将预填充交回原生调度器作最终切分。O23 和 O30 都会在活跃请求期间保留末个可读 prompt checkpoint 的额外引用，减少解码周转时过早失去 GDN 状态的机会。两版 OSCAR 的 FULL 物理页都是 2,304 token，精确窗口要求命中落在联合物理页边界。[管理器注册](../oscar_ascend/integration/specs.py#L108) · [checkpoint 选择与保留](../oscar_ascend/integration/prefix_checkpoint.py#L24) · [调度与释放钩子](../oscar_ascend/plugin.py#L335)

下表算的是**相同 prompt 再请求一次时，第二个请求的可复用 token 上限**。假设首个请求已完成相应预填充，所需页面和状态仍驻留，没有外部 KV 传输。为得到 logits，两版最多查询到 prompt 长度减一，再应用块边界和上述 MTP 规则。

| 重复 prompt 长度 | N23 | N30 | O23 | O30 |
|---|---:|---:|---:|---:|
| 2,000 token | 768 | 1,536 | 0 | 0 |
| 5,000 token | 3,840 | 4,608 | 2,304 | 4,608 |
| 5,000 token 中仍需新算 | 1,160 | 392 | 2,696 | 392 |

5,000 的例子中，O23 的上限为 `(floor(4,999/2,304) − 1) × 2,304`；O30 可用两张完整页。2,000 的例子中，N30 可以复用三个 512-token 块，OSCAR 尚未攒够一张联合页。因而即使 O30 在完整长前缀上改进很大，现场若常见较短共享前缀，N30 仍可能取得更大的整轮收益。表中数值均为源码算例；首个冷请求、淘汰、缺失 checkpoint 和到达顺序都会影响整轮命中率。[可读边界与原生切分回归](../tests/test_release_prefix_checkpoint.py#L118)

## 问六：原生 Qwen3.8-27B 的 E2E 收益，主要来自命中率还是算子？

> what about e2e improvement for native qwen3.8-27b, is it because of the bigger prefix cache hit rate or ops improvement?

**答：优先核对少算的 prefill 和持续批量，两者已有现场现象支持。当前信息不足以判定哪项占主导，也不足以给算子分摊耗时。** 前缀共享既减少新算 token，也可能释放准入空间。解码仍需读取完整上下文的历史 KV。整轮 E2E 同时受排队、批次利用率、每步耗时和 MTP 接受量影响。

| 要验证的解释 | 用现有日志作什么比较 |
|---|---|
| 前缀复用减少预填充 | 配对相同成功请求、顺序和预热条件，比较实际新算的 prompt token，按冷请求和有共享前缀的请求拆开。比较 TTFT 时同时看队列耗时。若共享请求显著少算、冷请求变化小，支持复用带来收益。 |
| 更多请求同时执行 | 比较 `Waiting > 0` 时的时间加权平均 `Running`、排队持续时间和输出 token/s。有调度明细时优先比较纯 decode 每步实际调度请求数。如果相同上下文和批量的步耗时接近，但大批量持续得更久，批量变化足以解释一部分吞吐提升。 |
| 相同工作量的执行更快 | 分别比较相近历史长度和新算 token 数的 prefill 步，以及相同 decode 批量、上下文、图模式和 MTP 接受情况的步。匹配后仍有加速，才有依据继续查算子、通信或调度开销；区分具体算子需要已有的同形状设备计时。 |

一个具体候选是 GDN prefill 的状态读写。工程的 v0.23 历史参考含 PR12607，已经调用融合的 chunk 算子。v0.30 会按硬件、可用算子和运行条件选择实现；其融合路径能只 gather/scatter 当前批次选中的状态行。卷积权重的预打包也有变化。源码可确认执行路径改变，现场实际选路和它占整轮的时间仍需日志或设备计时支持。[v0.30 GDN 分派](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/gdn.py#L776) · [按行读取状态](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/triton/mamba/state_index.py#L124)

同一批成功请求的三个计算口径如下：

- **整轮耗时降幅**为 `1 − T30 / T23`，**加速倍数**为 `T23 / T30`。T 取 AISBench 的 `Benchmark Duration` 并统一到秒。若只有 `Api infer task time elapsed`，四组另按该字段比较。
- **新算输入 token 减幅**为 `1 − F30 / F23`。F 优先取相同窗口内实测 computed prompt tokens，同时列本地命中、外部传入和重算量。如果只能用请求长度减首次准入缓存量，结果标记为“首次未命中 token”，另列重算和覆盖率。该比例只描述输入工作量，不能直接换算为 E2E 降幅。
- **有效输出吞吐**为 `成功请求实际生成 token 总数 / 整轮秒数`。MTP 接受率按同一窗口的 `Σaccepted / Σdrafted` 求得。客户端的平均 `E2EL − TTFT` 描述首 token 后的平均请求耗时；多个请求并发重叠，不能相加得到整轮墙钟时间。

<a id="log-prompt"></a>

## 可直接交给本地 DeepSeek 4.1 Flash 的提示词

上下文足够时给模型四组现有日志。文件较大时，每次只处理同一负载的一组客户端与服务端日志，最后合并四份结果。

```text
请用本地现有日志分析 Ascend 910B4 上 Qwen3.8-27B 的 AISBench 性能。
分组为 N23 原生 v0.23、N30 原生 v0.30、O23 OSCAR v0.23、O30 OSCAR v0.30。
我要判断原生 v0.30 的整轮耗时为什么下降更多，哪些证据支持前缀复用、持续批量或执行提速。

若有本地文件工具，请用解析器读取所有记录。若我分片粘贴，请等到 END RUN 再汇总。
分开处理每种输入长度（尤其 32K、64K）、每次重复、引擎重启、预热和实测。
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
   仅有滚动百分比时，只摘早/中/晚三条及时间，保留“无法确定整轮少算量”的结论。
5. 运行批量。在测量窗口内列采样间隔、覆盖时长、有积压的时长、Running 峰值；
   分别对服务活跃及 Waiting > 0 两种窗口算时间加权平均 Running。分早/中/晚列 Waiting、
   KV 使用率、生成 token/s、抢占/重算。若有逐步数据，列纯 decode 实际批量、步耗时、
   MTP 接受和草稿 token 总数。Running 是驻留请求快照；prompt 吞吐为零不足以判定纯 decode。
   每个引擎去重 TP rank 重复日志，按各自时钟划窗，不用未经校准的跨机时钟相减。
6. 输出。每个负载给一张四列表；原生与 OSCAR 各自计算跨版本节省秒数和加速倍数。
   对照冷请求与暖请求、同长度请求、同形状 prefill/decode 步，给样本数。列出
   “实测事实”“可解释这些事实的机制”“现有日志不能区分的因素”。只有聚合日志时
   保留不确定性，不给缓存或单个算子分摊整轮百分比，也不用四个 rank 的耗时累加。
```
