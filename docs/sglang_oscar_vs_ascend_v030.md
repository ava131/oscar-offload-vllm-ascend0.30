# 官方 SGLang OSCAR 与 vLLM 0.30 Ascend OSCAR 的 FULL attention 对照

比较对象是 Qwen3.8-27B 的 16 个 FULL 层（第 3、7、…、63 层，编号从 0 开始）。模型共有 64 层，其余 48 个 GDN 层保存递归状态。每个 FULL 层有 24 个 Q 头、4 个 KV 头，头维 D=256。官方 SGLang 脚本默认 TP2，每个 rank 有 12 个 Q 头、2 个 KV 头。本仓 910B4 candidate 使用 TP4，每个 rank 有 6 个 Q 头、1 个 KV 头。下文的字节数均注明按行、头或 rank 计。源码基准为官方 `sglang-rebase@218d3ff303` 和本仓 `vllm-v0.30-release@42607f94`。[官方 27B 配方][recipe] · [本仓配置与页预算](../README.md#物理页与精确窗口)

## 1. BS=1、128K 时的性能差距

官方主表中，Qwen3.8-27B 在 B200 的 INT2 / BF16 为 **125.5 / 139.4 tok/s**，在 H100 为 **79.9 / 79.7 tok/s**。两列均为 **128K 上下文、batch 1 的 decode 吞吐**。B200 吞吐下降 9.97%，等价于每个输出 token 耗时增加 11.08%。这个数字包含整条生成路径。README 没有用它单独测量 pack/unpack 两个算子，也没有给所有模型设 10% 上限。同表 Qwen3-8B 的 B200 比值为 0.82×。[官方原始表][up-results]

### 910B4 上的 v0.23 单请求实测

这次运行采用 PD 合部。用户保存的 2026-11-16 AISBench 输出和少量服务端摘录包含 native 与 OSCAR 各一次成功请求，输入均为 **135,110 token**，输出均为 **512 token**，并发为 1。下面用 `Benchmark Duration` 计算整轮吞吐。两组 API task elapsed 为 38.28 s 和 67.30 s，包含额外的客户端开销。

| 客户端指标 | native v0.23 | OSCAR v0.23 | 差异 |
|---|---:|---:|---|
| Benchmark Duration | 37.5578 s | 66.4801 s | 多 28.9223 s，耗时增加 77.01% |
| 整轮输出吞吐（512 / duration） | 13.6323 tok/s | 7.7016 tok/s | **下降 43.51%** |
| 收到首 token 的时间（TTFT） | 29.7196 s | 56.0131 s | **多 26.2935 s** |
| 首 token 到末 token（E2EL − TTFT） | 7.8382 s | 10.4670 s | **多 2.6288 s** |
| AISBench TPOT | 15.3 ms/token | 20.5 ms/token | 每个后续 token 多约 5.2 ms，按显示精度约 +34% |
| 首 token 后按剩余 511 个 token 计算的平均吞吐 | 65.19 tok/s | 48.82 tok/s | **下降 25.12%** |
| AISBench 的 Prefill Token Throughput（输入量 / TTFT） | 4,546.16 tok/s | 2,412.11 tok/s | 下降 46.94% |

PD 合部下，prefill 和 decode 共用设备和调度。对这一个请求可以按客户端收到首 token 的时刻切分，两个区间都包含服务和传输开销。**首 token 前多用 26.29 s，占整轮额外时间的 90.91%。首 token 后每交付一个新 token 也平均多用约 5.14 ms**（用未取整的两个客户端区间除以 511）。前者解释整轮差距主要出现在哪里，后者衡量长上下文下持续生成的代价。只把首 token 后的速度提高到 native 水平，OSCAR 的整轮时间约为 63.85 s。只把首 token 前的时间降到 native 水平，后续吞吐仍只有 48.82 tok/s。

现有服务摘录中两边均出现 aclgraph replay，活跃采样均为 Running=1、Waiting=0、滚动 prefix hit=0.0%。OSCAR 的活跃样本显示 KV 使用率 9.3%，native 为 22.2%，分母是各自的池容量。两边区间 prompt throughput 均约 13.5k tok/s，采样值不足以代表完整 prefill。OSCAR 出现 TP0–3 的 MTP 日志，一次投机采样记录接受 166 / 草拟 279、平均接受长度 2.78，native 缺少配对采样。完整服务日志已不可得。这次数据能确定两个区间都慢，以及各自的秒数。逐块 shape、派发核名、预热状态和设备耗时均未知。以下用 v0.30 的源码解释哪些成本值得排查，历史观测保持标为 v0.23。

### 128K 单请求在 v0.30 中的执行路径

| 128K 单请求经过的阶段 | 本仓 candidate 实际做的工作 | 最值得核实的成本 |
|---|---|---|
| 首次冷 prefill | 若整段符合零历史条件，走 current-only FIA。仍需旋转、准备输出和为以后写 KV。此时没有旧 INT2 历史可解包。 | 首块已慢时，先看旋转、写核和 FIA 输入输出处理。 |
| 后续 prefill chunk | 同一请求前一块已经产生历史，即使跨请求前缀命中为 0，后续块也要读它。按 128K=131,072、预算 16,384 粗算，满额时共 8 块，后 7 块分别从 16K 到 112K 历史开始。实际块长还受调度和 checkpoint 对齐影响。带历史的步骤走自定义 CV，压缩历史、精确窗口和 current 各自产生 partial，再合并。 | 区分历史反量化、BF16 tile 发布、Cube 矩阵乘、softmax、成员状态读写和同步。关注 C16 **实际形成多少簇**以及余组跑了多少次单组路径。 |
| 稳态 decode / MTP | 小步 target 通常走 q4，后续单 query 草稿走 q1。每个新 query 仍要读取可见的长历史。单条请求无法利用更高 KV 容量多接入其他请求。 | 按 target/draft 分开比较设备步时、输出或接受 token 数、历史读取字节、split 并行度及 partial 合并耗时。若差距集中在这里，优先研究 q4/q1。 |

如果每块恰好 16K，后 7 块开始时已有的历史长度之和为 `(1+…+7)×16,384 = 458,752`。align 模式下，首块按 2,304-token 联合边界可取 16,128，因此八块只是满预算的理想下界。实际历史读量还取决于 query 分组、掩码和硬件缓存。已有 32K 单请求诊断曾在暖 16K prefill 记录到 C16 约 1,189 ms、整个 CV 约 1,200 ms，这是检查长输入 prefill 的依据，128K 各阶段占比仍需同形状记录。[联合边界切块](../oscar_ascend/integration/prefix_checkpoint.py#L142) · [已有 C16 诊断](c16_internal_breakdown_20261019.md)

在上述 8 个满块、单请求、S=1、无 padding 的理想例子中，本仓工作量模型对每层每 rank 数出 **1,399,552 对历史 QK/PV tile 运算**。C16 复用后要解包 **109,312 个 KV256 tile**。每个新 token 只写一次压缩记录。写端量化随新增行数增长，读端的反复展开与矩阵计算还随可见历史和 query 组数增长。以上是源码计数，对应的实际块长和耗时由现场决定。[可复算的工作量模型](../tools/analyze_long_context_work.py#L34)

**压缩后的 KV 仍要经过 Vector 和 Cube。** 以一个已有 131,072 个历史位置、当前只生成一个 token 的 FULL 层为例，本地单 KV 头按固定精度边界可见 130,753 行 INT2 和 319 行精确历史（64 sink、255 recent，本步新行另计）。若每行恰读一次，历史 K/V 载荷约为 `130,753×144 + 319×1,024 = 18.27 MiB`，全 BF16 为 128 MiB。Vector 解包后仍要把 BF16 tile 供给 Cube。q1 只有 6 个有效 Q 行摊销每个 tile 的发布、矩阵计算和同步，FP32 partial 还要归并。这个例子给出了潜在收益和可能损耗的位置，18.27 MiB 不含表项、标签、工作区及重复访问。[固定精度边界](../csrc/kernels/attention_official_tasks.cpp#L145) · [decode 读核][decode-local]

### TPOT 为何也可能退化

BS1 长上下文每个生成步增加的 K/V 很少，却要读取几乎整个可见历史。对 v0.30 代码有三项具体怀疑。

| 成本来源 | 本仓每步执行什么 | 怎样区分 |
|---|---|---|
| 历史拆位、反量化和操作数发布 | q4/q1 从页表找到历史行，Vector 分别恢复 K、V、按当前精度策略舍入，向工作区发布 BF16 tile。Cube 载入矩阵操作数做 QK/PV。每个 tile 只有少数新 Q 行使用。 | 对比匹配形状的 target 验证步与 later draft 的读核事件。拆位本身、BF16 发布、搬入 L1 和等待是不同阶段，仅统计原始 INT2 字节会漏掉后三者。[q4 的读取与重建](../csrc/kernels/attention_cv_official_decode.cpp#L298) · [Cube/Vector 交接](../csrc/kernels/attention_cv_official_decode.cpp#L234) |
| 有效并行度和归并 | 本仓三种来源各分配 S 个槽。长压缩历史可并行，窗口和 current 短。S 过小会延长单个历史任务，S 过大又会增加空任务、FP32 partial 和 LSE 归并。小 batch 下每个 KV 头只有少数独立 Q 行。 | 同时看非空历史 split 和 merge，而非单独最大化 split 数。官方 CUDA 的按来源分片和并行 Stage 2 给出了实际消融，详见第 7 节。[本仓 split 选择][local-split] · [本仓 merge][local-merge] |
| 每步固定成本与 MTP | Q 及 K/V 旋转、K 中心化、输出逆旋转和校验都落在生成路径上。MTP 每轮包含 target 验证和 draft 推进，一个轮次可能交付多个输出 token。 | 用完整 target/draft 轮次的墙钟时间除以实际交付 token 数。只有 OSCAR 一段接受率，无法在“每轮执行更慢”和“每轮交付更少”之间定量分摊。两边的流式 ITL 分别为 44.8 和 58.5 ms，它们描述到包间隔，不能直接充当逐 token 设备步时。[本仓旋转][local-math] · [q4/q1 选择][dispatch] |

因此这次比较有两个优化目标。降低长 prefill 的时间可以明显缩短这条 512 输出请求的 E2E，降低 q4/q1 的每步成本可以改善 TPOT，输出越长，该差距就会在更多生成步中累积。

## 2. 一个 token 如何进入 KV 缓存

两边都使用旋转后的 K/V。以本仓正式配方为例，Q 乘 `Rk`，K 先减去该 KV 头的均值，再乘 `Rk`，V 乘 `Rv`。精确窗口保存**旋转后、clip 前的 BF16**。压缩路径对 K、V 各自 clip 和量化。attention 合并各段的结果后才做输出逆旋转。本仓使用按头校准的 recipe 3，MTP 草稿使用单位旋转和零均值。官方支持按头矩阵、K 均值和单独的 Q/输出变换，具体取决于加载的 PT。两份代码的配置相近不能证明校准矩阵相同。[官方旋转与前处理][sg-rotate] · [本仓旋转、写入和逆旋转][local-math]

| 阶段 | 官方 SGLang，标准 mixed INT2 | 本仓 910B4 candidate |
|---|---|---|
| extend / prefill 写入 | sink 前 64 个位置进入共享高精度池。非末块其余新位置分配 INT2 槽。末块按逻辑位置把中段分给 INT2、最近最多 256 个位置分给 BF16。标准写核按槽类型屏蔽 INT2 写入。混合 tile 的加载、排序仍可能覆盖被屏蔽的行。 | attention 先消费旧窗口和本步的旋转 K/V，结束后写核为有效槽写 144 B 历史记录。需要精确保留的位置另写 BF16 K/V 和标签。同一位置可以同时有压缩版和精确版。负槽可在两次 K/V 量化之前跳过。 |
| decode 写入与迁出 | 单步为每个请求追加一个 BF16 recent 槽。请求到达迁出边界时，将最老一批 8 行转成 INT2，再更新 `req_to_token`。BF16 recent 环容量为 256+7=263。普通均匀量化迁出可将多个层放在一个 GPU grid 中，各层分别量化，复用同一组槽位置。 | 有效写入在本步完成压缩，sink 与 recent 另保留精确行。recent 写环含 3 个 MTP 预留位置。物理页快照、原生页引用及按需 copy-on-write 支持请求分叉、恢复与 MTP。 |
| 生命周期 | 统一槽号划分 INT2 与高精度区域，`slot < HP_OFFSET` 表示压缩槽。共享的 sink 与每请求私有 recent 具有不同的生命周期。该 mixed 路径要求关闭投机解码，decode 分配器只接受 `token_per_req=1`。 | vLLM 使用原生 block table。FULL 读写器把 128-token 虚拟块还原为物理页和页内位置。窗口标签检查该行的页内位置。合部部署保留 MTP3 和原生 GDN checkpoint。 |

源码入口见 [官方分配和迁出][sg-alloc]、[官方跨层迁出核][sg-flush]、[官方 mixed 路径启用条件][sg-gate]、[本仓写核][local-store] 和 [精确窗口布局][local-layout]。

## 3. 量化、pack 和各组件布局

**量化决定 2 bit 的值，pack 决定这 2 bit 放在哪里。** D=256、每头一组、均匀量化时，每个 token 的每个 KV 头独立产生一套 K 参数和一套 V 参数。对一行旋转后的 BF16 值取绝对值，按升序选 `min(floor(r×256),255)` 处的阈值，按阈值对称裁剪。本仓默认 K 的 `r=.96`、V 的 `r=.92`，对应从零开始的第 245、235 项。设裁剪后的最小和最大值为 `a,b`。两边的普通写入都计算 FP32 的 `s=max(b−a,1e−8)/3`、`z=−a/s`，取 `x/s+z+0.5` 的整数部分作为编码。本仓还显式检查有限性并把编码限在 0 到 3。[官方普通写核][sg-pack] · [本仓量化器][local-quant]

**官方自己的两条写路径也有数值差异。** 普通 extend 写核排序后选中实际存在的阈值。D256 的 decode 迁出核在数值区间做 8 轮二分，按超过候选阈值的元素个数缩小区间。所得阈值可能落在两个 BF16 值之间，进而改变 scale 和编码。本仓普通写入使用 `Sort32` 和归并排序选择精确次序统计量。移植时可以独立借鉴多行并行，保留当前 clip 结果。[官方迁出阈值][sg-flush-clip] · [本仓量化器][local-quant]

| 组件（D256） | 官方 SGLang | 本仓 910B4 |
|---|---|---|
| K 码、V 码 | 每层两张独立 `uint8[S,H,64]` 表，S 为压缩槽数，H 为本地 KV 头数。单侧第 j 个字节低到高存通道 `j,j+64,j+128,j+192`，j=0…63。 | 每个 token/head 一条连续记录，字节 `[0,64)` 为 K、`[64,128)` 为 V。单侧有 32 个小端 uint16，第 j 个字低到高存通道 `j+32b`，b=0…7。 |
| 量化参数 | K、V 各有一张 `[S,H,2]` FP32 表，末维为 scale、normalized zero。 | 同一行字节偏移 128、132、136、140 依次为 `K_s,K_z,V_s,V_z`，均为 FP32。GM 有效行宽 144 B，写核 UB 暂存行距 160 B。 |
| 精确窗口 | K、V 独立 BF16 表。共享 HP-prefix 槽和请求私有 recent 环位于高精度区域，另预留图 padding 槽。逻辑位置通过请求槽表定位。 | 每物理页有 `64+256+3=323` 行。单头每行 K/V 各 512 B，外加 8 B 位置标签，合计 333,336 B/页。 |
| FULL 与 GDN | 16 个 FULL 层分配压缩/精确 K/V。48 个 GDN 层另有按层和状态槽组织的 conv、temporal 张量，由请求到状态槽的映射和 extra buffer 管理。 | 每层底层视图依次为所有页的 conv、SSM、padding 区。此模型每页预算 30,720+393,216+393,216=817,152 B。GDN 使用 conv/SSM。FULL 在对应视图的 SSM 区存 `2304×144=331,776` B 压缩历史，在 padding 区存精确窗口。 |

例如一侧通道 32 的编码为 1、其余全为 0。官方写入字节 32 的值为 `0x01`。本仓写入字节 0 的值为 `0x04`。两个读核都能还原通道 32，交换原始缓存则会读错通道。每行压缩载荷都为 `64+64+16=144 B`，单头 BF16 K/V 为 1,024 B。`1024/144≈7.11` 衡量这条记录的压缩比，整模型容量还受到窗口、GDN、页填充和并行布局影响。[官方物理张量][sg-pool] · [官方 GDN 状态池][sg-gdn] · [本仓打包][local-pack] · [本仓页布局][local-layout]

<a id="prefill-decode-flow"></a>

## 4. 从前缀查找到生成结束，两边怎样执行同一请求

**前缀命中长度**指请求入场时复用的 token 数。**本步历史长度**指本次 attention 开始时已有多少位置可读，包括复用的前缀、本请求先前算完的 prefill 块和已经提交的生成位置。冷请求即使跨请求命中为 0，在 decode 时也可以有 128K 历史。下表跟踪合部服务的真实输入。HP 表示高精度 BF16 槽。[官方请求匹配][sg-lookup] · [本仓 checkpoint][local-apc] · [本仓任务范围][local-tasks]

### 4.1 Prefill 到首个输出 token

| 步骤 | 本仓 vLLM 0.30 / 910B4 | 官方 SGLang 27B / standard mixed |
|---|---|---|
| 1．查找前缀、恢复状态 | vLLM 查原生 hash/block，按可恢复的 FULL 页、精确窗口和 GDN checkpoint 确定命中深度。命中时取得页引用，从该位置给新增 query 分块和分槽。未命中则从位置 0 开始。 | radix 查可共享的 sink 和压缩历史，避开请求私有 recent 环，并检查 GDN 状态。将复用的槽号写入请求槽表，为新增位置分配 HP 或 INT2 槽。两边都要为新的 logits 留出计算位置，即使整个 prompt 相同也可能需要计算一段页尾。[官方槽分配][sg-alloc] · [匹配上限][sg-cap] · [本仓联合边界][local-apc] |
| 2a．**冷首块**，本步历史为 0 | 若属于合格的真实 eager prefill 批尾，先校验零历史与有效行，旋转 Q/K/V，再用 TND current-only FIA 计算块内因果 attention。若批内位置或执行模式不满足条件，常规 CV 的历史任务为空，current 仍需计算。 | 旋转本步 Q/K/V，按槽类型写入当前 K/V。整批无前缀时，恢复函数直接返回空 K/V。若同批其他请求有历史，仅本请求取零行前缀。稠密 attention 直接使用本步旋转后的 BF16 K/V。[本仓零历史判定][current-plan] · [官方写入顺序][sg-ext-write] · [官方空前缀][sg-empty] |
| 2b．**命中后的第一块**，或**未命中请求的后续块**，本步已有历史 | 仅对新增位置产生 Q/K/V。压缩历史、精确 sink/recent、本步因果 K/V 分成三类任务。按本步 query 长度和阶段选核，符合条件的历史组走 C4/C16。精确历史取自页快照，本步 current 直接取旋转输入。各路产生 FP32 partial/LSE 并合并。 | 每层根据本次历史槽索引分别恢复 K/V。HP 直接取 BF16，INT2 拆位后用 FP32 `(code−z)×s` 重建，再舍入。逐请求拼接历史与本步 BF16 K/V，按实际 Q/K 长度及因果掩码调用 FA3、FlashInfer 或 SDPA。current 直接取旋转输入，省去了从刚写入的 INT2 槽重读。[本仓三路计算][local-impl] · [官方前缀重建][sg-rebuild] · [官方稠密计算][sg-ragged] |
| 3．完成本层、分块续算、采样首 token | 在旋转域完成 attention 后逆旋转，再为有效 K/V 写入 INT2 历史，并为需要保留的位置写 BF16 快照和标签。先读后写可以防止本块覆盖仍要读取的旧 recent。GDN 走原生路径。 | 本层的槽写入在稠密 attention 前完成，输出在 attention 后逆旋转。非末 prefill 块将 sink 以外的新位置分给 INT2，末块再保留 recent。两边都在下一块沿用本请求已算完的历史，在最后一个 prefill 块取得用于采样首个输出 token 的 logits。[本仓读写次序][local-impl] · [官方分块规则][sg-alloc] · [官方结果处理][sg-first-token] |

### 4.2 首个输出 token 之后的 decode

| 场景或步骤 | 本仓 vLLM 0.30 / 910B4 | 官方 SGLang 27B / standard mixed |
|---|---|---|
| **请求入场时零命中** | 常规 decode 第一步已有该请求完整的 prompt 历史，从本请求建立的压缩页和精确窗口读取。 | 请求槽表已指向 prefill 写入的槽，后续从这些 HP/INT2 槽读取。很短的 prompt 可只有 HP 历史。 |
| **请求入场时命中前缀** | block table 中同时可见共享前缀、请求自己的后缀和已提交的生成位置，按当前精度边界读取。 | 共享 sink/压缩槽与本请求后缀共同构成逻辑历史，recent 环归本请求持有。两边的 decode 都根据当前已分配的页或槽工作，每个新输出 token 无需再做一次入场前缀匹配。[本仓历史任务][local-tasks] · [官方 decode 索引][sg-indices] |
| 1．准备新位置和 Q/K/V | 普通 target 小步或 MTP 验证可走 q4。首轮 draft 仅在合格的 prefill 阶段有零历史 FIA 分支，其余按本步形状选核。后续单位置 draft 走 q1。按有效行与 slot 准备任务并旋转 Q/K/V。 | 常规 decode 为每个请求追加一个 HP recent 槽。迁出计数到界时，先将旧 8 行量化并更新映射。每层先将新位置的旋转 K/V 写进 HP，再旋转 Q，读取含新槽的序列。[本仓派发][dispatch] · [官方 decode 分配][sg-decode-alloc] · [官方写入入口][sg-decode-entry] |
| 2．读历史、计算、归并 | q4/q1 从带状 INT2 记录拆出 K/V，按 `fp32_metadata` 在 FP32 计算 `(code−z)×s` 再舍入 BF16。另读旧精确窗口，按因果位置使用本步尚未写缓存的 current。三路 FP32 partial/LSE 合并后逆旋转。 | grouped decode 让共享 KV 头的 Q 头一起处理一个历史 split。INT2 在核内解包，普通 grouped uniform 路径可在 Q dtype 中应用 scale/zero。HP 路直接读 BF16，包括刚写入的当前行。满足条件时 HP/INT2 共用一次 Stage 1 启动，Stage 2 归并，随后逆旋转。[官方 grouped 读核][sg-decode] · [本仓解包][local-unpack] · [官方 decode][sg-decode-main] · [官方融合条件][sg-fused] |
| 3．本层写入、提交与下一步 | attention 读完旧窗口后才写本步有效 K/V。MTP 依原生接受/拒绝协议决定实际提交和交付的 token，后续步沿用相应的位置与状态。 | 本层的当前行已在 HP 槽中。采样每步推进一个位置，下一步复用更新后的请求槽表。请求结束时，各自的缓存管理器按所有权与共享引用释放资源。[本仓写入][local-impl] · [官方按层写入][sg-decode-write] · [官方 mixed 启用条件][sg-gate] |
| **若进入单步时确实没有任何旧位置** | 在 target decode 模式下，压缩历史与窗口范围都为空，小步 CV 只算 current。相同的单行若属于合格的零历史 eager prefill，则按上表走 FIA。 | 普通服务由 prefill 采样首个输出 token。若考察 decode 接口的单行边界，当前 HP 槽写入后只有它参与 attention。有效区间由索引指针决定，图缓冲的分配长度不能说明存在 INT2 历史。[本仓阶段门][local-stage] · [官方 decode 入口][sg-decode-entry] |

**32K 算例。** 若请求入场时可复用 25,344 个 token，prefill 从余下 7,424 个位置开始，零命中则需计算全部 32,768 个位置。处理首个已采样 token 时，两条路径都能关注之前的 32,768 个位置。前缀命中省去前缀位置本身的重算，后续新 query 仍需访问它们。第 5 节按相同后缀比较解包次数，第 6 节推导两边的命中上限。官方另提供可选的 64-token FOSCAR paged decode，27B 默认配方使用上述 standard mixed 路径。[可选 FOSCAR 页布局][sg-foscar]

<a id="grouped-ops"></a>

## 5. 两个实现中的成组算子逐项对照

### 5.1 同一批新 query，各走哪个 attention 核

本仓 27B candidate 的 CV 读核有四个派发入口。**C4/C16** 把同一请求的若干个 query 组放在一起处理压缩历史。一个组最多容纳 128 个矩阵行，每个 token 对应 6 个 Q 头，因此一组最多有 `floor(128/6)=21` 个新 token。**q4/q1** 的数字直接指一个任务能处理的新 token 数，二者共用 M32/KV256 解码核模板。官方 SGLang 的标准 mixed extend 和单 token mixed decode 分别沿其他维度组织工作。[本仓派发映射][local-map] · [q4/q1 模板实例][local-owners] · [官方 extend][sg-extend] · [官方 decode grid][sg-group-grid]

| 本仓路径和分组条件 | 本仓怎样计算、复用哪些数据 | 官方 SGLang 如何完成相同的工作 |
|---|---|---|
| **C4 resident**，`attention_cv_official_resident_cluster4_out`。4 个完整组共 84 个新位置。成员须同请求、同 KV 头、同 split，覆盖同一非空历史区间，且区间终点到达本步已有历史末端。 | Vector 为 4 组展开并发布同一个至多 256 行的历史 K/V tile。Cube 将 K、V 同时保存在两个 L1 槽，按 `QK0,QK1,PV0,QK2,PV1,QK3,PV2,PV3` 穿插计算。两份 score 槽轮换，P 保存在各成员自己的 Q 工作槽后半区。每组单独维护 softmax 和输出。[成员判定][c4-members] · [C4 乘法循环][c4-loop] | 对相同的带历史 extend，先按前缀索引条目和 KV 头恢复 K/V，再把整段新 Q 与拼接好的 BF16 K/V 交给稠密后端。相隔 84 个新位置不触发额外一次 OSCAR 前缀恢复。不同 query tile 仍可能再次读取已展开的 K/V。[恢复核][sg-prefix-entry] · [拼接与调用][sg-ragged] |
| **C16 pipeline**，`attention_cv_official_pipeline_cluster16_out`。host 在本步最大 query 长度至少 8,192 时选此入口。设备检查同历史区间的 16 个完整组（336 个新位置）。 | 先载 K 供 16 组 QK，再载 V 供 16 组 PV，4 对信号交接 score/P。Vector 交替准备两个 KV tile。每成员的 softmax 统计可驻留 UB，FP32 输出累计在相邻 tile 间仍有工作区读写。[C16 Cube][c16-cube] · [C16 Vector][c16-vector] | 同一条标准 extend 路径也覆盖长 query。FA3 接收每请求的 Q/K 累计长度，FlashInfer ragged 接收长度、头数及因果参数。稠密库决定内部 query tile 和片上复用范围。只有 SDPA 后备在此层代码中显式切 Q，默认每次最多 1,024 个位置，尾块取实际长度。[后端分派][sg-ragged] · [SDPA 尾块][sg-sdpa] |
| **C1 核内独立组**。无法成簇的历史组、零散尾组，以及精确窗口和 current 任务。GQA6 的普通短 prefill（例如最大 query 长度 5–83）的 C4 入口也可只执行独立组。 | 同一组内仍复用 GQA 的 KV，组与组之间分别处理各自的 tile。C4/C16 都保留该循环，因此看到 C16 算子名不能推出所有 query 都获得了 16 组复用。[短组映射][local-map] · [核内普通任务][local-c1] | 对同一段短 query 或不满尾组的请求，按该请求的实际长度截取 BF16 前缀和 current，用因果关系限制当前位置能看到的键。标准路径没有额外的 OSCAR C1 回退调用。[官方 extend][sg-extend] |
| **q4 target / 小步**，`attention_cv_official_decode_out`。本步每请求最多 4 个位置，含 MTP3 的 target 验证。普通主模型单位置也可走 q4。 | `OwnerTile=4`，每个 KV 头最多 4×6=24 个有效 Q 行共享历史 tile，按各位置的因果边界计算。长 INT2 历史走双缓冲，Vector 为下一 tile 准备 K/V，Cube 执行 QK/PV。窗口和 current 按各自来源读取。[派发][dispatch] · [历史流水][local-q-pipe] | 标准 mixed decode 每个请求每步接收 **1 个**新位置，按请求、Q 头组、KV split 分工。该配置关闭投机解码，缺少一次验证 4 个位置的同配置入口。若输入的是 4 个已知的 extend token，走上方稠密 prefill。连续生成 4 个 token 则涉及逐步采样，两种工作量须分开。[官方分配][sg-decode-alloc] · [投机开关][sg-gate] |
| **q1 later draft**，`attention_cv_official_decode_q1_out`。后续草稿阶段且本步最大 query 长度为 1。 | `OwnerTile=1`，每个任务处理一个新位置、6 个有效 Q 头行。保留 q4 的历史流水，改为按单位置分配工作，便于将不同请求分散到多个核。[q1/q4 实例][local-owners] · [派发][dispatch] | 最接近的计算形状是普通单位置 decode。同一个 KV 头供 6 个有效 Q 头读取。CUDA 头 tile 可补到 8 并屏蔽多余行。其余并行来自请求和历史 split。官方此步生成正式 token，本仓 q1 推进草稿。比较 TPOT 应按最终交付 token 计数。[官方头分组][sg-group-grid] · [头 tile 约束][sg-head-tile] |
| **零历史 current-only FIA**。真实 eager prefill 或合格首轮 draft 的零历史批尾，通过元数据和设备校验。 | 对批尾按各请求长度调用原生 TND FIA，直接处理本步 BF16 Q/K/V，随后逆旋转并写缓存。若批首有历史请求，先按常规 CV 路径处理它们。[本仓批尾分派][current-suffix] | 零历史时标准 extend 返回空的前缀 K/V，直接以当前段作为稠密 attention 的 K/V。与 C4/C16 相同，后端通过各请求的 Q/K 长度划分边界。[空前缀分支][sg-empty] · [官方 extend][sg-extend] |

### 5.2 其余成组操作如何对应

| 分组的对象 | 本仓 910B4 | 官方 SGLang 27B |
|---|---|---|
| **请求与有效行** | 合格 eager 混合批按请求边界拆为批首短请求（各 ≤4 个位置、合计 ≤128）和含长 query 的后段，分别派发 FULL attention。合格 later draft 可把 padding 缓冲缩为每请求 1 个实际行，保留原 CV 分片预算。图捕获和 dummy 路径受单独约束。[混合批拆分][mixed-split] · [later draft 行压缩][compact-mtp] | extend 用累计长度把多个请求合到一次变长 attention 调用。decode grid 保留独立的请求轴。不同请求即使指向同一物理页，标准前缀恢复仍按各自的索引条目工作。[变长调用][sg-ragged] · [前缀恢复][sg-prefix-entry] |
| **任务、索引和层间复用** | prepare 按请求、KV 头、三类来源、split 建任务，负槽截断连续有效行组。在满足条件的同一 eager forward 内，多个 FULL 层可复用准备好的任务或槽位。[任务生成][local-tasks] · [复用条件][local-prepare] | decode 按 HP/INT2 划分槽位，支持按 512 个位置分块计数、前缀和与 scatter，形成各层使用的两路索引。规模条件不满足时走顺序构建。共享的是索引，每层的 K/V 各自读取。[官方索引构建][sg-indices] |
| **按历史区间分片、跨来源归并** | 压缩历史、精确历史、current 各预留 S 个 split，产出 FP32 partial/LSE。每个 `(token,Q头)` 单独按 split 顺序归并，写最终 LSE 和状态，再做输出逆旋转。[选择 S][local-split] · [归并][local-merge] | HP 和 INT2 各有索引和 split 数。满足条件时两类 Stage 1 程序共享一次 launch，各自产生 partial，同一 Stage 2 归并。CUDA 快速 Stage 2 在无需对外输出 LSE 时可沿 D 每 16 维分片。[Stage 1][sg-fused] · [Stage 2][sg-stage2] |
| **批量读取 Q、发布结果与旋转** | C4/C16 的 mask=15 同时启用成员 softmax 统计驻留、softmax tiling 缓存、批读 Q、批量发布 partial/LSE，另启用累计值延迟初始化。Q/K/V 的旋转可给 attention 和写核共用。[本仓 mask][mask] · [旋转][local-math] | mixed extend 预旋转后为写缓存和 attention 共用 K/V。decode 可按 token 行、Q 头批量执行 Q 旋转与输出逆旋转。稠密 prefill 库内部的 softmax 调度由后端决定。[官方输入复用][sg-ext-write] · [小行数旋转][sg-fastrot] |
| **量化分组、pack 与连续写** | D256 时每个 `(token,KV头,K或V)` 各自量化。写核在一个 tile 里最多处理 8 条记录，跳过负槽，可将同页相邻记录合为一次压缩历史 DMA。相邻行仍各有独立 scale/zero。[本仓 writer][local-store] | 普通写核以 `(token块,KV头)` 并行，每行独立量化。decode 按请求将最老 8 行从 BF16 迁出，多层共享迁出槽计划，再各自编码。另有可选 FOSCAR 按物理页去重、展开再 gather 的路径，27B 默认使用标准池。[普通写核][sg-pack] · [跨层迁出][sg-flush] · [可选页重建][sg-foscar-rebuild] |

**运行时如何识别这些路径。** `OSCAR_TRACE_DIR/worker-<pid>.jsonl` 中的 `attention_dispatched.cv_operator` 给出本次选核。若有与该生产核、同次调用对应的 `cluster_stats`，其中 `eligible_clusters`、`grouped_leaders`、`shared_history_kv_tiles` 可区分选核与实际成簇。已有 C4 探针展示这些计数的定义，使用的是旧 C4 入口。`avoided_history_kv_loads` 按逻辑 tile 计数。写端 `ATTENTION_OPT` 的 opt4 只计压缩历史写 DMA。[选核事件](../oscar_ascend/telemetry.py#L33) · [聚簇探针](../tools/probe_history_reuse.py) · [写端计数][old-runs]

源码中还保留 fast/striped、window-range/balanced、bundle/MDL/hybrid-L1、member-pipeline/L1-reuse、BF16/aligned/control、official 基础/finite/perf 及 pipeline C4 等实现或派发中间名。部分名称参与形状分派后再映射到上表四个最终 CV 入口，其余仅供其他配置或对照实验使用。研究用 request-window 读核还需要单独的存储格式。统计一次请求的开销时应以最终入口和设备执行分支为准。[算子族与最终映射][local-map] · [candidate 开关](../tools/serving_variants.py#L142) · [研究格式读核](../oscar_ascend/integration/cache_storage_ops.py#L10)

### 5.3 同一个 32K 请求在 C4、C16 与 SGLang 上的工作量

取已有历史 **25,344**、本步新增 **7,424** 的同一请求，按一层、一个 KV 头计算。假定所有行有效、S=1、历史页驻留。新 query 形成 `ceil(7,424/21)=354` 组。压缩历史任务扫描候选区间 `[64,25,344)`，每组跨 `ceil(25,280/256)=99` 个 KV tile。精确 recent 对应位置在该来源中由 mask 屏蔽，精确窗口和 current 的计算另计。[三类来源范围][local-tasks] · [工作量算法](../tools/analyze_long_context_work.py#L33)

| 同一请求所在的批次和路径 | 该请求的历史解包工作 | 可复用的范围 |
|---|---|---|
| 本仓，仅调度这 7,424 个位置，选 C4 | 88 个完整四组簇，余 2 组独立处理。逻辑 K/V tile 展开 `(88+2)×99=8,910` 次。 | 每个完整簇覆盖 84 个新位置。 |
| 本仓，若同批另一个带历史请求有 8,192 个新位置，且两者实际进入同一 CV 调用，选 C16 | 对原请求形成 22 个完整十六组簇，余 2 组独立处理，展开 `(22+2)×99=2,376` 次。原请求的历史 QK/PV tile 对数在两种分派下同为 `354×99=35,046`。 | 每个完整簇覆盖 336 个新位置。另一个请求改变 host 选核，不与原请求共享成员。 |
| 官方 SGLang，上述任一批次中的原请求 | 按该请求的 25,344 个前缀索引条目恢复一份 BF16 K/V，HP 条目直接读取，INT2 条目才拆位。该份 K+V 有效载荷为 **24.75 MiB**。与 current 拼接后的 32,768 行 K+V 为 **32 MiB**。 | 这份展开结果供该请求本步全部 7,424 个 query 使用。稠密 kernel 实际读取 BF16 的次数取决于后端分块与缓存。[K/V 恢复和拼接][sg-extend] |

C16 相对 C4 减少了这个例子里的重复解包，代价是维护更多成员状态。SGLang 进一步扩大了恢复结果的复用范围，同时付出整段 BF16 临时存储和拼接的代价。表中给出的是计算次数与张量载荷，设备延迟还取决于矩阵计算、同步和内存读写。对 TPOT，应比较第 5.1 节的 q4/q1、有效 split 和最终交付的 token 数。

## 6. 前缀命中如何改变工作量

SGLang 的 radix 按 token 序列查找可共享的 sink 和已提交压缩历史。对长度为 L 的查找键，mixed 模式还按页向下取整，将共享深度限制在 `min(L,max(64,L−256−7))` 以内，以便恢复请求保有自己的 BF16 recent 窗口。随后还要找到兼容、驻留的 GDN 状态。这个上限按本次查找键计算，不能对两个请求的任意公共前缀一律扣 263。本仓使用 vLLM 的 hash/block 查找，额外保留可恢复的联合 checkpoint 引用。27B align 配置的 GDN 边界为 768、FULL 物理页为 2,304，联合对齐单位为 2,304。两边均可能因驱逐、检查点缺失或最后 token 的重算要求缩短命中。[官方 radix 上限][sg-cap] · [官方 Mamba 组件][sg-mamba] · [本仓联合 checkpoint][local-apc]

**32K 算例。** 每条输入 32,768 个 token，60% 的请求各与已处理请求共享前 80%（约 26,214 个 token），其余请求无共享。忽略页对齐和驱逐，整个数据集按 token 计的理论命中率为 **48%**。假定这 26,214 个 token 已算过、对应页和 GDN 状态均可用，则有以下上限。

| 恢复条件 | 单个有共享前缀的请求最多能跳过 | 该请求至少还需计算的新位置 |
|---|---:|---:|
| SGLang，仅看 BF16 mixed 配置的 8 行页边界 | 26,208 | 6,560 |
| SGLang，若本次实际 GDN checkpoint 网格为 64 且该处状态可用 | 26,176 | 6,592 |
| 本仓 2,304-token 联合边界 | 25,344（11 页） | 7,424 |

本仓在这些假设下的数据集 token 命中率上限为 `0.6×25,344/32,768≈46.41%`。SGLang 的实际 GDN 网格和可用深度要从运行配置及状态树确认。命中减少了新 query 的数量，剩余每个 query 仍要关注命中的历史。SGLang 若把 26,176 个历史位置完整展开，单层、单 KV 头的一份 BF16 K+V 约占 25.56 MiB，逐请求拼接还可能另需缓冲。本仓每次展开一个有界 tile，复用次数取决于本步的 query 组。冷请求在后续 prefill 块和 decode 同样会读压缩历史。233 条合部 AISBench 是另一种并发负载，其滚动命中率、写核计数和整轮时差不用于推算本次 BS1 的性能。[官方检查点网格][sg-grid] · [本仓 233 条采样][old-runs]

## 7. 可移植优化与验证顺序

官方 README 还保留了一组较早版本的同实例消融。Qwen3-8B、B200、64K、BS1 的 decode 从 16.25 ms/token 开始，增加 INT2 split 上限后为 10.15，合并 Stage 1 并批量旋转后为 8.86，再调 split 和 tile 后为 8.36，并行 Stage 2 后为 7.50，同实例 BF16 为 5.94。官方还测到同形状 Stage 1 在 8、32、64 splits 下分别为 206、74、59 µs/层（最后一项配合 tile 调整）。它提供了“小 batch 下读核并行度会限制速度”的直接例证。27B/910B4 的收益需要在其自身路径上验证。[官方消融与内核计时][sg-ablation]

| 优先检查的路径 | 官方做法、本仓现状和可移植改动 | 适用情况与验证指标 |
|---|---|---|
| **1．q4/q1 长历史的 split 与归并** | 官方分别给 HP、INT2 分配 split，Stage 2 可按 D 分片。本仓已根据捕获形状、Cube 数和 arena 容量选 S（上限 32），三类源各预留 S 个 split 槽。merge 由每行的执行单元按 split 顺序累加。可以在固定 arena 内为压缩历史分配更多有效分片，给短窗口和 current 减少空任务，再试按 D 分片并保持各维原有 FP32 split 顺序。保留本仓输出 LSE 和错误状态的唯一写入者。[本仓分片][local-split] · [本仓归并][local-merge] | BS1 长 decode 优先。看实际形状、活跃/空 split、Cube 忙闲、Stage 1 与 merge 的设备时间、每个已接受输出 token 的耗时。增加分片会增加 partial 读写，官方旧消融用过上限 64，当前源码里该开关的默认值为 256。两者都需要按 910B4 的 Cube、工作区和归并成本重新定值。[当前官方默认值][sg-split-env] |
| **2．C16 暖 prefill 的状态与 tile 复用** | 官方 dense prefill 让一次恢复的 K/V 服务多个 query。本仓已有 C4/C16，C16 仍要为每成员在相邻历史 tile 间读写 FP32 输出累计，并交接 score/P。先量化已成簇与尾组的成本，再试在有界小组内连续处理多个 KV tile，使累计值多留一轮片上。预算并列计算 UB/L1、额外 KV 重读和同步，保留既有 FP32 softmax/归并顺序。 | 长 prefill 优先。已有旧版 32K 单请求诊断中，四个代表 Vector 单元的 softmax 链为 23.42–23.79 ms，unpack 为 5.41–5.42 ms，状态搬运为 6.11–6.28 ms。跟踪同一生产核的 device event、有效簇/余组、状态读写和 AIC/AIV 等待。这些单元的时间彼此重叠。[已有诊断与采样边界](c16_breakdown_analysis_20261020.md) |
| **3．单步槽索引和页址计划** | 官方按块 count、前缀和、scatter，一次建立两路索引供多层使用。本仓已能在符合条件时复用 prepare，但读核仍需在 tile 中查 block table。可按物理连续段生成小型描述符，同步调用的 FULL 层只复用同一 block-table 组及代次的地址计划，各层仍使用自己的 K/V。 | 长 decode、小 batch 或多 FULL 层重复查址。统计重复加载的表项、计划构建时间和每层实际省掉的查表，再比较净设备步时。覆盖图回放、MTP 接受/拒绝、COW、释放后页号复用，避免读到旧页。[官方索引构建][sg-indices] · [本仓 prepare][local-impl] |
| **4．多行量化与精确窗口写入** | 官方普通写核一次处理多行。当前 writer 已批读、合并历史 DMA，仍逐有效行分别调用 K、V 量化器，并为需要的窗口行重新读旋转 BF16。可先并行处理多行精确 clip/pack，或复用片上裁剪前 BF16 完成窗口写。若排序耗时高，D256 的 .96/.92 可分别精确选第 11/21 大值，替换完整归并。 | 冷 prefill、新增 token 多的步骤。逐字节比较 144 B、精确 K/V、标签、非法槽状态。覆盖并列值、常量、非有限值和页尾。分开计量 quant、历史 GM 写、窗口重读与写入。233 条采样层旧 opt4 已把每次历史 DMA 提到平均 7.68 行（上限 8），此处主要考察算术和窗口搬运。[本仓逐行量化与窗口重读][local-store] · [已有计数][old-runs] |
| **5．小行数旋转与校验** | 官方 decode 使用按头、支持 stride 的小矩阵核处理 Q 和输出，按 GQA 关系取旋转矩阵。本仓已经复用旋转后的 K/V、使用预分配输出。Q 的结果校验、K 中心化和最终输出校验仍有独立步骤。可针对 q1/q4 合并旋转后的校验与目标写入，或融合 K 中心化和旋转并保留原 BF16 中间舍入。 | 小 batch 的启动与中间发布占比高时。对齐每头输出、status、图缓冲地址和校准 PT。旧 opt2 在已测层省下的显式复制为 0 B，该结果不能用来估算融合收益。[官方小行数旋转][sg-fastrot] · [本仓旋转与输出][local-math] |
| **6．暖 prefill 的 current 因果 attention** | 官方把新 token 直接交给稠密 attention 后端。本仓零历史已有原生 FIA，带历史时 current 仍由 CV 的第三类任务计算，各 query 组分别处理可见的本块位置。可为这个 BF16 三角区域试用专门的分块 QK/PV 路径，直接产出与现有 merge 契约一致的 FP32 partial 和 LSE，历史和窗口继续使用现有读取器。当前原生 FIA 返回的 BF16 partial 会提前舍入，无法直接接入这个位置。[本仓精度边界][local-impl] · [三类任务的范围](../csrc/kernels/attention_official_tasks.cpp#L145) | 长 query、已有历史的 prefill。按压缩历史、精确窗口、current 三类分别数有效 tile，再比较 current 阶段设备时间、整个 FULL 层 event 和输出。验证因果边缘、分块边界、FP32 归并和最终一次逆旋转。若主要耗时落在历史，这一项的收益相应受限。 |

**较大改动的取舍。** 官方“先写 BF16、每 8 行再量化”能推迟短请求的历史写入，但直接采用会改变本仓每个物理页可恢复的精确窗口。需要同时解决 MTP3 的部分接受、丢弃后的环位置、跨请求共享、COW 和页释放顺序，适合在写核已被证实为瓶颈后单独评估。官方完整前缀物化会消耗随历史长度增长的 BF16 临时空间。本仓曾记录过全历史恢复的高开销，宜优先改进 C4/C16 的有界复用。官方也允许将 V 旋转折叠到 dense 投影权重，但 27B 默认关闭，折叠会改变舍入位置，输出逆旋转仍须遵守该模型的门控位置。[官方迁出][sg-alloc] · [官方权重折叠][sg-absorb] · [本仓 C16 读核][c16-cube]

**两项验收指标。** 针对本例，整轮延迟看首 token 前多出的 26.29 s，重点对应第 2、6 项及写入、旋转。生成效率同时看 TPOT（15.3 对 20.5 ms）和首 token 后吞吐（65.19 对 48.82 tok/s），重点对应第 1、3、5 项。若以后评估候选，使用同负载的整请求时间和每个实际交付 token 的时间分别判定，两项均保留。各核的事件按同 rank、同调用的关键路径解读。本文对这次历史运行的判断只使用已保存的摘录，无需补找服务日志或重跑请求。

[up-results]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/README.md#L64
[sg-split-env]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/environ.py#L1028
[sg-ablation]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/README.md#L417
[recipe]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/rotation/run/qwen3.8-27b.sh#L2
[sg-rotate]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/quantized_kv_prefill.py#L101
[sg-alloc]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/allocation.py#L375
[sg-flush]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/QuantKernel/gpu_flush_int2.py#L954
[sg-gate]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2062
[sg-pack]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/QuantKernel/oscar_rotation_clip_int2_kv.py#L90
[sg-flush-clip]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/QuantKernel/gpu_flush_int2.py#L214
[sg-pool]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/unified_kv_pool.py#L1136
[sg-gdn]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/memory_pool.py#L974
[sg-extend]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_backend.py#L1514
[sg-rebuild]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/quantized_kv_prefill.py#L198
[sg-decode]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L624
[sg-fused]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L2772
[sg-foscar]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/foscar_int2_tier.py#L1
[sg-indices]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_backend.py#L1090
[sg-cap]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/mixed_kv_prefix_mixin.py#L102
[sg-mamba]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L228
[sg-grid]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/runtime_context.py#L1912
[sg-fastrot]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/QuantKernel/oscar_rotate_rows.py#L22
[sg-absorb]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/models/qwen3_5.py#L1579
[local-impl]: ../oscar_ascend/integration/impl.py#L104
[local-math]: ../oscar_ascend/integration/official_math.py#L56
[local-store]: ../csrc/kernels/store_aligned_int2_runs.cpp#L121
[local-layout]: ../README.md#物理页与精确窗口
[local-quant]: ../csrc/kernels/aligned_writer_quantizer.h#L19
[local-pack]: ../csrc/kernels/striped_store_pack.h#L36
[local-unpack]: ../csrc/kernels/attention_aligned_unpack.h
[dispatch]: ../oscar_ascend/ops/cv_dispatch.py#L226
[c4-members]: ../csrc/kernels/attention_cv_official_resident_cluster4.cpp#L454
[c4-loop]: ../csrc/kernels/attention_cv_official_resident_cluster4.cpp#L556
[c16-cube]: ../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L577
[c16-vector]: ../csrc/kernels/attention_cv_official_pipeline_cluster16.cpp#L1132
[decode-local]: ../csrc/kernels/attention_cv_official_decode.cpp#L196
[mask]: ../oscar_ascend/ops/cv_dispatch.py#L48
[old-runs]: qwen27b_910b4_attention_32k.md#attention-port-233-results
[local-apc]: ../oscar_ascend/integration/prefix_checkpoint.py#L54
[local-split]: ../oscar_ascend/runtime.py#L116
[local-merge]: ../csrc/kernels/merge_lse_bf16.cpp#L48
[sg-ragged]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_backend.py#L1551
[sg-prefix-entry]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/quantized_kv_prefill.py#L223
[sg-sdpa]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_backend.py#L1737
[sg-decode-alloc]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/allocation.py#L752
[sg-group-grid]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L2316
[sg-head-tile]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/kernels/ops/attention/decode_attention.py#L114
[sg-ext-write]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_backend.py#L2977
[sg-empty]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/quantized_kv_prefill.py#L480
[sg-stage2]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L2652
[sg-foscar-rebuild]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/quantized_kv_prefill.py#L394
[sg-lookup]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/managers/schedule_batch.py#L1723
[sg-first-token]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L258
[sg-decode-write]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/unified_kv_pool.py#L1704
[sg-decode-main]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_backend.py#L3723
[sg-decode-entry]: https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_backend.py#L4079
[local-map]: ../oscar_ascend/ops/cv_dispatch.py#L139
[local-owners]: ../csrc/kernels/attention_cv_official_decode.cpp#L844
[local-q-pipe]: ../csrc/kernels/attention_cv_official_decode.cpp#L707
[local-c1]: ../csrc/kernels/attention_cv_official_resident_cluster4.cpp#L361
[current-suffix]: ../oscar_ascend/integration/current_only_dispatch.py#L26
[current-plan]: ../oscar_ascend/integration/current_only_plan.py#L35
[mixed-split]: ../oscar_ascend/integration/mixed_decode_split.py#L30
[compact-mtp]: ../oscar_ascend/integration/compact_later_mtp.py#L136
[local-tasks]: ../csrc/kernels/attention_official_tasks.cpp#L114
[local-prepare]: ../oscar_ascend/integration/prepare_reuse.py#L47
[local-stage]: ../oscar_ascend/integration/metadata.py#L116
