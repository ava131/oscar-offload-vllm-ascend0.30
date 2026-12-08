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

## 4. unpack、反量化与 attention 的执行顺序

| 路径 | 官方 SGLang | 本仓 910B4 |
|---|---|---|
| 带历史的 extend | 按槽号取历史，INT2 用移位和掩码解成 0…3，再用 FP32 `(code−z)×s` 重建，输出模型 dtype。HP 槽直接取精确 K/V。每层先得到 BF16 前缀，再按请求拼接 current K/V，交给可用的 FA3、FlashInfer ragged 或 SDPA。一个展开结果可供该次 extend 的所有 query 读取。 | prepare 给每个请求生成压缩历史、精确历史和 current 三类任务。Vector 按 tile 读取压缩记录、拆位和反量化，Cube 用 BF16 操作数做 QK/PV。精确历史用标签定位，本步 current 直接用旋转后的输入。各段保留 FP32 partial/LSE，合并后做 BF16 逆旋转。中间会发布有界的 BF16 tile，无需分配整个前缀的 BF16 张量。 |
| 稳态 decode | 先按请求把槽分成 HP 与 INT2 两路索引，每路再分 KV split。grouped kernel 让共享一个 KV 头的 Q 头一起读取同一片历史。默认 grouped uniform 路径可把 scale/zero 转到 Q 的 dtype 后重建。两路都活跃且满足维度、logit cap 等条件时，共用一次 Stage 1 启动，各 split 仍产生 FP32 partial/LSE，由 Stage 2 合并。 | q4/q1 路径均使用压缩历史、窗口和 current。candidate 采用 `fp32_metadata`，所有阶段都在 FP32 完成 `(code−z)×s` 再舍入 BF16，保留精度策略。每个源的 split 共同进入 LSE 归并。 |
| 可选后端 | FOSCAR 有独立的 64-token 页内分区布局及 paged decode，启用需要相应开关、库和页配置。27B 配方的默认 standard mixed 路径使用上两行流程。 | 910B4 使用自定义 Ascend C 读核。零历史且满足条件的 current-only 尾段可直接用原生 FIA（融合推理 attention）。 |

源码见 [官方 extend 主路径][sg-extend]、[前缀重建][sg-rebuild]、[grouped decode][sg-decode]、[可选 FOSCAR 页布局][sg-foscar]、[本仓解码与合并][local-impl] 和 [本仓解包][local-unpack]。

## 5. C4、C16 和其他成组操作分别复用什么

**C4/C16 沿同一请求的新 query 位置分组，GQA 沿 Q 头分组，KV split 沿历史位置分段。** 对 27B，本仓一个 query 组的预算为 128 个矩阵行，能放 `floor(128/6)=21` 个新 token，每个位置对应 6 个 Q 头，共 126 个有效行。4 组覆盖 84 个新位置，16 组覆盖 336 个新位置。符合条件时，这些组共享一份历史 K/V tile 的拆位、反量化和发布，每组仍各自计算 QK、softmax、PV 和 LSE。[本仓选核][dispatch] · [设备侧成簇判定][c4-members]

| 实际路径 | 哪些输入能进入 | 数据怎样流动 |
|---|---|---|
| C4 resident，`attention_cv_official_resident_cluster4_out` | 进入 C4 的步骤中，4 个完整组属于同一请求、KV 头和 split，具有相同的非空历史区间，区间终点等于该步 context，行对齐且状态有效。 | Vector 分小段展开历史，组装至多 256 行的 K/V tile。Cube 的两个 L1 槽同时驻留 K、V，两个 score 工作槽交替使用，P 保存在各成员 Q 工作槽的后半区。调度依次穿插 `QK0,QK1,PV0,QK2,PV1,QK3,PV2,PV3`。4 组分别维护 FP32 累计输出。[C4 执行循环][c4-loop] |
| C16 pipeline，`attention_cv_official_pipeline_cluster16_out` | 当前 host 将 `max_query_len≥8192` 的步骤送入 C16。设备继续检查 16 个组的同请求、同头、同区间等条件。`max_query_len` 是**本步**的最大 query 长度。命中 32K 前缀后只来 1 个新 token 不会因此进入 C16。 | Cube 载入一次 K，依次完成 16 组 QK，经 4 对信号交接 score/P，再载入一次 V，完成 16 组 PV。Vector 交替准备前后两个 KV tile。softmax 的最大值与归一化和可留在 UB。每成员 FP32 输出累计仍有跨 tile 的工作区读写。尾部不满 16 组或来源不符合时，核内逐任务处理。[C16 Cube][c16-cube] · [C16 Vector 与状态][c16-vector] |
| q4 / q1 解码，`attention_cv_official_decode_out` / `…_q1_out` | target 小步（含 MTP3 验证）本步可有至多 4 个 query，later draft 单 query 有独立入口。 | 单头每步分别最多有 24 或 6 个有效 Q 行使用该段历史，核按 M32 执行。它们没有 C4/C16 那样的 4/16 个完整时间组。历史长、BS1 时，增加可并行的有效 KV split 或减少每 tile 交接成本更相关。[解码选核][dispatch] · [q4 解码核][decode-local] |
| SGLang grouped decode、split 与 Stage 2 | 同请求、同 KV 头的一组 Q 头读一段历史。27B 的 GQA6 在 CUDA 对应 6 个有效头，tile 可填充到 8 头。D256 满足 mixed Stage 1 的维度条件，还需两路索引均非空，无 logit cap 等限制。 | grid 的轴是请求、Q 头组、历史 split。每个程序处理 HP 或 INT2 一路，生成 partial。Stage 2 将各 split 归并，CUDA 在不要求输出 LSE 且启用快速归并时，可沿 D 每 16 维并行。官方 extend 则由稠密后端在展开的 KV 上复用多行 query。[官方 grouped 与归并][sg-decode] · [官方 fused 条件][sg-fused] |
| 其他成组操作 | 本仓 cluster mask=15 启用成员 softmax 统计量驻留、缓存 softmax tiling、成批读取 Q 与成批发布结果，另启用累计值延迟初始化。写端 opt4 每次最多合并 8 条同页连续记录。SGLang 在满足规模条件时按 512 个位置分块建立 HP/INT2 索引，迁出核按 token 块、头、层展开。 | 成员复用降低历史读端重复工作。opt4 减少 GM **写指令**。SGLang 的 8 行迁出决定**何时**把 BF16 变成 INT2。三者计算的单位、数据方向和适用阶段各不相同。[本仓 cluster 开关][mask] · [官方索引构建][sg-indices] · [本仓写端实测][old-runs] |

**如何判断当前请求真的获得了 cluster 复用。** `OSCAR_TRACE_DIR/worker-<pid>.jsonl` 的 `attention_dispatched.cv_operator` 记录选核。聚簇探针中的 `eligible_clusters`、`grouped_leaders`、`shared_history_kv_tiles` 才说明多少组实际复用了历史。`avoided_history_kv_loads` 统计逻辑 tile 的重复加载，无法直接换算 HBM 字节或端到端秒数。例如当前批只有一个 7,424-query 的恢复后缀，且进入通用 CV 时，host 会选择 C4。同批另一个请求使最大 query 长度达到 8,192 时，host 可选择 C16，但设备仍逐请求检查成员。写端 `ATTENTION_OPT` 汇总只统计第 2、3、4 项写入及投影优化。[选核事件](../oscar_ascend/telemetry.py#L33) · [已有聚簇探针](../tools/probe_history_reuse.py)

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
