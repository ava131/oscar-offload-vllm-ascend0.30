# Agent 启动指令（v2）：将 OSCAR KV Cache INT2 量化适配到 vLLM Ascend 0.23.0

> 2026-10-28最新：PC align的短prefill续块也会触发#163错误fold。当前外部插件按真实prefill阶段统一保护none/align MTP及图选择；正常decode和所有OSCAR CANN/PT/16K/PC hash/lookup/MTP/timer保持。207项主机回归通过，不冒称四指标已达标。此前native_exact已撤下，见[当前状态修复](docs/gdn_prefill_state_20261028.md)。

> 2026-10-21数值修复：candidate默认v4，所有FULL来源统一旋转域、FP32 partial合并后仅一次最终逆旋转；新reader/prepare与current-only/MTP/APC探针一起切换，旧v3与timer不改。窗口采用明确native fixed-per-forward映射，不冒称SGLang 8-token分配器/未知V2 PT等价。原生GDN BF16、graph、预算与设备不变，禁止连接真机/测速，模型质量仍待用户验收。见docs/official_math_v4_20261021.md。

> 2026-10-20定向优化恢复：用户授权根据已有timer优化，并禁止修改timer。只针对C16已测softmax处理链及BF16转换；原C16保留为control，生产ABI/source名保持，candidate通过统一配置选择优化实现。完整数值/错误域/CANN与真实速度分别记账，不恢复真机连接或性能测试，不修改main/stable。见 `docs/c16_targeted_optimization_20261020.md`。

> 2026-10-19 C16内部诊断：用户要求继续拆解已观测的1199.604 ms CV热点。新增独立 `scripts/test_c16_breakdown.sh`，一次candidate服务、一条32K→16请求；在真实暖prefill输入上配对原C16与独立计时克隆，推理消费原核输出。设备内部阶段计数、逐位校验及计时扰动倍率一并报告；不将跨核相位相加或折算成旧1199 ms。普通启动和原生产内核不变，agent不连接真机、不运行性能测试。见 `docs/c16_internal_breakdown_20261019.md`。

> 2026-10-19诊断专项：暂停大规模优化；交付 `scripts/test_timer_32k.sh` 给用户真机运行，默认native BS4 / OSCAR BS4 / OSCAR BS8，32K×256输出。只在显式诊断入口采样，完整对照与profile耗时分离、保留原生graph/MTP。最终摘要≤200行/50KiB，完整日志落盘；agent不连接真机。本轮不更改数学、内核或正常启动参数，不据timer单独认定计算/访存bound。见 `docs/timer_32k_diagnosis_20261019.md`。

> 2026-10-18最新：默认所有入口使用原版Qwen3.8-27B，移除默认ascend权重量化及旧YaRN×4覆盖，按模型自身RoPE；显式W8A8仍支持，MTP/APC-off/16384/设备端口不变。官方OSCAR339368e的qqt/sst→U·H·Pbr替代默认data-free H；模型采样在NPU，离线FP64统计/eigh采用CPU同精度实现，不是推理回退。candidate默认使用版本化144B FP32 normalized-zero metadata/BF16旋转与attention，原136B与旧oracle留作历史；新v3容差预先固定。用户禁止性能测试/真机连接，仅源码/编译/功能/图契约验证。只推codex/oscar-bf16-attention，main/stable不动。

> 2026-10-16 BF16回归修复（档案#164）：关闭APC的VEC UB越界按新分支回归处理；新增FP32→BF16发布统一使用normal-mask有界repeat转换，禁止重引入大count转换。真实指令功能验证与真机验收分列，固定candidate入口/MTP/APC-off保持。

> 2026-10-16：用户明确授权在最新main7047ce36上新建BF16计算分支，main/stable不动。attention的FP32-only限制及旧FP32逐位比较由`configs/acceptance_bf16.json`独立BF16舍入合同替代；原始FP32参考和旧失败记录保留诊断。所有存储/调度/错误/图/部署边界及禁止连接真机要求仍有效。


> **2026-10-15 当前要求覆盖下方旧目标/启动设置**：以用户确认可用的 stable `f96820f1` 为主分支优化基底；APC 默认关闭且保留显式开关、token budget 16384、原生调度器及全部 vLLM argv 冻结。32K/64K、各300请求/512输出，均须比同参原生提升超过30%；本轮不连接真机，由用户最后验证。完整原始指标、来源和范围见 [`reports/stable_32k_64k_20261015/analysis.md`](reports/stable_32k_64k_20261015/analysis.md)，主机冻结回归使用独立保存的 stable argv。下方旧省略预算、默认开启APC及2–4倍目标保留为历史，不适用于本轮。

> **2026-10-12 单项与组合新门槛**：单项完整相关路径在当前优化基底上至少1.15倍（速度提升15%），精度和必要协议通过后即可进入组合；不要求每个点独立达到1.5倍或2倍。最终组合相对原生目标2–4倍，越快越好。保持默认prefix caching开启、原生预算和冻结精度；总MD统一裁决，不拼乘或向上取整局部倍率。

> **2026-10-12 新增兼容要求**：所有服务启动入口默认显式开启 prefix caching，固定 candidate 命令无需额外参数；prefix caching 必须在 OSCAR 上正确工作，覆盖共享压缩页、精确窗口、分叉写、释放复用、原生 GDN 与 MTP 命中边界；不能以关闭该功能解决。按[总 MD](skills/oscar-quant-optimization/SKILL.md)的 prefix caching 节与专项实现闭环执行。用户未提供错误栈，源码发现不得冒充该次真机错误根因。

> **2026-10-11 用户第一指示**：OSCAR已增加可驻留batch，却没有获得吞吐收益、反而更慢；必须定位并消除当前OSCAR执行路径中抵消容量优势的主要成本。按[总MD第一节](skills/oscar-quant-optimization/SKILL.md)组织全部后续工作，以实际batch、有效输出/步和包含MTP的step时间闭合因果，优先核反量化后的浮点展开、分层搬运、计算及同步；不再以局部微优化或容量比替代核心问题的解决。

> **2026-10-11 优化执行 SOP**：本工程量化/反量化性能迭代使用 [`skills/oscar-quant-optimization/SKILL.md`](skills/oscar-quant-optimization/SKILL.md)，以当前源码核实、增量净收益、冻结精度、组合去重、两个一键入口实际启用和真机反馈形成闭环。成功、失败、暂缓与未完成方向统一索引于 [`docs/optimization_ledger.md`](docs/optimization_ledger.md)；过小增量保留证据与重开条件，不装入本次组合。skill 不替代下方档案及 D.4 阅读要求，也不把局部模拟结果视为整轮达标。

> **2026-10-11 用户补充的提速机制**：明确采用组合优化。64K下以INT2降低实际KV访存和容量占用，让OSCAR容纳更大的实际decode批次；按原生访存受限的前提，要求组合仍由访存主导，量化/反量化及MTP不能成为新的计算瓶颈。按实际batch、每步有效输出和step时间核算decode吞吐倍率，再计混合prefill、爬坡/排空对整轮的影响。详见[`docs/quant_dequant_roofline_20261011.md`](docs/quant_dequant_roofline_20261011.md)；这是设计目标与有条件机制，不能只用KV压缩比或Running峰值宣布实现。

> **2026-10-10 历史目标（已由2026-10-12的2–4倍更新）**：64K整轮相对原生22.4分钟提速2–3倍可接受，评估成立后直接push；优化须适用于不同长度与场景。FULL KV 6–7倍目标及全部KV报告口径保持不变。优先压缩OSCAR量化、反量化及必要搬运的时间。
>
> **2026-10-09 用户最新启动约束**：所有服务入口省略 `--max-num-batched-tokens`，使用 vLLM Ascend 自己解析的默认值，不硬编码2048，也不通过OSCAR调度器或其他配置抬高预算。此前whole32K/whole64K方案退出服务入口；两个固定candidate命令不需要新参数。下方附录A的16384参数保留为历史证据，不再是当前启动设置。工作区必须读取实际引擎容量，原生GDN计算不变。

> v2 变更（2026-09-19）：第 0 节重写为「档案驱动开发、无回退铁律与一遍过工程要求」（新增 0.4 全阶段档案强制引用制 / 0.5 无回退判例 / 0.6 一遍过 10 条工程根因 / **0.7 算子开发两原则：精度第一 + 反复对照附录 D.4 打点日志**，并在 §6.3 强制每个内核交付 D.4 对照段）；新增 **5.0 设计方案总要求**（全局端到端架构先行：生命周期图/联动矩阵/时间线/两本账 → 逐点展开固定六问 → 四条验收性质[PR 语义 100% 兼容且精度准 / 与 vllm-ascend 100% 兼容 / 全链路无等待慢点 / 无回退] → 设计自审清单）；新增附录 E（kimi_oscar 首轮 13 轮真机故障速查）与附录 F（真机环境与版本声明）。调试档案 issue1_full_record.md 已扩至 120 条（新增第三部分 [74]~[86]，即本项目首轮真机记录）。v2.1（2026-09-19）：新增「阅读与执行路线」；修正过时引用（107→120、CV=Cube/Vector 核实注释）；各节补本项目已核实结论指针（§3.2/§4/§7/§8.2/§9-A07）。

> 目标模型：`Qwen3.5-27B-w8a8-mtp`。目标环境：Ascend NPU、4 卡、TP=4。实现方式：外部适配插件 + 独立 AscendC 算子包。
>
> 使用方式：将本文交给执行 Agent，按“核实参考实现 → 完善 Checklist → 设计 → 实现 → 真机验证 → 一键交付”的顺序持续推进。不要停留在方案、伪代码或能启动的演示版本。
>
> **阅读与执行路线（v2 新增，按序消费本文）**：
> 1. 先读第 0 节全部（0.1~0.7.4 铁律）与附录 D（性能红线与 D.4 打点解剖）——它们决定后面一切行为边界；
> 2. 按 0.1 通读 `issue1_full_record.md` 的速查表与索引（含第三部分 [74]~[86]，本项目首轮实证）；
> 3. 读第 3 节环境与调用链 + `docs/reference_manifest.md`（本项目已核实的参考清单）+ 附录 F（真机版本声明）；
> 4. 读第 4 节歧义表 + 第 5.0 节设计要求，再写 `docs/design.md`（结构强制按 5.0）；
> 5. 按第 5/6/7 节实现（算子带 0.7 的 D.4 对照段），按第 8 节做一键部署与 probe；
> 6. 真机迭代期间：任何报错 → 0.4-6 流程（查档案→核实→修复→回填档案与附录 E）；
> 7. 验收按第 9/10 节 Checklist 与矩阵，交付按第 11 节。
>
> **三条最高优先级铁律（细则见第 0 节，先于一切任务执行）**：
> ① **任务一开始，先把当前工作区下的 `issue1_full_record.md` 完整读一遍，建立整体印象**——那是 OSCAR 与真机交互的完整调试档案（现 120 条：前 107 条为上一版失败实现全过程，第三部分 [74]~[86] 为本项目首轮 13 轮迭代，覆盖编译、环境、数值、集成到性能定位全过程）；之后在任务中遇到任何不会的、不确定的、拿不准的、或真机报出的错误，必须再回该档案按报错关键字查表定位。真机交互记录是比推测可靠的一手资料；
> ② 严禁参考、阅读、复制任何失败 OSCAR 实现的代码（防污染红线）。允许使用的失败遗产只有两类：上述档案中的报错日志（用于避坑），以及附录 D 的性能对照数据（用于校准目标）。
> ③ **牢记上一版失败根因（附录 D.3）**：32K 标准输入下，失败 OSCAR 单个 prefill 步仅 dequant 一个算子就花 6.5s/卡（wall 6.8~7.0s），比原生整段 prefill（4.6s @ 6869.5 tok/s）还慢；attention 本身不慢（FIA 32K 步仅 ~18.7ms），瓶颈 100% 在"全历史 dequant 恢复后再做 attention"的反量化路径。因此本次实现：**不准有任何回退逻辑；必须完整实现原生 OSCAR 语义；各种序列长度、各种 batch size 都必须兼容；任何算子/相位的耗时绝对不允许差于同拉起方式的原生基线**。
>
> 信息说明：本文保留用户提供的目标、配置、布局线索、性能日志和历史错误。标为“待核实”的内容必须在实施前取得代码或运行证据。**（v2 状态：参考实现与本项目布局结论已在 `docs/reference_manifest.md`、`docs/design.md` 固化；真机环境与版本组成见附录 F；本项目首轮真机证据见附录 E 与档案第三部分。）** 附录 A~D 的日志是历史材料，不代表本次执行结果。

## 0. 最高优先级：档案驱动开发、无回退铁律与一遍过工程要求

> 本节是全文的最高约束。目标：**项目一次性写完、真机一遍通过**。历史项目（107 条）与本项目首轮（13 条，[74]~[86]）已经证明：绝大多数失败不是算法问题，而是**没有查档案就动手**造成的重复踩坑，以及**用回退/掩盖换来的假通过**。本节三条新增铁律（0.4/0.5/0.6）与原有 0.1~0.3 同级，先于一切任务执行。

### 0.1 遇到任何拿不准的问题，先查 `issue1_full_record.md`

当前工作区下的 **`issue1_full_record.md`（现共 120 条）** 由三部分构成：

- **G1~G34 + #1~#73（107 条）**：上一版失败 OSCAR 与真机交互的完整调试档案（2026-09-14~09-18，8×昇腾 910B4，CANN 9.1.0，bisheng/clang 15.0.5），覆盖编译链、环境、数值、集成、性能全过程；
- **#74~#86（13 条，第三部分）**：本新项目（kimi_oscar）2026-09-18 真机首轮 13 轮迭代记录（gitcode issue #1 原文），含每一轮的根因与修法——**其中约半数是前置检查/脚手架自身的实现错误而非算法错误，这是最直观的"哪些坑会被重犯"清单**。

**强制规则**：

- **任务一开始，先把 `issue1_full_record.md` 完整读一遍，建立整体印象**——它记录过哪些阶段的坑、症状速查表和 120 条总索引长什么样、每个阶段是怎么收口的。这一遍是为了对真机行为有预期，不是为了找具体答案。
- 之后执行过程中，遇到任何不会的、不确定的、拿不准的，或真机报出的任何错误/警告/挂起，**先回该档案按开头症状速查表定位条目，再决定下一步；禁止凭猜测硬试**。
- 该文件开头有"症状速查表"和 120 条总索引（含跳转行号）；调试中按表查、按号跳，不必每次从头线性通读。
- **闭环义务**：每修复一个真机报错，必须把"症状 → 根因 → 修法"按第三部分格式回填档案（新条目续号），并同步登记进第 8.2 节回归检查表。**档案不更新，任务不算完成。**

### 0.2 失败前科防污染红线

- 上一版 OSCAR 实现已经失败（最终因 dequant 路径性能崩盘未通过验收，实测数据见附录 D）。**严禁访问、阅读、复制或改写该失败实现的任何代码**——它会污染设计判断。本地任何失败的相关代码仓同理（与 H03 互为补充）。
- 允许使用的"失败遗产"只有两类，且都已整理在当前工作区内：① `issue1_full_record.md` 中的**报错日志**（用于避坑，不用于抄实现）；② **附录 D** 的**性能对照数据**（用于校准性能目标）。
- 判断基准：看报错日志是为了"不再犯同一个错、快速定位同类报错"，不是为了"沿用它的做法"。凡涉及实现选型的决定（缓存布局、算子划分、反量化路径、集成方式），一律以指定 PR reference、原生 vLLM Ascend 源码和第 5/6 节的设计要求为准。

### 0.3 失败根因与性能红线（附录 D.3，必须牢记，全文各处反复强调）

同一 32K 级输入的算子层面对比（同一台机器、同一拉起方式 = 附录 A 目标命令）：

- **原生基线**：31,897 tokens 整段 prefill **4.6s**（6869.5 tok/s）。
- **上一版失败 OSCAR**：单个 prefill 步仅 **dequant 一个算子就花 6.5s/卡**（占该步 wall 6.8~7.0s 的 95.4%）——**单步单算子比原生整段 prefill 还慢**。
- **attention 本身不慢**：FIA 在 32K 步仅 ~18.7ms、16K 步仅 ~7ms。瓶颈 100% 在反量化路径——上一版把历史 INT2 全量 dequant 恢复后再做 attention，正中 H09 禁止项（每步全历史 `full_dequant + inverse rotation`）。

由此得出本次实现的**三条不可退让的性能红线**（与 H17/H18 互为约束，验收见第 9/10 节）：

1. **不准有任何回退逻辑**：任何序列长度、任何 batch size、任何阶段（prefill / chunked prefill / decode / MTP verify）都必须走完整的原生 OSCAR 语义压缩路径；不得静默回退到原生 BF16 全历史、不得跳过 OSCAR、不得以"该场景暂不支持"降级。确实不可达的场景必须显式报错，而不是偷偷降级（细化判例见 0.5）。
2. **历史读取/恢复量必须对历史长度亚线性**：任何路径都不得做全历史恢复；必须用 `oscar-timing` 同级分相位打点自证。
3. **算子耗时绝不允许差于原生基线**：以附录 D.1 同拉起方式重跑的原生基线为参照系，32K 长输入门必须实测通过；任何算子/相位出现数量级退化即判失败。

### 0.4 【铁律】全阶段档案强制引用制（Archive-Driven Development）

**任何阶段产出的任何东西，都必须能指出它参考/规避了 `issue1_full_record.md` 的哪些条目。没有引用关系 = 不可信，立即停止该方向，先查档案再返工。**

具体要求（缺一不可）：

1. **设计阶段**：`docs/design.md` 必须有"历史故障回归检查表"（每条 = 档案条目号 → 根因 → 本设计的结构性规避点 → 验证方式），且覆盖率 100% 覆盖档案中与本项目相关的故障类（编译链/环境/数值/集成/图容量/FIA/性能/生命周期）。
2. **子代理（subagent）阶段——写任何代码的子代理，必须先亲自读 `issue1_full_record.md` 再动手**：
   - **子代理的第一动作**（在写任何 py / cpp / cmake / sh / 测试之前）必须是：读档案开头【症状速查表】与其子系统相关的全部条目（编译链 G1~G13/#3/#21、环境 G14~G24/#29/#30、数值 G25~G34/#4~#22、集成 #26~#52、FIA #53~#69、性能 #70~#73、本项目首轮 #74~#86），不得仅凭主代理转述的摘要写码——摘要会丢细节，档案里才有完整报错形态与收口方式。**凡涉及 AscendC 算子的子代理，还必须重读附录 D.4 原始打点日志全文并按 0.7.4 交付 D.4 对照段。**
   - **主代理的任务书必须显式携带**：档案路径（工作区根 `issue1_full_record.md`）+ 该子代理必须阅读的**条目号清单** + 各条目禁止的做法 + 必须参照的原生/PR 位置。禁止把子代理放进没有档案上下文的任务里。
   - **子代理的交付物**（代码/文档/测试）必须引用它实际防御的档案条目号（文件头注释/设计段）；交付摘要里要逐条说明「档案哪个条目影响了哪个决定」。没有引用 = 退回重做。
   - **续跑（resume）的子代理**保留上下文，但每当真机报出新错误，仍须先回档案查同族条目再继续改。
3. **每一个 py / cpp / cmake / sh 文件**：文件头注释必须引用其防御的档案条目号（如 `# 档案 G7/G8/G10/G11：merge 链接失败——本文件采用 ... 结构规避`）。没有需要防御的条目时，写"与档案无关（理由：...）"。
4. **每一个测试/检查/探针**：预期失败的断言必须能追溯到档案条目或 PR/原生证据；**禁止写"为了过测试而过测试"的断言**（见 0.5-判例 7）。
5. **脚本/流程阶段**：每个 phase 的实现必须先查档案同类 phase 的失败史（install / build / calibrate / probe / serve / cleanup 各自在档案中的条目），把对应故障模式落实为**结构性规避**而不是**事后捕获**。
6. **真机报错处理流程**：真机任何报错 → ① 先查档案定位同族条目 → ② 按条目速查 + 原生/PR 源码核实根因 → ③ 修复 → ④ 回填档案新条目 + 回归表。**跳步（未查档案直接改）视为流程违规，修复无效。**

### 0.5 【铁律】无回退逻辑——Bug 必须暴露（Bugs Must Surface）

**系统的任何组成部分，只允许两种结局：完整正确工作，或显式报错失败（fail-closed）。回退/降级/掩盖会让真机测试失效、让真 bug 被埋掉，比 bug 本身更糟。**

| 判例 | 允许（fail-closed / 观测） | 禁止（回退/掩盖） |
| --- | --- | --- |
| 1. 路径选择 | 不支持的场景抛 `OscarError` 并中止 | 静默走原生 BF16 路径、按序列长度/batch/相位跳过 OSCAR、"暂不支持"降级 |
| 2. 缺失输入 | 缺旋转 checkpoint 时显式要求 `--identity-rotation-ok` 才可用 identity 并全程醒目 WARN | 缺输入时静默使用 identity/默认值继续跑 |
| 3. 异常处理 | 异常向上抛、带上下文中止；可重试的瞬时错误**有限次**重试并记录每次失败 | `except: pass`、捕获后打印"跳过注入/降级运行"、无限重试直到"碰巧过" |
| 4. 检查与验收 | 质量闸（数值/性能/显存）不合格即 FAIL 并定位 | 环境**基线事实**（版本、源码树组成、能力探测结果）可"记录制"落盘不阻塞——这是观测不是回退；但**质量闸**（probe 数值、32K 门、MTP 对照、显存收益）绝不合格判 FAIL |
| 5. 精度/容差 | 门槛在调优前冻结（写进 `configs/acceptance.json`） | 事后按实测结果放宽容差/门槛、用平均值掩盖单项失败 |
| 6. 超时与挂起 | 有界超时 + fail-fast + 各 rank 进展可见 | 加大超时掩盖挂起、kill 重来直到"碰巧过" |
| 7. 测试断言 | 断言从 PR/原生证据/档案条目推导 | 把断言改成"和实现一致"（拿实现当参照）、删掉失败的用例 |
| 8. 静态检查 | 静态扫描禁止模式（`test_no_fallback_static.py` 类工具）作为 CI 级硬闸 | 用注释/字符串拼接绕过静态扫描 |

**区分关键**：回退 = **代码/数据路径**在真 bug 出现时换了一条掩盖它的路；记录制 = **环境事实观测**只落盘不影响路径选择。前者严禁，后者要求。

### 0.6 【铁律】一遍过工程化要求（13 轮真机故障的全部根因清单）

kimi_oscar 首轮 13 轮迭代（档案 [74]~[86]）证明：失败集中在**工程脚手架**而非算法。下列每一条都是真机实证过的根因，新项目必须在写码时就内建规避，**不允许再靠真机迭代暴露**：

1. **前置检查一律"记录制"**：环境基线事实（原生树组成、版本字符串、能力探测、哈希清单）只落盘 + WARN，绝不阻塞；唯一允许 FAIL 的前置检查 = 同一轮运行期间原生树被本任务改动（防自污染）。（[74]~[76]）
2. **bash 纪律**：全脚本 `set -euo pipefail`；任何可能非零退出的命令，禁止裸 `var="$(cmd)"` 赋值（会在 set -e 下静默中止）——必须 `set +e` 包裹显式取 `$?`；heredoc 内 python 的非零退出同理。（[75]）
3. **导入顺序 = 引擎顺序**：探测/插件代码 import vllm-ascend 子模块前，先 `import vllm_ascend.ops`（预初始化断开 ops→layernorm→device_op 循环，档案 #28/[78]）；插件 register 阶段零重模块导入（meta-path 延迟安装）；检查类断言用**解释器启动基线差分**（防 LD_PRELOAD/.pth 预载假阳性）。（[77]、[78]）
4. **CANN 构建环境自动补齐**：`ASCEND_CANN_PACKAGE_PATH`/`ASCEND_HOME_PATH`/`ASCEND_TOOLKIT_HOME`（cmake 变量 + 环境变量双口径），不依赖调用方 source set_env.sh（对齐 vllm-ascend 根 CMakeLists 做法）。（[79]）
5. **pybind11 3.x**：`pybind11_add_module` 需要 `find_package(Python3 COMPONENTS Interpreter Development.Module)`，否则 `python3_add_library` 未定义。（[80]）
6. **SOC_VERSION 决定头文件族，必须从设备名映射**：`ascend910b` → dav_m200（310P 族，无 bf16 vconv）；`ascend910b4` → dav-220/A2（有 bf16）。用 `torch_npu` 读设备名（Ascend910B4→ascend910b4，vllm-ascend setup.py A2 映射表），兜底 ascend910b1；`ASCEND_COMPUTE_UNIT` 同步并 CACHE FORCE。CANN 的 `*_t` 类型（bfloat16_t 等）在全局命名空间；dav_m200 上 `DataCopyPad`/`Select` 部分形态不可用——**写 kernel 前先在参照物（vllm-ascend 同栈内核）里找同 API 先例**。（[81]~[83]）
7. **fork 前父进程建 torch 池**：vLLM 只在 OMP_NUM_THREADS 未设置时才在父进程 `torch.set_num_threads(1)`；若环境预 pin 了 OMP，必须在创建 LLM/EngineCore 前显式 `torch.set_num_threads(pin值)`，否则 worker fork 后 `Invalid thread pool!`。（[84]）
8. **build 目录配置漂移即清**：构建状态签名（源码指纹+CANN+参数+SOC）变化 → 清空 build 目录重 configure；构建失败 → 自动干净重试一次再报错。（[85]）
9. **校准层数口径**：校准引擎（无 speculative_config）只有 16 个 FULL 层；MTP draft 层 `max_tokens=1` 校准时从不触发、协方差必为空矩阵——校准 16 模型层，draft 层按 PR 语义 identity 回退并醒目 WARN。（[86]）
10. **一切"待核实"显式列出**：任何未在真机复核的假设（布局不变量、版本差异、API 先例）必须写进 `docs/checklist.md` 并配真机复核脚本，禁止"先假定对了再说"。

### 0.7 【铁律】算子开发两原则：精度第一 + 反复对照附录 D.4 打点日志（快且准）

> 本条与 0.3 性能红线互为表里，针对**每一个 AscendC 算子的设计与编写**（含所有子代理）。前人已经在真机上把"慢算子"和"不准算子"的坑全部踩过一遍——**不反复对照 D.4 原始打点日志就写算子，等于蒙着眼重走失败路。**

#### 0.7.1 第一原则：精度必须准确，且先于一切性能诉求

1. **语义逐位对齐 PR**：INT2 编码映射、4-per-byte LSB-first 位序、fp16 先舍入的 scale/zero、量化公式 `q=clamp(int((x-zero)/scale+0.5),0,3)`、per-(token,head) 单向量单组粒度、旋转正交等价链（Q 侧 `q@R_k`、输出侧 `@R_v^T`）——任何一条与 PR 不一致，该算子即判失败，**不存在"差不多就行"**。
2. **验收门槛冻结在前**：pack/unpack 位级精确；store↔dequant atol/rtol=2e-3；fused attention vs 参考 5e-3；prefill/window relL2<2e-2；staging 全驱逐一致 1e-4（均出自 PR 测试，见 `configs/acceptance.json`）。**数值门槛不过，禁止进入任何性能比较**；事后放宽容差即判失败（0.5-判例 5）。
3. **参考实现对拍先行**：每个算子先写纯 torch 参考实现（`ops/reference.py` 语义镜像），算子与参考对拍通过后，才允许谈性能；数值诊断必须区分**系统性恒定偏置**（scale/meta 布局错）与随机误差（档案 #13~#16 的 bias_mean/spread 方法）。
4. **性能绝不用语义换**：禁止以降低累加精度、跳过窗口段、改近似量化器、省掉边界处理等方式换速度；快而错的算子 = 失败，慢而准的算子才有优化资格。

#### 0.7.2 第二原则：设计/编写每一个 AscendC 算子，必须反复对照附录 D.4 原始打点

附录 D.4（失败 OSCAR 32K `oscar-timing` 原始日志，逐字完整保留）是**算子级失败解剖报告**。它给出的相位基线必须背下来：

| 相位（device ms/卡） | 短 decode 步（n≈22） | 16K 全量 prefill（无历史） | **32K 续写步（hist_rows=16064）** | 教训 |
| --- | --- | --- | --- | --- |
| prepare | ~1.4ms（host） | ~1ms | ~725ms（host，异常） | host 侧开销必须可控 |
| stage_restore / phase0_store / materialize | ≈0 | ≈0 | ~0.5ms | 常态应近零 |
| **dequant** | 未触发 | 未触发 | **6,499.8~6,655.1ms（95.4%）** | **逐行 inline dequant + 全历史物化 = 死路** |
| fia | 0.6~1.1ms | ~7ms | 18.5~18.9ms | **attention 本身从来不慢** |
| phase1_stores | 0.2~0.3ms | **~215ms** | **~209ms** | 写路径小算子堆积/非融合写是第二瓶颈 |
| wall | 3~6ms | 0.23~0.30s | **6.81~6.97s** | 单步比原生整段 32K prefill（4.6s）还慢 |

**每个算子的强制自查四问**（答案必须写进 kernel 头注释与 `docs/design.md` 对应小节）：

1. 本算子对应 D.4 的哪个相位？（store↔phase1_stores；history_stage1↔dequant+fia；window↔fia 一部分；merge↔materialize/其他）
2. 前人在该相位是怎么死的？（逐行 inline dequant？全历史物化？写路径冗余搬运？host 循环？）
3. 本实现凭什么**结构性地**不会重蹈？（逐 tile 融合、UB 内解包、历史读 136B/token 一次性、q_len×Hq 行级复用、无全历史物化、写路径融合 scatter、无逐请求 Python 循环、无 .item() 同步）
4. 量级上限是多少？（对齐 D.4 基线：decode 步各相位应 ≈ 或优于 fia 的 0.6~1.1ms 量级；16K 写路径应显著优于 215ms；**任何相位禁止出现随历史长度线性增长的全量恢复/搬运**）

**子代理强制**：凡编写或审查算子的 subagent，除第 0.4 节第 2 条的「先读档案再动手」义务外，任务书还必须附带本表（D.4 相位基线）与上述四问，并显式要求重读**附录 D.4 原始打点日志全文**（不是只看结论数字——日志里有前人每个相位的真实时间戳形态）；子代理交付物若未回答四问或未对照 D.4，退回重做。

#### 0.7.3 D.4 的四条直接推论（写算子前默背）

1. **dequant 相位必须不存在于热路径**：INT2 解包/反量化只能融合在 attention kernel 的 tile 流水里（UB 内），任何"先 dequant 到 HBM 再 attention"的结构即否决。
2. **attention 不是瓶颈，别再优化错方向**：FIA 32K 仅 ~18.7ms；算子设计重心是"如何让 INT2 路径的 attention 也保持这个量级"，而不是别的地方。
3. **写路径是第二瓶颈**：phase1_stores 215ms/16K tokens 不可接受——store 必须融合（clip+quant+pack+scatter 单 kernel），禁止 torch 小算子拼接。
4. **prepare/host 725ms 是异常信号**：host 侧任何随 token 数增长的处理（逐请求循环、同步、Python 组装）都会在这里现形——批量元数据全部设备侧向量化。

#### 0.7.4 子代理同样适用（强制，主代理必须逐字下达）

以下指令是对**主代理及其派生的每一个子代理**的同等约束，主代理在派发任何算子相关任务时必须**逐字**包含它：

> 「写的算子的时候第一精度一定要准确，第二你和包括你的subagent在设计和编写每一个ascendc算子的时候一定要反复去reference "D.4 失败 OSCAR 32K 算子打点原始日志（完整保留）"，前人已经给你踩过坑了，要去避免这种慢的算子，想办法设计出来速度快，然后精准的还原原生oscar逻辑的算子。」

子代理据此必须做到（缺一即退回重做）：

1. **先读档案再动手**（0.4-2）：先读 `issue1_full_record.md` 症状速查表与其子系统全部相关条目；写算子前**必须重读附录 D.4 原始打点日志全文**（逐行 JSON，不是只看 D.2/D.3 的结论数字——要看到前人每个相位真实的时间戳形态：dequant 6499.8~6655.1ms 是怎么吃掉 95.4% 的、phase1_stores ~209~215ms 是怎么堆出来的、fia 为什么只有 7~18.7ms）。
2. **精度第一**：任何实现先逐位对齐 PR 语义并通过纯 torch 参考对拍（冻结容差，禁止事后放宽），再谈性能；禁止以降低累加精度、跳过窗口段、改近似量化器、省边界处理换速度。
3. **D.4 四问交付**：每个 kernel 头注释与 `docs/design.md` 对应小节必须含「D.4 对照段」——对应哪个相位、前人在该相位怎么死、本实现凭什么结构性不死、预期量级 vs D.4/原生基线。
4. **禁止慢算子结构**：任何随历史长度线性增长的全量恢复/搬运（全历史 dequant、物化 BF16 历史、逐行 inline dequant）、写路径小算子拼接、host 热路径逐请求循环/`.item()`，在设计评审时即否决，不得进入实现。
5. **子代理交付摘要**必须列出：参考了档案/D.4 的哪些条目与数字，以及它们如何影响了设计决定。

## 1. 任务目标与完成定义

将指定 **OSCAR vLLM PR** 中的 KV Cache 量化算法适配到 vLLM Ascend 0.23.0 对应的软件栈，重构相关底层算子，使用 **AscendC** 实现并优化，使其能够运行在 **GDN 线性注意力与 FULL 全注意力混合模型**上。

任务必须同时满足以下条件：

1. **算法范围正确**：OSCAR 仅作用于 FULL 层的 K/V；GDN 层的 conv、SSM 状态及其原生计算、更新语义保持不变。
2. **真实节省 KV 显存**：History 使用 INT2 持久化存储，Sink/Recent 保持 BF16。节省必须反映到物理分配或可用 KV 容量，不能只改变数据格式而保留原来的冗余分配。
3. **功能完整**：支持首次 prefill、chunked prefill、普通 decode、原生 MTP/speculative decoding、混合长度 batch、长上下文和目标启动配置。
4. **性能不慢于原生**：在相同硬件、模型、软件、输入和启动条件下，适配后的端到端性能不得慢于原生 vLLM Ascend。必须实测，不能从 INT2 压缩比推导性能结论。**算子层面同样不允许任何相位差于原生**——上一版失败根因即 32K 步 dequant 单算子 6.5s/卡（附录 D.3，占该步 95.4%），本次任何算子/相位出现数量级退化即判失败。
5. **外部集成**：不修改真机上的 vLLM Ascend 原始源码；通过外部插件、注册、Hook、子类化或受控运行时 monkey-patch 集成。
6. **可直接部署**：交付真实可运行代码，以及一个完成“安装插件 → 编译 AscendC → probe → 清理本任务 NPU 资源 → 正式启动服务”的 Bash 入口。
7. **可审计**：每个完成的 Checkpoint 都有代码位置、相关代码片段、解释和适用的测试或性能证据。没有执行的验证必须明确标记为未运行。

**不得将以下状态报告为完成**：仅完成设计；仅 Python reference 正确；仅编译成功；仅 HTTP 返回 200；仅短序列可运行；未进入 OSCAR 路径；MTP 被关闭；长序列回退；**存在任何回退/降级逻辑**（静默回退原生路径、特定序列长度或 batch size 下跳过 OSCAR、以显式报错之外的方式降级）；显存收益未落地；性能或精度未验收；**任何算子/相位耗时差于附录 D.1 原生基线**。

## 2. 执行边界与要求优先级

### 2.1 硬约束

| 编号 | 必须遵守的要求 |
| --- | --- |
| H01 | 不修改、覆盖或替换真机 vLLM Ascend 原始源码文件；适配代码放在独立工程。不要通过修改原生 vLLM 文件绕过此限制。 |
| H02 | 保留用户原限制：**“不准任何 cp”**。交付脚本不得使用 `cp` 命令，也不得用其他复制、写入或替换手段覆盖原生代码以实现适配。插件和算子通过独立工程的安装、构建和加载机制集成。 |
| H03 | **严禁参考、阅读、复制本地任何失败的 OSCAR 实现及其相关代码仓**（防污染红线，详见第 0.2 节）。失败遗产中允许使用的只有：当前工作区 `issue1_full_record.md` 的报错日志（避坑用）与附录 D 的性能数据（校准目标用）。 |
| H04 | 新增的量化、反量化、旋转、逆旋转、裁剪、移位、打包、解包及相关 KV 数据搬运均在 NPU 上执行，核心数据路径用 AscendC 实现。 |
| H05 | 不通过 `.cpu()`、`.to("cpu")`、NumPy 或逐元素 Python 运算处理在线 KV 数据；热路径不得增加逐请求 Python 循环、`.item()` 等同步开销。 |
| H06 | 仅替换 FULL 层所需的缓存布局与读写/Attention 路径；保留 GDN 状态和原生页号、层号、组共享页的逻辑对应关系。 |
| H07 | 必须重写 Decode Stage1 为真正的 **fused INT2 CV kernel**；CV 的含义与计算分工以指定 PR 和目标硬件实现为准，不能只改函数名。**（v2 核实：OSCAR 上游无 "CV" 术语——两个 OSCAR 参考仓中均不存在；在目标硬件上 CV = Ascend 的 Cube/Vector 双计算单元分工，参见 references/vllm-ascend `attention/dsa_v1.py` 与 `docs/design.md` §5.2 的落地。）** |
| H08 | 不保留冗余的完整 BF16 History、重复 Sink/Recent staging 或重复历史 MTP shadow cache；不得用 KV 双写抵消压缩收益。 |
| H09 | Decode/verify 不得每步执行全历史 `full_dequant + inverse rotation`，不得把完整历史恢复到 HBM 后再调用普通 Attention。 |
| H10 | chunked prefill 不重复搬运或压缩已完成处理的历史；首次 prefill 尽量减少不必要的压缩及压缩后立即恢复。 |
| H11 | MTP 必须遵循原生 vLLM Ascend 的计算、提交和回滚语义；不能误把 verify 当成普通 prefill，不能增加重复计算。 |
| H12 | MTP 对同一历史 INT2 数据应跨 query 复用，历史 HBM 读取量不得随 `q_len` 线性倍增；必须以 kernel 设计和测量证明。 |
| H13 | 16K–50K 输入长度必须实际进入并使用 OSCAR，不得静默回退；必须兼顾混合长度 batch。 |
| H14 | 必须保持附录 A 的目标启动参数，包括 TP=4、MTP、异步调度、图模式、W8A8 权重量化和 GDN cache dtype；不能通过关闭功能获得验收通过。 |
| H15 | 每次 probe、校准或临时服务结束后，先确认本任务创建的 worker 和 NPU 资源已释放，再启动正式服务。 |
| H16 | 任务一开始先把当前工作区下的 `issue1_full_record.md` 完整读一遍建立整体印象；执行中遇到任何不会的、不确定的、拿不准的或真机报错，必须再回该档案按开头症状速查表定位条目，然后才决定下一步；禁止凭猜测硬试（详见第 0.1 节）。 |
| H17 | **不准有任何回退逻辑**：任何序列长度、任何 batch size、任何阶段（prefill / chunked prefill / decode / MTP verify）都必须走完整的原生 OSCAR 语义压缩路径；不得静默回退到原生 BF16 全历史、不得跳过 OSCAR、不得降级。确实不可达的场景必须显式报错，而不是降级（详见第 0.3 节）。 |
| H18 | **算子耗时绝不允许差于原生基线**：以附录 D.1 同拉起方式重跑的原生基线为参照系；任何路径不得做全历史恢复，历史读取/恢复量必须对历史长度亚线性；交付实现必须自带 `oscar-timing` 同级分相位打点（prepare / stage_restore / phase0_store / materialize / dequant / fia / phase1_stores / summary）（详见第 0.3 节、附录 D.3）。 |

“纯 NPU”约束针对计算和 KV 数据路径。必要的配置读取、形状推导、op_host tiling、批量调度元数据、安装和日志工作可以在 Host 执行，但必须避免由此引入在线 KV 数据回传和频繁设备同步。调试时的小规模结果核对与在线实现分开，不能作为生产 fallback。

### 2.2 遇到冲突时如何处理

遵循以下顺序：**硬约束和任务目标 → 已核实的指定 PR/目标环境行为 → 本文中的初步设计建议**。

- 用户给出的布局数字和历史记录必须保留，实施时核实其适用条件，不能未经验证就硬编码。
- “保持三大条框架”“保持每页大小不变”等属于初步设计方向。如果只是把压缩后空出的空间变成 padding，不能满足真实节省显存的目标，该方案不得作为最终实现。
- 若硬约束之间在目标环境中确有冲突，给出代码级证据、已尝试路径和受影响范围；继续不依赖该冲突的工作，不能偷偷修改源码、改变算法或降低验收要求。
- 已明确授权按设计实施，不要在设计完成后重复询问是否开始。只有缺少无法推导的关键输入、必须改变硬约束或操作超出授权范围时才提出具体问题。

## 3. 目标环境、输入与参考资料

### 3.1 已提供信息

| 项目 | 用户提供的值或线索 |
| --- | --- |
| 模型 | `Qwen3.5-27B-w8a8-mtp`，GDN + FULL 混合架构 |
| 模型路径 | `/softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp` |
| 目标适配版本 | vLLM Ascend 0.23.0 |
| 部署规模 | 4 张 Ascend NPU，TP=4，DP=1 |
| vLLM 历史版本字符串 | `0.23.0+empty` |
| vLLM Ascend 历史版本字符串 | `0.23.1.dev0+g5cb98caaa.d20260822` |
| torch / torch_npu | `2.10.0+cpu` / `2.10.0.post4` |
| Triton | `3.2.0`；仅为环境信息，不改变 AscendC 实现要求 |
| 历史源码位置 | `/vllm-workspace/vllm`、`/vllm-workspace/vllm-ascend`；先只读核实 |
| 默认 OSCAR 窗口 | Sink 先取 `S=64`，Recent 先取 `R=256`，均须可配置并与 PR 对齐 |
| 正式服务配置 | 完整命令见附录 A，重构时原样保留 |
| 原生性能与错误证据 | 完整历史日志见附录 B、C；失败 OSCAR 与原生基线的 32K 性能对照见附录 D；全量 120 条真机调试日志见当前工作区 `issue1_full_record.md`（用法见第 0.1 节） |

这些版本和路径来自用户提供的历史环境。执行时记录实际版本、commit、加载路径和接口能力；不能只因开发版字符串不等于 `0.23.0` 就拒绝，也不能完全跳过兼容性检查。`torch` 含 `+cpu` 后缀本身不能替代 torch_npu/NPU 能力探测。

### 3.2 启动阶段必须补齐的输入

先在当前任务明确提供的资料、指定 `reference` 目录和正式代码仓范围内查找，不广泛扫描旧项目或失败仓库。建立 `docs/reference_manifest.md`，至少记录：

- OSCAR vLLM PR 的准确链接/编号、目标 commit、reference 路径、关联实现和测试文件。
- 目标 vLLM、vLLM Ascend 的实际 commit、安装路径、Python/torch/torch_npu/CANN/驱动/固件/编译器版本。
- NPU 型号、单卡可用 HBM、可用卡号、TP 拓扑和目标环境访问方式。
- 模型配置中的层类型、层数、KV head 数、head dimension、TP 后各 rank 的本地维度、GDN 状态形状和 dtype。
- 当前生效的 block size、KV cache spec、分组规则、Attention 后端、MTP 路由和图捕获机制。
- PR 的旋转矩阵或检查点来源、量化参数、校准流程、已有精度测试和配置方式。
- 公平对照需要的输入数据、输出长度、并发、采样参数、重复次数和质量验收指标。

**本指令未给出 OSCAR PR 的确切链接、reference 绝对路径或真机连接方式。** 若提供的执行环境中也没有，明确请求缺失项，并继续不依赖它们的整理工作；不得凭相似名称选取另一套 OSCAR 实现，也不得伪称已读过 reference。（v2 状态：本项目已锁定——OSCAR PR #46774 head `57286d5d`、快照 11 个文件；vLLM `0fc695fc`；vllm-ascend v0.23.0+PR#12607 `19e43698`；清单见 `docs/reference_manifest.md` 与附录 F。）

### 3.3 必须读懂的调用链

阅读与任务有关的完整调用链，包括接口、调用者、元数据结构和测试，形成带文件/函数位置的说明：

1. OSCAR：配置 → Sink/History/Recent 状态管理 → 旋转/裁剪/量化 → cache store → prefill/decode → 输出合并。
2. vLLM KV 管理：`kv_cache_utils.py` → cache spec/层分组 → block 分配与生命周期 → block table/slot mapping。
3. vLLM Ascend：`model_runner_v1.py` → 物理分配与视图 → FULL/GDN 后端 → worker 初始化和算子调用。
4. Qwen3.5：混合层结构 → FULL KV 路径 → GDN conv/SSM 状态 → TP 分片。
5. MTP：draft → target verify → acceptance/rejection → commit/rollback → 下一轮调度及状态可见性。
6. 执行模式：首次 prefill、chunked prefill、decode、混合 batch、异步调度、图捕获/回放、前缀缓存和页回收。

读完 reference 后，先完善第 9 节的 Checklist，再完成设计并直接实施。

## 4. 已有布局线索与必须核实的歧义

### 4.1 用户提供的“三大条”布局

原稿描述了统一页式缓存中的三条连续区域：

| 区域 | 原稿容量 | 用途 |
| --- | --- | --- |
| A | `nb × 15,360` 字节 | GDN 的 conv |
| B | `nb × 393,216` 字节 | FULL 的 K 或 GDN 的 SSM |
| C | `nb × 393,216` 字节 | FULL 的 V |
| 合计 | `nb × P`，`P = 801,792` 字节 | `15,360 + 393,216 + 393,216` |

原稿同时提供：

- 层分组表述为“4 组 × 16 层，每组包含 `[GDN, GDN, GDN, FULL]` 交替，共 64 层”。
- “每组共享一个 `KVCacheTensor`，共 16 个 Tensor”，每个大小为 `P × nb`。
- 在 `model_runner_v1.py` 中实际分配 16 个 `torch.zeros(P × nb, dtype=int8)`，每个形状为 `(P×nb,)`。
- FULL 使用 B/C 存 K/V，GDN 使用 A/B 存 conv/SSM，没有独立的 FULL 式 K/V。

原始偏移线索，统一以 `b` 表示页号、`t` 表示原稿中的索引：

```text
conv  = A_start + b × 15,360 + t × conv_element_bytes
K/SSM = nb × 15,360 + b × 393,216 + t × 512
V     = nb × 408,576 + b × 393,216 + t × 512
```

这些是核查入口，不是已经确认的地址公式。尤其不能直接把 FULL 的 token 寻址公式套到 GDN 的状态维度上。**（v2 状态：本项目已逐项核实——`P=801792 = conv(15360)+ssm(fp32 786432)` 的真实来源、"B/C 区=K/V" 证伪、INT2 位宽更正、分组与张量布局公式，见 `docs/design.md` §2.2 与 `docs/reference_manifest.md` §4；剩余真机关门项 Q-overlap 与 LCM 块大小行为在 `docs/checklist.md` 跟踪。）**

### 4.2 在写布局代码前逐项消除歧义

| 疑点 | 实施前必须查清的内容 |
| --- | --- |
| 4 组、16 层、16 个 Tensor 的关系 | 列出真实的层号 → 层类型 → cache group → tensor → 物理区间映射，解释分组与共享关系。 |
| “共享 B 条”的含义 | 区分共享布局模板、共享大分配、不同偏移视图与同时存活的真实地址别名；没有证据不得断言 FULL/GDN 同时写相同字节。 |
| `P` 与实际页布局 | 核实它是每个 Tensor 的页字节预算、组合状态大小还是其他单位，以及是否受 GDN 最大状态尺寸约束。 |
| 128、256、768、512 字节 | 原稿含 head_dim 可能为 128 或 256 的推测，以及 `768 × 2 = 1536` 的疑问。核实 hidden size、head_dim、KV heads、本地 KV 维度和 TP 分片，不能与 512 字节/token 混用。 |
| FP16 与 BF16 | 两者均按 2 字节/元素计容量，但运算和数据解释不同。原稿两种写法都出现；最终以配置和 reference 明确 dtype。 |
| INT2 位宽 | 原稿“INT2（4 bits per element）”与其 `0.25 字节/元素` 计算冲突。按 INT2 应为 **2 bits/元素、每字节 4 个元素**；4 bits/元素属于 INT4。编码、符号、位序和量化映射仍须核实 PR。 |
| History 的 160 字节/token | 原稿 K/V 各 256 元素时，裸 INT2 K+V 为 128 字节；160 字节是含 pad 的参考值。必须列出多出的 32 字节及实际元数据/对齐来源，不可硬编码。 |
| Sink/Recent 的作用域 | 原稿按页描述前 S/后 R；需对照 PR 确认请求全局窗口语义与物理跨页映射，不能在每个物理页重复分配整套 Sink/Recent。 |
| 固定页大小后的“节省” | 若空出的空间仍被原分配占用，必须证明它增加了可用缓存容量或确实减少分配；仅保留为 padding 不算节省。 |

## 5.0 设计方案总要求（全局架构先行，端到端联动）

> 设计文档（`docs/design.md`）不许是局部要点的拼盘。它必须**先用一张端到端的全局架构回答"所有部件怎么一起联动"**，再对架构上的每一个点逐点展开。碎片化的设计 = 集成阶段炸给真机看。设计评审时先过本节四条验收性质，全绿才算设计完成。

### 5.0.1 第一层：全局端到端架构（必须先写，缺一不算设计）

设计文档开头必须给出下列四张图/表，覆盖 **vLLM-ascend、调度器、KV 管理、OSCAR 语义、KV layout、MTP、prefill、chunked prefill、decode、prefix cache、抢占/生命周期、图模式、TP、异步调度、W8A8 权重量化**之间的全部联动：

1. **端到端生命周期图**：**一个或一组 batch 请求**（必须同时覆盖：单请求；以及混合 batch——长短序列不一、prefill / decode / MTP verify 共存、请求动态加入与退出）从 API 进入 → scheduler 调度与块分配（分组/块表/页；batch 内每个请求的窗口与历史范围如何分别推导） → worker/model_runner 前向 → FULL 层 OSCAR 后端与 GDN 层原生后端的各自路径 → 各阶段（首次 prefill / chunked prefill 续 chunk / decode / MTP draft+verify）的 KV 写入与读取 → 输出与页回收。图上每个节点标注：**数据形态**（BF16 / INT2 slot / staging BF16 / 元数据）、**所在设备与流**、**同步点**、**触发的原生符号与插件接缝**；混合 batch 的元数据必须展示批量向量化推导（无逐请求 Python 循环），且任意一条 batch 情形（短序列/空 History/跨页/混合长度/各种 batch size）都能在图上被指认。
2. **维度联动矩阵**：行 = OSCAR 的关注点（spec/布局、store、history attention、window、merge、旋转/clip/量化、校准、MTP、显存收益），列 = 原生机制（平台后端选择、KV spec 注册、分配/视图、块表与 slot mapping、调度块大小 LCM、prefix cache、Mamba/GDN 状态、MTP proposer、图捕获 FULL_DECODE_ONLY、TP 通信、异步调度、W8A8）。每格写清：原生行为（file:line 证据）/ OSCAR 如何接入（注册/wrap/子类/受控 patch，不改源码）/ 必须保持的不变量。
3. **关键时间线**：① 一个 token 从 projection 产出 → 旋转 → clip/量化/打包落盘（+staging）→ 被 decode/verify/续 chunk 的 fused kernel 消费 → 页回收的完整旅程；② MTP 一轮（draft 3 步 → verify(q_len=4) → 全接受/部分接受/全拒绝）的缓存可见性与窗口推导时间线；③ 抢占→恢复后各状态（INT2 页、staging owner、GDN conv/ssm）的一致性时间线。
4. **全局账两本**：(a) **显存/容量推导链**——从模型配置（层数/层型/head 维度/TP）→ spec 与分组（48 GDN + 17 FULL → 3 mamba 组 + 1 FULL 组 → 17 共享张量）→ 张量内布局（conv/ssm/尾切 K-V 区）→ 池块数与可用 token 容量（INT2 + 块大小机制的收益落点），全链路公式，不给局部孤式；(b) **性能预算表**——每个相位（prepare/store/history_attn/window_attn/merge/host）的 HBM 流量与计算量上界，对照附录 D.4 与 D.1 原生基线，host/device 分工与异步边界。
5. **长度标尺表（长度通用性，强制）**：短序列自不待言（L<S、L<S+R、空 History 已在窗口语义内覆盖）；**本项目的长序列工作负载 30K–60K 起步，向上直至 `max_model_len=262144`**。设计的每一点都必须给出一行长度标尺：在 16K / 32K / 50K / 100K / 262144 下，该点的**行为**（窗口边界、跨页、元数据形状、workspace 占用、kernel tiling 与 grid、块表列宽、打点形态）与**量级**（HBM 流量、计算量、耗时上界）各是什么。禁止任何"按长度分叉"的逻辑（某长度以上走不同分支=回退，0.5 判例 1）；确实随长度变化的量（split 数、tile 数、workspace）必须是**连续公式**而非分段分支。

### 5.0.2 第二层：逐点展开（架构上每个点一节）

架构图中的每个节点/维度都必须有对应展开小节，每节固定回答六问：

1. **原生机制是什么**（原生/PR 源码 file:line 证据，不许凭记忆）；
2. **OSCAR 语义要求是什么**（PR 证据；与 PR 不一致处进"差异登记表"，见 5.0.3-性质 1）；
3. **怎么接入**（entry point / 注册表 / wrap / 子类 / 受控 patch 的具体符号与时机；幂等与可撤销）；
4. **不变量与边界**（短序列/空 History/跨页/混合 batch/极限长度各自的行为）；
5. **失败怎么办**（fail-closed 的具体异常与诊断字段；**禁止出现"回退/降级/暂不支持"**）；
6. **怎么验证**（哪个 probe/测试/打点关门，验收标准是哪一条冻结门槛）。

### 5.0.3 设计必须证明的四条性质（评审判据）

1. **OSCAR 原生逻辑 100% 兼容、精度准确——但 PR 是按 vLLM（CUDA/上游）思维写的，其工程设计在 vllm-ascend 上必须重设计并允许优化**：
   - **必须 100% 对齐的是数值语义**：INT2 编码映射与位序、量化器公式与 fp16 舍入自洽、窗口（Sink/History/Recent）定义、旋转正交等价链（`q@R_k` / `@R_v^T`）、clip 语义、精度口径与验收容差。
   - **必须重设计/优化的是工程实现**（PR 原生思维是 CUDA/Triton 与上游调度，不是 Ascend）：Triton kernel 形态 → AscendC fused kernel（tile 内解包/在线 softmax/Cube-Vector 分工）；PR `supports_spec_as_decode=False`（verify 被归类 prefill 全量反量化——本任务 H09/D.3 明令禁止）→ Ascend 原生支持 q_len=4 verify 且历史 tile 跨 query 复用；PR `_cudagraph_support=NEVER` → 目标 `FULL_DECODE_ONLY` 图模式（UNIFORM_BATCH + 固定 split + 预分配 workspace）；PR 续 chunk 全量反量化+逆旋转物化 → 续 chunk 直接 fused INT2 attention（零物化）；PR 边界层 skip 等"allocator 机制未就绪"的权宜 → 在 Ascend 布局内正面解决或显式登记；staging arena 的原子协议 → 按 NPU 能力重证等价。
   - **每一项"PR 工程设计 → Ascend 重设计"都必须证明语义等价**（数学等价链/数值对拍）并登记进差异表（差异 = 实现形态差异，不是语义差异）；PR 快照未覆盖的语义（spec decode 融合、hybrid 混合模型、图模式、MLA 真集成）不是"差异"，是 Ascend 侧必须补全的设计自由度——按 OSCAR 语义自行设计并自证，标"PR 未覆盖 + 自证方式"；PR 未定义清的地方标"待核实"并给复核路径；数值门槛冻结在前，事后放宽即判设计失败。
2. **与 vllm-ascend 100% 兼容**：只经允许接缝接入、不改原生文件（H01/H02）；GDN 的 conv/SSM 状态与原生页号/层号/组共享页关系不变；调度块大小 LCM、prefix cache、页复用/抢占、MTP proposer 语义不变；FULL_DECODE_ONLY + 异步调度 + TP=4 + W8A8 + mamba cache dtype 共存；插件注入失败即显式中止，不冒充成功。
3. **快——全链路无"等"和"慢"，且对所有长度成立**：长度标尺内（30K–60K 起步至 262144）任何相位不得出现随历史长度线性增长的全量恢复/搬运（0.3/0.7 重申）；设计必须列出**等待点清单**（设备同步、host 热循环、串行小 kernel、HBM 往返、重复搬运、锁/事件、AiCPU 回退、Python 组装元数据），逐项给出结构性消除或量化上界；历史读取量对历史长度亚线性（无全历史恢复）；MTP 历史 tile 跨 query 复用（不随 q_len 线性倍增）；每个算子带 D.4 对照段（0.7）；相位耗时不得差于附录 D.1 同拉起原生基线。
4. **无回退逻辑**：设计中不得存在任何回退/降级分支（0.5 判例适用）；不可达场景 = 显式报错 + 诊断字段；静态扫描工具（`test_no_fallback_static.py` 类）必须把"回退字样/模式"列为硬闸。

### 5.0.4 设计文档自审清单（写完必须逐项打勾）

- [ ] 任意 token 的完整旅程能在架构图上被指出来吗（产生→落盘→被消费→回收）？
- [ ] 每个联动维度都有原生源码行号证据吗？（凭记忆的论断视为无证据）
- [ ] 性能预算表覆盖每个相位且对照 D.4/原生基线吗？
- [ ] 全文存在任何"暂不支持/跳过/回退/降级"字样吗？（存在即返工）
- [ ] 每个设计点都有长度标尺（16K/32K/50K/100K/262144 的行为与量级）吗？30K–60K 起步的长序列是主战场，不是边角案例。
- [ ] 待核实项是否全部列出且各有真机复核脚本/关门 phase？
- [ ] 差异登记表（vs PR / vs 原生）是否完整且逐项有证据？

## 5. 算法与缓存设计要求

### 5.1 保留 OSCAR 语义，分别设计存储与计算

按用户提供的算法说明：

```text
Sink    : 固定的初始 tokens，BF16
History : 历史 tokens，旋转 + 裁剪后量化为 INT2
Recent  : 最近 tokens，BF16

逻辑写路径：KV → Rotate & Clip → Quantize/Pack INT2 → Paged Cache
逻辑读路径：Paged Cache → Dequantize → Inverse Rotate → Attention
```

以上读路径描述数学语义，不意味着每个 decode/verify step 都要在 HBM 中生成完整 BF16 历史。必须研究 PR 中旋转、Query 变换、Attention 累加和输出逆变换的具体关系，证明融合实现与参考算法一致，再确定哪些变换可以合并或移动。不能未经证明就把 K/V 的逆旋转随意换到 Query 或输出侧。

`--quantization ascend` 对应的现有模型权重量化配置必须保留；OSCAR KV 量化配置按 PR 的方式通过外部适配接入，避免覆盖或混淆 W8A8 权重量化。

### 5.2 先定义逻辑窗口，再映射物理页

以参考实现确认的请求级窗口语义为基础，定义序列长度 `L`、配置 `S=64`、`R=256`。对于不重叠窗口，可用以下边界核对短序列：

```text
s = min(S, L)
r = min(R, L - s)
h = L - s - r

Sink    : [0, s)
History : [s, L - r)
Recent  : [L - r, L)
```

最终必须对照 PR 确认边界语义，覆盖 `L < S`、`L < S+R`、空 History 和跨页情况；不能直接使用可能为负的 `H = T-S-R` 分配内存。

设计必须回答：

- token 如何由逻辑位置映射到 block table、物理页和各段偏移？页号与层号的原生关系如何保留？
- Recent 滑出后何时压缩为 History？如何做到正常追加时仅处理新增/迁移 token？
- Sink/Recent 如何只保留必要的 BF16 数据，并与 History 分配一起参与容量核算？
- MTP 的已提交与暂存 token 如何区分？接受、部分接受和拒绝后，长度、页表、窗口、量化参数及状态如何一致更新？
- GDN 与 FULL 的共享分配或视图边界如何保证不重叠写坏？若原分组阻止回收压缩空间，如何在外部适配范围内解决？
- 前缀共享、页复制/写时复制、请求完成/取消、页复用、抢占与恢复时，窗口身份和元数据如何保持正确？

### 5.3 必须给出的字节公式

不要把“256 维”当成全局常量。按 **每层、每 rank、每 token** 定义：

```text
E_K = n_kv_heads_local × d_k
E_V = n_kv_heads_local × d_v

BF16_KV_payload = 2 × (E_K + E_V)                           # 字节/token
INT2_K_payload  = ceil(2 × E_K / 8)                         # 字节/token
INT2_V_payload  = ceil(2 × E_V / 8)                         # 字节/token
INT2_KV_payload = INT2_K_payload + INT2_V_payload

align_up(x, a) = ceil(x / a) × a
```

上式仅是 payload 下界；若逐 head/group 单独打包，应按真实打包单元分别取整后求和。继续展开 scale、zero point（若 PR 使用）、旋转参数、分组描述、长度、页表及 padding 的布局和对齐。明确元数据按 token、group、page、layer 还是 rank 计费，防止漏算或重复计费。

原稿示例在 `E_K = E_V = 256` 时：

```text
BF16/FP16 K = 512 字节；V = 512 字节；K+V = 1024 字节/token
裸 INT2 K  = 64 字节；V = 64 字节；K+V = 128 字节/token
参考 History K+V = 160 字节/token（含 pad，组成待核实）
```

为实际布局给出以下完整预算，并区分共享分配，避免重复相加：

```text
M_FULL = M_Sink_BF16 + M_Recent_BF16 + M_History_INT2
       + M_quant_metadata + M_mapping + M_alignment

M_cache_total = 所有真实物理缓存分配的总和
M_runtime_extra_peak = 旋转常量 + 算子 workspace + MTP 必要暂存
                     + 图捕获相关缓冲及其他新增分配的实际峰值
```

必须同时报告固定 token 数下的实际字节和固定 HBM 预算下的可用 token/block 容量。原生 KV 池可能按预算预分配，不能只比较进程总显存；也不能只给 FULL 裸 INT2 的理论压缩比，而忽略 GDN 和新增开销。

允许算法必需的有界工作区和 NPU 片上 tile 暂存，但必须说明生命周期、峰值与复用方式；不得演变为完整 BF16 History 副本。MTP 必要暂存只能服务原生推测生命周期，不得复制整段历史缓存。

### 5.4 三大条框架的采用条件

优先复用原有 KV 管理、block table 和逻辑分组，仅替换 FULL K/V 的存储和读取。原稿建议维持 GDN 的 A/B 区域，改造 FULL 使用的 B/C 区域；这是一条需要验证的候选路径。

设计文档必须证明：

1. GDN 物理视图、状态容量与更新语义保持正确。
2. FULL INT2 的节省能够被 allocator 或容量规划实际利用。
3. 无原生 FULL BF16 KV 与新 INT2 KV 并存的冗余池。
4. 新物理布局、原生页表逻辑和算子寻址完全一致。

若上述条件不成立，调整外部缓存规格/视图/分配适配方案并说明依据；不能以“最小改动”为由保留无效的显存优化，也不能修改原生源码绕过问题。

## 6. AscendC 算子与执行路径

### 6.1 先做完整算子清单

建立 `docs/operator_inventory.md`。逐项记录输入输出 shape/dtype/layout、调用阶段、数据量、同步点、现有实现、AscendC 入口、融合归属和验证方法。至少覆盖：

| 算子/能力 | 必须处理的问题 |
| --- | --- |
| `rotate_clip_quant_int2` | 旋转、裁剪、scale/量化参数、量化、位打包和写入的融合；K/V 参数分别核实。 |
| INT2 pack/unpack | 2-bit 编码、位序、尾部元素、head/group 边界、对齐、并发写入。 |
| KV Store / Recent→History | Sink/Recent 正确写入、窗口迁移、页地址映射，避免 staging 和双写。 |
| `dequant_inverse_rotate` | 用于参考对齐和确有需要的有界恢复；不得成为 decode/verify 全历史恢复路径。 |
| Decode Stage1 | 真正 fused INT2 CV kernel：压缩历史读取、解包/反量化、所需变换与 Attention 计算融合。 |
| Sink/Recent/window attention | 与 History 部分统一注意力语义，避免由大量 Torch 小算子拼接。 |
| Stage2/输出合并（若需要） | 正确合并各段/分块的 softmax 统计量和输出，验证稳定性。 |
| MTP 多 query verify | 同一历史 tile 跨 query 复用，正确 causal mask、位置和接受/拒绝后的缓存可见性。 |
| Prefill/chunked prefill | 复用原生必要计算，增量存储，避免旧 chunk 重搬运和重复量化。 |
| 批量元数据/索引操作 | 长度、slot/block 映射和提交回滚所需处理，避免逐请求 Python 热循环和 AiCPU 数据路径。 |

以上名称用于表达职责，最终函数名、文件名和融合边界由 reference 与目标硬件确定。不能机械地把每一行都实现成独立 kernel。

### 6.2 Decode 与 MTP 的性能不变量

- **先把上一版的失败数字当作设计前提（附录 D.3）**：32K 步 dequant 单算子 6.5s/卡、占该步 95.4%，而原生整段 32K prefill 才 4.6s。任何会产生"随历史长度线性增长的全量恢复/搬运"的设计，在写代码前就必须被否决。
- 不能每个 verify step 对全部历史做显式 `full_dequant + inverse rotation`。原稿指出稠密逆旋转可能额外引入 `O(LD²)` 计算；必须给出实际实现的计算量和带宽分析。
- 不将历史长度为 `L` 的完整 BF16 K/V 写回 HBM，再用另一个 kernel 读取做 Attention。
- MTP 不为每个 query 单独扫描同一份历史 INT2 HBM。设计历史 tile 的读取与跨 query 复用，量化 `q_len` 增长时的历史读取量。
- 多 query 必要的 Attention 算术会随 `q_len` 增加；禁止的是重复历史搬运、重复恢复及重复执行原生已经完成的工作，不能用省略必要计算满足指标。
- KV Store、window attention、恢复与合并不能堆积大量 Torch 小算子；用 profiler 检查 kernel launch 数、设备空隙和 Host 调度开销。
- 对等价的原生算子或 Attention 阶段做分阶段性能对照，融合后的算子性能应接近原生；最终仍须满足端到端不慢于原生的要求。
- 融合必须落到 AscendC 内核的数据复用和执行实现；仅包装多个既有调用为一个 Python API 不算完成。
- 对混合长度 batch 使用批量元数据和合适的 tiling，避免按最长请求无条件搬运所有请求的填充历史。

### 6.3 每个核心内核的设计交付内容

给出 AscendC 伪代码及最终实现，解释全局内存/片上缓冲布局、tile 选择、硬件计算单元分工、异步搬运与同步、累加精度、mask、边界处理、跨核归约和 workspace 生命周期。

**每个内核还必须交付一个「D.4 对照段」**（第 0.7 节铁律）：① 该内核对应附录 D.4 打点的哪个相位；② 前人在该相位的失败模式（逐行 inline dequant / 全历史物化 / 写路径冗余搬运 / host 异常开销）；③ 本实现结构性规避的具体机制（tile 融合、UB 内解包、一次性 136B/token 历史读取、行级复用、融合 scatter、无 host 热循环）；④ 预期量级与 D.4 基线/原生基线的对比结论。**没有 D.4 对照段的内核设计视为未完成。**

**精度门槛先行**：内核进入性能对照前，必须先通过与纯 torch 参考实现的对拍（位级或 `configs/acceptance.json` 冻结容差）；数值不达标即返工，禁止带错跑分。

图捕获所需的固定地址、workspace、算子注册与动态长度元数据必须与目标 `FULL_DECODE_ONLY` 路径兼容；MTP 中 `enforce_eager=true` 的实际作用域以原生行为为准，不能擅自把整个服务改成 eager。

## 7. 外部集成架构与初始化

以以下结构为起点，补全实际文件、函数和注册位置：

```text
原生 vLLM scheduler / KV manager
  └─ 原生 vLLM Ascend worker
       └─ 外部注册 / Hook / 子类 / 受控 monkey-patch
            └─ OSCAR plugin package
                 ├─ 配置、兼容性探测、FULL 层路由
                 ├─ KV spec / 视图 / 分配适配与批量元数据
                 ├─ prefill / decode / MTP 集成
                 └─ independent operator package
                      ├─ AscendC op_host / op_kernel
                      ├─ custom OPP 构建产物
                      └─ torch extension / 自定义算子注册
```

必须说明每个外部接入点调用或包装的原生符号，以及不改原生文件的实现方式。`vllm.plugins` 等接口是否适用，以当前版本核实为准。（v2 状态：本项目实例——`vllm.general_plugins` entry point + meta-path 延迟 patch（防 #28 循环导入）+ `register_custom_kv_cache_specs` + `get_attn_backend_cls`/`get_kv_cache_spec`/`_allocate`/`_reshape` 三处 wrap + `ASCEND_CUSTOM_OPP_PATH` 算子加载链，见 `docs/design.md` §3 接入点表。）

初始化要求：

1. 版本判断采用版本/commit 记录与接口能力 probe，不使用单一字符串相等判断，也不使用无条件兼容放行。
2. 插件导入阶段避免提前触发平台初始化和 `DeviceOperator` 循环导入；明确加载时机，验证 CLI、API server 和各 worker 的导入顺序。
3. monkey-patch 必须幂等，保留函数签名与实例/类/静态方法的绑定语义，支持撤销到原生入口。
4. 校验 worker 中实际加载的插件、OPP/扩展路径和算子版本，不以主进程导入成功代替全 rank 验证。
5. 明确 NPU stream、设备、dtype、workspace 与图模式契约；Host 包装层不做 KV 数值计算。
6. OSCAR 被启用时，注册或路径选择失败必须明确失败，不能打印“跳过注入”后以原生路径冒充成功。

## 8. 一键部署、probe 与历史故障处理

### 8.1 唯一正式入口

最终交付一个 Bash 脚本，例如 `scripts/install_probe_serve.sh`，并在 README 给出一条实际可运行的命令。内部可以调用模块化子脚本；用户无需手动补做安装、编译或清理步骤。

执行顺序必须为：

```text
读取配置并记录环境/源码状态
  → 检查 NPU、依赖、编译器和接口能力
  → 安装外部插件并编译/加载 AscendC 算子
  → 若 PR 要求，生成或验证旋转/校准检查点
  → 执行算子、集成、TP=4 和目标路径 probe
  → 关闭临时引擎/worker，清理本任务资源
  → 验证 NPU 进程与内存已释放
  → 按附录 A 及必要的 OSCAR 插件配置启动正式服务
  → 验证就绪、实际推理及 OSCAR 路由
```

脚本必须：

- 在关键步骤失败时以非零退出码退出，打印阶段、错误、完整日志位置；probe 失败或资源未清理完毕时不得继续拉起正式服务。
- 可重复执行，记录插件/算子/配置版本和构建结果，避免加载旧产物。
- 用清晰的进程生命周期和退出处理管理本任务的 API server、EngineCore、worker、校准进程及共享内存。
- “清理 NPU”指释放本任务创建的进程和资源，并验证释放结果；不能只调用 `empty_cache()` 后假定 worker 已退出，不能无差别终止他人任务或重置整机设备。
- 对编译、worker 初始化、probe、退出等待和健康检查设置可诊断的超时，输出每个 rank 的进展。
- 正式启动前核对原生源码未被修改；保留目标命令各项参数，新增 OSCAR 配置的来源与作用必须明确。

开发期可以使用较小 probe 缩短反馈时间，但最终验收必须恢复目标配置、TP=4、MTP 和规定的长序列场景。

### 8.2 将历史错误转化为回归检查

2026-12-11档案#181：9243276在实际swap恢复后仍Trap。修复reset按current行号覆盖prev accepted快照，真实native reorder/同步/GPU correction/SSM选择链负控；同场回归连续恢复迁页、共享/NULL/lookahead字节保护。checkpoint protocol v2隔离旧错误remote prefix且保持新版本跨重启复用；allTP完成日志单条去重，不改原生external hit百分比。官方未修改Qwen3.8-27B配置target/draft均262144，32K上限推断不用于本轮归因。证据见[兼容审计](docs/issue1_compatibility_audit.md)，未连接NPU，不声明硬件故障已排尽。

2026-12-10档案#179/#180：自写offload在KV近满、换出恢复后Trap。新增真实native页表后处理双队列错页反例、partial restore的manager/pool错误hash反例及预算/verifier边界回归；模型流在任何页复用前等待旧GDN writer，非对齐prefill先物化下一状态边界。另保留MTP整batch skip导致历史空洞的未修边界回归，不能只放宽fit gate。详见 [兼容审计](docs/issue1_compatibility_audit.md)，CPU通过不升级NPU/图/服务状态。

2026-11-12档案#175（同族#153）：finite C4/C16 已写入manifest却漏登扩展自报capabilities，启动被拒绝。补齐绑定能力表，必须执行完整C++/CMake/Python能力集合对拍与loader差集诊断测试；保持严格加载校验，重新编译后真机启动仍待用户确认。

2026-10-28本地续审#163：不得由固定32K内部块对齐外推align永无末4续块。回归覆盖实际prefix命中、末尾剩余预算、同块/换块SSM与conv状态、nativeprefill最终提交/下一decode及图恢复；当前修复扩展到none/align，见[修复与207项回归](docs/gdn_prefill_state_20261028.md)。这不是新增真机条目。

2026-10-28档案#173/#174：性能已达标但127条PC质量集十轮top3四项不合格。native_exact局部旋转方案后来被用户反馈否决，默认已撤下。保留失败与独立数值证据，不再启用该policy；见[历史交付及撤下](docs/native_exact_current_precision_20261028.md)。

2026-10-28新增档案#172：用户实测34bc的64K达标，但32K及以下退化30%。所有长度统一撤销decode批量Cast，恢复232b完整decode源；C16保持34bc完整源。禁止新增长度分界；新回归门同时固定两条阶段路径和原分流/配置身份，见[通用修复](docs/universal_regression_repair_20261028.md)。

2026-10-23新增档案#171：PC开启时20请求decode周转可能淘汰GDN prompt checkpoint，联合命中归零。外部原生引用保留与完成/取消/抢占/共享/卸载回归见 [证据与成本](docs/prefix_checkpoint_retention_20261023.md)；仅主机通过，不升级NPU/质量/性能状态。

下表给出需要防止重现的问题，不把单条日志直接当成已确定根因。完整原始材料见附录 C；**全量 120 条调试日志在当前工作区 `issue1_full_record.md`（前 107 条 = 上一版失败实现全过程；第三部分 [74]~[86] = 本项目首轮 13 轮新故障模式，其速查索引另见附录 E），按第 0.1 节的查表方法定位，实施任何阶段前先把其中同类故障模式登记为本表的回归检查项**。

| 历史现象 | 必须落实的检查与处理 |
| --- | --- |
| #181 恢复后accepted行身份错配、external0误判卸载无效 | 保持prev-row D2H快照直到native remap，只重置恢复行current状态并移除该旧ID；真实完成+恢复+重排链负控验证。checkpoint协议隔离旧payload并验证新版本重启hit。swap完成须allTP/唯一receipt，取消标discarded，不能改原生百分比假造命中。 |
| #179/#180 自写offload反复换出恢复后Trap | 计数副本事件不能替代页表/物理池reuse屏障；覆盖旧global后处理与新zero/copy/table上传及async restore的次序。partial state不得冒充完整GDN hash；执行真实native splitter/manager/pool负控，保留单token完整verifier。MTP整批skip空洞另列未修，错误码/blk编号不能替代首错族/码。 |
| #163续审：PC align的warm spec-width prefill读错GDN状态 | 保留真实prefill分类与第0列最终提交，阻止误入decode图；normal decode/dummy/capture保持。末尾预算、prefix命中、跨块预处理、conv/SSM与下一decode成链验证，不用总输入长度分界。 |
| #173/#174 四指标精度不合格；native_exact方案无有效模型交付 | 默认撤下该policy并清除旧配置残留，保留失败证据；局部旋转误差改善不能替代四项质量与两性能场景共同验收。 |
| #172 长输入改善而短输入回归 | 不将某个prefill helper直接移入共用decode；拆开实际执行阶段，保住已达标基底。所有长度使用相同组合，禁止按输入/context/历史长度切版本；两端目标必须同时成立。源码身份与实际路由测试防止生成链混回撤下项。 |
| #169 C16启动图缓存输入解包expected20，worker失败后继续空等 | 外部插件加载前校验kernel/forward输入数与example_inputs，不兼容走原生cache-miss重编译并保留AOT包装；外层/内层缓存按源码/配置/版本隔离；quiet启动发现明确worker失败即显示片段并清理，不能仅看父进程存活。 |
| #168 timer最后汇总str+float报错 | 官方trace ts为字符串、dur为数值；解析入口统一规范化并覆盖官方flow，混合类型全目录CLI回归；优先--summarize-only恢复已有导出，不能要求重跑模型或伪造断点。 |
| #167 timer单tokenflush空TPOT median；daemon worker不能解析profiler | 空延迟分布用null与sample_count0；worker仅采集raw，两个服务释放后普通子进程离线analyse，校验真实设备任务导出，不能以SDK返回None/0认定成功。 |
| #166 校准 LLM 两层 fork 后 `Invalid thread pool!` | 在校准子进程创建和 vLLM 导入前设置 `VLLM_WORKER_MULTIPROC_METHOD=spawn`，核 EngineCore/Ascend worker 都用原生 get_mp_context；父进程建池不能替代两层隔离，正式服务配置保持。 |
| #165 prepare-rotations 下载 GPQA 报 SSL 自签名证书链错误 | 默认使用随包固定 SHA 的官方数据，实际 wheel 必须包含压缩数据；禁网主机验证、数据 SHA 参与 PT 缓存身份，缺失匹配 PT 自动校准，数据损坏/显式坏 PT 继续失败，不关闭 TLS。 |
| #151 history解包64.71%，用户candidate整轮仍约19分钟 | 新整数布局/half转换保持旧数学和live/padding检查，原核保留独立对照；65536码穷举、特殊half逐位、NPU图和同形2+5速度门必过，局部份额不能外推整体19→8。 |
| #151 q4测量已完成却最终缺证据：阶段状态覆盖同名结果 | 子进程输出不得占用run_phase的`<phase>.json`；保留数据/退出状态两个文件，用真实子进程回归验证，不仅mock phase。失败显示具体缺失字段，不降低精度/签名门。 |
| #150 q1局部收益通过后，q4目标图占比仍未拆解 | 保留已验证内核；q4用实际paged BF16 FIA对照，并将正常Event与独立插桩分开。只按同核/引擎/来源解释SYS_CNT，不将跨核最大值、重叠区间或单算子×层数当全图实测；不重跑AISBench。 |
| #150后续：MTP q1/N128/S3 CV约48.5ms，q4约14.8ms；实际history仅6核参与 | 后续MTP的host q1标记允许独立逐token调度，但保留全部padding/task/数学/地址。真NPU同形逐位、图、2+5设备测速门先行；不用AISBench重跑，不把核数比或单样本份额当全程收益。 |
| #150 decode32无复用簇仍运行C4，0.104%差值阻断服务 | 用单请求query上界证明不可能成簇时选择既有fe0 INT2核；生产/probe共享分流，保留原始C4数值/图门。相同算子自比记重复性，实际C4仍执行ratio≤1.0；小差值不得冒充端到端根因。 |
| #148 局部 CV/K4 加速而用户 LongBenchv2 精度下降，整批仍远慢于原生 | 保留用户确认精度正确的 fe0 原内核；候选独立入口须同输入逐位、冻结 oracle、图回放和速度门全部通过。局部时间不得折算为用户整批占比；用同 rank/step/stream 的异步区间并集观察真实负载，完整模型精度与约8分钟目标仍由用户验收。 |
| #145 M128 CV在D64/Q6/context511出现NaN，Q1/Q4通过 | 同一score UB从MTE3读出切换到MTE2覆写必须建立MTE3→MTE2依赖；重复NaN工作区覆盖32行块及双lane边界。CPU-debug串行DMA不替代真NPU数值门；一键继续完整热点与native/OSCAR长请求并发性能门。 |
| `Unsupported vllm-ascend version: 0.23.1.dev0+g5cb98caaa.d20260822` | 区分目标版本与开发构建版本，核实 commit/接口兼容性，不误拒绝，也不盲目放行。 |
| `DeviceOperator` partially initialized / circular import | 调整外部插件导入依赖和注册时机，测试全新进程启动；不能捕获后跳过 OSCAR 注入。 |
| `Device string must not be empty` | 在创建 LLM/校准引擎前确认平台识别成功；定位先前导入失败，不用硬填 device 字符串掩盖问题。 |
| `LD_PRELOAD detected`、`Invalid thread pool!`、`ParallelOpenMP.cpp:64`、递归 terminate | 记录动态库和线程池环境，检查初始化、进程启动和线程设置顺序；通过复现诊断，不盲目增加预加载库或反复修改线程数。 |
| `No module named 'vllm._C'` | 按 Ascend 实际路径判断是否缺少必需能力，不能照搬 CUDA 扩展修复方式，也不能把所有 warning 都当作可忽略。 |
| Breakable cudagraph 被 Ascend 禁用的提示 | 区分原生平台能力提示与 OSCAR 新增故障，验证目标 `FULL_DECODE_ONLY` 实际执行路径。 |
| 旋转检查点生成时 NPU OOM | 历史记录为 NPU 0 总量 29.49 GiB、已分配 28.97 GiB、尝试再分配 172 MiB。核实 TP、残留进程、重复加载和校准峰值，不得用单卡加载整个模型或在服务占卡时重复加载模型。 |
| `'LLM' object has no attribute 'model'` | 使用当前版本实际支持的 worker/model 访问机制，不能假设前端 `LLM` 暴露内部模型。 |
| `function is not serializable`，提示 `VLLM_ALLOW_INSECURE_SERIALIZATION=1` | 核实 RPC 支持的消息/方法机制，优先使用已注册方法与可序列化数据；不能只因报错提示就默认打开不安全序列化绕过。 |
| `_guarded_pre_register() takes 1 positional argument but 2 were given` | 检查原函数签名与 Python 方法绑定，验证 CLI 参数注册和 worker 两条入口。 |
| probe 结束后 worker 未退、强杀、泄漏 shared_memory | 记录本任务进程与资源所有权，按顺序退出并等待，确认 NPU 释放，再启动下一阶段。 |
| `No available shared memory broadcast block found in 60 seconds` | 定位具体 rank 是否卡在编译、权重/KV 量化或通信；提供各阶段进度、超时和清理，不能只提高超时掩盖挂起。 |
| 原生 `rejection_sample` fallback warning | 记录其在基线中的状态；保持 MTP 语义，并区分原生警告与 OSCAR 新增的错误路由。 |
| 原生 int32/int64 `ArgSort` 转 AiCPU warning | profiler 区分原生已有路径与插件新增操作；插件热路径不得引入同类数据处理回退，也不能未经数值范围验证就把索引强转 float32。 |
| #140 配对20–30K/K4性能门失败；HCCL INFO、启动等待与TBE关停EOF同轮出现 | 原生/OSCAR同输入先核实各自4/4完成、清理和NPU释放，再按逐请求TTFT/TPOT/E2E及固定token的batch墙钟比较；性能比不达冻结阈值即失败。INFO与成功关停噪声不冒充启动首错，完整日志保留、终端仅精确折叠已证实的良性形态；设备归因仍要单独逐相位/逐source验证，不能从SSE墙钟反推CV内核时间或提高300秒死线掩盖。 |
| #157 默认APC首轮candidate服务四rank同步507035 vector trap | trap即冻结status_guard发现某族status非零（与#142同一Trap偏移0x264，内核未变）；后续定位到MTP attention族，具体错误码尚无回传。prefix hit=0不能排除APC align/自身窗口，低generation不能判定内部无draft。归因用默认关闭的 `OSCAR_GUARD_HOST_SYNC=1` 给出 site/family，不回读内容、不动fe0冻结集；later-draft仅按原生明确discard掩码隔离，活行非法slot保留给guard。详见2026-10-13复审。 |

旋转检查点若需生成，必须复用正确的权重量化与 TP 配置，明确其与模型/层/rank/维度/PR 版本的对应关系，避免重复校准和错误复用。校准中的旋转、量化及大规模数据计算同样遵守 NPU 约束，不能因处于离线阶段就转移到 CPU 处理。

## 9. 端到端 Checklist 与证据规则

先读 reference，再将以下初始清单细化为项目中的 **`docs/checklist.md`**。这是持续更新的唯一完成状态表，不能只在最终汇报时补勾。

规则：

- `[ ]` 表示尚未通过；`[x]` 仅表示该项验收已通过且证据存在。
- 每项保留稳定 ID。状态可补充 `pending / in_progress / passed / failed / blocked / not_run`；失败或未运行不得勾选。
- 完成后立即更新代码位置、必要片段、解释、执行命令、环境、预期与实测结果、日志/报告路径。
- 代码实现完成与 NPU 验证完成分别记录；静态审查、模拟或编译不能代替真机验收。
- 证据引用固定 commit 和文件/函数/行号；后续修改使证据失效时重新验证并更新。
- 若核实后某个补充项不适用，写明范围与证据，不能用“不适用”撤掉硬约束。

### 阶段 A：输入、环境与 reference 核实

- [ ] **A01** 建立 reference 清单，锁定 OSCAR PR 与相关 vLLM/Ascend commit，确认未参考失败仓库。
- [ ] **A02** 记录实际软件、NPU、CANN/编译环境、模型配置和原生源码状态。
- [ ] **A03** 跑通原生目标配置的基线，保存命令、输入、版本、MTP/图模式与资源记录。
- [ ] **A04** 读懂第 3.3 节调用链，记录 FULL/GDN、TP、KV 分组、MTP 和图模式的真实入口。
- [ ] **A05** 核实第 4 节全部歧义，给出层/组/Tensor/地址映射与字节来源。
- [ ] **A06** 读取 PR 的配置、旋转、量化和精度验证方法，完善本 Checklist，列出仍缺失的输入。
- [ ] **A07** 任务开始时已把 `issue1_full_record.md`（含第三部分 [74]~[86]）完整读一遍并掌握其查表用法（症状速查表 → 条目跳转），并将其中与当前任务相关的故障模式登记进第 8.2 节回归检查；确认不会参考任何失败 OSCAR 实现的代码（第 0.2 节红线）。

### 阶段 B：设计与预算

- [ ] **B01** 产出 `docs/design.md`，列出外部新增文件/函数/类及其包装的原生入口。**结构必须符合第 5.0 节**：全局端到端架构（生命周期图/联动矩阵/时间线/两本账）先行，逐点展开固定六问，自审清单逐项打勾；碎片化设计视为 B 阶段未完成。
- [ ] **B02** 完成请求窗口、物理页、GDN 隔离、TP 分片、页生命周期和 MTP 提交/回滚设计。
- [ ] **B03** 给出所有 payload、元数据、padding、workspace 和总 HBM 公式，证明压缩收益可落地。
- [ ] **B04** 完成算子清单、AscendC 融合划分、Decode Stage1 伪代码和逐阶段读写流程。
- [ ] **B05** 给出 decode 计算量、HBM 流量、MTP 跨 query 复用和 Host 调度预算。
- [ ] **B06** 固定功能、精度、性能测试方法和验收门槛，设计一键脚本及错误清理流程。

阶段 B 通过后直接进入实现；不必重复等待用户批准已授权的实现工作。

### 阶段 C：独立算子与插件实现

- [ ] **C01** 独立插件/算子工程可安装、可编译、可加载，原生源码未修改，安装脚本不使用 `cp`。
- [ ] **C02** 版本能力 probe、延迟注册和幂等 Hook 通过 CLI、API server、各 worker 初始化验证。
- [ ] **C03** 实现并验证 INT2 编码、旋转/裁剪/量化、KV store 与 Recent→History 增量迁移。
- [ ] **C04** 实现真实 fused INT2 CV Decode Stage1（CV=Cube/Vector，见 H07 注），并完成必要的分块/分段输出合并。
- [ ] **C05** Sink/Recent Attention、History Attention 和参考数学语义一致，数值稳定。
- [ ] **C06** 实现原生页表兼容的物理分配与视图，GDN 不受影响，HBM 中无冗余完整历史副本。
- [ ] **C07** 在确有需要的路径提供有界恢复能力，证明 decode/verify 不走全历史恢复。

### 阶段 D：端到端执行路径

- [ ] **D01** 首次 prefill 正确，未引入不必要的重复压缩和恢复。
- [ ] **D02** chunked prefill 正确，已处理历史不随每个新 chunk 重搬运或重压缩。
- [ ] **D03** 普通 decode 持续进入压缩历史路径，无全历史 BF16 HBM 恢复。
- [ ] **D04** MTP draft/verify 与原生流程一致，完整接受、部分接受、完全拒绝后的缓存和 GDN 状态正确。
- [ ] **D05** MTP 多 query 复用历史 tile，读取量测量支持“不随 `q_len` 线性倍增”。
- [ ] **D06** 混合长度和 prefill/decode/verify 混合调度正确，不依赖逐请求 Python 热循环。
- [ ] **D07** 16K、32K、50K 长输入实际使用 OSCAR，跨页与跨窗口边界均正确。
- [ ] **D08** TP=4、异步调度、目标图模式和 W8A8 权重量化共存，所有 rank 路由正确。
- [ ] **D09** 前缀缓存、页共享/复用、请求取消/结束、抢占恢复等目标环境可达生命周期通过验证。

### 阶段 E：精度、性能与显存验收

- [ ] **E01** 核心算子对齐参考；覆盖 pack/unpack、量化边界、尾块和 attention 数值误差。
- [ ] **E02** GDN 隔离检查通过；FULL 量化后的层输出、模型输出与约定质量指标达标。
- [ ] **E03** MTP 接受率、接受长度、输出正确性和有效生成吞吐完成对照。
- [ ] **E04** 固定 token 数和固定 HBM 预算两种口径下证明真实缓存收益，计入全部新增开销。
- [ ] **E05** profiler 证明无禁止的 CPU/AiCPU 数据处理、同步、冗余 KV 双写及全历史恢复。
- [ ] **E06** 按第 10 节逐工况比较原生性能；无未解释退化，不以平均值掩盖慢项；**任何算子/相位耗时不得差于附录 D.1 原生基线**（上一版 dequant 6.5s/卡的崩盘即判失败的标准，见附录 D.3）。
- [ ] **E07** 对照第 8.2 节验证历史故障防护，保存实际覆盖结果而非仅声明"已避免"。
- [ ] **E08** **无回退逻辑验证**：静态审查 + 全量工况扫描证明代码中不存在任何回退/降级路径；16K/32K/50K 与各种 batch size 下 OSCAR 压缩路径全部实际命中（H13/H17），不存在静默走原生 BF16 全历史的分支。

### 阶段 F：一键交付

- [ ] **F01** 一条 Bash 命令完成安装、编译、所需校准、probe、资源清理和正式启动。
- [ ] **F02** 验证正常退出、失败退出和中断后的清理，重复执行不会遗留 worker 或加载旧产物。
- [ ] **F03** 正式服务按目标配置启动并完成真实请求，记录 OSCAR compressed decode/MTP 路由证据。
- [ ] **F04** 交付代码、设计、完整 Checklist、测试/性能/显存报告、日志及 README 中的一键命令。
- [ ] **F05** 检查所有硬约束和未完成项，最终结论准确列出已验证范围、失败项及阻塞项。

### 每个 Checkpoint 的证据模板

```markdown
### C04 — fused INT2 CV Decode Stage1

- 状态：pending / in_progress / passed / failed / blocked / not_run
- 对应要求：H07、H09，以及相关验收项
- 代码版本：<commit>
- 实现位置：<文件:行号、函数/类名>
- 关键代码片段：<仅列能证明该要求的部分>
- 实现解释：<如何满足该要求；为什么没有走禁止路径>
- 验证环境与配置：<NPU、版本、TP、输入形状、模式>
- 执行命令：<可复现命令>
- 预期结果：<事先定义的判定标准>
- 实测结果：<数值、状态、路径命中、资源或 profiler 结果>
- 证据文件：<日志/测试输出/报告/trace 路径>
- 剩余问题与下一步：<如无则写无>
```

## 10. 验收矩阵与性能比较

### 10.1 功能与精度

至少覆盖下表。边界值应根据真实 block size、head/group 形状扩展，不能只测整齐形状。

| 维度 | 最低覆盖要求 |
| --- | --- |
| 窗口边界 | `S-1/S/S+1`、`S+R-1/S+R/S+R+1`，短序列、空 History、Recent 滑出和跨页。 |
| 数值与位布局 | INT2 全部编码值、裁剪边界、scale 边界、尾部打包、K/V 量化参数与层/rank 对应。 |
| 地址与 head 映射 | 非连续 block table、非零偏移、尾块、TP 本地分片，以及实际模型使用的 GQA/head 对应关系。 |
| 输入长度 | 短序列及 16K、32K、50K；测试中明确 K 的计数口径，至少包含 16,384、32,768、50,000 token。 |
| Prefill | 单次 prefill、多个 chunk、不同 chunk 划分产生一致的算法结果，超出单批 token 预算的实际路径。 |
| Decode | 多步追加、窗口迁移、页边界、请求结束后页复用。 |
| MTP | 正式配置 `num_speculative_tokens=3`；覆盖原生实际产生的 `q_len`、全接受/部分接受/全拒绝及跨窗口/页边界。 |
| Batch | 单请求、多个并发等级、长短混合、prefill/decode/verify 共存、请求动态加入/退出。 |
| 运行方式 | TP=4、异步调度、目标 `FULL_DECODE_ONLY` 及 MTP 原生 eager 作用域。 |
| KV 生命周期 | 前缀命中/未命中、共享页修改隔离、取消、回收复用，以及目标配置实际可达的抢占恢复。 |
| 配置上限 | 保留 `max_model_len=262144`、`max_num_seqs=128` 等原设置；核实容量与边界，报告极限长度的实测范围和资源限制，不能静默缩短配置。 |

质量评估需区分 **量化算法固有误差** 与 **移植实现错误**：先对齐指定 OSCAR reference，再与原生模型比较层输出、logits/任务指标和 MTP 接受行为。原稿未给出统一数值容差或质量下降门槛，必须在调优前从 PR/现有标准提取并写入验收配置；缺少依据的门槛标记为待确认，不能事后按结果放宽。

### 10.2 公平的原生性能对照

“不比原生慢”是验收目标，不是未测量就可以做出的保证。附录 B 是历史线索，不能代替同环境重跑的配对基线。

**32K 输入长度是本项目的标准验收长度。** 附录 D 给出同一拉起方式（附录 A 目标命令）下的实测对照：原生 TP4 基线 31,897 tokens prefill 全程 4.6s（6869.5 tok/s），而上一版失败 OSCAR 单个 32K 步仅 dequant 就耗 6.5s/卡——失败根因在反量化路径，不在 attention。本次性能验收必须以同环境重跑的原生基线为参照系，且提供不低于 oscar-timing 粒度的分相位打点，证明无任何相位出现同类数量级退化。**不允许任何回退逻辑**：若某工况下 OSCAR 路径未命中而实际走了原生路径，该工况直接判失败；16K/32K/50K 各种序列长度与各种 batch size 必须全部实测覆盖（H17、E08）。

固定并记录：NPU 与 TP、软件 commit、模型与权重量化、启动参数、输入内容及 token 数、输出 token 数、采样参数、并发/到达方式、prefix cache 状态、MTP 参数、预热和计时范围。

至少报告：

- TTFT、TPOT/ITL、端到端延迟及相应 P50/P95。
- Prompt throughput、有效生成吞吐、完成请求数、失败率与超时。
- MTP acceptance length、draft acceptance rate、各位置接受率及 draft/verify 耗时。
- KV 实际字节、可用容量、进程峰值 HBM、workspace 和 MTP 暂存。
- 核心 kernel 时延、launch 数、Host 时间、同步次数和历史读取流量。

在测试前固定重复次数、统计方法和测量噪声处理方式。每个必测工况单独列原生/OSCAR/比值/差异，不把不同 Running、Waiting 或缓存命中状态的日志直接相比。若观察到退化，应定位并优化；证据不足、只在部分场景达标或仍有退化时，报告尚未完成性能验收，不能用总体平均加速抵消单项失败。

历史原生日志包含：单请求生成吞吐约 9.9–12.2 tokens/s 的若干窗口，以及 Running=3/6/8/11/14/15 时的 8.2/19.4/38.0/45.8/58.4/78.7 tokens/s。对应 prompt throughput、waiting、cache 使用率与 MTP 指标均不同，完整证据见附录 B。这些数字仅用于复现场景和发现异常。

### 10.3 必须证明“压缩路径真的生效”

使用可关闭的诊断计数、trace 或 profiler，至少证明：

- 哪些 FULL 层使用 OSCAR，GDN 层仍走正确原生路径。
- prefill、decode、MTP verify 的实际后端/内核选择，以及 16K–50K 长输入的路径命中。
- HBM 中实际分配了哪些缓存，是否有完整 BF16 History、重复 staging 或 shadow cache。
- 改变历史长度 `L` 和实际 `q_len` 时，历史读取量、恢复量与 kernel 次数如何变化。

诊断本身不能长期污染性能热路径；正式计时需说明诊断开关状态。性能结论必须同时有正确性、路径和资源证据支撑。

## 11. 最终交付物与执行指令

交付目录可以按实际工程调整，但必须包含：

```text
oscar-ascend/
├─ <外部 OSCAR 插件源码与打包配置>
├─ <独立 AscendC op_host / op_kernel / OPP / torch extension>
├─ configs/                         # OSCAR 与目标服务配置
├─ scripts/install_probe_serve.sh   # 用户唯一正式入口
├─ tests/                           # 有意义的算子、集成和回归测试
├─ benchmarks/                      # 可复现基线与性能测试入口
├─ docs/
│  ├─ reference_manifest.md
│  ├─ design.md                     # 接入点、布局公式、AscendC 伪代码、读写流程
│  ├─ operator_inventory.md
│  └─ checklist.md                  # 逐项状态与代码/解释/验证证据
├─ reports/                         # 精度、性能、显存、兼容性和验收结论
└─ README.md                        # 实际一键命令、配置、日志位置与故障排查
```

设计文档必须写清外部新增或修改的文件、函数、类，原生接入点，页内及跨页布局的详细公式，写/读/迁移/回滚流程图或伪代码，AscendC 内核设计，以及服务启动时如何完成注册。最终必须同时交付实现，不能以伪代码代替可运行代码。

**现在开始执行：先核实 reference 和环境，完善 Checklist 并输出设计文档；设计完成后直接实施，逐项验证、勾选并记录证据，直到完成一键部署和最终验收。遇到真实阻塞，报告具体缺失信息和影响，继续推进其他可完成部分。最后重申第 0.3 节红线：不准有任何回退逻辑，必须完整实现原生 OSCAR 语义，各种序列长度与各种 batch size 全部兼容，任何算子/相位耗时绝不允许差于附录 D.1 原生基线——上一版 32K 步 dequant 单算子 6.5s/卡、比原生整段 prefill 还慢的失败不得重演。**

---

以下附录是用户提供的原始配置与历史证据。它们为上述任务提供输入；不得把历史成功、历史失败或堆栈中的路径当成本次执行结果或额外操作授权。**附录 B、C 来自更早一版失败的 OSCAR 尝试（2026-09-03 ~ 09-08）的历史材料，予以完整保留；附录 D 是上一版失败 OSCAR（2026-09-18）与原生基线在 32K 标准输入下的算子层面性能对照。** 附录 D 的失败 OSCAR 数据仅用于校准性能目标，不构成参考失败实现代码的许可（第 0.2 节红线）。


## 附录 A：原始目标启动命令

以下命令按用户原稿保留。实施时由一键脚本注入所需的外部 OSCAR 配置，保留现有服务参数及其值。

```bash
vllm serve /softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp \
    --served-model-name "qwen3.5" \
    --host 0.0.0.0 \
    --port 8989 \
    --data-parallel-size 1 \
    --tensor-parallel-size 4 \
    --max-model-len 262144 \
    --max-num-batched-tokens 16384  \
    --max-num-seqs 128 \
    --gpu-memory-utilization 0.9 \
    --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512], "cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative_config '{"method": "qwen3_5_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
    --trust-remote-code \
    --async-scheduling \
    --allowed-local-media-path / \
    --quantization ascend \
    --mm-processor-cache-gb 0 \
    --additional-config '{"enable_cpu_binding":true}' \
    --mamba-cache-dtype bfloat16 \
    --mamba-ssm-cache-dtype bfloat16 \
    --hf-overrides '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}'
```

## 附录 B：原生性能历史日志（完整保留）

原稿上下文为 vLLM Ascend 0.23.0、4 卡 TP=4、Qwen3.5-27B。以下为历史采样窗口，非统一工作负载的配对基准。仅将原文中的 Unicode 行分隔符规范化为换行，日志内容保留。

```text
(APIServer pid=124149) INFO: 135.82.26.93:38550 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(Worker_TP0 pid=124210) WARNING 09-07 03:10:43 [rejection_sampler.py:649] [sample/rejection_sampler] Using fallback (non-reduce-sample) path in rejection_sample. This path should not be used in the new distributed flow. enable_reduce_sample=False, has_target_indices=False
(APIServer pid=124149) INFO 09-07 03:10:47 [loggers.py:271] Engine 000: Avg prompt throughput: 2461.4 tokens/s, Avg generation throughput: 4.5 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 3.8%, Prefix cache hit rate: 0.0%
(APIServer pid=124149) INFO 09-07 03:10:47 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.38, Accepted throughput: 0.08 tokens/s, Drafted throughput: 0.10 tokens/s, Accepted: 31 tokens, Drafted: 39 tokens, Per-position acceptance rate: 0.846, 0.846, 0.692, Avg Draft acceptance rate: 79.5%
(APIServer pid=124149) INFO 09-07 03:10:57 [loggers.py:271] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 11.3 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 3.8%, Prefix cache hit rate: 0.0%
(APIServer pid=124149) INFO 09-07 03:10:57 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.05, Accepted throughput: 7.60 tokens/s, Drafted throughput: 11.10 tokens/s, Accepted: 76 tokens, Drafted: 111 tokens, Per-position acceptance rate: 0.811, 0.703, 0.541, Avg Draft acceptance rate: 68.5%
(APIServer pid=124149) INFO 09-07 03:11:07 [loggers.py:271] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 12.2 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 3.8%, Prefix cache hit rate: 0.0%
(APIServer pid=124149) INFO 09-07 03:11:07 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.30, Accepted throughput: 8.50 tokens/s, Drafted throughput: 11.10 tokens/s, Accepted: 85 tokens, Drafted: 111 tokens, Per-position acceptance rate: 0.946, 0.730, 0.622, Avg Draft acceptance rate: 76.6%
(APIServer pid=124149) INFO 09-07 03:11:17 [loggers.py:271] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 10.6 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 3.8%, Prefix cache hit rate: 0.0%
(APIServer pid=124149) INFO 09-07 03:11:17 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 2.79, Accepted throughput: 6.80 tokens/s, Drafted throughput: 11.40 tokens/s, Accepted: 68 tokens, Drafted: 114 tokens, Per-position acceptance rate: 0.789, 0.605, 0.395, Avg Draft acceptance rate: 59.6%
(APIServer pid=124149) INFO 09-07 03:11:27 [loggers.py:271] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 9.9 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 3.8%, Prefix cache hit rate: 0.0%
(APIServer pid=124149) INFO 09-07 03:11:27 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 2.83, Accepted throughput: 6.40 tokens/s, Drafted throughput: 10.50 tokens/s, Accepted: 64 tokens, Drafted: 105 tokens, Per-position acceptance rate: 0.829, 0.600, 0.400, Avg Draft acceptance rate: 61.0%
(APIServer pid=124149) INFO: 135.82.26.93:42704 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42706 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42714 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42722 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42724 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42732 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42742 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42744 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42748 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42758 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42774 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42784 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42788 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42790 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO 09-07 03:11:37 [loggers.py:271] Engine 000: Avg prompt throughput: 80.7 tokens/s, Avg generation throughput: 9.1 tokens/s, Running: 1 reqs, Waiting: 6 reqs, GPU KV cache usage: 2.2%, Prefix cache hit rate: 26.1%
(APIServer pid=124149) INFO 09-07 03:11:37 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.13, Accepted throughput: 6.40 tokens/s, Drafted throughput: 8.99 tokens/s, Accepted: 64 tokens, Drafted: 90 tokens, Per-position acceptance rate: 0.933, 0.700, 0.500, Avg Draft acceptance rate: 71.1%
(APIServer pid=124149) INFO: 135.82.26.93:42798 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42814 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42826 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42840 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42844 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42856 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42870 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42878 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42894 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42910 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42926 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42930 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42940 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42954 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42970 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42980 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42986 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42988 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42704 - "POST /v1/chat/completions HTTP/1.1" 200 OK
[rank1]:[W907 03:11:39.571834370 ArgSortKernelNpuOpApi.cpp:41] Warning: Warning: kernel [ArgSort] can not support dtype int32 or int64 on AiCore, Now this kernel is running on AiCpu.If you are more concerned about high-performance execution,please cast dtype to float32. (function operator())
[rank2]:[W907 03:11:39.572183330 ArgSortKernelNpuOpApi.cpp:41] Warning: Warning: kernel [ArgSort] can not support dtype int32 or int64 on AiCore, Now this kernel is running on AiCpu.If you are more concerned about high-performance execution,please cast dtype to float32. (function operator())
[rank3]:[W907 03:11:39.573440150 ArgSortKernelNpuOpApi.cpp:41] Warning: Warning: kernel [ArgSort] can not support dtype int32 or int64 on AiCore, Now this kernel is running on AiCpu.If you are more concerned about high-performance execution,please cast dtype to float32. (function operator())
[rank0]:[W907 03:11:39.573642340 ArgSortKernelNpuOpApi.cpp:41] Warning: Warning: kernel [ArgSort] can not support dtype int32 or int64 on AiCore, Now this kernel is running on AiCpu.If you are more concerned about high-performance execution,please cast dtype to float32. (function operator())
(APIServer pid=124149) INFO: 135.82.26.93:42722 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO 09-07 03:11:47 [loggers.py:271] Engine 000: Avg prompt throughput: 6229.9 tokens/s, Avg generation throughput: 8.2 tokens/s, Running: 3 reqs, Waiting: 28 reqs, GPU KV cache usage: 10.1%, Prefix cache hit rate: 3.8%
(APIServer pid=124149) INFO 09-07 03:11:47 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.20, Accepted throughput: 5.50 tokens/s, Drafted throughput: 7.50 tokens/s, Accepted: 55 tokens, Drafted: 75 tokens, Per-position acceptance rate: 0.840, 0.720, 0.640, Avg Draft acceptance rate: 73.3%
(APIServer pid=124149) INFO 09-07 03:11:57 [loggers.py:271] Engine 000: Avg prompt throughput: 6964.8 tokens/s, Avg generation throughput: 19.4 tokens/s, Running: 6 reqs, Waiting: 26 reqs, GPU KV cache usage: 20.8%, Prefix cache hit rate: 2.2%
(APIServer pid=124149) INFO 09-07 03:11:57 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.24, Accepted throughput: 13.20 tokens/s, Drafted throughput: 17.70 tokens/s, Accepted: 132 tokens, Drafted: 177 tokens, Per-position acceptance rate: 0.881, 0.712, 0.644, Avg Draft acceptance rate: 74.6%
(APIServer pid=124149) INFO: 135.82.26.93:42758 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO 09-07 03:12:07 [loggers.py:271] Engine 000: Avg prompt throughput: 6731.4 tokens/s, Avg generation throughput: 38.0 tokens/s, Running: 8 reqs, Waiting: 23 reqs, GPU KV cache usage: 28.6%, Prefix cache hit rate: 1.6%
(APIServer pid=124149) INFO 09-07 03:12:07 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.35, Accepted throughput: 26.50 tokens/s, Drafted throughput: 33.90 tokens/s, Accepted: 265 tokens, Drafted: 339 tokens, Per-position acceptance rate: 0.920, 0.779, 0.646, Avg Draft acceptance rate: 78.2%
(APIServer pid=124149) INFO: 135.82.26.93:42774 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO 09-07 03:12:17 [loggers.py:271] Engine 000: Avg prompt throughput: 7926.7 tokens/s, Avg generation throughput: 45.8 tokens/s, Running: 11 reqs, Waiting: 21 reqs, GPU KV cache usage: 37.4%, Prefix cache hit rate: 1.2%
(APIServer pid=124149) INFO 09-07 03:12:17 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.30, Accepted throughput: 31.69 tokens/s, Drafted throughput: 41.39 tokens/s, Accepted: 317 tokens, Drafted: 414 tokens, Per-position acceptance rate: 0.899, 0.739, 0.659, Avg Draft acceptance rate: 76.6%
(APIServer pid=124149) INFO 09-07 03:12:27 [loggers.py:271] Engine 000: Avg prompt throughput: 5274.4 tokens/s, Avg generation throughput: 58.4 tokens/s, Running: 14 reqs, Waiting: 18 reqs, GPU KV cache usage: 47.9%, Prefix cache hit rate: 1.0%
(APIServer pid=124149) INFO 09-07 03:12:27 [metrics.py:101] SpecDecoding metrics: Mean acceptance length: 3.23, Accepted throughput: 40.19 tokens/s, Drafted throughput: 53.99 tokens/s, Accepted: 402 tokens, Drafted: 540 tokens, Per-position acceptance rate: 0.872, 0.744, 0.617, Avg Draft acceptance rate: 74.4%
(APIServer pid=124149) INFO: 135.82.26.93:42844 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO: 135.82.26.93:42856 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=124149) INFO 09-07 03:12:37 [loggers.py:271] Engine 000: Avg prompt throughput: 6750.8 tokens/s, Avg generation throughput: 78.7 tokens/s, Running: 15 reqs, Waiting: 16 reqs, GPU KV cache usage: 53.1%, Prefix cache hit rate: 0.8%
```

## 附录 C：历史环境与失败日志（完整保留）

以下为故障证据。JSON 外观的片段存在原始格式缺项，堆栈含截断或转写内容，均按原样保留，不将其视为可直接执行的配置。日志中的旧项目路径不在允许参考的代码范围内。

```text
[W908 06:04:38.048124580 FunctionLoader.cpp:48] Warning: LD_PRELOAD detected, FunctionLoader prefers RTLD_DEFAULT for symbol resolution. (function operator())
{
"status": "failed",
"npu_acceptance": "not_run",
"versions": {
"vllm": "0.23.0+empty",
"vllm-ascend": "0.23.1.dev0+g5cb98caaa.d20260822",
"torch": "2.10.0+cpu",
"torch_npu": "2.10.0.post4",
"triton": "3.2.0"
"error": "Unsupported vllm-ascend version: 0.23.1.dev0+g5cb98caaa.d20260822"
}


"error": "cannot import name 'DeviceOperator' from partially initialized module 'vllm_ascend.device.device_op' (most likely due to a circular import) (/vllm-workspace/vllm-ascend/vllm_ascend/device/device_op.py)"

Exception raised from set_num_threads at /pytorch/aten/src/ATen/ParallelOpenMP.cpp:64 (most recent call first):
frame #0: c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits, std::allocator >) + 0xc8 (0xffff841c5978 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libc10.so)
frame #1: c10::detail::torchCheckFail(char const*, char const*, unsigned int, std::__cxx11::basic_string<char, std::char_traits, std::allocator > const&) + 0xc4 (0xffff84169adc in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libc10.so)
frame #2: c10::detail::torchInternalAssertFail(char const*, char const*, unsigned int, char const*, char const*) + 0x48 (0xffff841c2028 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libc10.so)
frame #3: + 0x14b2868 (0xffff85342868 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so)
frame #4: torch::autograd::Engine::thread_init(int, std::shared_ptrtorch::autograd::ReadyQueue const&, bool) + 0x234 (0xffff8992a124 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so)
frame #5: + 0xad58c4 (0xffff8f0658c4 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libtorch_python.so)
frame #6: + 0xd29cc (0xffff929529cc in /lib/aarch64-linux-gnu/libstdc++.so.6)
frame #7: + 0x803c8 (0xffff92b303c8 in /lib/aarch64-linux-gnu/libc.so.6)
frame #8: + 0xe9edc (0xffff92b99edc in /lib/aarch64-linux-gnu/libc.so.6)

terminate called recursively
terminate called after throwing an instance of 'c10::Error'
what(): pool INTERNAL ASSERT FAILED at "/pytorch/aten/src/ATen/ParallelOpenMP.cpp":64, please report a bug to PyTorch. Invalid thread pool!
Exception raised from set_num_threads at /pytorch/aten/src/ATen/ParallelOpenMP.cpp:64 (most recent call first):
frame #0: c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits, std::allocator >) + 0xc8 (0xffff841c5978 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libc10.so)
frame #1: c10::detail::torchCheckFail(char const*, char const*, unsigned int, std::__cxx11::basic_string<char, std::char_traits, std::allocator > const&) + 0xc4 (0xffff84169adc in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libc10.so)
frame #2: c10::detail::torchInternalAssertFail(char const*, char const*, unsigned int, char const*, char const*) + 0x48 (0xffff841c2028 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libc10.so)
frame #3: + 0x14b2868 (0xffff85342868 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so)
frame #4: torch::autograd::Engine::thread_init(int, std::shared_ptrtorch::autograd::ReadyQueue const&, bool) + 0x234 (0xffff8992a124 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so)
frame #5: + 0xad58c4 (0xffff8f0658c4 in /usr/local/python3.12.13/lib/python3.12/site-packages/torch/lib/libtorch_python.so)
frame #6: + 0xd29cc (0xffff929529cc in /lib/aarch64-linux-gnu/libstdc++.so.6)
frame #7: + 0x803c8 (0xffff92b303c8 in /lib/aarch64-linux-gnu/libc.so.6)
frame #8: + 0xe9edc (0xffff92b99edc in /lib/aarch64-linux-gnu/libc.so.6)


WARNING 09-03 12:43:08 [interface.py:255] Failed to import from vllm._C: ModuleNotFoundError("No module named 'vllm._C'")
WARNING 09-03 12:43:08 [interface.py:255] Failed to import from vllm._C: ModuleNotFoundError("No module named 'vllm._C'")
WARNING 09-03 12:43:08 [interface.py:255] Failed to import from vllm._C: ModuleNotFoundError("No module named 'vllm._C'")
WARNING 09-03 12:43:08 [interface.py:255] Failed to import from vllm._C: ModuleNotFoundError("No module named 'vllm._C'")
INFO 09-03 12:43:08 [platform.py:62] Breakable cudagraph is force disabled on Ascend because DeepSeek V4 PIECEWISE cudagraph is not supported yet.
[oscar-ascend] 平台不可用，跳过注入: cannot import name 'DeviceOperator' from partially initialized module 'vllm_ascend.device.device_op' (most likely due to a circular import) (/vllm-workspace/vllm-ascend/vllm_ascend/device/device_op.py)
INFO 09-03 12:43:08 [api_utils.py:273] non-default args: {'dtype': 'bfloat16', 'max_model_len': 128, 'disable_log_stats': True, 'enforce_eager': True, 'model': '/softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp'}
Traceback (most recent call last):
File "/workspace/new_oscar_triton/tools/gen_rotations.py", line 193, in
sys.exit(main())
^^^^^^
File "/workspace/new_oscar_triton/tools/gen_rotations.py", line 55, in main
llm = LLM(
^^^^
File "/vllm-workspace/vllm/vllm/entrypoints/llm.py", line 349, in init
self.llm_engine = LLMEngine.from_engine_args(
^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/v1/engine/llm_engine.py", line 162, in from_engine_args
vllm_config = engine_args.create_engine_config(usage_context)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/engine/arg_utils.py", line 1714, in create_engine_config
device_config = DeviceConfig(device=cast(Device, current_platform.device_type))
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/usr/local/python3.12.13/lib/python3.12/site-packages/pydantic/_internal/_dataclasses.py", line 121, in init
s.pydantic_validator.validate_python(ArgsKwargs(args, kwargs), self_instance=s)
File "/vllm-workspace/vllm/vllm/config/device.py", line 78, in post_init
self.device = torch.device(self.device_type)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: Device string must not be empty
[ERROR] 2026-09-03-12:43:08 (PID:372, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception
❌ [oscar-ascend] 旋转检查点生成失败
日志: /tmp/oscar_ascend_logs/20260903_124227

File "/vllm-workspace/vllm/vllm/engine/arg_utils.py", line 1714, in create_engine_config
device_config = DeviceConfig(device=cast(Device, current_platform.device_type))
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/usr/local/python3.12.13/lib/python3.12/site-packages/pydantic/_internal/_dataclasses.py", line 121, in init
s.pydantic_validator.validate_python(ArgsKwargs(args, kwargs), self_instance=s)
File "/vllm-workspace/vllm/vllm/config/device.py", line 78, in post_init
self.device = torch.device(self.device_type)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: Device string must not be empty
[ERROR] 2026-09-03-12:49:01 (PID:453, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception
❌ [oscar-ascend] 旋转检查点生成失败
日志: /tmp/oscar_ascend_logs/20260903_124820

(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] return Qwen3_5DecoderLayer(
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] ^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] File "/vllm-workspace/vllm/vllm/model_executor/models/qwen3_5.py", line 163, in init
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] self.mlp = Qwen3NextMLP(
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] ^^^^^^^^^^^^^
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] File "/vllm-workspace/vllm/vllm/model_executor/models/qwen2_moe.py", line 90, in init
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] self.gate_up_proj = MergedColumnParallelLinear(
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] File "/vllm-workspace/vllm-ascend/vllm_ascend/ops/linear.py", line 248, in init
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] AscendColumnParallelLinear.init(
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] File "/vllm-workspace/vllm-ascend/vllm_ascend/ops/linear.py", line 425, in init
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] self.quant_method.create_weights(
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] File "/vllm-workspace/vllm-ascend/vllm_ascend/quantization/method_adapters.py", line 64, in create_weights
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] weight_dict = self.quant_method.get_weight(input_size_per_partition, output_size_per_partition, params_dtype)
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] File "/vllm-workspace/vllm-ascend/vllm_ascend/quantization/methods/w8a8_dynamic.py", line 62, in get_weight
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] params_dict = {"weight": torch.empty(output_size, input_size, dtype=torch.int8)}
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_device.py", line 109, in torch_function
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] return func(*args, **kwargs)
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=610) ERROR 09-03 12:54:51 [core.py:1195] torch.OutOfMemoryError: NPU out of memory. Tried to allocate 172.00 MiB (NPU 0; 29.49 GiB total capacity; 28.97 GiB already allocated; 28.97 GiB current active; 122.25 MiB free; 28.98 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.
(EngineCore pid=610) Process EngineCore:

File "/workspace/new_oscar_triton/tools/gen_rotations.py", line 138, in main
model_mod = llm.model.model if hasattr(llm.model, "model") else llm.model
^^^^^^^^^
AttributeError: 'LLM' object has no attribute 'model'
(EngineCore pid=1703) INFO 09-04 00:07:36 [core.py:1178] [shutdown] EngineCore: trigger received signal=SIGTERM
(EngineCore pid=1703) INFO 09-04 00:07:36 [core.py:1297] [shutdown] EngineCore: start mode=abort timeout=0s
(EngineCore pid=1703) INFO 09-04 00:07:36 [core.py:1328] [shutdown] EngineCore: request processing complete; starting resource teardown
(EngineCore pid=1703) INFO 09-04 00:07:36 [core.py:1191] [shutdown] EngineCore: exiting busy loop
(EngineCore pid=1703) INFO 09-04 00:07:36 [multiproc_executor.py:428] [shutdown] Executor: waiting for worker exit count=4
(Worker_TP0 pid=1731) INFO 09-04 00:07:36 [multiproc_executor.py:790] Parent process exited, terminating worker queues
(EngineCore pid=1703) WARNING 09-04 00:07:40 [multiproc_executor.py:438] [shutdown] Executor: workers still running after grace period; sending SIGTERM count=4
[ERROR] 2026-09-04-00:07:36 (PID:1672, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception
WARNING 09-04 00:07:41 [utils.py:607] [shutdown] Process manager: force killing remaining processes count=1
/usr/local/python3.12.13/lib/python3.12/multiprocessing/resource_tracker.py:279: UserWarning: resource_tracker: There appear to be 1 leaked shared_memory objects to clean up at shutdown
warnings.warn('resource_tracker: There appear to be %d '
❌ [oscar-ascend] 旋转检查点生成失败

File "/workspace/new_oscar_triton/tools/gen_rotations.py", line 134, in main
per_rank = llm.llm_engine.apply_model(calib.capture_cov)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/v1/engine/llm_engine.py", line 420, in apply_model
return self.collective_rpc("apply_model", args=(func,))
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/v1/engine/llm_engine.py", line 417, in collective_rpc
return self.engine_core.collective_rpc(method, timeout, args, kwargs)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/v1/engine/core_client.py", line 927, in collective_rpc
return self.call_utility("collective_rpc", method, timeout, args, kwargs)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/v1/engine/core_client.py", line 864, in call_utility
self._send_input(EngineCoreRequestType.UTILITY, (0, call_id, method, args))
File "/vllm-workspace/vllm/vllm/v1/engine/core_client.py", line 850, in _send_input
msg = (self.core_engine, request_type.value, *self.encoder.encode(request))
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/v1/serial_utils.py", line 171, in encode
bufs[0] = self.encoder.encode(obj)
^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/v1/serial_utils.py", line 222, in enc_hook
raise TypeError(
TypeError: Object of type <class 'function'> is not serializableSet VLLM_ALLOW_INSECURE_SERIALIZATION=1 to allow fallback to pickle-based serialization.

File "/vllm-workspace/vllm/vllm/entrypoints/cli/main.py", line 88, in main
cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/entrypoints/cli/serve.py", line 164, in subparser_init
serve_parser = make_arg_parser(serve_parser)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/entrypoints/openai/cli_args.py", line 382, in make_arg_parser
parser = AsyncEngineArgs.add_cli_args(parser)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/vllm-workspace/vllm/vllm/engine/arg_utils.py", line 2597, in add_cli_args
current_platform.pre_register_and_update(parser)
TypeError: _install_pre_register_guard.._guarded_pre_register() takes 1 positional argument but 2 were given
[ERROR] 2026-09-04-01:19:23 (PID:358, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception

(APIServer pid=53556) INFO 09-08 11:48:06 [launcher.py:46] Route: /is_scaling_elastic_ep, Methods: POST
(APIServer pid=53556) INFO 09-08 11:48:06 [launcher.py:46] Route: /v1/chat/completions/render, Methods: POST
(APIServer pid=53556) INFO 09-08 11:48:06 [launcher.py:46] Route: /v1/completions/render, Methods: POST
(APIServer pid=53556) INFO: Started server process [53556]
(APIServer pid=53556) INFO: Waiting for application startup.
(APIServer pid=53556) INFO: Application startup complete.
(APIServer pid=53556) INFO: 135.82.26.93:46528 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(EngineCore pid=53623) INFO 09-08 11:49:29 [patch_shm_broadcast.py:74] No available shared memory broadcast block found in 60 seconds. This typically happens when some processes are hanging or doing some time-consuming work (e.g. compilation, weight/kv cache quantization).
```

## 附录 D：失败 OSCAR 与原生基线的性能对照（32K 标准输入，完整保留）

**32K 输入长度是本项目的标准验收长度。** 以下两组数据来自同一台机器、同一拉起方式（附录 A 目标启动命令）的真机实测：一组是禁用 OSCAR 插件的原生 TP4 基线（验收参照系），一组是上一版失败 OSCAR 的算子级打点（`oscar-timing`）。**它们仅用于校准性能目标与定位禁区，不代表本次执行结果，更不构成参考失败实现代码的许可（第 0.2 节红线）。**

### D.1 原生 TP4 基线（OSCAR 插件禁用）

```json
{"scope": "native TP4 timing baseline; OSCAR plugin disabled", "status": "baseline_passed_engine_stopped", "boot_seconds": 309.6, "long_input_tokens": 32782, "generations": [{"prompt": "Summarize the principle of KV-cache compression ", "prompt_tokens": 13, "seconds": 2.4, "tokens_per_second": 5.4, "output_tokens": 24}, {"prompt": "Write a Python function that returns the n-th Fi", "prompt_tokens": 12, "seconds": 0.6, "tokens_per_second": 21.5, "output_tokens": 24}, {"prompt": "List three differences between prefill and decod", "prompt_tokens": 12, "seconds": 0.6, "tokens_per_second": 21.4, "output_tokens": 24}, {"prompt": "Summarize the principle of KV-cache compression ", "prompt_tokens": 13, "seconds": 0.6, "tokens_per_second": 21.1, "output_tokens": 24}, {"prompt": "Long-input gate paragraph: chunked prefill, rece", "prompt_tokens": 31897, "seconds": 4.6, "tokens_per_second": 6869.5, "output_tokens": 24}]}
```

要点：boot 309.6s；短 prompt（12~13 tokens）约 0.6s、21.1~21.5 tok/s（首条冷启动 2.4s / 5.4 tok/s）；**32K 长输入门：31,897 tokens prefill 全程 4.6s → 6869.5 tok/s**。

### D.2 上一版失败 OSCAR 的算子层面打点（oscar-timing，每卡 device 耗时，重点是 32K）

| 步类型 | dequant | fia | materialize | phase1_stores | 其余 phase | wall |
| --- | --- | --- | --- | --- | --- | --- |
| 短 decode 步（n=22~23） | 未触发 | 0.6~1.1 ms | host ~0.0003s | 0.2~0.3 ms | ≈0 | ~3~6 ms |
| 16K 全量 prefill 步（n=16384，cached=[0]） | 未触发 | ~7 ms | ≈0 | **~215 ms** | ≈0 | ~0.23~0.30 s |
| **32K 续写步（n=15522 新增，total_kv=31906，cached=[16384]，hist_rows=16064）** | **6499.8~6655.1 ms** | 18.5~18.9 ms | ~0.5 ms | ~209 ms | ≈0 | **6.81~6.97 s** |

32K 步的算子层面占比：dequant ≈ **95.4%**（6500/6811ms），phase1_stores ≈ 3.1%，fia ≈ 0.27%，其余合计 <0.1%。dequant 只在存在已压缩历史时被触发（32K 步 cached=16384 → hist_rows=16064；16K 步 cached=[0] 无历史故未触发）。原始打点日志逐字完整保留在 D.4；更多上下文见当前工作区 `issue1_full_record.md` 后半段 #70~#71（查表关键字 "oscar-timing" / "dequant"）；观察命令为 `tail -f logs/<最新时间戳>/whole-service-probe.log | grep --line-buffered oscar-timing`。

### D.3 对照结论：失败根因在 dequant 路径，不在 attention

- 同一 32K 级输入的算子层面对比：原生整体 prefill **4.6s**（31,897 tokens，6869.5 tok/s）；失败 OSCAR **单个 prefill 步仅 dequant 一个算子就花 6.5s/卡**（wall 6.8~7.0s）——单步单算子比原生整段 prefill 还慢。
- attention 本身不慢：FIA 在 32K 步仅 ~18.7ms、16K 步仅 ~7ms。瓶颈 100% 在反量化路径——该实现把历史 INT2 全量 dequant 恢复后再做 attention，正中 H09 禁止项（每步全历史 `full_dequant + inverse rotation`）。
- 对本次实现的硬性启示：
  1. 任何路径（prefill / decode / verify）都不得做全历史恢复（H09），历史读取与恢复量必须对历史长度亚线性，并用同级别打点自证；
  2. 性能验收以 D.1 同拉起方式重跑的原生基线为参照系，32K 长输入门必须实测通过；
  3. 交付的实现必须自带 `oscar-timing` 同级分相位打点（prepare / stage_restore / phase0_store / materialize / dequant / fia / phase1_stores / summary），使任何相位退化都能在日志中直接定位。

### D.4 失败 OSCAR 32K 算子打点原始日志（完整保留）

以下为上一版失败 OSCAR 在 whole-service-probe 阶段的 `oscar-timing` 原始打点，逐字保留（来自真机 whole-service-probe.log，含短 decode 步、两个 16K 全量 prefill 步、以及末尾 dequant 崩盘的 32K 续写步；多 worker 打印存在交错）。

`````text
root@node93:/workspace/benchmark-3.1-20260119-master# tail -f /workspace/codex_oscar_c/logs/20260918T004637419752Z/whole-service-probe.log  | grep --line-buffered oscar-timing
(Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0014}, "t": "oscar-timing", "ts": "00:54:35.837"}
(Worker_TP0 pid=435810) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0015}, "t": "oscar-timing", "ts": "00:54:35.837"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0015}, "t": "oscar-timing", "ts": "00:54:35.838"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0015}, "t": "oscar-timing", "ts": "00:54:35.839"}
(Worker_TP1 pid=436004) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:35.868"}
(Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.868"}
(Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.869"}
(Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:35.869"}
(Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:35.869"}
(Worker_TP0 pid=435810) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:35.871"}
(Worker_TP0 pid=435810) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.871"}
(Worker_TP0 pid=435810) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.871"}
(Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:35.872"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:35.872"}
(Worker_TP2 pid=436218) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:35.873"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0041, "t": "oscar-timing", "ts": "00:54:35.873"}{"phase_end": "fia", "host_s": 0.0013, "t": "oscar-timing", "ts": "00:54:35.873"}(Worker_TP2 pid=436218) 
{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.873"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.874"}
(Worker_TP0 pid=435810) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.874"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.874"}
(Worker_TP1 pid=436004) (Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 1.1, "phase1_stores": 0.3}, "wall_s": 0.006}, "t": "oscar-timing", "ts": "00:54:35.874"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:35.874"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 1.1, "phase1_stores": 0.3}, "wall_s": 0.004}, "t": "oscar-timing", "ts": "00:54:35.874"}(Worker_TP2 pid=436218) 
{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:35.874"}
(Worker_TP3 pid=436435) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:35.874"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0003, "t": "oscar-timing", "ts": "00:54:35.875"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.875"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.001, "t": "oscar-timing", "ts": "00:54:35.875"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:35.876"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:35.876"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.876"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 1.1, "phase1_stores": 0.3}, "wall_s": 0.004}, "t": "oscar-timing", "ts": "00:54:35.876"}
(Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 0.001, "t": "oscar-timing", "ts": "00:54:35.877"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:35.877"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 1.1, "phase1_stores": 0.3}, "wall_s": 0.004}, "t": "oscar-timing", "ts": "00:54:35.878"}
(Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0078}, "t": "oscar-timing", "ts": "00:54:36.157"}
(Worker_TP3 pid=436435) (Worker_TP0 pid=435810) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0041}, "t": "oscar-timing", "ts": "00:54:36.157"}{"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0074}, "t": "oscar-timing", "ts": "00:54:36.157"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0051}, "t": "oscar-timing", "ts": "00:54:36.157"}
(Worker_TP1 pid=436004) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:36.176"}
(Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.177"}
(Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.177"}
(Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:36.177"}
(Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:36.178"}
(Worker_TP1 pid=436004) {"phase_end": "fia", "host_s": 0.0011, "t": "oscar-timing", "ts": "00:54:36.179"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.179"}
(Worker_TP0 pid=435810) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:36.179"}
(Worker_TP1 pid=436004) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 0.7, "phase1_stores": 0.2}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:36.179"}
(Worker_TP2 pid=436218) (Worker_TP3 pid=436435) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:36.180"}(Worker_TP0 pid=435810) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:36.180"}
{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.180"}
(Worker_TP2 pid=436218) (Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.180"}{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.180"}
(Worker_TP0 pid=435810) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.180"}
(Worker_TP2 pid=436218) (Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.180"}{"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.180"}
(Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:36.180"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:36.181"}
(Worker_TP2 pid=436218) (Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:36.181"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:36.181"}
(Worker_TP2 pid=436218) (Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:36.181"}{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:36.181"}
(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0006, "t": "oscar-timing", "ts": "00:54:36.181"}
(Worker_TP0 pid=435810) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.182"}
(Worker_TP3 pid=436435) (Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:36.182"}{"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:36.182"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.7, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:36.182"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.182"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:36.182"}
(Worker_TP3 pid=436435) (Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.5, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:36.183"}{"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.5, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:36.183"}
(Worker_TP0 pid=435810) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0009}, "t": "oscar-timing", "ts": "00:54:37.503"}
(Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0008}, "t": "oscar-timing", "ts": "00:54:37.504"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0009}, "t": "oscar-timing", "ts": "00:54:37.504"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.001}, "t": "oscar-timing", "ts": "00:54:37.504"}
(Worker_TP0 pid=435810) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.529"}
(Worker_TP1 pid=436004) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.529"}(Worker_TP0 pid=435810) 
{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.529"}
(Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.529"}
(Worker_TP0 pid=435810) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.530"}
(Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.530"}
(Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.530"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.530"}
(Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.530"}
(Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.530"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "fia", "host_s": 0.0022, "t": "oscar-timing", "ts": "00:54:37.532"}{"phase_end": "fia", "host_s": 0.0019, "t": "oscar-timing", "ts": "00:54:37.532"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.533"}{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.533"}
(Worker_TP3 pid=436435) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.533"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.004}, "t": "oscar-timing", "ts": "00:54:37.533"}{"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.004}, "t": "oscar-timing", "ts": "00:54:37.533"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.533"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.534"}(Worker_TP2 pid=436218) 
{"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.534"}
(Worker_TP2 pid=436218) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.534"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.534"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.534"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.534"}
(Worker_TP2 pid=436218) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.535"}
(Worker_TP2 pid=436218) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.535"}
(Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 0.0008, "t": "oscar-timing", "ts": "00:54:37.535"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.535"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:37.536"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0008, "t": "oscar-timing", "ts": "00:54:37.536"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.536"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:37.536"}
(Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0024}, "t": "oscar-timing", "ts": "00:54:37.791"}
(Worker_TP0 pid=435810) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0024}, "t": "oscar-timing", "ts": "00:54:37.791"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0018}, "t": "oscar-timing", "ts": "00:54:37.791"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0011}, "t": "oscar-timing", "ts": "00:54:37.791"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.797"}{"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.797"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.798"}{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.798"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.798"}{"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.798"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.798"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.798"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.798"}{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.798"}
(Worker_TP3 pid=436435) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.798"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.799"}
(Worker_TP2 pid=436218) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:37.799"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.799"}
(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:37.799"}
(Worker_TP2 pid=436218) (Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.799"}{"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:37.799"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.800"}(Worker_TP0 pid=435810) 
{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.800"}
(Worker_TP3 pid=436435) (Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.800"}{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.800"}(Worker_TP2 pid=436218) 
{"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.800"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.1, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:37.800"}
(Worker_TP1 pid=436004) {"summary": {"device_ms": {"stage_restore": 0.1, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:37.800"}
(Worker_TP2 pid=436218) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:37.800"}
(Worker_TP2 pid=436218) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:37.800"}
(Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:37.801"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.801"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:37.801"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.5, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:37.801"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:37.801"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:37.802"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0008}, "t": "oscar-timing", "ts": "00:54:39.277"}{"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0008}, "t": "oscar-timing", "ts": "00:54:39.277"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0009}, "t": "oscar-timing", "ts": "00:54:39.278"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0009}, "t": "oscar-timing", "ts": "00:54:39.278"}
(Worker_TP1 pid=436004) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.299"}
(Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.299"}
(Worker_TP0 pid=435810) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.299"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.299"}{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.299"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.300"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.300"}
(Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.300"}
(Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.300"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.300"}
(Worker_TP3 pid=436435) (Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.302"}{"phase_end": "fia", "host_s": 0.0017, "t": "oscar-timing", "ts": "00:54:39.302"}{"phase_end": "fia", "host_s": 0.0014, "t": "oscar-timing", "ts": "00:54:39.302"}
(Worker_TP3 pid=436435) (Worker_TP2 pid=436218) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.302"}(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.302"}
{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.302"}{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.302"}
(Worker_TP2 pid=436218) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.302"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.302"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.004}, "t": "oscar-timing", "ts": "00:54:39.303"}{"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.004}, "t": "oscar-timing", "ts": "00:54:39.303"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.303"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.303"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.303"}
(Worker_TP2 pid=436218) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.303"}
(Worker_TP2 pid=436218) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.303"}
(Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:39.304"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:39.304"}(Worker_TP3 pid=436435) 
{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.304"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:39.305"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.305"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:39.305"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0021}, "t": "oscar-timing", "ts": "00:54:39.556"}{"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0021}, "t": "oscar-timing", "ts": "00:54:39.556"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0017}, "t": "oscar-timing", "ts": "00:54:39.556"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 22, "max_q": 22, "qsl": [0, 22], "seconds": 0.0012}, "t": "oscar-timing", "ts": "00:54:39.557"}
(Worker_TP0 pid=435810) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.562"}
(Worker_TP1 pid=436004) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.562"}
(Worker_TP0 pid=435810) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP0 pid=435810) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP2 pid=436218) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP2 pid=436218) (Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.563"}{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.563"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.564"}
(Worker_TP3 pid=436435) {"step": {"n": 22, "rows": 1, "max_q": 22}, "t": "oscar-timing", "ts": "00:54:39.564"}
(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0006, "t": "oscar-timing", "ts": "00:54:39.564"}(Worker_TP3 pid=436435) 
{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.564"}(Worker_TP2 pid=436218) 
{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.564"}
(Worker_TP1 pid=436004) (Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0006, "t": "oscar-timing", "ts": "00:54:39.564"}{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.564"}
(Worker_TP0 pid=435810) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.564"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.565"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.565"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.3, "materialize": 0.3, "fia": 0.7, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:39.565"}
(Worker_TP3 pid=436435) (Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:39.565"}{"summary": {"device_ms": {"stage_restore": 0.1, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:39.565"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 22, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:39.565"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:39.565"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.566"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:39.566"}(Worker_TP3 pid=436435) 
{"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:39.566"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:39.566"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:39.567"}
(Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0008}, "t": "oscar-timing", "ts": "00:54:40.841"}
(Worker_TP0 pid=435810) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0008}, "t": "oscar-timing", "ts": "00:54:40.841"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0008}, "t": "oscar-timing", "ts": "00:54:40.842"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0009}, "t": "oscar-timing", "ts": "00:54:40.842"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:40.863"}{"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:40.863"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.863"}{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.863"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.863"}{"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.863"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:40.864"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:40.864"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:40.864"}{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:40.864"}
(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0009, "t": "oscar-timing", "ts": "00:54:40.865"}
(Worker_TP1 pid=436004) {"phase_end": "fia", "host_s": 0.0009, "t": "oscar-timing", "ts": "00:54:40.865"}
(Worker_TP2 pid=436218) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:40.865"}(Worker_TP0 pid=435810) 
{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.865"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.865"}
(Worker_TP3 pid=436435) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:40.865"}
(Worker_TP2 pid=436218) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 0.7, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP1 pid=436004) {"summary": {"device_ms": {"stage_restore": 0.0, "phase0_store": 0.0, "materialize": 0.0, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP2 pid=436218) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP2 pid=436218) (Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:40.866"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:40.866"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0007, "t": "oscar-timing", "ts": "00:54:40.867"}
(Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 0.0008, "t": "oscar-timing", "ts": "00:54:40.867"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.868"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:40.868"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:40.868"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.9, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:40.868"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) (Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0022}, "t": "oscar-timing", "ts": "00:54:41.116"}{"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0021}, "t": "oscar-timing", "ts": "00:54:41.116"}{"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0018}, "t": "oscar-timing", "ts": "00:54:41.116"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 23, "max_q": 23, "qsl": [0, 23], "seconds": 0.0011}, "t": "oscar-timing", "ts": "00:54:41.117"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:41.123"}{"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:41.123"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.123"}{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.123"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.123"}(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.123"}
{"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:41.123"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.124"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:41.124"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:41.124"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:41.124"}{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:41.124"}
(Worker_TP2 pid=436218) {"step": {"n": 23, "rows": 1, "max_q": 23}, "t": "oscar-timing", "ts": "00:54:41.124"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.124"}
(Worker_TP2 pid=436218) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.124"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:41.124"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP1 pid=436004) {"phase_end": "fia", "host_s": 0.0006, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0006, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP2 pid=436218) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP2 pid=436218) (Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 23, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:41.125"}{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP3 pid=436435) (Worker_TP1 pid=436004) {"phase_end": "fia", "host_s": 0.0006, "t": "oscar-timing", "ts": "00:54:41.125"}{"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.7, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.4, "materialize": 0.4, "fia": 0.8, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:41.125"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.126"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0006, "t": "oscar-timing", "ts": "00:54:41.126"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.7, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:41.126"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:41.126"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.4, "fia": 0.7, "phase1_stores": 0.3}, "wall_s": 0.003}, "t": "oscar-timing", "ts": "00:54:41.127"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.0009}, "t": "oscar-timing", "ts": "00:54:42.545"}{"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.0009}, "t": "oscar-timing", "ts": "00:54:42.545"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.001}, "t": "oscar-timing", "ts": "00:54:42.546"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.001}, "t": "oscar-timing", "ts": "00:54:42.547"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:42.577"}{"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:42.577"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.577"}{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.577"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.578"}{"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.578"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:42.578"}{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:42.578"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:42.578"}{"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:42.578"}
(Worker_TP2 pid=436218) {"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:42.582"}
(Worker_TP3 pid=436435) {"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:42.582"}
(Worker_TP2 pid=436218) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.582"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.582"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.582"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.582"}
(Worker_TP2 pid=436218) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:42.583"}
(Worker_TP2 pid=436218) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:42.583"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:42.583"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:42.583"}
(Worker_TP1 pid=436004) {"phase_end": "fia", "host_s": 0.0799, "t": "oscar-timing", "ts": "00:54:42.658"}
(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0799, "t": "oscar-timing", "ts": "00:54:42.658"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0755, "t": "oscar-timing", "ts": "00:54:42.659"}
(Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 0.0754, "t": "oscar-timing", "ts": "00:54:42.659"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.659"}
(Worker_TP0 pid=435810) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.659"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0003, "t": "oscar-timing", "ts": "00:54:42.659"}(Worker_TP3 pid=436435) 
{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:42.659"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 7.2, "phase1_stores": 215.1}, "wall_s": 0.299}, "t": "oscar-timing", "ts": "00:54:42.880"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 7.0, "phase1_stores": 215.7}, "wall_s": 0.304}, "t": "oscar-timing", "ts": "00:54:42.881"}
(Worker_TP1 pid=436004) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 6.9, "phase1_stores": 215.8}, "wall_s": 0.304}, "t": "oscar-timing", "ts": "00:54:42.881"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 7.1, "phase1_stores": 215.7}, "wall_s": 0.299}, "t": "oscar-timing", "ts": "00:54:42.881"}
(Worker_TP0 pid=435810) (Worker_TP1 pid=436004) (Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.2469}, "t": "oscar-timing", "ts": "00:54:47.953"}(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.2473}, "t": "oscar-timing", "ts": "00:54:47.953"}{"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.2465}, "t": "oscar-timing", "ts": "00:54:47.953"}
{"prepare": {"rows": 1, "tokens": 16384, "max_q": 16384, "qsl": [0, 16384], "seconds": 0.2455}, "t": "oscar-timing", "ts": "00:54:47.953"}
(Worker_TP1 pid=436004) {"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:47.960"}
(Worker_TP0 pid=435810) {"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:47.960"}
(Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.960"}
(Worker_TP0 pid=435810) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.960"}
(Worker_TP2 pid=436218) {"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP0 pid=435810) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP3 pid=436435) (Worker_TP2 pid=436218) {"step": {"n": 16384, "rows": 1, "max_q": 16384}, "t": "oscar-timing", "ts": "00:54:47.961"}{"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0002, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0002, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.961"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.962"}(Worker_TP2 pid=436218) 
{"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:47.962"}
(Worker_TP2 pid=436218) {"phase_end": "materialize", "host_s": 0.0002, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:47.962"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:47.962"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0002, "plan": {"total_kv": 16384, "cached": [0], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:47.962"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 0.0096, "t": "oscar-timing", "ts": "00:54:47.971"}
(Worker_TP1 pid=436004) (Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 0.0103, "t": "oscar-timing", "ts": "00:54:47.972"}(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 0.0094, "t": "oscar-timing", "ts": "00:54:47.972"}
{"phase_end": "fia", "host_s": 0.0102, "t": "oscar-timing", "ts": "00:54:47.972"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.972"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.972"}(Worker_TP0 pid=435810) 
{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.972"}(Worker_TP3 pid=436435) 
{"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:47.972"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 6.9, "phase1_stores": 215.7}, "wall_s": 0.233}, "t": "oscar-timing", "ts": "00:54:48.194"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 7.0, "phase1_stores": 215.7}, "wall_s": 0.233}, "t": "oscar-timing", "ts": "00:54:48.194"}(Worker_TP1 pid=436004) 
{"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 7.0, "phase1_stores": 215.8}, "wall_s": 0.234}, "t": "oscar-timing", "ts": "00:54:48.194"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.0, "fia": 7.0, "phase1_stores": 216.0}, "wall_s": 0.234}, "t": "oscar-timing", "ts": "00:54:48.194"}
(Worker_TP2 pid=436218) {"prepare": {"rows": 1, "tokens": 15522, "max_q": 15522, "qsl": [0, 15522], "seconds": 0.7249}, "t": "oscar-timing", "ts": "00:54:48.944"}(Worker_TP0 pid=435810) 
{"prepare": {"rows": 1, "tokens": 15522, "max_q": 15522, "qsl": [0, 15522], "seconds": 0.7255}, "t": "oscar-timing", "ts": "00:54:48.944"}
(Worker_TP3 pid=436435) {"prepare": {"rows": 1, "tokens": 15522, "max_q": 15522, "qsl": [0, 15522], "seconds": 0.7247}, "t": "oscar-timing", "ts": "00:54:48.944"}
(Worker_TP1 pid=436004) {"prepare": {"rows": 1, "tokens": 15522, "max_q": 15522, "qsl": [0, 15522], "seconds": 0.7262}, "t": "oscar-timing", "ts": "00:54:48.944"}
(Worker_TP1 pid=436004) {"step": {"n": 15522, "rows": 1, "max_q": 15522}, "t": "oscar-timing", "ts": "00:54:48.970"}
(Worker_TP1 pid=436004) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.970"}
(Worker_TP0 pid=435810) {"step": {"n": 15522, "rows": 1, "max_q": 15522}, "t": "oscar-timing", "ts": "00:54:48.970"}
(Worker_TP1 pid=436004) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.970"}
(Worker_TP0 pid=435810) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.970"}
(Worker_TP1 pid=436004) {"trace": "dequant.begin", "t": "oscar-timing", "ts": "00:54:48.971"}
(Worker_TP1 pid=436004) (Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 31906, "cached": [16384], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:48.971"}{"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.971"}
(Worker_TP0 pid=435810) {"trace": "dequant.begin", "t": "oscar-timing", "ts": "00:54:48.971"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 31906, "cached": [16384], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:48.971"}
(Worker_TP2 pid=436218) {"step": {"n": 15522, "rows": 1, "max_q": 15522}, "t": "oscar-timing", "ts": "00:54:48.972"}
(Worker_TP2 pid=436218) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.973"}
(Worker_TP2 pid=436218) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.973"}
(Worker_TP3 pid=436435) {"step": {"n": 15522, "rows": 1, "max_q": 15522}, "t": "oscar-timing", "ts": "00:54:48.973"}
(Worker_TP3 pid=436435) {"phase_end": "stage_restore", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.973"}
(Worker_TP2 pid=436218) {"trace": "dequant.begin", "t": "oscar-timing", "ts": "00:54:48.973"}
(Worker_TP2 pid=436218) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 31906, "cached": [16384], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:48.973"}
(Worker_TP3 pid=436435) {"phase_end": "phase0_store", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:48.974"}
(Worker_TP3 pid=436435) {"trace": "dequant.begin", "t": "oscar-timing", "ts": "00:54:48.974"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0003, "plan": {"total_kv": 31906, "cached": [16384], "mask": [2048, 2048]}, "t": "oscar-timing", "ts": "00:54:48.974"}
(Worker_TP1 pid=436004) {"phase_end": "dequant", "host_s": 0.0041, "hist_rows": 16064, "t": "oscar-timing", "ts": "00:54:48.975"}
(Worker_TP0 pid=435810) {"phase_end": "dequant", "host_s": 0.0042, "hist_rows": 16064, "t": "oscar-timing", "ts": "00:54:48.976"}
(Worker_TP2 pid=436218) {"phase_end": "dequant", "host_s": 0.0045, "hist_rows": 16064, "t": "oscar-timing", "ts": "00:54:48.978"}
(Worker_TP3 pid=436435) {"phase_end": "dequant", "host_s": 0.0043, "hist_rows": 16064, "t": "oscar-timing", "ts": "00:54:48.979"}
(Worker_TP1 pid=436004) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:48.984"}
(Worker_TP1 pid=436004) {"phase_end": "materialize", "host_s": 0.0092, "t": "oscar-timing", "ts": "00:54:48.984"}
(Worker_TP0 pid=435810) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:48.985"}
(Worker_TP0 pid=435810) {"phase_end": "materialize", "host_s": 0.0094, "t": "oscar-timing", "ts": "00:54:48.985"}
(Worker_TP2 pid=436218) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:48.988"}
(Worker_TP2 pid=436218) {"phase_end": "materialize", "host_s": 0.0096, "t": "oscar-timing", "ts": "00:54:48.988"}
(Worker_TP3 pid=436435) {"trace": "fia.begin", "t": "oscar-timing", "ts": "00:54:48.988"}
(Worker_TP3 pid=436435) {"phase_end": "materialize", "host_s": 0.0095, "t": "oscar-timing", "ts": "00:54:48.988"}
(Worker_TP1 pid=436004) (Worker_TP3 pid=436435) {"phase_end": "fia", "host_s": 6.569, "t": "oscar-timing", "ts": "00:54:55.554"}{"phase_end": "fia", "host_s": 6.5652, "t": "oscar-timing", "ts": "00:54:55.554"}
(Worker_TP1 pid=436004) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:55.554"}
(Worker_TP3 pid=436435) {"phase_end": "phase1_stores", "host_s": 0.0003, "t": "oscar-timing", "ts": "00:54:55.554"}
(Worker_TP2 pid=436218) {"phase_end": "fia", "host_s": 6.7194, "t": "oscar-timing", "ts": "00:54:55.707"}
(Worker_TP2 pid=436218) {"phase_end": "phase1_stores", "host_s": 0.0003, "t": "oscar-timing", "ts": "00:54:55.708"}
(Worker_TP0 pid=435810) {"phase_end": "fia", "host_s": 6.7235, "t": "oscar-timing", "ts": "00:54:55.709"}
(Worker_TP0 pid=435810) {"phase_end": "phase1_stores", "host_s": 0.0002, "t": "oscar-timing", "ts": "00:54:55.709"}
(Worker_TP1 pid=436004) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.5, "dequant": 6500.0, "fia": 18.5, "phase1_stores": 208.6}, "wall_s": 6.811}, "t": "oscar-timing", "ts": "00:54:55.780"}
(Worker_TP3 pid=436435) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.5, "dequant": 6499.8, "fia": 18.7, "phase1_stores": 208.6}, "wall_s": 6.807}, "t": "oscar-timing", "ts": "00:54:55.780"}
(Worker_TP2 pid=436218) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.6, "dequant": 6653.4, "fia": 18.9, "phase1_stores": 209.0}, "wall_s": 6.962}, "t": "oscar-timing", "ts": "00:54:55.934"}
(Worker_TP0 pid=435810) {"summary": {"device_ms": {"stage_restore": 0.3, "phase0_store": 0.3, "materialize": 0.5, "dequant": 6655.1, "fia": 18.7, "phase1_stores": 209.3}, "wall_s": 6.966}, "t": "oscar-timing", "ts": "00:54:55.936"}
`````

---

## 附录 E：kimi_oscar 首轮 13 轮真机故障速查（2026-09-18，档案 [74]~[86] 的索引卡）

> 本表是第 0.6 节的证据底子。每一轮 = 症状 → 根因 → 修复 commit → 档案条目。**新项目写码前先过一遍本表，确认每一类的结构性规避已经内建。**

| 档案 | 症状 | 根因（一句话） | 修复 commit |
| --- | --- | --- | --- |
| [74] | `native_pristine(vllm-ascend) FAIL`（4 个 M 文件） | "工作区必须干净"误杀预期组成（v0.23.0+PR#12607 以未提交修改应用） | 组成哈希核验（1f500e7）→ 记录制（e037592） |
| [75] | install 静默失败（无 FAIL 明细） | `set -euo pipefail` 下 `out="$(python3 …)"` 命令替换遇非零退出中止脚本 | 4e22f4f（set +e 包裹取 rc） |
| [76] | `native_pristine FAIL`：apply_top_k_top_p_custom 等 15 文件预期外 | 真机组成比 PR#12607 还多（上游已移除算子的复活，见附录 F） | e037592（记录制：真机现状即基线） |
| [77] | `register_lightweight FAIL: 拖入重模块 ['torch_npu']` | 检查自身先 import torch，环境预载被算到插件头上 | 9ed331c（解释器启动基线差分） |
| [78] | env-check：`DeviceOperator` 循环导入；`AttentionCGSupport` 属性不存在 | 探测直接 import model_runner_v1（#28 同族）；探测路径写错模块 | 9a72eb0（先 import vllm_ascend.ops；改 vllm.v1.attention.backend） |
| [79] | build configure：`ASCEND_CANN_PACKAGE_PATH does not exist` | tikcpp host_config.cmake:60 需要 set_env 语义变量 | 4585fea（探测后自动补齐，cmake 变量+环境变量双口径） |
| [80] | build configure：`Unknown CMake command "python3_add_library"` | pybind11 3.1.0 NewTools 需要 Python3 Development.Module 组件 | 6a01b32 |
| [81] | 首编 4 类：`AscendC::bfloat16_t` 不存在；float↔unsigned；`Select` 无 5 参；`DataCopyPad<uint8>` unsupported | CANN `*_t` 类型在全局命名空间；dav_m200 部分 API 形态缺失 | 547f5ea（全局类型/禁互转/二分 clip/4-token 组对齐 DMA） |
| [82] | `unknown type name 'bfloat16_t'` ×26 | 编译器 typedef 受门控不可见 | 2dda136（`typedef __bf16 bfloat16_t` 兜底，真 bf16 非 dummy） |
| [83] | `Cast<float,__bf16>` 无 `CastIntrinsicsImpl` 重载 | **SOC_VERSION=ascend910b → dav_m200（310P 族）**；910B4 属 A2（dav-220） | 56bd33a（SOC 从设备名映射 ascend910b4） |
| [84] | `Invalid thread pool!`（EngineCore worker 启动即炸） | vLLM 只在 OMP 未设时才在父进程建池；预 pin OMP 跳过其建池分支 | e1e8852（fork 前父进程显式建池） |
| [85] | merge 链接 `ld.lld unknown file type`（G7/G8 回潮） | build 目录被多配置增量复用，ExternalProject 子工程喂陈旧 .o | 253d740（配置漂移清目录 + 一次干净重试） |
| [86] | `found 16 FULL layers but expect_layers=17` | 校准引擎无 speculative_config，draft 层不存在且校准时永不触发 | b56597a（校准 16 模型层，draft identity 回退） |

**教训汇总（写码前先默念）**：①前置检查一律记录制；②环境/脚手架代码和算子代码同等级别地查档案、写测试；③凡涉及 CANN/SOC/编译链的决定，先在参照物（vllm-ascend 同栈代码）里找先例；④任何修复必须回填档案与回归表（本表即范例）。

---

## 附录 F：真机环境与版本声明（2026-09-18 真机实测值；先查本表再谈"版本不对"）

### F.1 真机实测环境（install/env-check probe 输出为准，随 `reports/env.json` 更新）

| 项 | 真机值 | 来源/证据 |
| --- | --- | --- |
| NPU | 8×Ascend910B4（32 GiB/卡；本任务用 0-3，TP=4） | `torch_npu_devices device_count=8` |
| 驱动/管理工具 | npu-smi 25.5.1（每芯片两行表，HBM 在第二行） | 真机 `npu-smi info` |
| CANN | 9.1.0（`/usr/local/Ascend/cann-9.1.0`） | env-check probe |
| 编译器 | bisheng clang 15.0.5（2026-07-30 build）；host gcc/g++ 11.4.0 | env-check / cmake |
| cmake | 4.4.2 | env-check |
| Python | 3.12.13（`/usr/local/python3.12.13`） | env.json |
| torch / torch_npu / triton | 2.10.0+cpu / 2.10.0.post4 / 3.2.0 | env.json |
| pybind11 | 3.1.0 | cmake configure 输出 |
| 模型 | `/softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp` | 启动命令 |
| 环境噪音（已知、非故障） | `LD_PRELOAD detected`（FunctionLoader）；`Breakable cudagraph is force disabled on Ascend`；`Qwen2VLImageProcessorFast deprecated`；`ArgSort ... AiCpu` warning；`rejection_sample fallback` warning | 各阶段日志；均为原生/环境既有行为，不要当 OSCAR 故障处理 |

### F.2 vLLM / vllm-ascend 版本组成（2026-09-18 GitHub 复核结论）

| 树 | 真机状态 | 与本地 references/ 的关系 |
| --- | --- | --- |
| vllm | `0.23.0+empty`，commit `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`（tag v0.23.0） | **完全一致**（references/vllm 同 commit，深度 1 clone） |
| vllm-ascend | `0.23.1.dev0+g5cb98caaa.d20260822`；工作树 = tag v0.23.0（`5cb98caaadeff42b5b62b996e34bb2aaa29d20fd`，2026-08-16）+ PR#12607（`16e0ef697e4c3f59cf907c05f625cdcd9b5abea6`，仍 open、无更新 commit）以未提交修改应用（4 改 + 35 新增） | references/vllm-ascend（= tag + 同 PR head cherry-pick，`19e43698`）**语义等价** |
| vllm-ascend 额外差异 | 真机另有 `csrc/moe/apply_top_k_top_p_custom/**`（14 个文件）：该算子是上游 PR#6098 引入、PR#8146 移至 csrc/moe/、**PR#12232（2026-07-23）从 main 移除并 backport #12822 的官方已弃用代码**（弃用原因：issue #10821 top_p<1.0 性能劣化，由 torch_npu 原生承接）；真机文件与移除前 commit `397db56c7cb4741a89adba4da4fca7401022ef86` 同名同路径；真机 `csrc/build_aclnn.sh` / `csrc/torch_binding.cpp` 与参考树内容不一致——正是注册该复活算子的编辑 | **本地参考树不含（也不应引入）**；与本任务无关，不依赖、不删除；完整性检查按记录制落盘（`logs/<ts>/native_integrity_vllm-ascend.json`） |

### F.3 PR pin 刷新协议（沿用 references/PROVENANCE.md）

- vllm-ascend PR#12607：open、head=`16e0ef69`（2026-07-29，此后无活动，带 merge-conflicts）。每 2 周刷新一次 pin；上游合并后立即改为 merge commit 引用。
- vLLM PR#46774（OSCAR）：open WIP、head=`57286d5d2cb08c3dcd8c17bb59e132d6985e6796`（2026-08-20 后无新 commit，needs-rebase）。同协议刷新。
- 快照实际文件数：PR#46774 快照为 **11 个文件**（早期文档误写 21，以 `references/PROVENANCE.md` 与本表为准）。

### F.4 版本不一致时的处置顺序

1. 先查本附录与 `issue1_full_record.md`（症状速查表 [74]~[86] 的版本类条目）；
2. 再查 `configs/native_integrity/` 清单与 `logs/<ts>/native_integrity_*.json`（真机实际组成哈希）；
3. 需要在线核实版本组成时，用 GitHub PR/commit API 复核（禁止凭版本字符串猜）；复核结果回填本附录与 `docs/reference_manifest.md`；
4. **真机现状即基线**：前置检查一律记录制，不因版本/组成差异阻塞；质量闸（数值/性能/显存）不受影响。
