# OSCAR Ascend：端到端设计与可证边界

> **历史记录**　包含早期布局和多个优化阶段。当前 candidate 的 FP32 量化参数和页长见[页布局](v030_port.md#物理页与精确窗口)。 [文档目录](README.md)

2026-10-28档案#173/current-only新精度政策：在已有无历史精确suffix资格下，直接原Q/K/V native FIA，输出不经历旋转往返；原中心化、K/V旋转及INT2/精确snapshot写入保留。历史和混合来源仍完整v4旋转域。D.4四问：①current fused FIA，②避免全历史恢复且消除无必要有限精度变换，③原context/slot/finite/error门、输入缓冲与writer所有权均保留，④删除2个query-head GEMM，不增加copy、kernel或workspace。timer本身不动，K/V旋转从FIA相位移入store相位，总工作量账必须计入该迁移。详见[设计与证明](native_exact_current_precision_20261028.md)。

2026-10-28档案#172：34bc的64K达标但32K及以下回归，原组合失败。当前统一恢复232b完整q4/q1 decode，C16/helper保持34bc完整源；不新增任何输入/context/历史长度分界，原调度和参数不变。D.4四问：作用于有界FIA的BF16发布；禁止旧全历史恢复；复用原单repeat发布及其完整所有权/FP32/错误协议，无新增工作区或条件；双目标必须同时成立。身份门、真实路由与fresh组合CANN见[通用回归修复](universal_regression_repair_20261028.md)。

2026-10-27 长上下文优化的 D.4 四问：①作用于 v4 fused FIA 的 score 有限性检查、可见范围判断与 BF16 操作数发布；②旧全历史恢复 6499.8–6655.1ms 和 store 209–215ms 仍为禁止结构，不能作为当前占比；③C16 复用已有死 dequant UB 做充分界证书，证书未通过仍用原 count-mode 行归约；完全可见 current/window 保留同一 finite 判据，q4/q1 只批量发射同地址同 RNE 的转换，不改变 FP32 状态、KV256、错误域或 #145 所有权；④无新增 UB/GM、无历史物化，新增 Abs/块归约需与减少的逐行等待共同计账。固定 16384、APC/GDN/MTP、PT 和 timer；32K 已达标是用户报告，本轮 64K 收益及 32K 不退化仍待设备验收。实际路径、逐项工作量和验证见[长上下文分析](long_context_optimization_20261027.md)。

2026-10-21 candidate默认数值链升级为v4，具体生命周期、预分配、错误优先级、窗口映射与适配边界见[官方V1算术修复](official_math_v4_20261021.md)。下文旧原空间窗口/分源逆旋转描述仅适用于历史配置；新配置所有来源先旋转、FP32合并后仅一次逆旋转，原生GDN/MTP与物理页所有权不变。

本设计以 PR `57286d5d`、vLLM `0fc695fc`、Ascend `19e43698` 为准，历史故障来自工作区档案 G1–G34、#1–#130。本轮已完成源码调用链、VM CANN编译和官方CPU-debug；设计证明、CPU调试、设备完成、图捕获、图回放、性能分别记账。待验证项不能勾选。

2026-10-20 C16定向优化的D.4四问：①对应有界历史/window fused FIA中的finite检查和BF16发布；
②D.4旧全历史恢复6499.8–6655.1ms及冗余store209–215ms仍为禁止结构；
③保留原tile/FP32在线状态/错误语义与#145所有权，仅省去无消费者的归约结果发布和重复发射，
运行UB/GM容量不增加；④只有现有timer热点量级，无新速度结果，不能把指令减少比例当设备或模型收益。
实现、逐位验证和启用范围见[本轮设计](c16_targeted_optimization_20261020.md)。

## 1. 全局生命周期

```mermaid
flowchart TD
 API[API 单请求或混合批] --> S[原生 scheduler: 分组页表与逻辑长度]
 S --> R[Ascend runner: 已有设备 qsl / seq_lens / slots / block tables]
 R --> G[GDN: 原生 conv / SSM 与状态更新]
 R --> F[FULL: 外部 spec / metadata / AscendC]
 F --> W[BF16 sink / recent / 当前 chunk 与有界推测区]
 F --> H[History INT2 持久页]
 W --> A[causal attention / FP32统计]
 H --> A
 A --> O[稳定 LSE 合并与输出逆旋转]
 O --> M[原生 MTP acceptance / rejection]
 M --> S
 S --> E[完成 / 取消 / 抢占 / 原生页回收]
```

在线数据位于所属 TP rank 的 NPU，算子使用当前 NPU stream。Host 只处理配置、形状和已有批量调度元数据；生产不得从设备读 KV 到 Host。图模式需要固定地址与可回放设备元数据。临时 probe 设备同步只用于验证，不能混入计时生产路径。

## 2. 联动矩阵与接缝

| 关注点 | 原生机制与证据 | 外部接入 | 不变量 |
|---|---|---|---|
| 后端选择 | platform.py:815 | 延迟 classmethod 包装 | GDN 不改；FULL 启用失败则中止 |
| spec/分组 | platform.py:1292; kv_cache_utils.py:1158 | 自定义 FULL spec | 各 group 独立页表，共享物理池 |
| 分配/视图 | model_runner_v1.py:4080,4351,4696 | 包装 allocation/reshape | GDN SoA 地址逐字节保留 |
| blocks/slots | worker/block_table.py:52–88 | virtual128→physical B | 页号不重定义，逆映射准确 |
| MTP | spec_decode/llm_base_proposer.py:215 | 复用 target/draft 生命周期 | draft eager 不改变 target 图 |
| 图/异步 | platform.py:630; runner:3093 | 固定 buffer/device metadata | 无 D2H，dummy slots不写持久页 |
| TP/W8A8 | runner 原生模型路径 | FULL attention 之外不替换 | 4 rank / ascend 权重量化保留 |
| prefix/抢占 | 原生 block 分配/共享 | 原生padding中的页边界精确snapshot | 无 owner 丢失后 INT2 替代 |
| 校准 | PR rotation.py; 论文 compute_kv_rotation.py | 模型/PR指纹 artifact | Hadamard 标明 data-free |

接缝路径均相对 `references/vllm-ascend/vllm_ascend/`，vLLM 管理文件相对 `references/vllm/vllm/v1/`。详尽证据见 `native_integration.md`。

## 3. 时间线与窗口

单 token：projection → 当前chunk直接参与精确causal attention → fused rotate/clip/quant/pack仅处理新K/V并写INT2页 → 在同一launch保留精确sink或页内recent snapshot/tag → 后续attention按全局窗口选INT2/BF16 → 原生页回收。与PR一致，新token先保存INT2表示；精确窗口只保留一份canonical BF16，后续滑入History无需重复量化，也无需恢复已压缩旧chunk。

MTP：draft 三步 → target verify 最多四 query → 原生 acceptance 得到有效长度 → 可见范围排除被拒绝部分 → rejected物理尾部下轮覆盖（无独立shadow历史）。计算中的可见长度、持久提交长度和 staging 已物化长度是三个量，不能把 seq_len 当已提交长度（#37–49）。verify 必须复用历史 tile；固定窗口不能因为拒绝而丢失 BF16 行。

抢占/恢复：原生页与 GDN 状态按原生协议处理；FULL 窗口身份必须随着页共享/写时复制/释放同步。本实现用原生物理页自身持有唯一snapshot，无独立request-owner arena。完整不可变前缀页保留尾R+spec行供任意prefix边界重用；只在逻辑首部写Sink，不把每页局部边界当全局窗口。后续MTP draft的seq_lens可能仍含拒绝token，device prepare通过真实slot与无序virtual块表恢复逻辑位置（原生方法已执行复现），不使用mrope坐标。详见 runtime_implementation.md。

窗口公式：`s=min(S,L); r=min(R,L-s); h=L-s-r`。Sink `[0,s)`、History `[s,L-r)`、Recent `[L-r,L)`。PR sink 向下对齐整页以及 staging 驱逐后的 INT2 替代不能作为本任务固定窗口的实现，列为需独立验证的工程差异。

## 4. 显存账

每 head/token：`K=ceil(Dk/4)+4`，`V=ceil(Dv/4)+4`，其中每侧4 B是 FP16 scale/zero。Dk=Dv=256 时136 B，BF16是1024 B。顺序为 K payload/meta 后 V payload/meta；无无依据160 B常量。

GDN 原生为 SoA：conv 位于 `b*C`，SSM 位于 `nb*C+b*M`。因此 FULL packed 页只能使用对应 SSM 区，不可按 `b*P` AoS 写。缓存模式为align/all时 `U=lcm(B_mamba,128)`；原生none模式不共享前缀状态，`U=128`。两种模式均按 `B_full=floor(M/(Hkv*slotbytes*U))*U` 计算。虚拟页 v 的物理页 `v//(B_full/128)`，页内 token `(v%(B_full/128))*128+t`。C/M 从真实状态形状与dtype取得，P另从原生 `MambaSpec.page_size_bytes` 读取，不能用P减conv反推SSM。

原生 `patch/platform/patch_mamba_config.py:94–119` 以单K页对齐SSM，随后计算双K/V页并增加conv padding，因此典型 `P=C+2*M`。历史/无spec形状示例 M=393216、C=15360 时P=801792；给定linear heads16/48、D128、TP4、convK4与MTP3，实际原生函数推导 C=30720、P=817152（真实目标config仍须现场核实）；**801792不是FP32 SSM的证据**。单本地KV head、D256时nativeB=768；prefix启用且mamba align时 `:143–146` 令 `B_mamba=nativeB`，本布局得到 `B_full=2304`、scheduler LCM=2304。本次真机prefix关闭、mode=none时，原生保留 `B_mamba=max_model_len=262144`；它表示请求状态跨度，不是FULL物理页对齐。外部FULL spec保留此原生字段和模式，以128为页内对齐，得到 `B_full=2816`、22个虚拟128块、payload=382976B。原生分组仍计算scheduler/hash LCM=2883584（prefix关闭，无前缀哈希消费），原生GDN manager保持每请求1个运行状态+3个MTP状态。没有修改GDN对象、启动参数或原生调度器。Snapshot仍为333336B，位于原生393216B尾padding中。原生配置/分组/manager/释放/GDN reshape/input-batch及两种块长下MTP跨页方法已有可执行回归，真机整机初始化结果待回传。

#128 补齐原生 `AttentionGroup.create_metadata_builders` 接缝：MTP会调用 `copy_with_new_block_size(128)` 为builder创建虚拟块视图。`OscarFullAttentionSpec` 通过显式 `metadata_block_view` 标记允许这个副本；`storage_block_size`、`layout`、真实payload与page字节数始终保留物理页值。原始group spec保持2304/2816，builder副本block_size为128；复制回物理块时移除标记。普通dataclass resize、未知块长、混合物理/虚拟spec merge仍报错，不改变池大小、GDN状态或数值路径。真实原生proposer初始化与AttentionGroup（含多个builder）回归覆盖none/align及不拆分分支；MTP slot更新回归采用实际初始化后的128块长。

池 bytes=`num_tensors*nb*P`，包括原生尾padding `nb*(P-C-M)`；packed只使用实际SSM区，padding按物理页放精确snapshot（每页不超过原生已计费空间）。单请求 FULL token容量随 B_full 改变，但实际 capacity 还受3个 GDN group 的状态块、LCM、MTP、prefix占用制约。额外独立预算包括旋转常量、固定split workspace和当前chunk scratch；这些在model构造期预分配，计入原生profile，不能在KV预算确定后才偷分配。Snapshot BF16/tag已在P内，不重复计费。**不能仅根据136/1024宣布全模型显存收益。**

## 5. 性能账与长度标尺

| 相位 | 计算/流量 | D.4历史量级 | 本轮结论 |
|---|---|---|---|
| prepare | 批量设备元数据 O(batch+new tokens) | 725ms host 异常 | 禁止逐请求 Python 热循环 |
| store | O(new/migrated tokens·D²) rotation，O(tokens·D) quant | 16K约215ms | rotate+clip+quant+pack+scatter已有融合实现 |
| history attention | Θ(LD/4) compressed读取，O(qLD)算术 | full dequant 6.5s、FIA18.7ms | 不准全历史BF16物化；CV未验收 |
| windows | O((S+R+q)D) | FIA子相位 | 只需精确有界BF16 |
| merge | O(q·Hq·splits·D) | materialize约0.5ms | FP32稳定LSE合并 |

| L | History上界 S64/R256 | INT2 bytes/head/layer/rank | native128页表列下界 |
|---:|---:|---:|---:|
|16384|16064|2184704|128|
|32768|32448|4412928|256|
|50000|49680|6756480|391|
|100000|99680|13556480|782|
|262144|261824|35608064|2048|

所有长度用同一公式和 tile 循环；实际表列数取原生 buffer.shape，不用上表替代MTP额外容量（#36）。workspace只依赖固定tile、query容量和split上界，不分配 `[L,D]` BF16历史。

### 硬约束冲突登记

H18的“历史读取亚线性”与任意数据的精确 dense attention 不可同时成立：若算法不读取某个历史V，改变该V即可改变正确输出。至少Ω(L)读取不可消除。可以满足的是全历史BF16物化量为0，MTP跨query共享tile。这个冲突仍未被用户修订，不勾选H18。

A2 Cube/Vector片上交接也需实际CANN编译/运行证据；不能把经GM中转的 `VECIN` 当作零HBM解包。参见 `ascendc_design.md`。本机Lima VM中CANN9.1、910B4编译及官方CPU-debug已通过。实现使用每Cube固定GM通信，容量与L无关，但总通信流量线性；不将其冒充纯片上零HBM。C04真实NPU执行/性能仍未签。

## 6. 每个节点固定六问

| 节点 | 原生机制 | OSCAR语义 | 接入 | 边界不变量 | 失败 | 验证 |
|---|---|---|---|---|---|---|
| quant | PR store:41–77 | FP32输入、FP16 meta先舍入 | AscendC vector | 单head组、LSB-first尾块 | 非有限/零scale显式错误 | 独立oracle位级对拍 |
| rotation | PR attn:219–243 | x@R和abs quantile clip | AscendC融合算子 | 正交、来源可追溯 | artifact缺失或不匹配中止 | orthogonality+模型质量 |
| layout | runner:4696 | 压缩仅FULL | 外部spec/view | GDN地址隔离 | 无法容纳则显式错误 | byte区间与真实allocator |
| metadata | runner:3034 | 批量长度和slot | 独立builder | native容量与device不变 | 容量/形状契约错误 | capture/replay真机 |
| lifecycle | MTP/native blocks | BF16窗口不可遗失 | 原生页+canonical snapshot | prefix/COW/reject一致 | provider未就绪中止 | 状态机及真实调度 |
| attention | PR decode+LSE merge | 等价Q旋转/输出逆旋转 | 真实Cube/Vector kernel | causal/GQA/全长度 | 无production替代路径 | device→graph→TP4 |
| deployment | 原生serve参数 | 压缩路由确实命中 | 外部包+当前stream | 原生源码不变 | phase非零+资源清理 | 故障注入+硬件证据 |

## 7. 历史故障回归

| 档案 | 根因类 | 结构规避 | 验证 |
|---|---|---|---|
|G1–G13/#3/#21/#79–85/#87–93|CANN编译/tiling/API/UB|单一ABI头、真实SOC、签名清build、原生先例|目标编译+加载+数值 |
|G14–G24/#23–25/#29–30/#84/#96–97|证书/校准/线程池|可信CA、采样一致性、fork前建池、显式artifact来源|本地环境记录+NPU校准 |
|G25–G34/#4–22/#53–69/#111|meta/数值/输出/LSE|独立PR oracle、冻结阈值、输出全部写入|CPU语义+NPU对拍 |
|#26–52/#74–78|导入/容量/事务|轻量hook、实际buffer容量、owner不伪造|fresh process+调度状态机 |
|#70–73|全历史恢复/慢store|禁止独立全历史dequant生产路径|分相位device计时 |
|#94–95/#101/#116–117/#120/#125|shell吞错误/日志/cwd/挂起|Python相位管理、绝对cwd、独立日志、实时终端输出、进程组超时；服务子进程输出一并转发|故障注入确认进程退出前能看到错误，并保留原退出码 |
|#98–110/#112–115/#118–122|构建产物/符号/运行加载口径|明确direct-launch单路径、产物manifest、真实call probe|加载≠设备完成 |
|#51/#68/#71/#129|短请求成功后长请求无进展；有效任务行号stride30与20核分配共因子导致仅2核做current源|按source/head/split内连续querytile分配；current源止于该tile因果末尾；显式同步诊断、请求硬截止|CANN/CPU-debug、16K任务全覆盖及20/24/32核均衡检查；实机性能/停滞复验仍待回传|
|#34/#36/#128|MTP元数据复制block_size128被物理页2816校验拒绝|显式metadata副本保留physical layout/storage_block_size，原始group不变|真实原生MTP初始化/AttentionGroup builder与复制/非法大小回归；目标重跑待确认|
|#34/#36/#127|prefix关闭时把GDN请求跨度262144当FULL页对齐，容量为0|按原生none/align模式计算FULL页，保留GDN原对象与原生LCM、MTP状态数|真实native配置/分组/manager增长释放/reshape/input-batch/MTP跨页回归；目标复跑待回传|
|#74–76/#123|部署设备为null，安装前配置阻断|按本次附录F固定0–3卡和ascend910b4；移除默认环境/源码/readiness审计，保留全部真实探针|默认配置及部署相位本地回归；目标复跑待回传 |
|#124|README混淆真机与开发机命令，缺.venv/limactl|真机首屏一条命令使用现有Python；本地CPU与Mac/Lima命令单列开发说明|文档与默认部署命令核对；目标复跑待回传 |
|G18/#98/#107/#125|扩展的签名kernel依赖库存在但动态加载路径不含实际目录；CANN禁用RPATH|仅在本工程恢复RPATH并包含相邻lib目录；按manifest绝对路径加载已校验kernel，再导入扩展；不修改系统CANN或原生源码|VM旧ELF已证实NEEDED存在而RPATH/RUNPATH缺失；修订链接及Linux加载回归通过，node93后续75项原语NPU执行通过确认已越过该故障 |
|G26/G28/G30/#13/#126|CV有效query之后进入padding时，Vector清零复用缓冲未等待上一行MTE3搬出，造成末个有效head的Q被覆盖|padding的Duplicate之前建立MTE3→V依赖；仅约束固定query tile已有缓冲，不扩大历史恢复/存储，不加Host逐head或CPU替代路径|源码同步缺口与head5置零数值复现匹配目标最大误差/位置；保留0.005冻结容差，修订后的目标CV/图/性能待复跑 |

## 8. 自审

#145 / D.4：fused FIA的两个32行score块复用同一UB，P由MTE3写出后，下一块在MTE2读入前必须等待MTE3；`MTE3_V`不能约束MTE2。块尾改为`MTE3_MTE2`，后续既有`MTE2_V`保护计算，不叠加事件、不改变数学或tile容量，仍禁止D.4约6.5秒的全历史恢复。源码缺口和Q6首错形态吻合，CPU串行模拟不能证明异步竞争已在NPU消失。冻结oracle及重复NaN工作区回归后，继续完整算子/模型配对门；事件数量相同不能替代真实性能测量。

- [x] 全局数据旅程、预算与原生接缝已建立。
- [x] PR工程差异、数学冲突和历史失败未隐藏。
- [x] 原生页/snapshot/MTP可见性源码及原生方法、CPU-debug回归已完成；真机生命周期另列。
- [x] 真正fused CV、融合旋转裁剪、设备metadata和guard已实现并经CANN编译。
- [x] CANN编译和官方CPU-debug通过。
- [ ] 真实NPU数值、图回放、性能和实际容量通过。

设计尚未达到四条性质全绿；任何拒绝启动的门禁都不能计作实现完成。

## 9. 已落地内核的D.4四问与实现差异

| 内核/相位 | 前次故障量级 | 本实现结构 | 量级和证据边界 |
|---|---|---|---|
| prepare | host约725ms | 一次设备metadata launch；后续draft由BT/slot定位，CPU不读长度值 | O(new_tokens log requests + metadata)，后续draft每req查有效表列；CPU-debug，NPU耗时未测 |
| rotate/fused store | 16K写约215ms | Hadamard蝶形或FP32 dense tile；精确sort percentile；只写新token和canonical snapshot | O(NHDlogD)或O(NHD²)，固定UB<64KiB；26个CPU-debug用例 |
| history/window/current CV | dequant6499.8–6655.1ms vs FIA18.5–18.9ms | 同一kernel流式读码、Vector解包/softmax、Cube QK/PV/输出逆旋转；Mq64容纳GQA6×MTP4 | INT2读取Θ(L)，每Cube固定278528B(D256) GM，显式UB161024B/AIV；无[L,D]恢复；实际NPU耗时未测 |
| merge | materialize约0.5ms | FP32稳定LSE，空split poison不参与，独立Log输出buf | O(N*Hq*splits*D)，CPU-debug S1/3/128 |
| guard | host/串行小op易累积 | 单设备核聚合四状态并Trap，替代eq/all/assert多launch | O(status元素)，无D2H；CPU-debug真错误注入通过 |

每项更完整六问/ABI/同步与预算在 cv_implementation.md、rotation_pipeline.md、runtime_implementation.md；它们与本表共同构成本设计。Hadamard是明确算法选择，dense旋转也已实现，不是运行失败后的替代路线。默认无profiling事件；显式OSCAR_TIMING的host_s不写成device_ms，设备时间由真实NPU trace归因（profiling.md）。

运行调用链为prepare→rotate→CV→merge→新KV store→guard；native源方法实际执行测试还验证了spec merge的AssertionError协议、17/16/16/16分组和共享页manager分配。C、M、P和GDN保留页数均动态读取。若假定三个GDN组保留全历史状态，Bfull由768到2304仅将总块数12L/2304降为10L/2304，理论上限约1.2倍而非3倍；align的实际保留与prefix/LRU另按原生manager核算；本次none配置则保留每个GDN组1+3状态，FULL块长2816，最终收益待实机。

工程差异：本工程使用原生已有ascendc_library/direct-launch，不产出custom OPP vendor。PR窗口驱逐到INT2的退化行为被精确snapshot取代；所有不可用snapshot或非法量化metadata显式报错。常量向量导致FP16 scale下溢为0的PR未定义域仍显式报错，未私改epsilon。全部工程差异与真实未验项保留在checklist中。

### 9.1 静态形状自适应分块

默认arena容量不变，设 `qtile=floor(64/GQA)`、`groups=ceil(n/qtile)*Hkv`，选择 `S=max(1,min(32,ceil(CubeCores/groups),floor(arena_token_capacity/n)))`。只读取已经给定的shape/设备属性；同一捕获n始终得到同S/地址/stride，不读取CPU seq_lens。原partial/LSE/tasks/status平面arena复用为3*S段，保证n*S不超预分配容量。实际20Cube/GQA6时n4→S20，n16384→S1，避免单请求历史只有一个task。新增S2/S20真实CPU-debug已证明互斥历史分区、query复用、empty splits与真实3*S merge的数值一致；没有因此宣称NPU提速。

#129 性能排查：D.4重新逐行对照。该算子对应dequant+FIA；历史全量恢复6499.8–6655.1ms而FIA18.5–18.9ms的结构仍禁止。本次没有增加历史恢复或另一路attention：仅改变任务归属顺序、移除因果上不可见的future-only tile。固定GM/UB预算、GQA querytile及数学精度不变；实际有效计算仍为精确attention复杂度，不声称亚线性。GQA6/Q16K/S1示例旧current任务只落在2/20核；新分配每核81–82个querytile。原始current源KVtile为839168，因果裁剪后为420761，见reports/prefill_work_analysis.json（按程序计算值为准）；这些是静态工作量，不是实测加速。新63项官方CPU-debug通过，仍需NPU逐相位证据及与原生0.6–1.1ms短步/18.5–18.9ms FIA量级比较。

#130/D.4：对应历史解包+FIA及current精确FIA。历史全量恢复曾6499.8–6655.1ms，而FIA18.5–18.9ms；本轮仍不恢复全历史。每个AIV半tile最多16行：history按虚拟128边界切连续段，用带head stride的2D DMA一次搬入，跨边界重新查表；current使用一次2D DMA与一次BF16→FP32 Cast，复用naturalBuf。逐行finite校验、量化metadata与FP32数学均保持，窗口tag路径不改，UB/GM预算不增加。减少的是DMA/Cast提交数量，最多16行合并，不等同16倍实测提速；仍需达到原生0.6–1.1ms短步和18.5–18.9ms FIA量级。67项官方CPU-debug（含多head/跨页/尾行）通过，真实设备性能尚待复验。用户确认ArgSort/AiCPU告警基线也存在，不据此归因OSCAR，也不修改原生排序类型。

### 9.2 长请求并发的结构修订（#141）

D.4四问：相位是fused history/window/current attention；旧全历史解码需6.5s、FIA仅18.5–18.9ms。本轮继续禁止全历史物化，修正CV内部矩阵分块与可见性扫描，并将主模型eager prefill的精确current源交给原生causal TND FIA。目标仍是同硬件同负载追平原生，以下操作数是结构预算，尚非设备速度。

| 成本 | 旧路径 | 本轮路径与边界 |
|---|---|---|
| FP32 Cube QK/PV | basic16×32×32；M≈60,N128,K256时各约128次MMAD | basic64×64×128；各约4次，L0A/B各32KiB×双缓冲，L0C16KiB；HF32关闭；短query仍可能触发SDK小M barrier |
| 每query可见性 | 逐个扫描128候选位置 | history/current单区间、window至多两个区间，直接由causal/sink/recent推导；mask与FP32 softmax不变 |
| INT2 scale/zero | 每16行分别发16次Muls、16次Adds | 原生Brcb和row-stride Mul/Add；D256变成4次Mul、4次Add及2次Brcb，保持FP16 metadata校验、FP32先乘后加，无新增UB |
| 在线softmax | 每query行独立max/exp/sum、alpha标量回读与同步 | 原生A2 FP32 SoftmaxFlashV2按有效行向上对齐8更新；alpha用Brcb批量乘acc；有限性检查和精确mask保留；临时空间复用已消费的dequant/natural缓冲 |
| current prefill | 全部经FP32 CV softmax/GM通信 | 原生BF16 current FIA返回完整output/LSE，写source2 split0；CV source2空任务仍校验并写padding/状态；history/window仍CV |
| CPU元数据 | 无设备值回读 | 原生已存在的CPU qstart镜像，每个CommonAttentionMetadata对象构造一次tuple；不对NPU调用tolist/cpu/item；无逐层同步 |
| 语义路由 | 全CV | 仅主模型PrefillNoCache/ChunkedPrefill/PrefillCacheHit；所有MTP draft（含index0）、capture与decode继续CV；失败立即报错 |

当前请求内部负slot在FIA前由同stream status_guard拒绝；尾部padding从active tokens与累积长度排除。每层最多暂存当前步output/LSE和固定4MiB causal mask，无历史BF16副本。先完成所有读与merge，再写新KV，保持旧window快照可见性。

SoftmaxFlashV2使用`WITHOUT_BRC`的一行一个FP32 max/sum/alpha；stats仍512B，旧/新max与sum分为四个32元素区间。空状态max用`-FLT_MAX`且sum=0，避免全mask行出现`-inf-(-inf)`；零sum仍发布零输出和`-inf` LSE。临时空间随D64/128/256分别为4/8/16KiB，SDK按容量拆分行，不额外分配UB；CubeReady后才复用解包区，完整P tile发布及CV跨核flag保持。此处改变归约调度，不改变FP32累计类型或冻结容差。

4条长度的注意力配对计算中，current源占比随每请求chunk上限4K/8K/16K约为15.5%/29.8%/55.9%；不能将最大值套用实际混合调度。新旧Matmul都可能在单次调用内完整装载A/B到L1；改basic块降低L1→L0、MMAD与barrier次数，不声称减少相同比例的GM/HBM流量。固定GM scratch和CV跨核同步仍存在。

一键入口自动先校验当前构建及CV/旋转NPU精度，再检查实际current FIA、生产三源合并和任务改写，失败不启动服务。client K4比值门不放宽；本机CANN/CPU-debug只能排除编译与数值契约错误，不能证明NPU性能。

### 9.3 根据已测历史CV热点修改（#144）

D.4四问：本轮修改的是fused dequant+FIA内部；历史全量恢复6.5s而FIA约19ms的失败路径仍禁止。新诊断给出prefill CV23.535s与单层约494ms。已确认当前GQA6每组仅10 query复用历史，以及V的UB Gather/分散GM写。候选改为M128×KV256、21 query复用；K/V自然[256,D]，PV用运行期B不转置；位平面独立操作共用屏障。FP32/HF32关闭、精确窗口/因果mask/slot/MTP位置/错误状态保持，冻结数值门不变。

GM每Cube为Q128D+K256D+V256D+score/P32768+PV128D个FP32，D256合917504B；20Cube固定17.5MiB，比前版多9.375MiB，与历史长度无关。每AIV的64行acc常驻UB，32行score块复用；删除V转置索引、V转置缓冲和独立PV缓冲，D256显式UB157184B。未采用M256的GM累积状态spill，避免以更多读写抵消复用收益。短query仅发布实际M行的P，NaN poison测试验证不依赖未初始化pad行。

这套修改减少的是重复历史读取、解包、细碎V搬运与握手；QK/PV总算术量近似不变。布局变更也可能改变Cube搬运效率、softmax分块的舍入和decode的split数量，故通过新旧同输入算子A/B及冻结输出/LSE门检验净收益，再由无诊断同步的native/OSCAR K4判断端到端目标；静态操作数不能代替这两个结果。只用独立合成输入，禁止重跑用户自有127请求数据集。

## 2026-09-29：64K与混合长历史的 balanced/C16 候选

依据：档案#126/#129/#143–#152、D.4完整原始打点；原文`reports/target_64k_mixed_20260929.txt`，计算口径`reports/performance_budget_20260929.json`。120×65100输入、每条512输出均成功；OSCAR3331.550s、原生1371.969s，墙钟差1959.581s。OSCAR平均TTFT快60.889s，TPOT却为1382.8ms vs212.1ms；TPOT包括被别的prefill阻塞的时间，不能称decode kernel慢6.52倍。容量31/12是用户观察，容量优势不能直接换算吞吐倍数。

### 已确认的开销和优化选择

1. **问题存在**：同31q4逻辑输入，N128/S3 CV11.328ms→N16384/S1 CV34.972ms；cold mixed CV35.656ms；warm mixed CV125.104ms、current FIA7.015ms。N和S同时变化，不能只归因split。CV是这些单层形状中的大项；它们不是完整服务各相位占比。
2. **所有者分配**：旧调度把连续21token作为遍历单元，31个q4 leader位于0,4,…120，在N16384/S1仅落到6/20核。独立`attention_cv_fast_balanced_out`把遍历单元改4；数学query组仍是128/GQA，prepare/task字节、所有KV范围及每query浮点顺序不变。全49152个task依然各访问一次，history leader变20核每核1–2个。旧N128/S3为18核/max6，新遍历可20核/max5，但固定循环成本增加；当前纯N128仍用已测fast_out。
3. **历史复用**：独立`attention_cv_fast_cluster16_out`从已测fast C4扩到16组完全相同request/head/split/context/KV范围、且kvend=context的query组。每组的FP32在线acc/max/sum、QK/PV/softmax、mask前有限性检查、错误覆盖和KV遍历次序不变；只改变组间执行次序和有界状态存放。first pass仍处理所有followers/非法/非共享组，但按4token遍历；second pass以16×queryTile的bucket分配唯一簇owner。
4. **两本账**：符合条件的组，C4→C16可把解包/packed读取次数再降到1/4；QK/PV、softmax及逐组spill/restore不会降到1/4。每核workspace D256为4,997,120B，20核99,942,400B；较C4每卡增加63,160,320B，在原生KV预算前预留且跨FULL层复用。UB形状与fast C4相同，无全历史恢复缓存。前沿/尾部/短组仍完整执行同一INT2 C1数学，绝无BF16历史替换。
5. **为什么不盲扩所有形状**：只有已知max_query_len≥8192才选C16（目标GQA6下有足够簇供20核）；较短或未知长query保留C4。later-MTP q1保留已验证fast_q1。原base路由只有N>128才选balanced。`experimental_mixed_cv`必须依赖history+fast；默认原配置/显式baseline仍保持既有fe0语义。candidate统一预设自动启用新两核，不把优化仅留在probe。
6. **收益的反证条件**：冷mixed可能无C16簇，却仍有扫描成本；C16增加状态与判定开销，balanced增加outer workitems，均可能抵消收益。旧C4已有27%左右局部提升，继续扩大复用不能假定再快4倍；也没有证据证明这两项足以消掉整程58.82%耗时。短NPU门必须逐例对比当前fast基线和新算子，实际不同算子的CV及整个attention包络均不允许回退；若失败即停。只分析与验证这些有证据的结构改动，不调整模型/GDN/MTP语义、不降低FP32精度，不改用户完整AISBench负载。

### D.4四问及验收边界

- 相位是融合history/window/current的CV，不是把INT2恢复到HBM后调用FIA。
- D.4的6.5秒恢复、约725ms host准备、209ms store均是要避免的结构；本轮不增加host逐请求循环/读回，不做整段BF16历史。
- 新核保持KV256有界展开和全部旧数学/同步，C16共享的是完全一致的读域；NPU图地址在建图前分配，不动态创建历史缓冲。
- 工作量上界是eligible C4块的读/解包再减75%、q4拥有者6→20；额外spill、扫描和未改计算须实测，不能把这些比例当作端到端速度。

短验证覆盖cold/warm混合、同cohort两种padding，以及65100历史的decode和48840历史加16260新token的长prefill；另测第一轮MTP draft保留完整source2 CV的路径，共8项；2次预热/5次ABBA NPU Event，逐位partial/LSE/status/merge、冻结oracle、active C16与balanced同地址改Q的独立图，非法shared metadata与单组QR NaN错误传播。`install_observe_serve.sh --variant candidate --probe-only --diagnose-mixed`自动包含新门，不加载模型、不重跑AISBench；一形状一条`PERF_MIXED_OPT`加最终结果。此为算子/单层attention实验，不是完整TP4模型图或8分钟/22.9分钟性能验收。

### 本轮本地验证与CPU超时修复

CANN ascend910b4编译通过，生产AscendC/ABI源码指纹与已编译版本一致。主机关键回归135 passed、36 skipped（28真NPU、1 Linux ELF、7不适用host组合）。官方CPU-debug最终9个完整用例通过：balanced q4的S1/S3、C16 D64有效簇/poison/尾部边界/非对齐请求、D256有效簇与小形状、非法shared metadata。数值是partial/LSE/status逐位对拍加独立冻结oracle。证据`reports/mixed_cv_local_validation.json`和`reports/mixed_cv_cpu_debug_20260929.json`。

原combined harness将fe0、C16、merge/oracle放入同一个120s预算，D256q336与非对齐q3+q336各出现过rc124。没有删除原例、缩小输入、放宽误差或调高120s。新`tools.run_mixed_cv_cpu_debug`先真实运行fe0并过oracle，写新建目录中的原始参考bytes，再独立运行C16逐位比/同oracle；每次执行仍限120s，核对golden及参考bytes SHA/尺寸且失败立即停止。相位计时证明D256 fe0 kernel约50.007s、C16约70.576s，两者相加已超过120s；含各自校验的两进程分别57.280/77.735s全部通过。非对齐完整例分别62.565/78.836s通过。旧超时日志与最终通过记录同时保存，不将模拟器耗时当NPU速度。该工具仅用于维护者本地CANN VM，不是真机部署前置命令。

新balanced/C16的真NPU精度、独立图、速度仍未在本机验证；新增目标短门须过关。已有旧fast/C4/q1真NPU通过不会代替新核证据，更不代表已经追平8分钟或本次1371.969秒。

## 2026-10-13：MDL q1 与 q4 组合，保持全部浮点数学

在当前`d8171f…` decode bundle母源上，仅以官方Normal/MDL模板改变GM/ND→L1的B装载。q4已有完整1.15976倍资格；本轮q1独立同库948223→797943 ticks、1.188334254倍，全部24任务/三源/尾部/padding、partial/LSE/status逐位、原空间oracle和6组CPU错误域通过。两条路径复用生产文件内同一数学模板；仅把已有私有q1符号公开为`attention_cv_mdl_decode_q1_out`，统一`experimental_mdl_decode`开关在later-draft q1真实路由生效。GDN、target q4资格、C4、缓存格式和原生预算保持原有语义。

### D.4四问

1. **相位**：融合history反量化与FIA中的QK/PV数据交付；没有新增离线dequant相位。
2. **失败教训**：D.4全历史恢复6499.8–6655.1ms、写路径209–215ms不能重演；这些数值不是当前q1占比。
3. **结构性规避**：保留KV256固定双缓冲、FP32/HF32-off、原K128序列、AIV解包发布、有限性错误域和所有跨核flags；不增加历史大小的缓存或CPU数据回传。完整指令证据确认每次history QK/PV由8×32KiB B装载合为1×256KiB，GM逻辑字节未减少，不能叫HBM带宽压缩。
4. **成本界与验收**：workspace仍1146880B/core、UB158656B/AIV；完整q1算子局部18.833%提速，中间history周期39508.5→28352.5ticks不外推成整轮倍率。later-q1仅是MTP工作的一部分，不能与q4倍率相乘。两固定candidate入口均选择新注册算子；observe要求q4/q1各自数值、固定地址换输入graph及完整CV+merge+BF16copy的1.15门；NPU、graph、模型质量和整轮2–4倍均未由本机模拟证明。

证据：[q1资格](../reports/q1_mdl_qualification_20261013/summary.json)、[装载完成链](../reports/q1_mdl_qualification_20261013/load-analysis.json)、[设备门](mdl_decode_gate.md)。首次环境exit127和基线后处理padding误判exit1均保留，完整数值后的后处理修正另附SHA绑定链，不修改原返回码。


## 2026-10-15 stable 固定启动下的 L1 数据复用

依据档案 #34/#36/#126/#129/#145/#148/#151/#154–160 与 D.4，设计及资源明细见 [本轮设计](stable_optimization_20261015.md)。新增q4 hybrid仅按地址重排不可变Rv；C16 B1只在原16成员同请求/同历史域内复用一个固定256KiB B1，保持FP32/K128次序、错误域和INT2/精确窗口边界。元数据、GDN及原生源码不改。C16增加47.5MiB/rank（20核），Rv约4.25MiB/rank，均在原生KV profiling前分配。

D.4四问：①对应融合history dequant/FIA内部的浮点数据装载和同步；②规避旧全历史恢复约6.5秒、非融合store约215ms及异常host prepare约725ms，旧数值不作本轮分母；③固定KV256、单B1及16个固定score槽，没有历史长度大小的恢复张量，没有BF16精度替代或静默原生回退；④新增GM/L1、固定任务扫描、所有源及merge/copy均计入相应完整门，源码省字节不能宣称省时。CPU-debug、CANN编译、CAModel、真实NPU、图、模型质量和两场景整轮性能各自记录，不相互替代。

## v0.30 候选写核的 D.4 对照

`store_aligned_int2_runs_out` 对应 `phase1_stores`。附录 D.4 的旧实现写入 16K 新行耗时约 215 ms，随后恢复整段历史耗时约 6.5 s。候选写核只处理本步的新行，每个核一次读取至多八条记录所用的槽号。负槽可跳过 K、V 两次编码。有效记录连续且落在同页时，一条 DMA 可写入最多八条 144 B 记录，片上行距为 160 B。计数器给出少做的编码和搬运次数，当前设备耗时和整轮效果由本次实测确定。详见[优化指标与运行方法](qwen27b_910b4_attention_32k.md#native-ideas-for-oscar)。
