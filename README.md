# OSCAR Ascend 外部适配工程

固定优化交付入口：`git pull --ff-only && bash scripts/install_serve.sh --variant candidate`。每轮实现均须同步编译、候选配置和实际算子路由；直启与probe共用`tools/serving_variants.py`候选预设。该直启命令仍不运行测试/probe/AISBench，后四卡只需追加`--rear-cards`。

已实现 FULL 层 INT2 缓存、真正的 Cube/Vector attention、融合旋转/裁剪/写入、精确窗口、MTP 位置修正、固定图缓冲、外部插件及一键安装/探针/服务流程。GDN 使用原生状态和 reshape。新增代码不覆盖原生 vLLM/Ascend 源文件。

## vllm-v0.30-release 与 perf 分支的差异

**已回退到方案 C 之前的 `checkpoint-v0.30@a8b6485`。** 正式服务直接使用页首的 candidate 命令。下表是用户提供的 233 条 GSM8K 请求的 AISBench 实测，每组均成功 233 条，共 8,530,103 个输入 token，每条生成 512 个 token。

| 233 条请求，PD 合部 | v0.23 整轮 | v0.30 整轮 | 墙钟缩短 | 全程输出吞吐（token/s） | 吞吐提升 |
|---|---:|---:|---:|---:|---:|
| 原生 | 2,116.98 s | 1,585.23 s | **531.75 s（25.12%）** | 56.35 → 75.25 | **33.54%** |
| OSCAR | 1,668.28 s | 1,499.49 s | **168.79 s（10.12%）** | 71.51 → 79.56 | **11.26%** |

原生多节省 **362.96 秒**，OSCAR v0.30 仍比原生 v0.30 早 **85.74 秒**完成。用户确认这组是 **prefill/decode 合部**。两类工作共享同一组卡与调度步，TTFT、TPOT 都会受同批其他请求影响。归因以相同工作量的整轮吞吐、持续驻留数和混批执行路径为准。[233 条请求的工作量与实测](docs/qwen27b_v023_v030_aisbench_qa.md#gsm8k-233-source-audit)

原生平均 Running 从 13.67 升到 14.58，中、后段的生成吞吐由约 49 升到 73–75 token/s。OSCAR 在 0.23 已有 26.33 个平均驻留请求，0.30 为 26.35，滚动前缀命中率均值仍从 30.0% 升至 43.2%。**源码上优先怀疑带历史 FULL attention 在混批步中的成本。** 原生更新了 BF16 KV 写入和分页读取，OSCAR 的部分命中、长输入续算仍走 perf 分支的 INT2 历史读取、精确窗口和 FP32 合并，还按长短行形状分派。一个混批步耗时缩短，同批 decode 也能更早推进。主模型两侧都调用 v0.30 dense FFN。这组日志缺少每步新算量、实际批形状和设备耗时，尚不能把 362.96 秒分摊给某个核。[混批证据、源码与判别方法](docs/qwen27b_v023_v030_aisbench_qa.md#gsm8k-233-serving)

**量化成本要分写、读两侧看。** 命中的前缀沿用原来的 INT2 页；新 K/V 经过裁剪、量化和打包。写核在检查无效 slot 之前已对输入行做量化，带 padding 的步可能付出额外工作。读侧按需解包历史 tile，用 FP32 scale/zero 重建，再将 BF16 操作数交给 Cube。同一簇可复用解包结果，后续步再访问这段历史仍需重建。D256 的单条 K/V 历史记录由原生 BF16 的 1,024 B 降至 144 B；整页另外包含精确窗口等数据。两版 OSCAR 沿用同一编解码核源码。它能解释为何原生读写提速无法等比例传递，目前缺少这 233 条合部负载的编解码耗时。[量化、打包、解包与反量化的源码及历史设备计时](docs/qwen27b_v023_v030_aisbench_qa.md#gsm8k-233-codec)

此前的 `32k_228` 是另一份负载，结论方向相反。该组中 OSCAR 整轮缩短 251.39 秒（14.16%），原生缩短 43.59 秒（2.38%）。两组分别归档。[228 条请求的日志与六个原问](docs/qwen27b_v023_v030_aisbench_qa.md)

在完整重放 5,000-token 输入的整页算例中，v0.30 单机路径允许复用到本地已验证的第 4,608 个 token。v0.23 的 MTP 路径会回退最后一个匹配块，因此升级后原生可多复用 768 token，OSCAR 可多复用 2,304 token。[5,000-token 算例推导](docs/qwen27b_v023_v030_aisbench_qa.md#prefix-replay-5000)

当前 910B4 candidate 对满足条件的零历史后缀调用原 FIA V1。q1/q4、C4、C16 自定义注意力核内部已用 Ascend C `SoftmaxFlashV2`。[算子 V1/V2 对照](docs/qwen27b_v023_v030_aisbench_qa.md#operator-interfaces)

本分支从 `codex/oscar-perf-profile@79c5461e` 移植，目标为 **Ascend 910B4，TP4**。vLLM 和 vLLM-Ascend 均固定到 **v0.30.0 正式标签**，提交分别为 `ced6857afa0e`、`c09d3e20b9c4`。Ascend 的 910B Dockerfile 也指定 vLLM v0.30.0。上游镜像使用 Python 3.12、CANN 9.2.1，Ascend 依赖清单指定 Torch 2.10.0、torch-npu 2.10.0.post7、triton-ascend 3.6.0.post2。项目编译目标取 `configs/target.json` 中的 **`ascend910b4`**。两个只读源码子模块可用 `git submodule update --init --depth 1` 取到 `references/`。部署使用当前 Python 环境中已安装的发行版。[完整提交及参考目录](docs/reference_manifest.md)

| 环节 | perf 分支 | v0.30.0 分支 |
|---|---|---|
| 启动与调度 | 原生 V1 runner、TP4、16,384 token 预算、PC 默认开启、target `FULL_DECODE_ONLY`、MTP3 draft eager | 固定 candidate 命令及阶段顺序相同。显式插件列表同时加载发行版的 `ascend_model` 模型注册。默认卡 0–3、端口 8989；`--rear-cards` 使用 4–7、7878。|
| KV 分配 | `shared_by` 将多个层名绑定到同一缓冲 | 按发行版描述符的 `layers/offset/layer_stride/block_stride` 创建单个 backing 上的层视图；相同区间复用同一视图。原生 reshape 接收每组的 kernel block size，GDN 保留连续 conv/SSM 视图。|
| 页预算与位置 | Ascend 的 Qwen 混合页补齐规则为 OSCAR 的 BF16 精确窗口提供空间 | 在 release 的混合页对齐入口按实际模型 shape/dtype 恢复该预算，向规划器发布 INT2 的真实字节数。原生 block table 仍将 FULL 物理页展开为 128-token 块。仅在原生要求 copy-on-write 时，一并复制精确窗口和位置标签。|
| 前缀缓存 | 联合 FULL/GDN 边界保留最后可读 prompt checkpoint，立即释放路径归还额外页引用 | 按 Ascend standalone 的 EAGLE 查找规则决定可读边界。在 scheduler 构造时绑定 Ascend 最终安装的方法，每个 chunk 交由原生 splitter 最终裁剪。延迟释放时将引用放进同一原生 fence 队列。精确窗口要求命中物理页边界。|
| GDN、MTP 与采样 | 外部插件修正短 prefill 误判、later-draft 拒绝长度及旧采样器的边界读取 | 发行版处理真实 prefill 与 decode 图分类、拒绝长度更新及采样边界。插件保留逻辑槽位还原、明确 discard 行的遮罩、固定图缓冲，按 release proposer 的参数传递元数据，避免重复扣减拒绝 token。|
| MTP 紧凑执行 | 只对满足条件的 eager later draft 去除 padding 行，保留真实请求及原有 CV 分段 | 读取 v0.30 的 AscendConfig、TP 通信配置及实际投影层，沿用相同的行选择与张量切片；保留首步、图捕获和 dummy 路径。|
| Ascend C 与数值 | q1/q4 decode，C4 resident、C16 pipeline，cluster mask 15；INT2 读写、BF16 QK/PV、FP32 softmax/LSE、合并后一次逆旋转 | 同一套核源码、生成器、算子 schema 和调度策略。候选继续选择 `attention_cv_official_resident_cluster4_out`、`attention_cv_official_pipeline_cluster16_out`、`merge_lse_bf16_out`。校准继续使用 per-head center recipe 3、K=.96/V=.92 与 FP32 metadata；定时器沿用 perf 实现。|
| 编译复用 | 依赖源码、工具链和运行时版本生成缓存签名 | 主机构建签名增加模块化 CANN 版本文件与编译器 include 环境；图缓存另计 Transformers 和 Ascend Triton 版本。|

### 物理页与精确窗口

下表使用与 perf 对照的 **D256、每 rank 一个 KV head、BF16 GDN、MTP3** 测试几何。conv shape 为 `(6,2560)`，SSM shape 为 `(12,128,128)`。实际预算由加载后的状态 shape 推导。

| 每层的物理量 | perf | v0.30.0 candidate |
|---|---:|---:|
| 单页字节预算 | 817,152 | 817,152 |
| conv / SSM / padding（字节） | 30,720 / 393,216 / 393,216 | 30,720 / 393,216 / 393,216 |
| FULL INT2，每 token/head | 144 B | 144 B |
| align 模式，GDN checkpoint / FULL 物理页 | 768 / 2,304 token | 768 / 2,304 token |
| none 模式，FULL 物理页 | 2,688 token | 2,688 token |
| 精确 K、V 和 int64 位置标签 | 323 行，共 333,336 B | 323 行，共 333,336 B |

同一层区域内，`N` 为池的物理页数。下图每一段先容纳全部 `N` 页，再进入下一段；层视图在 backing 中可以有非零起始偏移。

```text
层区域起点                  + N × conv_bytes           + N × ssm_bytes
│ N 个 conv 段              │ N 个 SSM 段               │ N 个 padding 段             │
│ GDN conv                  │ GDN SSM 或 FULL INT2      │ FULL 的 BF16 K、V 和位置标签 │
```

原生池分配互斥的活跃物理页 ID。align 模式下每个 FULL 物理页映射到 18 个 128-token 块，none 模式下映射到 21 个。单页精确窗口包含 64 个 sink 位置和 259 个 ring 位置（256 recent + 3 个推测位置）。窗口随物理页共享、复制和回收。

### 验证范围

- 主机测试使用 conda 环境 `llm_deploy`，其中预装 vLLM 0.28.0、Torch 2.14.0。缓存、调度、MTP、构建复用及候选路由专项回归通过 166 项；BF16 参考计算、旋转、反量化和分派回归通过 140 项。移植测试直接执行上述两个 v0.30.0 标签的规划器、状态 reshape、block table、调度器、GDN 和 proposer 相关函数。从已初始化子模块的工作区运行核心移植测试可用 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/test_release_cache_bridge.py tests/test_release_prefix_checkpoint.py tests/test_v030_runtime_hooks.py tests/test_compact_later_mtp.py::test_release_candidate_compacts_v030_predictor_through_native_decorator`。
- 独立 conda 环境使用 Python 3.12、Torch 2.10.0+cpu 和 torch-npu 2.10.0.post7。v0.30.0 专项测试通过 63 项；实际参数解析器接受完整 candidate 命令，实际 KV spec 注册表接受 OSCAR FULL spec。已用本机 CANN **9.3.0** 和 GCC 13 针对 `ascend910b4` 编译、链接生产 AIC/AIV 核库及 Python 扩展，核对构建清单的 68 项能力并验证二次构建复用。仅有驱动桩的主机在核库加载时中止，算子装载及调用仍待 910B4 验证。上游镜像使用 CANN 9.2.1。
- `llm_deploy` 全量 pytest 结果为 3,163 项通过、158 项失败、141 项跳过、8 项 setup 错误。逐项对比 `79c5461e` 在同一环境下的全量结果，158 个失败用例和 8 个 setup 错误在 perf 基线中也出现。部分历史用例断言 PC 默认关闭，与 perf 的目标配置冲突；8 个 setup 错误均缺少历史日志 `reports/target_64k_120_20261009.txt`。
- 910B4 真机服务、图回放、端到端精度及速度待现场证据。质量口径为 PC 开启的 127 条样本，两侧各 10 轮取 top-3 均值，accuracy/easy/hard/short 差距分别小于 1 个百分点。速度分别看 32K 和 64K、各 300 请求 × 512 输出；移植前后用 perf 作对照，原历史性能目标另以同参 native 作对照。此前用户确认的速度记录对应 `614c739`。

## LongBench v2 离线统计：按输入长度分析准确率与无答案回复

使用已完成的 AISBench 日志和对应 `outputs/` 结果，无需重跑 benchmark、启动模型或连接 NPU。脚本从日志自动查找各轮保存的结果，默认按 **4096 token** 分桶，并使用最多 **8 个工作线程**并行分析。

在 AISBench 目录执行（本工程位于相邻的 `new_oscar_ascend` 目录）：

```bash
python ../new_oscar_ascend/tools/longbench_length_stats.py \
  oscar_pc_fulllongbenchv2_bench_20261113.log
```

也可在本工程目录执行，并导出 CSV：

```bash
python tools/longbench_length_stats.py /path/to/ais_bench.log \
  --bench-root /path/to/benchmark \
  --workers 8 --bin-size 4096 --csv length_stats.csv
```

`--bench-root` 指向包含 `outputs/` 的 AISBench 根目录，仅在日志中的结果路径无法直接找到或已搬迁时需要。CSV 路径必须尚不存在，以免覆盖已有报告。

终端以彩色表格输出相同输入长度区间的以下指标：

| 指标 | 统计口径 |
| --- | --- |
| 准确率 | 每轮先计算区间准确率，再对有样本的轮次等权平均；标出最高准确率区间 |
| 无答案数量与比例 | AISBench 提取规则未提取出 A/B/C/D 的回复；错误选项仍算已给出答案。比例按每轮区间比例等权平均 |
| 无答案回复平均输出长度 | 对该区间所有已知长度的无答案回复汇总求平均，包含 reasoning；不是各轮均值的再次平均 |
| 覆盖率与错误统计 | 显示参与轮次、可分类样本及输出长度覆盖率；末尾汇总跳过的轮次/记录、路径和原因 |

优先使用保存的输入/输出 token 数。缺少计数时，在 CPU 上用本地 tokenizer 重建：路径优先级为 **`--tokenizer` → 保存的 AISBench 模型配置 → 本工程 `configs/target.json` 的 `model`**，无需手动重复传入当前模型路径。此时需要当前 Python 环境已安装 Transformers；不加载模型权重、不下载文件。重建长度会明确标注，各轮打印输入长度最小值/最大值；原服务若使用自定义 chat template，需注意其与本地默认模板的差异。

常用选项：

- `--workers 1`：串行分析；线程数范围为 1–32。
- `--tokenizer /path/to/model`：分析其他模型时显式覆盖 tokenizer 路径。
- `--inspect`：仅查看结果文件字段结构，不打印大段 prompt。
- `--result-glob 'predictions/vllm-api-stream-chat/LongBenchv2.jsonl'`：一轮包含多个模型/数据集时指定结果。
- `--no-color`：关闭颜色；重定向输出时也会自动关闭颜色。
- `--strict`：遇到不可用记录/轮次时失败；默认跳过并在末尾报告。输出长度缺失不会删除已知的准确率或无答案统计。

没有可用样本时显示 `N/A` 并返回非零状态，不生成虚假的准确率。无答案判定沿用 AISBench 提取器，不是语义拒答或截断检测；缺失/请求失败记录单独计入错误汇总。完整字段说明、分母、计分一致性检查及自定义字段用法见 [LongBench 长度统计使用说明](docs/longbench_length_stats.md)。

## 提取 LongBench v2 子集用于测速

从原始 `LongBench-v2/data.json`（JSON 数组，也支持 JSONL）抽样生成测速 JSONL，每行严格为：

```json
{"question": "完整 context + 问题 + A/B/C/D 选项", "answer": "none"}
```

在 AISBench 目录执行，随机抽取 50 条：

```bash
python ../new_oscar_ascend/tools/extract_longbench_speed.py \
  ais_bench/datasets/LongBench-v2/data.json longbench_speed.jsonl \
  --count 50 --seed 42
```

只选输入长度在 **[32768, 65536)** token 内的 20 条：

```bash
python ../new_oscar_ascend/tools/extract_longbench_speed.py \
  ais_bench/datasets/LongBench-v2/data.json longbench_speed_32k_64k.jsonl \
  --count 20 --seed 42 --min-tokens 32768 --max-tokens 65536
```

- `question` 使用 AISBench 风格的完整长上下文提示词，不仅是原数据集中的短问题；不会包含原答案标签。
- `--count` 为必填的精确条数；按 `--seed` 无放回抽样，输出按原数据顺序排列。候选不足或数据字段不完整时明确报错，不写出不足条数的结果。
- 长度筛选按完整 chat prompt 的 token 数，默认读取本工程 `configs/target.json` 的 `model` tokenizer，也可用 `--tokenizer /path/to/model` 覆盖。计数在 CPU 上重建，不启动模型、不下载权重；不会裁剪或填充 prompt。若原服务采用自定义 chat template，应核对模板一致性。
- 不传长度边界时只需 Python 标准库，不加载 tokenizer。JSON 数组和 JSONL 均按记录流式读取；不修改原始数据，也不覆盖已存在的输出文件。
- `answer="none"` 仅为测速格式占位，不适用于准确率评测。

## fe0 精度基准与历史复用实验

用户最新candidate完整耗时约19分钟，8分钟目标尚未达到。本轮已实现q4/q1/C4共用的精确fast unpack候选（位平面布局和FP16 metadata批量转换），CANN编译与官方CPU-debug22/22通过；目标NPU精度/图/净收益仍须短probe。完整方案与边界见[fast unpack](docs/fast_unpack.md)。

2026-09-28：已从用户实际负载中定位到MTP后两轮q1的历史任务偏载，新增独立调度实验。后续不再要求重跑AISBench；下一轮仅用短probe：

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant candidate --probe-only
```

此模式完成原算子/图/速度门及新增fast unpack门后退出，不加载模型。q1真机已逐位通过，N128/S3耗时下降69.39%、N16384/S1下降85.10%；完整服务收益不外推。下一轮关注`PERF_FAST_UNPACK`。已完成的q4诊断默认不再重复，显式`--diagnose-q4`可重新采证，见[q4诊断口径](docs/q4_diagnostic.md)与[本次实际负载分析](docs/observation_20260928.md)。

当前以用户确认精度正确的`fe0e925`为基准。原`attention_cv.cpp`及store/rotate/merge等计算内核保持该版本字节一致；默认仍运行原算子。`codex/aisbench-stable`保持精确的fe0提交。新C4算子仅在显式候选模式中使用，冻结容差没有放宽，也未重新加入已回退的AR/位图或元数据向量化。

### 一键验证候选并启动，用户自行运行 AISBench

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant candidate
```

它安装/编译，先执行fe0数值门，再对新旧算子做相同输入逐位对拍、图回放及交替A/B测速；任何失败立即停止，绝不自动换成另一个服务。通过后才启动候选测试服务。模型质量与8分钟目标仍待用户完整评测，算子通过不代表这些目标完成。

### 一键观察 fe0 的实际 AISBench 负载

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant baseline
```

也可用`--variant native`启动不含OSCAR计算逻辑的原生对照。三种模式均从`configs/target.json`生成本次有效配置，不改原文件；同卡同端口的上一服务须先停止。看到`OBSERVE_READY`后，用自己的AISBench请求端口8989、模型名`qwen3.5`。脚本不发送测试推理请求，不生成用户数据集。

仅打印关键`PERF_HISTORY_REUSE_*`和`OBSERVE_*`行，完整数据保存在本次`logs/observe-*`。采证使用有界异步NPU Event，区分同rank、同step、同stream的attention并集与其余时间；原生扣原生attention，OSCAR扣接管的FULL路径。图回放保留整图时间，图内细项标缺失。事件采样仍有扰动，不能用稀疏样本直接反推整轮墙钟。详见[端到端方案与实验边界](docs/history_reuse_experiment.md)。

## 现有完整部署与 K4 探针入口

以下入口保留原fe0默认路径；本轮C4实验和外部负载采证使用上面的`install_observe_serve.sh`。

在 node93 的本项目目录执行这一条命令：

```bash
git pull --ff-only && bash scripts/install_probe_serve.sh
```

默认读取 `configs/target.json`：物理 NPU **0,1,2,3**、`ascend910b4`、TP=4、端口 **8989**，模型为 `/softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp`。这些值来自本次启动文档附录 A/F；全部子进程使用同一配置，不继承其他任务卡号。脚本使用当前 `python3`，也可通过 `OSCAR_PYTHON` 指定已有解释器；node93 无需创建 `.venv`、安装 Lima 或运行 `validate_vm.sh`。

默认流程：安装构建依赖/插件 → 编译算子 → 真 NPU 算子对拍及 CV/旋转探针 → 自动准备旋转文件 → TP4/MTP/长输入/图服务探针 → 回收本任务进程及 NPU 资源 → 正式服务并验证真实请求。**探针保留且失败即停止**；启动流程不执行环境清单、原生源码扫描或 readiness 前置审计。安装、编译、数值、服务或资源清理失败都会保留日志和退出码，不改走原生 FULL 或 CPU。每个阶段的输出、服务启动日志及 traceback 都实时显示在当前终端，同时写入 `logs/<本次运行>/`；失败时打印阶段名、退出码和日志路径，无需打开文件才能看到错误。该流程尚未在目标 NPU 全程执行。此次启动修订对应档案 #74–76/#94–98/#107/#117/#123–125；最新真机CV数值失败记录见 #126。

已跑通过完整探针、只想重新编译安装并直接启动时（不运行任何测试或probe）：

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
```

它只执行安装构建依赖/插件 → 编译算子 → 自动准备旋转文件，全部成功后以 `tools.target_cli` 前台路径直接拉起正式服务（与 `scripts/serve_direct.sh` 同一启动入口）；任一相位失败即保留真实退出码并停止，不会拉起服务。该入口不执行算子/服务探针和配对性能门，不能充当验收证据；正式验收仍使用 `scripts/install_probe_serve.sh`。

`--variant candidate`生成本轮有效配置并启用C4历史复用、后续MTP q1调度和新fast unpack；新版本应先通过上面的真实NPU短probe。终端打印`SERVE_MODE variant=candidate C4=on Q1=on FAST_UNPACK=on`。它不启用独立q4 profile算子。`--variant baseline`使用fe0；省略该参数时遵循原配置，当前`configs/target.json`默认未启用这些实验路径。原配置文件不会被修改。

使用后四张物理卡 **4,5,6,7**、端口 **7878**，增加`--rear-cards`：

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate --rear-cards
```

设备与端口写入本轮有效配置，安装/编译/旋转准备和服务统一使用该配置。省略`--rear-cards`时，默认仍为0,1,2,3和8989；不修改`configs/target.json`。

不启动设备即可查看计划：

```bash
bash scripts/install_probe_serve.sh --plan
python3 -m tools.target_cli --print-command
```

需要单独调试某个阶段时：

```bash
python3 -m tools.deploy --only build-ops
python3 -m tools.deploy --only probe-ops
python3 -m tools.service_probe --config configs/target.json --output reports/service.json --log-dir logs/service
```

**最新真机结果：128、16K、32K、50K四个串行请求均已生成16个token，并开始混合并发探针（#130）。** 32K和50K仍很慢，完整并发/质量/性能尚未验收。本轮将历史INT2与当前BF16的逐token搬运改为有界分块DMA，保持计算公式、精度阈值与固定UB/GM预算；提速幅度待目标实测。日志会明确debug_sync是否启用，并区分客户端等待、host事件及设备同步检查点。ArgSort转AiCPU告警已由用户确认基线也有，本轮未改该原生路径。[最新原文](reports/target_serial_50k_progress.txt)。

当前运行的采证（只读本轮进程、日志、trace和所属PID的CANN日志，不启动模型、不接触设备、不发信号）：

```bash
python3 -m tools.inspect_run --run-dir logs/20260922T053137.509986Z
```

采证结果写到该目录的 `stall-inspection.json`。停止本轮后，可用显式调试入口重跑完整流程：

```bash
bash scripts/debug_service.sh
```

它保留目标参数、全部探针和图模式，对tokens≥1024的非捕图调用增加NPU流同步检查点，逐rank记录 `phase_begin`、`waiting_for_device`、`device_completed`。`waiting_for_prior_work` 表示还在等待此前原生工作。捕图期间不会插入同步；普通入口默认关闭这些检查点。同步调试会改变调度和耗时，不能当作性能验收数据。

以下仅用于本地开发，不是 node93 的部署步骤。已配置本项目 `.venv` 的开发机可运行 CPU 测试：

```bash
.venv/bin/python -m pytest -q
```

Mac 宿主机安装 Lima 且 `oscar` VM 已启动时，可运行：

```bash
bash scripts/validate_vm.sh
```

此命令在 Lima `oscar` VM 的独立 `/home/sunao2000.linux/gpt_new_oscar` 目录编译、链接，并运行同一份 AscendC kernel 的官方 CPU 调试器。首次配置可加 `--bootstrap`，仅安装该目录独立虚拟环境的依赖；不访问 VM 中旧项目代码。报告在 [reports/vm/validation.json](reports/vm/validation.json)，最新一轮共61个算子用例通过，另含 MTP/padding 元数据检查。

一键性能诊断已并入 `git pull --ff-only && bash scripts/install_probe_serve.sh`：它自动依次启动原生和 OSCAR 服务，对同一组 **synthetic** 的 20K/23K/27K/30K 四路并发、每路64输出 token 测量 TTFT/TPOT/E2E 与吞吐，确认两轮资源释放，再按冻结的速度比值决定是否进入正式服务。终端仅打印少量阶段/资源状态、故障与最多8行配对 `PERF_*` 摘要；完整输出仍在本轮 `logs/`。只需把这些摘要或失败行直接贴回。`bash scripts/probe_concurrency.sh` 是省去完整安装/功能门的单命令快路径：它先校验AscendC构建签名，源码漂移则自动重编并跑真NPU CV/旋转数值门，然后自动跑原生→OSCAR两轮，无需第二条 `--native` 命令。正式服务就绪后等待 `OBSERVER_READY`，再用自己的压测程序发送32并发长请求；被动报告只观测该流量，不生成数据集或请求。单批 synthetic 速度门不是全工况性能验收。详见[服务探针](docs/service_probe.md)。

一键配对中的原生阶段只用于明确的基线测量，OSCAR失败绝不会切换到原生服务。HTTP测量不伪造设备时间或MTP query长度；硬件、数值、显存、profiler证据齐全后才能做最终验收。[性能协议](benchmarks/README.md)与[分相位profiling](docs/profiling.md)给出数据格式和命令。

算子采用独立 `ascendc_library` + 同流 direct-launch 的原生已有工程方式；交付两个共享库和带签名manifest，不安装custom OPP vendor。这一实现方式的差异见[算子设计](docs/ascendc_design.md)。Python wheel本身不含NPU二进制，目标入口首次使用本机CANN编译。扩展保留相邻 `lib` 的运行搜索路径，loader 使用 manifest 中校验过的 kernel 绝对路径加载，不要求手工设置本项目的 `LD_LIBRARY_PATH`（档案 #125）。后续源码、工具链、参数签名及产物指纹一致时复用已有产物，跳过 CMake 配置和编译；有变化或产物损坏时重新构建。

默认旋转为论文明确支持的data-free Hadamard，在NPU生成、绑定模型/PR指纹，不能冒充样本校准。严格artifact加载、样本统计和旋转构造API另在 `rotations.py`；缺层不能静默identity，MTP draft采用档案#86的明确identity策略并告警。模型级质量容差仍须在目标实测前定义。

详细状态：[检查清单](docs/checklist.md)、[全局设计](docs/design.md)、[原生接缝](docs/native_integration.md)、[运行时](docs/runtime_implementation.md)、[参考语义](docs/semantics.md)、[算子清单](docs/operator_inventory.md)、[服务探针](docs/service_probe.md)。`references/` 只读且不入新工程Git；目标部署不依赖它，本地完整native源码契约测试需要这些已提供的参考树。

## Conversation dataset token statistics

On `codex/oscar-perf-profile`, run from the repository root using a Python
environment with `transformers` and the local Qwen3.8-27B tokenizer files.
The CSV path is required. This tool loads only the tokenizer, not model weights,
and does not start a service or require an NPU.

For a reproducible random sample of 10,000 independent requests:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv \
  --no-multi-turn --sample-rows 10000 --seed 42
```

For all requests, with each CSV row treated independently:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv --no-multi-turn
```

For full multi-turn analysis, omit `--no-multi-turn`:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv
```

By default, conversations comprise all rows sharing `(user_id, context_id)`,
ordered by `create_date` and original row order, without an inactivity cutoff.
The report includes user/output token lengths, reconstructed full-prompt lengths,
added lengths, conversation turn counts, elapsed time between turns, and the number
of intervening requests. Length and gap tables show mean, median, minimum,
P10–P90, and maximum/P100. Reconstructed prompts are not measured original service
prompts. `--no-multi-turn` ignores user/context IDs, carries no history between
rows, and leaves cross-request gap and prompt-growth statistics unavailable.

The combined table has separate **Unit**, **Samples (N)**, and **Sample basis**
columns. N counts non-missing observations; it is never the number of tokens.
Mean, median, min/max, and percentiles use the unit on that metric's row.
For example (illustrative values, not measurements):

| Metric | Unit | Samples (N) | Sample basis | Mean |
| --- | --- | --- | --- | --- |
| Current user input | tokens | 100 | requests | 42.5 |
| Time between requests | seconds | 72 | turn transitions | 12.5 |
| Intervening requests | requests | 72 | turn transitions | 8 |
| Turns per conversation | turns/conversation | 28 | conversations | 3.57 |

Here, 100 requests contribute to the input-token average; **100 is not a token
length**. `N/A` means unavailable, not zero. Each metric and coverage counter is
explained directly below the tables. Coverage counters have their own units
(`rows` or `conversations`); an over-limit counter counts rows, not tokens.
First turns have no preceding-turn observation, and missing responses are
excluded, so sample counts can differ by metric. CSV column names and numeric
JSON fields remain stable; `summary.json` additionally includes
`metric_definitions` and `counter_definitions` with labels, units, and explanations.

| Argument | Behavior / default |
| --- | --- |
| `csv` | Required positional path to the input CSV. |
| `--no-multi-turn` | One conversation per row; only the `history` column is required. Default: multi-turn analysis, also requiring `user_id`, `context_id`, and `create_date`. |
| `--sample-rows N` | Uniform random sample of up to N rows without replacement. N must be positive; omitted means all rows. |
| `--seed N` | Sampling seed, default `42`. Same unchanged file and seed select the same rows across worker counts. |
| `--workers N` | CPU worker count. Default `0` uses all CPUs available to the process; `1` runs serially. Lower it to reduce CPU and RAM usage. |
| `--model PATH` | Local tokenizer/model directory. Default: `model` in `configs/target.json`, currently `/softwarePlatform/models_directory/Qwen3.8-27B`. No downloads. |
| `--output-dir PATH` | New output directory; must not already exist. Default: a timestamped directory under `reports/conversation_stats/`. |
| `--color auto\|always\|never` | Colored terminal tables; default `auto`. `NO_COLOR` disables automatic color. |

Sampling scans the whole CSV to select row numbers, then reads it again to parse
and tokenize only selected rows; it does not retain the whole file in memory.
When sampling with multi-turn analysis, histories, turn counts, and request gaps
describe **selected rows only**, not the full dataset. Use `--no-multi-turn` for
independent per-request length sampling.

Progress is printed while processing. The output directory contains `report.txt`,
`summary.json`, `turns.csv`, `conversations.csv`, and `by_turn.csv`. These contain
metrics rather than conversation text. Missing responses and malformed histories
are reported explicitly. Token lengths are never truncated to the model context
limit; over-limit counts are reported instead of repeated tokenizer warnings.

See [the detailed usage and metric definitions](docs/conversation_statistics.md)
or run `python3 -m tools.analyze_conversations --help`.

## Standalone performance and profiling branch

Prefix caching reads `configs/target.json` (`enable_prefix_caching: true`).
No memcache installation, offload connector or host/file cache configuration is required.

### Method 1: repository-managed profiling (OSCAR and native)

Use `codex/oscar-perf-profile`, from the repository root in the prepared
Python/CANN environment. Stop any existing service first. Remove
`profiler_config` from the selected configuration, or set it to `null`: do not
run this profiler together with native HTTP profiling or `--diagnose-trap`.
The script prepares and starts its own service; no separate `install_serve.sh`
launch is needed. Use fresh log-directory names for every trial.

Terminal 1, OSCAR:

```bash
bash scripts/profile_serve.sh --variant candidate --log-dir logs/profile-oscar-new
```

After `READY`, terminal 2 (configure AISBench to use the printed service port
and served model):

```bash
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
# After AISBench completes:
bash scripts/profile_serve.sh --finish logs/profile-oscar-new
```

Wait for terminal 1 to finish request draining, profiler finalization, service
shutdown, device release and analysis. Then repeat sequentially for native:

```bash
# Terminal 1:
bash scripts/profile_serve.sh --native --log-dir logs/profile-native-new
# Terminal 2, after READY:
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
bash scripts/profile_serve.sh --finish logs/profile-native-new
```

Profiling defaults to the external accuracy workload; `--scene accuracy` remains
compatible. APC stays enabled as configured; observed hits are reported.
Both commands accept `--config /path/to/config.json`; model, devices, port, MTP,
token budget and prefix caching follow that config or explicit overrides.
`--variant baseline` is historical OSCAR, **not native vLLM**: use `--native`.
APC means this is not a guaranteed cold-cache/pure-prefill test. Default quick
analysis processes rank 0 without traces; `--report-mode full` processes all
ranks and traces and takes longer. `--decode-steps` defaults to 30.

### Method 2: native vLLM HTTP-controlled profiling (OSCAR and native)

This method also works on `codex/oscar-bf16-attention`. Its existing captures
can be analyzed with the tools on `codex/oscar-perf-profile` without recollection.
Add the following **top-level field** to the selected JSON config, inserting
a comma between adjacent fields as needed:

```json
"profiler_config": {
  "profiler": "torch",
  "torch_profiler_dir": "./vllm_profile_oscar",
  "torch_profiler_with_stack": false
}
```

The JSON field uses an underscore (`profiler_config`), while the vLLM CLI flag
uses a hyphen (`--profiler-config`). Nested keys start with **torch**, not
`touch`. Use separate output directories for each service and trial. Relative
paths use the service working directory; absolute paths avoid ambiguity.

Launch OSCAR:

```bash
bash scripts/install_serve.sh --variant candidate --config configs/target.json
```

The launcher forwards the JSON field; it does **not** accept `--profiler-config`
directly as a shell argument. Inspect the generated argv without starting NPU work:

```bash
python3 -m tools.target_cli --config configs/target.json --print-command
```

For native vLLM, stop OSCAR and make a separate copy of the same config with
`torch_profiler_dir` set to `./vllm_profile_native`. In the already prepared
environment, start native computation with:

```bash
python3 -m tools.target_cli --native --config /path/to/native-profile.json
```

This command does not install dependencies or compile OSCAR. If using your own
direct `vllm serve` command instead, retain the same model/serving arguments
and append this flag:

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile_native","torch_profiler_with_stack":false}'
```

For **each** service, wait for readiness, then in another terminal:

```bash
# Replace 9090 with the actual port printed by the service.
PROFILE_URL=http://127.0.0.1:9090
curl --fail-with-body -X POST "$PROFILE_URL/start_profile"
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
curl --fail-with-body -X POST "$PROFILE_URL/stop_profile"
```

Wait for stop/export to complete. Endpoints are **POST `/start_profile` and
`/stop_profile`, without `/v1`**. Do not use `profile_serve.sh --finish` for this
method. Long recording intervals generate large captures and slow exports.
Profiling itself adds overhead; these timings are not unprofiled benchmarks.

### Explicit normal and detailed kernel passes

`profile_kernel_breakdown.sh` is an additional diagnostic entry point. Each
command starts one service and owns its native vLLM profiler. It reuses
`configs/target.json` through a generated copy, including MTP, local prefix
caching, devices, port and token budget. It does not change `install_serve.sh`
or the original configuration. Do not combine it with another timing controller
or send separate `/start_profile` requests to its service.

The candidate also enables C4 resident K/V and C4/C16 lazy accumulator
initialization. Their independent switches, preservation checks, and validation
limits are described in [the implementation note](docs/attention_pipeline_breakdown_20261113.md).
Real-NPU correctness and speed remain to be measured; compilation is not a
performance result.

Run independent passes with the same benchmark inputs and concurrency:

Run the commands from the repository root on `codex/oscar-perf-profile` after
`git pull --ff-only`. Stop any service using the configured devices/port first.
Point AISBench at the host, port and served model in `configs/target.json`.
**`--run-id bs4` is only a directory label; it does not set batch size.** Set
concurrency in your AISBench configuration (4 for the BS4 comparison, 8 for
BS8), and keep the dataset, output length and sampling settings identical
between passes. Use `--run-id bs8` for the separate BS8 captures.

```bash
# Terminal 1: ordinary profiler capture, without internal kernel counters.
bash scripts/profile_kernel_breakdown.sh --mode normal --run-id bs4 --config configs/target.json
# Terminal 2, after READY: run the benchmark, then finish this exact pass.
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
bash scripts/profile_kernel_breakdown.sh --mode normal --run-id bs4 --finish

# After the first service exits, terminal 1: bounded internal kernel counters.
bash scripts/profile_kernel_breakdown.sh --mode detailed --run-id bs4 --config configs/target.json
# Terminal 2, after READY: repeat the same benchmark, then finish.
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
bash scripts/profile_kernel_breakdown.sh --mode detailed --run-id bs4 --finish

# Native baseline: same configuration, OSCAR disabled.
bash scripts/profile_kernel_breakdown.sh --native --mode normal --run-id bs4 --config configs/target.json
# After benchmarking:
bash scripts/profile_kernel_breakdown.sh --native --mode normal --run-id bs4 --finish
```

The default output directories are
`logs/kernel-breakdown-bs4-oscar-normal`,
`logs/kernel-breakdown-bs4-oscar-detailed`, and
`logs/kernel-breakdown-bs4-native-normal`. Use a fresh run ID for subsequent runs;
existing captures are never overwritten. `--log-dir PATH` selects a custom
directory, and `--finish PATH` finishes that directory. `--plan` prints the
derived profiler configuration without installation or device access.

Wait for `[oscar-breakdown] READY` before starting AISBench. Once AISBench
finishes, run the matching `--finish` command in terminal 2 and let terminal 1
exit normally: it drains requests, stops profiling, flushes counters and cleans
up the service. Then start the next pass. Do not terminate terminal 1 to finish
a successful capture. Normal and detailed are separate runs; detailed mode
does not replay the normal run's saved inputs. No memcache connector is needed,
and prefix caching follows the target configuration.

Detailed mode builds an independent diagnostic library and preallocates bounded
counter storage (`--samples 1..8`, default 8; `--max-mib 1..64`, default 64).
Counters describe sampled actor invocations, not every graph replay. The stop
RPC flushes idle workers before service cleanup; missing or failed rank
acknowledgements fail the pass. Native closed operators have no OSCAR internal
phase counters: their placement, durations and available PMU remain observable.
Instrumentation changes pipeline overlap. Per-actor ticks/phase shares are
diagnostic work measurements, not production latency. Instrumentation overhead
is explicitly unavailable unless matched normal/detailed call timing exists.

```bash
# Reuse raw data; no benchmark rerun is needed for export or reporting.
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --analyze --engine-audit --skip-trace
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --analyze --engine-audit --skip-trace
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --rank 0 --skip-trace
# Optional exact sidecar call/actor and operator-name filters:
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --kernel cluster4 --actor AIC --skip-trace
# Attach a separately collected detailed pass explicitly to an ordinary report:
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --section breakdown --breakdown-dir logs/kernel-breakdown-bs4-oscar-detailed --skip-trace
# --call-id selects the printed site identity; --engine filters measured engines.
python3 -m tools.profile_report ./vllm_profile_oscar --engine-audit --engine AI_CPU --skip-trace
```

To compare the ordinary OSCAR and native captures, export the native capture
once, then analyze the existing files:

```bash
python3 -m tools.profile_report logs/kernel-breakdown-bs4-native-normal --analyze --rank 0 --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --compare-baseline logs/kernel-breakdown-bs4-native-normal --rank 0 --skip-trace --top 10
```

For text-only sharing, save and paste these reports; no raw-file transfer is
required. The first command summarizes actual engine placement, and the next
two show sampled internal phases for C4 and C16 across their recorded actors:

```bash
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-normal --engine-audit --rank 0 --skip-trace --top 10 | tee bs4-engines.txt
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --kernel cluster4 --rank 0 --skip-trace --top 4 | tee bs4-c4-phases.txt
python3 -m tools.profile_report logs/kernel-breakdown-bs4-oscar-detailed --section breakdown --kernel cluster16 --rank 0 --skip-trace --top 4 | tee bs4-c16-phases.txt
```

`PHASE_PER_ACTOR` reports phase ticks and, when the clock contract is available,
microseconds per sampled actor invocation. `ACTOR` reports phase work shares;
neither is an end-to-end latency sum. Use `--actor AIC`, `--actor AIV0` or
`--actor AIV1` to narrow the report, and `--call-id node-N` with a printed node
ID to inspect a specific site. Missing internal samples cannot be reconstructed
from an older ordinary capture; engine auditing can still reuse its exports.
If offline analysis times out, rerun the analysis command against the same
directory with `--analysis-timeout 1800`; do not repeat the benchmark just to
retry export. Once exports exist, omit `--analyze` for faster summaries.

The same `--engine-audit` works on existing `profile_serve.sh` captures and
native `--profiler-config` directories. It reads **Accelerator Core** (or
**Task Type** in an `op_summary` export), not the operator's Type column.
AiCPU fallbacks are listed separately even outside the largest kernels.
`AI_CORE` does not imply pure Cube execution, and `AI_VECTOR_CORE`/`MIX_AIC`
are not automatically errors. Reference placement comparisons require matching
exported shape, dtype, format, role and execution mode; missing evidence stays
unverified. All kernel totals, sampled raw field provenance and duplicate counts
remain in JSON; complete task records remain in the original exports. Exact IDs link internal sidecars to the owned capture; time
proximity never invents a task association. Text is bounded to 200 lines/50 KiB
(comparison output remains within 80 lines/16 KiB).

For an isolated ArgSort dtype/placement check on the target machine:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m tools.probe_argsort_engine --output logs/argsort-probe-unique --device 0
python3 -m tools.profile_report logs/argsort-probe-unique --analyze --engine-audit --skip-trace
```

Choose the visible physical device explicitly for that probe. Its six captures
compare native/candidate Boolean, int32 and int64 sorting, including large
integers; no general integer-to-float cast is applied. The reported engine is
established by the target export, not by the warning text or a kernel name.

### Analyze profiling reports (`tools.profile_report`)

Run these commands from the repository root on `codex/oscar-perf-profile`.
The report analyzer is `python3 -m tools.profile_report` (there is no separate
`analyze_report` module). It accepts captures from either profiling method and
does not start a service or repeat the benchmark.

#### Existing native HTTP-profiler captures

Use the directories configured by `torch_profiler_dir`, or an individual
`rank0_*_ascend_pt` directory. Select the specific trial to avoid combining
unrelated captures nested under a common parent.

```bash
# Fast summaries when kernel_details exports already exist:
python3 -m tools.profile_report /workspace/vllm_profile_native --rank 0 --skip-trace --top 10
python3 -m tools.profile_report /workspace/vllm_profile_oscar --rank 0 --skip-trace --top 10

# If exports are missing, analyze the retained raw data in the CANN/torch_npu environment:
# Finish profiling and stop the serving workload first.
python3 -m tools.profile_report /workspace/vllm_profile_native --analyze --rank 0 --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report /workspace/vllm_profile_oscar --analyze --rank 0 --skip-trace --analysis-timeout 1800

# Compare OSCAR (positional argument) against native vLLM (--compare-baseline):
python3 -m tools.profile_report /workspace/vllm_profile_oscar --compare-baseline /workspace/vllm_profile_native --rank 0 --skip-trace --top 10
# Add --pmu to the comparison command for detailed pipeline counters.
```

`--analysis-timeout` is seconds per raw capture. Existing valid exports are
reused; if analysis times out, keep the raw directories and rerun the analysis
command with a larger timeout. Run `--analyze` separately for each side before
comparison; it cannot be combined with `--compare-baseline`.

Native HTTP captures appear as an unsegmented `native` interval: request counts,
cache hits, MTP statistics and decode/prefill step shapes may be unavailable.
`--window decode` cannot turn such a capture into a verified decode-only window.
Missing exports are unavailable, not zero cost. Task sums and PMU ratios do not
establish end-to-end latency or equal work between captures.

#### Managed captures from `profile_serve.sh`

Raw captures survive analysis failures. Reuse them without another service run:

```bash
# Fast reports from existing exports:
python3 -m tools.profile_report logs/profile-oscar-new --rank 0 --skip-trace --top 5
python3 -m tools.profile_report logs/profile-native-new --rank 0 --skip-trace --top 5
# Recover SDK exports if necessary, after service cleanup:
python3 -m tools.profile_report logs/profile-oscar-new --analyze --rank 0 --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report logs/profile-native-new --analyze --rank 0 --skip-trace --analysis-timeout 1800
# Compare already exported decode windows:
python3 -m tools.profile_report logs/profile-oscar-new --compare-baseline logs/profile-native-new --rank 0 --window decode --skip-trace --top 3
```

Use `--window early` or `--window all` for other comparison windows; early
windows may contain mixed prefill/decode. Window selection does not establish
equal request shapes. `--skip-trace` avoids expensive trace parsing; omit it
to attempt target/draft correlation from available traces. Focus a report with
`--section kernels`, `--section stages` or `--section host`.
Comparisons show compact timing summaries for both sides first. Add `--pmu`
to include detailed pipeline counters in terminal output; full counters remain
in JSON regardless. Missing exports are reported as unavailable, not zero time.

Full evidence is written to `profile-report.json` or `profile-comparison.json`
in the input/candidate directory (its parent when passing managed `profiles`).
Terminal output is bounded. Paste the text between `OSCAR_PROFILE_SUMMARY_BEGIN`
and `OSCAR_PROFILE_SUMMARY_END`, or `OSCAR_PROFILE_COMPARISON_BEGIN` and
`OSCAR_PROFILE_COMPARISON_END`; no file transfer is required.
Missing or ambiguous matches remain unknown. Pipeline counters overlap and are
not wall time; do not sum rank costs into end-to-end latency.
MTP analysis is offline only. `OSCAR_FLIGHT_LOG_DIR` enables optional bounded
host-only crash context.

The candidate enables `experimental_compact_all_later_mtp`: eligible later eager
MTP calls trim padding while retaining original CV split geometry. To compare
the old policy, generate a candidate config, set this field false, and launch
that config using `python3 -m tools.target_cli --config /path/to/effective-target.json`
without `--variant` (which reapplies the preset). The installer itself defaults
to candidate, so omitting its variant argument does not preserve overrides.
This compaction policy does not change CANN kernels or numerical contracts.
Hardware speed and model accuracy for the new compaction policy are unverified.

The candidate also enables `experimental_cluster_finite_fastpath`, selecting
separate C4/C16 kernels that batch eligible finite checks while retaining the
original exceptional-value checks. The original kernels remain available by
setting this flag false in a generated config and launching through `target_cli`
without `--variant`. Disable dependent cluster performance flags as well.
See [BS4/BS8 bottleneck analysis](docs/profile_bottleneck_20261112.md) for the
evidence and validation limits; the speed benefit is not yet measured on NPU.

The combined attention bundle adds resident softmax statistics, cached SDK
tiling, batched query staging/publication, merge-to-BF16 fusion and qualified
current-only BF16-copy elimination. The candidate enables the bundle; each
feature has an independent control. See [combined attention bundle](docs/attention_bundle_20261112.md)
for configuration fields, rollback commands and validation boundaries.

Standalone MTP analyzer accepts baseline vLLM service logs and OSCAR statistics journals.
Run `python3 -m tools.analyze_mtp --help` for supported inputs; no service is started.

```bash
python3 -m tools.analyze_mtp --log /path/to/service.log
python3 -m tools.analyze_mtp --baseline /path/to/native.log --candidate /path/to/oscar.log --output mtp-comparison.json
```
Use either vLLM SpecDecoding log lines or the recorded statistics journal.
Acceptance is accepted/drafted tokens; mean acceptance length includes the
non-draft token. Missing intervals remain missing, not zero acceptance.

### Analyze HTTP-controlled captures

Captures collected with `--profiler-config` and `torch_profiler_dir` can be
read directly, without rerunning the benchmark:

```bash
python3 -m tools.profile_report ./vllm_profile --skip-trace --top 5
# If kernel_details.csv has not been exported, stop/finalize profiling first:
python3 -m tools.profile_report ./vllm_profile --analyze --skip-trace --analysis-timeout 1800
# Export each side separately before comparing HTTP-controlled runs:
python3 -m tools.profile_report ./vllm_profile_oscar --analyze --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report ./vllm_profile_native --analyze --skip-trace --analysis-timeout 1800
python3 -m tools.profile_report ./vllm_profile_oscar --compare-baseline ./vllm_profile_native --rank 0 --skip-trace --top 3
# Compare existing captures (rank must be recorded in profiler_info_<rank>.json):
python3 -m tools.profile_report logs/profile-oscar-new --compare-baseline ./vllm_profile --rank 0 --skip-trace --top 3
```

The parent profiler directory, a single `*_ascend_pt` capture, or its
`ASCEND_PROFILER_OUTPUT` directory are accepted. Analysis requires the target
machine's torch_npu SDK; reading exported CSVs does not. Raw data is preserved,
exports are reused when complete, and analysis has a timeout per capture.
`--compare-baseline` cannot be combined with `--analyze`; export each side first.
Each session/device is reported separately. Rank is never inferred from a PID
or physical device ID; omit `--rank` if rank metadata is absent.

HTTP-controlled captures lack OSCAR workload, cache, MTP, step-shape and host-scope
metadata. They are labeled `native`/`PARTIAL` even for OSCAR computation: this
label identifies the capture format, not the model implementation. This remains
true when `--window decode` is
requested for comparison. Operator counts and timing distributions are usable,
but whole-capture totals are not a matched decode comparison or an end-to-end
speedup. No automatic family deltas are computed for native intervals.

### Troubleshooting

- **404 from start_profile:** use the actual service port and `/start_profile`,
  not `/v1/start_profile`. Check that printed argv includes `--profiler-config`
  and restart the service after editing its config. An ordinary launch without
  profiling does not register that route.
- **Unexpected keyword argument:** use `torch_profiler_dir` and
  `torch_profiler_with_stack`, not `touch_*`; keep `profiler_config` top-level.
- **Rank unknown:** omit `--rank` for a standalone report if rank metadata is
  absent. Rank-filtered comparison requires verified rank metadata.
- **Analysis timeout:** retain raw captures, stop/finalize profiling, and rerun
  analysis with a larger `--analysis-timeout`. Start with `--skip-trace` and a
  single verified rank. Managed recovery requires recorded service cleanup and
  device-memory release; do not modify records to bypass that check.
- **Missing PMU/stage/shape data:** `PARTIAL` means incomplete evidence, not
  zero cost. Analysis cannot reconstruct counters that were never captured.

The standalone MTP commands above analyze vLLM service logs or OSCAR statistics
journals, not profiler kernel CSVs. Preserve each service log for acceptance-rate
comparisons. For cache-reuse inputs, run `python3 -m tools.analyze_cache_reuse --help`
and see [serving statistics](docs/serving_statistics.md).
