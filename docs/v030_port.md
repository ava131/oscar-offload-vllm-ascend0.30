# v0.30.0 移植对照与历史实测

[文档目录](README.md) · [项目首页](../README.md)

> 本文保留原 README 的移植记录。表中启动配置来自当时的脚本。5,000 token 算例对应无卸载的本地前缀查找，开启 `kv_both` 后边界可能改变。详见[卸载说明](kv_offload_v030.md)。

## vllm-v0.30-release 与 perf 分支的差异

[官方 SGLang OSCAR 与本仓的 attention 实现对照](sglang_oscar_vs_ascend_v030.md)涵盖 INT2 布局、编解码和 BS=1、128K 的优化分析。[零历史与前缀命中时的 prefill / decode 全流程](sglang_oscar_vs_ascend_v030.md#prefill-decode-flow) · [C4、C16、C1、q4、q1 及其他成组操作逐项对照](sglang_oscar_vs_ascend_v030.md#grouped-ops)

移植时的候选以方案 C 之前的 `checkpoint-v0.30@a8b6485` 为基础，默认启用可移植表第 2、3、4 项。910B4 的 233 条 GSM8K 实测中，采样 FULL 层的 Q/K/V 已连续，写核跳过 3,536 条负槽记录，连续段合并减少了 86.98% 的压缩历史写 DMA 指令。[逐项实测与整轮耗时](qwen27b_910b4_attention_32k.md#attention-port-233-results) · [开关和 AISBench 命令](qwen27b_910b4_attention_32k.md#attention-port-run) · [DeepSeek 日志分析提示词](qwen27b_910b4_attention_32k.md#attention-port-prompt)

在移植前的 233 条 GSM8K 请求上，910B4 的 PD 合部服务从 v0.23 升到 v0.30 后，原生整轮输出吞吐提高 33.54%，OSCAR 提高 11.26%。[从前缀命中到 FULL attention 的完整讲解](qwen27b_910b4_attention_32k.md) · [批尾补齐、负 slot 与 K/V 量化](qwen27b_910b4_attention_32k.md#current-suffix-slots)

完整重放 5,000 token、按整页命中时，v0.30 单机无卸载路径可复用前 4,608 个已验证的 token。v0.23 的 MTP 路径会回退最后一个匹配块。按各自页大小计算，升级后原生可多复用 768 token，OSCAR 可多复用 2,304 token。[5,000-token 算例推导](qwen27b_v023_v030_aisbench_qa.md#prefix-replay-5000)

移植时的 910B4 candidate 对满足条件的零历史后缀调用 FIA V1。q1/q4、C4、C16 自定义注意力核内部使用 Ascend C `SoftmaxFlashV2`。[算子 V1/V2 对照](qwen27b_v023_v030_aisbench_qa.md#operator-interfaces)

v0.30.0 移植分支从 `codex/oscar-perf-profile@79c5461e` 移植，目标为 **Ascend 910B4，TP4**。vLLM 和 vLLM-Ascend 均固定到 **v0.30.0 正式标签**，提交分别为 `ced6857afa0e`、`c09d3e20b9c4`。Ascend 的 910B Dockerfile 也指定 vLLM v0.30.0。上游镜像使用 Python 3.12、CANN 9.2.1，Ascend 依赖清单指定 Torch 2.10.0、torch-npu 2.10.0.post7、triton-ascend 3.6.0.post2。项目编译目标取 `configs/target.json` 中的 **`ascend910b4`**。两个只读源码子模块可用 `git submodule update --init --depth 1` 取到 `references/`。部署使用当前 Python 环境中已安装的发行版。[完整提交及参考目录](reference_manifest.md)

| 环节 | perf 分支 | v0.30.0 分支 |
|---|---|---|
| 启动与调度 | 原生 V1 runner、TP4、16,384 token 预算、PC 默认开启、target `FULL_DECODE_ONLY`、MTP3 draft eager | 固定 candidate 命令及阶段顺序相同。显式插件列表同时加载发行版的 `ascend_model` 模型注册。默认卡 0–3、端口 8989；`--rear-cards` 使用 4–7、7878。|
| KV 分配 | `shared_by` 将多个层名绑定到同一缓冲 | 按发行版描述符的 `layers/offset/layer_stride/block_stride` 创建单个 backing 上的层视图；相同区间复用同一视图。原生 reshape 接收每组的 kernel block size，GDN 保留连续 conv/SSM 视图。|
| 页预算与位置 | Ascend 的 Qwen 混合页补齐规则为 OSCAR 的 BF16 精确窗口提供空间 | 在 release 的混合页对齐入口按实际模型 shape/dtype 恢复该预算，向规划器发布 INT2 的真实字节数。原生 block table 仍将 FULL 物理页展开为 128-token 块。仅在原生要求 copy-on-write 时，一并复制精确窗口和位置标签。|
| 前缀缓存 | 联合 FULL/GDN 边界保留最后可读 prompt checkpoint，立即释放路径归还额外页引用 | 无卸载时按 Ascend standalone 的 EAGLE 查找规则决定可读边界。在 scheduler 构造时绑定 Ascend 最终安装的方法，每个 chunk 交由原生 splitter 最终裁剪。延迟释放时将引用放进同一原生 fence 队列。精确窗口要求命中物理页边界。|
| GDN、MTP 与采样 | 外部插件修正短 prefill 误判、later-draft 拒绝长度及旧采样器的边界读取 | 发行版处理真实 prefill 与 decode 图分类、拒绝长度更新及采样边界。插件保留逻辑槽位还原、明确 discard 行的遮罩、固定图缓冲，按 release proposer 的参数传递元数据，避免重复扣减拒绝 token。|
| MTP 紧凑执行 | 只对满足条件的 eager later draft 去除 padding 行，保留真实请求及原有 CV 分段 | 读取 v0.30 的 AscendConfig、TP 通信配置及实际投影层，沿用相同的行选择与张量切片；保留首步、图捕获和 dummy 路径。|
| Ascend C 与数值 | q1/q4 decode，C4 resident、C16 pipeline，cluster mask 15。INT2 读写、BF16 QK/PV、FP32 softmax/LSE、合并后一次逆旋转。 | 候选使用原读核和合并路径。写端新增 `store_aligned_int2_runs_out`，支持负槽提前跳过和同页连续写入。每条压缩记录仍占 144 B，校准使用 per-head center recipe 3、K=.96/V=.92 与 FP32 metadata。 |
| 编译复用 | 依赖源码、工具链和运行时版本生成缓存签名 | 主机构建签名增加模块化 CANN 版本文件与编译器 include 环境；图缓存另计 Transformers 和 Ascend Triton 版本。|

## 物理页与精确窗口

perf 与 v0.30.0 的对照配置均为 **D256、每个 rank 一个 KV head、BF16 GDN、MTP3**。conv 形状为 `(6,2560)`，SSM 形状为 `(12,128,128)`。部署时按模型实际加载的状态形状计算页预算。

| 每层的物理量 | perf | v0.30.0 candidate |
|---|---:|---:|
| 单页字节预算 | 817,152 | 817,152 |
| conv / SSM / padding（字节） | 30,720 / 393,216 / 393,216 | 30,720 / 393,216 / 393,216 |
| FULL INT2，每 token/head | 144 B | 144 B |
| align 模式，GDN checkpoint / FULL 物理页 | 768 / 2,304 token | 768 / 2,304 token |
| none 模式，FULL 物理页 | 2,688 token | 2,688 token |
| 精确 K、V 和 int64 位置标签 | 323 行，共 333,336 B | 323 行，共 333,336 B |

每层按 conv、SSM、padding 的顺序划分存储区域。每个区域连续存放池内全部 `N` 个物理页的对应部分。层视图在底层缓冲区中的起始偏移可以非零。

```text
层区域起点                  + N × conv_bytes           + N × ssm_bytes
│ N 个 conv 段              │ N 个 SSM 段               │ N 个 padding 段             │
│ GDN conv                  │ GDN SSM 或 FULL INT2      │ FULL 的 BF16 K、V 和位置标签 │
```

原生池分配互斥的活跃物理页 ID。align 模式下每个 FULL 物理页映射到 18 个 128-token 块，none 模式下映射到 21 个。单页精确窗口包含 64 个 sink 位置和 259 个 ring 位置（256 recent + 3 个推测位置）。窗口随物理页共享、复制和回收。

## 移植阶段的验证范围

- 主机测试使用 conda 环境 `llm_deploy`，其中预装 vLLM 0.28.0、Torch 2.14.0。缓存、调度、MTP、构建复用及候选路由专项回归通过 166 项；BF16 参考计算、旋转、反量化和分派回归通过 140 项。移植测试直接执行上述两个 v0.30.0 标签的规划器、状态 reshape、block table、调度器、GDN 和 proposer 相关函数。从已初始化子模块的工作区运行核心移植测试可用 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/test_release_cache_bridge.py tests/test_release_prefix_checkpoint.py tests/test_v030_runtime_hooks.py tests/test_compact_later_mtp.py::test_release_candidate_compacts_v030_predictor_through_native_decorator`。
- 独立 conda 环境使用 Python 3.12、Torch 2.10.0+cpu 和 torch-npu 2.10.0.post7。v0.30.0 专项测试通过 63 项；实际参数解析器接受完整 candidate 命令，实际 KV spec 注册表接受 OSCAR FULL spec。已用本机 CANN **9.3.0** 和 GCC 13 针对 `ascend910b4` 编译、链接生产 AIC/AIV 核库及 Python 扩展，核对构建清单的 68 项能力并验证二次构建复用。仅有驱动桩的主机在核库加载时中止，算子装载及调用仍待 910B4 验证。上游镜像使用 CANN 9.2.1。
- `llm_deploy` 全量 pytest 结果为 3,163 项通过、158 项失败、141 项跳过、8 项 setup 错误。逐项对比 `79c5461e` 在同一环境下的全量结果，158 个失败用例和 8 个 setup 错误在 perf 基线中也出现。部分历史用例断言 PC 默认关闭，与 perf 的目标配置冲突；8 个 setup 错误均缺少历史日志 `reports/target_64k_120_20261009.txt`。
- 该次移植验证尚缺 910B4 正式服务、图回放、端到端精度及速度记录。质量验收使用开启 PC 的 127 条样本，两侧各跑 10 轮、取 top-3 均值，accuracy/easy/hard/short 四项差距均须小于 1 个百分点。速度验收分别使用 32K 和 64K 输入，各 300 个请求，每个生成 512 token。移植对照为 perf 分支，历史性能目标的对照为同参 native。用户此前确认的速度记录对应 `614c739`。
