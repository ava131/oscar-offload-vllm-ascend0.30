# v0.30 启动入口与验收

[文档目录](README.md) · [启动指南](OSCAR_SERVE_GUIDE.md) · [卸载日志](kv_offload_v030.md#如何判断卸载是否生效)

本文按提交 `372241b` 的实现整理。目标场景是 Ascend 910B4 上的 Qwen3.8-27B，单副本 TP4、MTP3、BF16、前缀缓存和 MemCache 卸载。多副本和其他 TP 组合需要独立验证。

## 启动入口

| 项目 | 安装后直接运行 `vllm serve` | 旧脚本 `scripts/install_serve.sh --variant candidate` |
|---|---|---|
| 参数来源 | vLLM 参数和 `--oscar-config`，插件生成会话配置 | [target.json](../configs/target.json) 经 [target_cli.py](../tools/target_cli.py) 转成参数 |
| OSCAR 开关 | 显式传 `--enable-oscar` | 通过 `OSCAR_ENABLED` 和 `OSCAR_TARGET_CONFIG` 传递 |
| 卸载 | 不传连接器时关闭，开启时用 `OscarAscendStoreConnector` | 配置默认开启，`--no-kv-offload` 只关闭卸载 |
| 设备与端口 | 按环境和命令指定，指南完整示例使用 1144 | 默认 0–3 和 8989，`--rear-cards` 使用 4–7 和 7878 |
| MTP 和图模式 | 分别指定 `--speculative-config` 和 `--compilation-config` | `qwen3_5_mtp` 深度 3，draft eager，主模型 `FULL_DECODE_ONLY` |
| 批次与长度 | 按命令或 vLLM 默认值 | 长度 262,144，最多 128 个序列，批次预算 16,384，显存利用率 0.9 |

**已复现的主机校验问题**。旧脚本的 `serve_argv()` 生成了自定义连接器参数，却没有 `--enable-oscar`。[插件校验](../oscar_ascend/cli_bootstrap.py)从解析后的参数读取开关。将生成的组合交给校验函数会得到 `OscarAscendStoreConnector requires --enable-oscar`。该错误发生在启动参数校验阶段，与运行中的 NPU 异常分开排查。使用[场景 2 的独立完整命令](OSCAR_SERVE_GUIDE.md#oscar-offload)可以避免混用两套入口。

**对照组**。旧脚本的 `--variant baseline` 选择历史 OSCAR FP32 路径并移除卸载。原生加卸载应使用[场景 1](OSCAR_SERVE_GUIDE.md#native-offload)。若要单独测量 OSCAR 卸载的影响，比较场景 2 和[场景 3](OSCAR_SERVE_GUIDE.md#oscar-local)，其余参数和输入保持一致。

## 崩溃排查进度

| 代码范围 | 已知变化 | 仍需确认 |
|---|---|---|
| `719a32c`、`b81136a` | 修正物理页清零范围，保护快照读取期间的计数器 | 原始报错时是否实际走到该路径，见[早期审计](issue1_compatibility_audit.md) |
| `58bd222` | 增加 Mamba/MTP 跨流同步，处理未调度请求的游标和 MTP 页清零 | 连续抢占、页复用和异步回载的状态一致性 |
| `7b62624` | swap 恢复保留当前步 padded speculative decode 的草稿长度 | 多次恢复后实际接受长度与各层写入位置是否一致 |

**未对齐的部分 prefill 恢复仍有风险**。[切分逻辑](../oscar_ascend/integration/prefix_checkpoint.py)在已计算位置未对齐 GDN 块时交回原生切分器。上游 Ascend 的 KV consumer 在已有前缀时可能跳过对齐。主机检查中，32,768 token 的 prompt 在 25,278 处续算，预算为 3,339，曾出现登记位置为 25,344、状态标记仍为 25,278 的情况。将首段限制为 66 token 后两者一致。这是用于后续回归的边界用例，尚未在出错请求上确认。

历史日志中的异步报错栈不足以确定首个失败的算子或状态。要归因到某一次 Trap，需要同一次运行的请求位置、页映射、MTP 接受长度和首个异常状态。上述主机用例不能证明旧故障的根因，也不能证明当前版本已消除故障。

## 如何验收

| 项目 | 需记录的证据 |
|---|---|
| 启动与执行 | 记录提交、有效命令、设备、模型和旋转产物。检查全 TP 拓扑、算子加载、实际完成、主模型图捕获与回放、MTP 执行及显存峰值。 |
| 抢占恢复 | 同一请求出现保存和 `kind=swap`，各 TP 分片的版本一致。与无抢占的确定性生成对照 token ID，覆盖连续抢占和物理页重用。 |
| 外部前缀 | 使用重复 token 前缀，排除本地命中后保留外部索引，确认各 rank 出现 `kind=prefix` 并核对输出。 |
| 长时间稳定性 | 记录请求总数、成功与失败数、运行时长、抢占次数及内存变化。覆盖混合 prefill、decode、MTP 拒绝和恢复。 |
| 精度 | 移植协议要求开前缀缓存，127 条样本两侧各跑 10 轮，取 top-3 均值。accuracy、easy、hard、short 四项差距均须小于 1 个百分点。 |
| 性能 | 移植协议使用 32K 和 64K 输入，各 300 请求，每个生成 512 token。注明对照为 perf 分支还是同参原生服务，并区分有无卸载。 |

[原始验收配置](../configs/acceptance.json)另有逐项要求。输入长度为 16,384、32,768、50,000、100,000、262,144，并发为 1、4、16、128，query 长度为 1–4。每个用例预热 2 次、测量 5 次取中位数，延迟比不得超过 1，吞吐比不得低于 1。`model_quality` 中 logits、任务指标和 MTP 接受率的容差仍为 `null`，需要在测量前定义，不能按零或通过处理。

[历史移植数据](v030_port.md)、[233 请求实验](qwen27b_910b4_attention_32k.md)和[长上下文单请求实验](sglang_oscar_vs_ascend_v030.md)分别对应各自的版本与负载。本文没有新增 910B4 真机结果，当前提交的完整卸载验收仍待补齐。
