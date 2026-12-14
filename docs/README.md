# OSCAR 文档目录

[返回项目首页](../README.md) · 适用版本为 vLLM 0.30.0 和 vLLM-Ascend 0.30.0。首次部署从下表开始。查旧实验时请同时核对分支、提交和负载。

## 安装与排查

| 要做的事 | 从这里开始 |
|---|---|
| 安装插件、选择设备、准备旋转矩阵 | [启动指南](OSCAR_SERVE_GUIDE.md) |
| 对照三种启动方式 | [原生卸载](OSCAR_SERVE_GUIDE.md#native-offload) · [OSCAR 卸载](OSCAR_SERVE_GUIDE.md#oscar-offload) · [仅 OSCAR](OSCAR_SERVE_GUIDE.md#oscar-local) |
| 配置 MemCache、判断外部命中和抢占恢复 | [缓存卸载](kv_offload_v030.md) |
| 理解旧脚本参数、核对已知问题与测试范围 | [v0.30 启动入口与验收](release_v030.md) |
| 更换模型、SoC 或并行度 | [能力边界](OSCAR_HARDCODED_INVENTORY.md) · [上游版本与参考源码](reference_manifest.md) |

## 实现与评测

| 主题 | 资料 |
|---|---|
| 物理页、精确窗口与前缀 | [移植与布局](v030_port.md) · [v0.23 与 v0.30 算例](qwen27b_v023_v030_aisbench_qa.md) |
| 吞吐与算子路径 | [910B4 的 233 请求实验](qwen27b_910b4_attention_32k.md) · [SGLang 实现对照与长上下文分析](sglang_oscar_vs_ascend_v030.md) |
| 数据准备与统计 | [命令汇总](dataset_tools.md) · [LongBench v2 指标](longbench_length_stats.md) · [对话数据统计](conversation_statistics.md) |
| 性能分析 | [历史采集命令](profiling_workflows.md) · [服务统计](serving_statistics.md) · [性能协议](../benchmarks/README.md) |

## 历史档案

以下记录保留当时的配置、判断与命令。旧文中“当前”“默认”“已通过”均以该文的实验阶段为准。

- [早期全局设计](design.md)、[参考数值语义](semantics.md)、[原生接入](native_integration.md)和[运行时](runtime_implementation.md)记录原型的设计约束。当前 candidate 的数据布局见[物理页与精确窗口](v030_port.md#物理页与精确窗口)。
- [fe0 与 K4 部署记录](legacy_deployment.md)、[历史检查清单](checklist.md)和[优化记录](optimization_ledger.md)用于追溯实验。
- [Issue #1 兼容性分析](issue1_compatibility_audit.md)记录早期修复。[完整档案](../issue1_full_record.md)和[工程启动说明](../oscar_ascend_agent_start.md)保留原始上下文。
