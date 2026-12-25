# OSCAR for vLLM-Ascend (v0.30.0)

`oscar_ascend` 是面向昇腾 NPU（Ascend 910B 系列）与 `vLLM / vLLM-Ascend v0.30.0` 的 **OSCAR INT2 KV Cache 压缩 + MemCache 分层卸载（DDR / SSD）** 插件，无需修改上游 `vllm` 或 `vllm-ascend` 源码即可通过标准 `vllm serve` 命令按需启用或关闭。

**性能开发分支 `mixed-length-oscar-perf`** 引入了新的 AscendC 算子，需要重新编译安装。纯短批沿用原生 FIA。主模型混合解码图在支持的配置下使用同一个算子读取原生 BF16 和 OSCAR INT2 页，数值与速度待真机验证。

本分支的 `vllm serve --enable-oscar` 默认启用[按输入长度混合服务](docs/MIXED_LENGTH.md)。首次输入少于 16384 tokens 时走原生 BF16，达到 16384 tokens 起走 OSCAR INT2。两种请求共享物理 KV 池。使用 `--oscar-config '{"mixed_length_threshold":null}'` 让所有请求走 OSCAR，或传 `{"mixed_length_threshold":32768}` 恢复原来的 32K 门限。不加 `--enable-oscar` 时保持原生服务。真机性能与精度尚待验收。

在 [服务日志](docs/MIXED_LENGTH.md#服务日志) 中搜索 `MIXED_ROUTES` 查看原生 BF16 和 OSCAR INT2 的累计请求数，搜索 `MIXED_LATENCY` 查看分路延迟。本分支移除了逐请求 KV 采样，仍保留设备端状态校验。

---

## 核心特性

- **标准 `vllm serve` 插件化集成**：通过 `--enable-oscar` / `--no-enable-oscar` 开关启用或关闭（默认关闭），通过 `--oscar-config '{...}'` 灵活配置旋转矩阵路径、校准参数等。
- **高压缩比 + 精确窗口保精度**：Full Attention 层采用旋转域 INT2 量化存储（`packed`）+ 端点精确 BF16 窗口（`sink` + `recent`），完整兼容混合 GDN（Linear Attention）、MTP 投机解码与 `FULL_DECODE_ONLY` ACLGraph。
- **多卡拓扑支持**：支持可变 Tensor Parallel（TP4 / TP8 等）与单机多副本 Data Parallel（如 8 卡 `TP4 × DP2`）。
- **高性能分层卸载（`OscarAscendStoreConnector`, `packed_v2`）**：
  - 17 层 FULL 按逻辑页打包大 Key、48 层 GDN 按 16 层分块打包，消除小 Key 碎片与 SSD 小文件压力；
  - 共享前缀仅在 `terminal` 与显式 `shared_prefix_boundary` 发布，仅卸载端点精确窗口（首页 `sink` + 尾页 `recent`），并基于 `page_hashes` 内容寻址去重 + 并发 `-3006` 容忍；
  - 私有抢占 Swap 保留全页完整窗口与严格同步清理，兼顾正确性与高并发容量。

---

## 快速安装

在已安装 `torch`、`torch_npu`、CANN、`vllm`、`vllm-ascend v0.30.0`（以及开启卸载时所需的 `memcache` / `pyzmq`）的昇腾环境中：

```bash
git clone --branch mixed-length-oscar-perf --single-branch --depth 1 https://github.com/ava131/oscar-offload-vllm-ascend0.30.git
cd oscar-offload-vllm-ascend0.30

# 编译 AscendC 算子并安装插件（原生算子有变更时，即使使用 -e 也要重新安装）
pip install --no-build-isolation --no-deps -e .
```

> 离线环境请确保已预装 `cmake>=3.26`、`ninja`、`pybind11>=3`、`threadpoolctl>=3`，并设置 `OSCAR_NO_AUTO_INSTALL_BUILD_DEPS=1`。

---

## 快速启动示例

### 1. 开启 OSCAR（不开启外部卸载）

```bash
vllm serve /path/to/Qwen3.8-27B \
  --enable-oscar \
  --served-model-name qwen3.8 \
  --dtype bfloat16 \
  --host 0.0.0.0 --port 1144 \
  --tensor-parallel-size 4 \
  --data-parallel-size 1 \
  --max-model-len 262144 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --mamba-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype bfloat16 \
  --enable-prefix-caching \
  --async-scheduling \
  --trust-remote-code
```

### 2. 开启 OSCAR + MemCache 分层卸载（DDR / SSD）

在上述命令基础上追加 `--kv-transfer-config`（搭配 `OscarAscendStoreConnector`）：

```bash
  --kv-transfer-config '{"kv_connector":"OscarAscendStoreConnector","kv_connector_module_path":"oscar_ascend.offload.connector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backend":"memcache","load_async":true,"max_batch_objects":256,"timeout_seconds":60}}'
```

> 关闭 OSCAR（`--no-enable-oscar` 或省略 `--enable-oscar`）且开启原生卸载时，将 `kv_connector` 切回原生 `AscendStoreConnector` 即可。

---

## 文档导航

| 文档 | 内容说明 |
|---|---|
| [docs/OSCAR_SERVE_GUIDE.md](docs/OSCAR_SERVE_GUIDE.md) | 完整启动方式说明、`--enable-oscar` / `--oscar-config` 参数详解、旋转矩阵预生成与复用、DP/TP 配置示例 |
| [docs/OSCAR_OFFLOAD_STORAGE_OPT_GUIDE.md](docs/OSCAR_OFFLOAD_STORAGE_OPT_GUIDE.md) | `packed_v2` 卸载存储优化说明、64K/32K 容量预期与新增验证日志（`PREFIX_SAVE` / `PREFIX_LOAD` / `PC_SUMMARY`）一键验收指南 |
| [docs/OSCAR_HARDCODED_INVENTORY.md](docs/OSCAR_HARDCODED_INVENTORY.md) | 当前实现中的架构假设与硬编码参数清单（便于后续泛化扩展） |

---

## 仓库目录结构

```text
oscar_ascend/   # OSCAR 插件核心代码（CLI/插件入口、运行时、注意力集成、MemCache 卸载）
csrc/           # AscendC 算子源码与 PyTorch 绑定
configs/        # 目标部署与验收配置模板
scripts/        # 启动与部署辅助脚本
tools/          # 算子编译、旋转矩阵预校准与部署工具
tests/          # 单元测试与协议校验套件
docs/           # 使用、验收与硬编码清单文档
```
