# OSCAR Ascend 外部适配工程

本仓库为 vLLM 和 vLLM-Ascend **0.30.0** 提供 OSCAR 插件。FULL attention 使用 INT2 KV 缓存、BF16 精确窗口和 Ascend C 算子，GDN 继续使用原生算子。可选的 MemCache 卸载支持抢占恢复和外部前缀复用。

[文档目录](docs/README.md) · [安装与完整命令](docs/OSCAR_SERVE_GUIDE.md) · [卸载排查](docs/kv_offload_v030.md) · [已知问题与验收](docs/release_v030.md)

## 在 910B4 上启动 Qwen3.8-27B

在已有 CANN、Torch、torch_npu、vLLM 和 vLLM-Ascend 的环境中，从仓库根目录安装插件。安装会编译算子。若已设置 `VLLM_PLUGINS` 白名单，请保留 `ascend,ascend_model,oscar_ascend`。

```bash
python -m pip install --no-build-isolation .
```

下面用物理卡 0–3 启动一个 TP4 副本，启用 MTP3 和本地前缀缓存。首次启动可能需要校准旋转矩阵。请按实际环境修改模型路径。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar --served-model-name qwen3.8 --port 8989 \
  -dp 1 -tp 4 --dtype bfloat16 --enable-prefix-caching \
  --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 \
  --max-model-len 262144 --max-num-seqs 128 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}'
```

**启用卸载**时，先准备 [MemCache 环境](docs/kv_offload_v030.md)，再把下面的参数追加到同一条命令。插件安装不包含厂商 SDK。

```text
--kv-transfer-config '{"kv_connector":"OscarAscendStoreConnector","kv_role":"kv_both"}'
```

上面是精简示例。`--enable-oscar` 不会自动套用 [configs/target.json](configs/target.json)。要比较原生卸载、OSCAR 卸载和仅 OSCAR，请用[启动指南](docs/OSCAR_SERVE_GUIDE.md)第四节的完整参数，统一设备、端口和负载。

> 旧脚本 `scripts/install_serve.sh --variant candidate` 默认请求卸载，但生成的命令缺少插件校验所需的 `--enable-oscar`。该组合在主机校验中被拒绝。详见[入口差异](docs/release_v030.md#启动入口)。

## 安装插件并用 vLLM 启动单机多副本

下面使用 8 张卡启动两个稠密模型副本。每个副本使用 TP4 和 MTP3。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar -dp 2 -tp 4 \
  --dtype bfloat16 --enable-prefix-caching \
  --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}'
```

| 数据并行 `-dp` | 每副本 `-tp 1` | `-tp 2` | `-tp 4` | `-tp 8` |
|---|---:|---:|---:|---:|
| 1 | 1 卡 | 2 卡 | 4 卡 | 8 卡 |
| 2 | 2 卡 | 4 卡 | 8 卡 | 16 卡 |
| 4 | 4 卡 | 8 卡 | 16 卡 | 32 卡 |
| 8 | 8 卡 | 16 卡 | 32 卡 | 64 卡 |

表中列出单机最低卡数 `DP × TP`。用户分别设置 `--data-parallel-size` 和 `--tensor-parallel-size`，也可使用上面的短参数。可见卡数可以超过所需卡数。模型仍需满足 TP 分片和显存要求。遇到 OOM 时，用户可调大 TP 并相应调整 DP 或可见卡数。插件不会自动改写并行度。

- **分卡**。示例中 DP0 使用 0–3 卡，DP1 使用 4–7 卡。单独传入 `--device-ids 4,5,6,7` 时，编号指物理卡。若同时设置了 `ASCEND_RT_VISIBLE_DEVICES`，`--device-ids` 的数字按可见列表的下标解释。例如可见列表为 `4,5,6,7` 时，`--device-ids 2,3` 选择 6、7 卡。
- **核对启动结果**。检查 `[oscar] ENABLED` 的 `dp`、`tp` 和设备列表。每个 worker 输出一条 `WORKER_TOPOLOGY`。上例应有 8 个不同的 `(dp_index, tp_rank)` 组合，每个副本内的 TP 编号均为 0–3。开启卸载时，核对每个副本对应的 `KV_OFFLOAD_READY`。worker 日志中的 `device` 是进程看到的设备编号。

独立服务探针和 `ATTENTION_RUN` 整轮采样按 DP1 使用。表中卡数只表示拓扑要求，具体模型和负载还要验证显存、精度和性能。

## 物理页与精确窗口

在上述 TP4、D256、BF16 GDN、MTP3 配置下，每个 rank 有一个 KV 头。每条 INT2 记录含 FP32 量化参数，共 144 B。`align` 模式下 GDN 每 768 token 保存状态，一个 FULL 物理页覆盖 2,304 token。精确窗口包含 64 个 sink、256 个 recent 和 3 个推测位置。不同拓扑需按实际形状重新计算。

[页布局与字节预算](docs/v030_port.md#物理页与精确窗口) · [算子与布局限制](docs/OSCAR_HARDCODED_INVENTORY.md)

## 验证范围

本仓库有历史移植测试和真机数据。当前版本的 MTP、抢占恢复、外部命中和长时间稳定性需要分别验证。`External prefix cache hit rate` 单独一项无法判断抢占恢复是否工作。

[验收条件与缺口](docs/release_v030.md) · [移植对照与历史实测](docs/v030_port.md) · [如何读卸载日志](docs/kv_offload_v030.md#如何判断卸载是否生效)
