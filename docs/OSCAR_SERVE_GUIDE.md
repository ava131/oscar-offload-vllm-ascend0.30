# OSCAR vLLM Serve 插件安装与启动说明

本文介绍如何在 vLLM 和 vLLM-Ascend 0.30.0 环境中安装 OSCAR 插件，使用原生 `vllm serve` 配置单机数据并行、张量并行、MTP 和可选的 KV 卸载。插件入口独立于仓库的部署脚本。

本地 `mixed-length-oscar-perf` 分支的默认候选配置启用 `mixed_length`。请在当前分支安装，按[混合服务说明](MIXED_LENGTH.md)设置和验收。下文的发布分支用于原始版本。

---

## 一、安装方式（一步完成依赖安装 + 算子编译 + 插件注册）

使用以下命令获取支持单机多副本的发布分支：

```bash
git clone -b oscar-release-vllm-0.30.0 https://github.com/ava131/oscar-offload-vllm-ascend0.30.git
cd oscar-offload-vllm-ascend0.30
```

### 1. 标准安装（推荐用于生产/全新容器）

```bash
pip install --no-build-isolation .
```

### 2. 开发可编辑安装（适合需要频繁改代码/算子源码的场景）

```bash
pip install --no-build-isolation -e .
```

### 安装阶段自动完成的内容

1. **安装 OSCAR 最小依赖**：`cmake>=3.26`、`ninja`、`pybind11>=3`、`threadpoolctl>=3`（如环境尚未安装会自动补装）。
   - **注意**：OSCAR **不会**安装任何 KV Offload 依赖（`memcache-hybrid`、`memfabric-hybrid`、`pyzmq` 均由宿主机/基础镜像自行管理，避免覆盖厂商 SDK）。
2. **现场编译 AscendC 算子**：根据当前机器 CANN 工具链与 `torch_npu` 头文件编译 `_oscar_ascend_ops*.so` 和 `liboscar_ascend_kernels*.so`：
   - 普通 `pip install --no-build-isolation .` 会将编译好的 `.so` 与签名清单一并拷入 `site-packages/oscar_ascend/_ops_artifacts/`，安装完成后即使删除源码目录也可正常运行；
   - 可编辑 `pip install --no-build-isolation -e .` 保留在仓库 `build/ascendc/` 下，并在加载时继续做 `csrc/` 源码防漂移校验。
3. **注册插件与命令行工具**：
   - 自动注册 `vllm.general_plugins` 入口 `oscar_ascend = oscar_ascend.plugin:register`；
   - 自动安装独立离线预生成命令 `oscar-prepare-rotations`。

> **为什么需要 `--no-build-isolation`？**  
> 因为昇腾容器里的 `torch` 与 `torch_npu` 安装在当前 Python 环境中；若不加 `--no-build-isolation`，pip 会新建隔离构建环境，导致编译脚本看不到 `torch_npu` 的 C++ 头文件。

### 离线环境 / 构建期可选环境变量（仅 `pip install` 阶段应急使用）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `OSCAR_SOC_VERSION` / `SOC_VERSION` | 优先按本机 NPU 探测，无卡时回退 `SOC_VERSION` 再回退 `ascend910b4` | 显式覆盖目标 SoC（`OSCAR_SOC_VERSION` 优先级最高，可避开基础镜像里预置的 `SOC_VERSION`） |
| `OSCAR_BUILD_JOBS` | 自动按容器 CPU 配额 | 内存吃紧的构建机可限制 CMake 并行编译核数，例如 `OSCAR_BUILD_JOBS=8` |
| `OSCAR_NO_AUTO_INSTALL_BUILD_DEPS` | 未设置（允许自动补装） | 设为 `1` 时禁止 `setup.py` 自动调用 pip，离线环境请先手动装好 `cmake`/`ninja`/`pybind11`/`threadpoolctl` |
| `OSCAR_SKIP_BUILD_OPS` | 未设置（默认编译） | 仅在无 CANN/NPU 的纯主机单测环境设为 `1` 以跳过算子编译 |

---

## 二、新增 CLI 参数与全部默认值

安装插件后，运行 `vllm serve --help=all`（或 `vllm serve --help=OscarConfig`）即可查看新增的 `OscarConfig` 参数组：

| CLI 参数 | 默认值 | 说明 |
|---|---|---|
| `--enable-oscar` / `--no-enable-oscar` | **`False`（默认关闭）** | 开启/关闭 OSCAR INT2 KV 压缩插件。不传或传 `--no-enable-oscar` 时，原生 `vllm serve` 与原生 `AscendStoreConnector` 完全不受影响。 |
| `--oscar-config` | **`None`（等价 `{}`）** | JSON 字符串或 JSON 文件路径，集中收纳所有 OSCAR 专属参数（旋转矩阵路径、自动校准策略、窗口大小、裁剪系数等）。 |

### `--oscar-config` 完整字段与默认值

不传 `--oscar-config` 或传入 `--oscar-config '{}'` 时，全部使用下表默认值（与线上已验证的 `candidate` 配方完全一致）：

| 字段名 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `variant` | `"candidate" \| "baseline"` | `"candidate"` | 运行档位。`candidate` 启用完整的 BF16 对齐 + official math + striped cache + C4/C16 加速组合；`baseline` 为历史 FP32 路线（不支持 offload）。 |
| `mixed_length` | `bool` | `true` | candidate 按首次输入长度分流。设为 `false` 时全部使用 OSCAR。 |
| `mixed_length_threshold` | 正整数 | `32768` | 混合服务门限，单位为 token。低于门限走原生 BF16，达到或超过门限走 OSCAR INT2。例 `--oscar-config '{"mixed_length_threshold":16384}'`。 |
| `attention_opts` | `string \| null` | `null`（candidate 下默认全开 `2,3,4`） | candidate 注意力优化项，如 `"2,3,4"`、`"2,4"` 或 `"none"`。 |
| `rotation_dir` | `string \| null` | `null` | 旋转矩阵所在目录（与 `rotation_artifact` 互斥）。见下方“旋转矩阵行为规则”。 |
| `rotation_artifact` | `string \| null` | `null` | 旋转矩阵 `.pt` 文件精确路径（如 `/path/to/calibrated.pt`，与 `rotation_dir` 互斥）。 |
| `rotation_k_path` | `string \| null` | `null` | 预生成的 K 旋转矩阵文件路径（`k_rotation_qqt_r_h_pbr.pt`，必须与 `rotation_v_path` 成对提供）。 |
| `rotation_v_path` | `string \| null` | `null` | 预生成的 V 旋转矩阵文件路径（`v_rotation_sst_r_h_pbr.pt`，必须与 `rotation_k_path` 成对提供）。 |
| `rotation_method` | `"qqt_sst" \| "hadamard"` | `"qqt_sst"` | 旋转矩阵方法。`qqt_sst` 为官方数据校准方案（生产默认）；`hadamard` 为数据无关快速矩阵（无需跑模型，精度较低）。 |
| `rotation_variant` | `"perhead_center" \| "shared_v1" \| null` | `null`（`candidate`+`qqt_sst` 自动选 `"perhead_center"`） | 校准变体。`perhead_center` 按全局 KV 头编号选择本地分片或副本的旋转矩阵和均值。 |
| `rotation_calibration_tokens` | `int (>0)` | `30000` | 自动校准时采样的 token 预算。 |
| `rotation_calibration_prompts` | `string \| null` | `null`（内置官方 GPQA 数据集） | 自定义校准集路径（CSV 或 JSONL）。 |
| `rotation_workers` | `"auto" \| int (>0)` | `"auto"` | 校准完成后 CPU FP64 拟合阶段并发进程数。 |
| `auto_prepare_rotations` | `bool` | `true` | 旋转矩阵缺失时是否在首次启动阶段自动拉起独立校准子进程生成并落盘。设为 `false` 时缺失直接报错并打印预生成命令。 |
| `cache_dir` | `string \| null` | `null`（默认 `$XDG_CACHE_HOME/oscar_ascend/rotations` 或 `~/.cache/oscar_ascend/rotations`） | 未指定 `rotation_dir`/`rotation_artifact` 时的默认旋转矩阵缓存根目录。 |
| `sink_tokens` | `int (>=0)` | `64` | 保留全精度（BF16）的 Sink token 数量。 |
| `recent_tokens` | `int (>0)` | `256` | 保留全精度（BF16）的 Recent 滑动窗口 token 数量。 |
| `k_clip_ratio` | `float (0, 1]` | `0.96` | Key 量化裁剪比例。 |
| `v_clip_ratio` | `float (0, 1]` | `0.92` | Value 量化裁剪比例。 |
| `diagnose_guard` | `bool` | `false` | 调试用守卫诊断模式（开启后强制 eager + host sync，性能数据无效，生产请保持 `false`）。 |
| `phase_timeout_seconds` | `int (>0)` | `1800` | 离线校准等阶段超时时间（秒）。 |
| `shutdown_timeout_seconds` | `int (>0)` | `30` | 子进程优雅退出超时时间（秒）。 |

### 旋转矩阵加载与自动生成规则

1. **未指定 `--oscar-config` 或设为 `{}`**：
   - 使用默认缓存目录 `~/.cache/oscar_ascend/rotations/<model_fingerprint>/<recipe_hash>/calibrated.pt`。
   - 缓存已存在 → 直接加载复用（0 校准耗时）；
   - 缓存不存在 → 首次启动 `vllm serve --enable-oscar` 时，在正式推理引擎初始化前自动拉起独立校准子进程（`OSCAR_ENABLED=0`，`spawn` 隔离）采集并生成落盘，子进程退出完全释放显存后再拉起正式服务；后续重启直接命中缓存秒过。
2. **指定了 `rotation_dir` 或 `rotation_artifact`**：
   - 路径下已有匹配当前模型的完整产物（`calibrated.pt` + K/V pair + `.oscar.complete.json`）→ 直接加载复用；
   - 路径下有从其他机器拷贝过来的 K/V 原始文件（`k_rotation_qqt_r_h_pbr.pt` + `v_rotation_sst_r_h_pbr.pt`，即使没有 `.oscar.complete.json` 或来自不同路径的机器）→ 自动在 CPU 上几秒内导入到本地缓存目录（**不跑模型前向，也不改写共享目录**）；
   - 路径为空或文件不存在 → 若 `auto_prepare_rotations=true`（默认），自动触发校准并将结果直接写入你指定的路径，下次启动即可直接复用；若 `auto_prepare_rotations=false`，直接报错提示运行 `oscar-prepare-rotations`。
3. **显式指定了 `rotation_k_path` + `rotation_v_path`**：
   - 直接 CPU 导入该 K/V 对文件（不跑模型前向）并加载。

---

## 三、`--kv-transfer-config` 组合规则速查

| `--enable-oscar` | `--kv-transfer-config` | 结果 |
|---|---|---|
| **关闭（默认 / `--no-enable-oscar`）** | 不传 | 原生 `vllm serve`（无 offload） |
| **关闭（默认 / `--no-enable-oscar`）** | `AscendStoreConnector` | **原生 `vllm serve` + 原生 offload**（完全不受 OSCAR 影响） |
| **关闭（默认 / `--no-enable-oscar`）** | `OscarAscendStoreConnector` | **启动前立即报错拦截**（提示加 `--enable-oscar` 或换回 `AscendStoreConnector`） |
| **开启（`--enable-oscar`）** | 不传 | **OSCAR（无 offload）** |
| **开启（`--enable-oscar`）** | `OscarAscendStoreConnector` | **OSCAR + OSCAR MemCache offload** |
| **开启（`--enable-oscar`）** | `AscendStoreConnector`（或其他非 OSCAR connector） | **启动前立即报错拦截**（提示改为 `OscarAscendStoreConnector` 并打印标准 JSON） |

### `OscarAscendStoreConnector` 默认补齐字段

使用 `--enable-oscar` 搭配 `OscarAscendStoreConnector` 时，下表缺省字段会自动补齐为规范默认值（也可以全部显式写出）：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `kv_connector` | *(必填)* `"OscarAscendStoreConnector"` | OSCAR 字节布局连接器 |
| `kv_connector_module_path` | `"oscar_ascend.offload.connector"` | 缺省时自动补齐 |
| `kv_role` | `"kv_both"` | 命令行显式传入，供 vLLM 解析配置时校验 |
| `kv_load_failure_policy` | `"fail"` | 缺省时自动补齐 |
| `kv_connector_extra_config.enabled` | `true` | 缺省时自动补齐 |
| `kv_connector_extra_config.backend` | `"memcache"` | 仅支持 `memcache` |
| `kv_connector_extra_config.use_layerwise` | `false` | 必须为 `false` |
| `kv_connector_extra_config.load_async` | `true` | 支持布尔值或 `"true"`/`"false"` 字符串 |
| `kv_connector_extra_config.max_batch_objects` | `256` | 范围 `[1, 4096]` |
| `kv_connector_extra_config.timeout_seconds` | `60` | 范围 `(0, 600]` |

---

## 四、各种场景完整启动命令

### 场景 1：原生模式（不开启 OSCAR + 原生 `AscendStoreConnector` offload）

不传 `--enable-oscar`（或显式传 `--no-enable-oscar`），保持你现有的原生命令即可：

```bash
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --served-model-name qwen3.8 \
  --dtype bfloat16 --host 0.0.0.0 --port 1144 \
  --data-parallel-size 1 --tensor-parallel-size 4 \
  --max-model-len 262144 --max-num-seqs 128 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","load_async":"false"}}' \
  --trust-remote-code --async-scheduling --allowed-local-media-path / \
  --mm-processor-cache-gb 0 --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --enable-prefix-caching
```

---

### 场景 2：开启 OSCAR + Offload（默认配置，首次自动生成旋转矩阵）

只需加上 `--enable-oscar`，并将 `--kv-transfer-config` 切换为 `OscarAscendStoreConnector`（`--oscar-config` 可省略或传 `'{}'`）：

```bash
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --served-model-name qwen3.8 \
  --dtype bfloat16 --host 0.0.0.0 --port 1144 \
  --data-parallel-size 1 --tensor-parallel-size 4 \
  --max-model-len 262144 --max-num-seqs 128 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --kv-transfer-config '{"kv_connector":"OscarAscendStoreConnector","kv_connector_module_path":"oscar_ascend.offload.connector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"enabled":true,"backend":"memcache","use_layerwise":false,"load_async":true,"max_batch_objects":256,"timeout_seconds":60}}' \
  --trust-remote-code --async-scheduling --allowed-local-media-path / \
  --mm-processor-cache-gb 0 --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --enable-prefix-caching
```

配置好 MemCache 后，可以使用以下简写。
> ```bash
> --kv-transfer-config '{"kv_connector":"OscarAscendStoreConnector","kv_role":"kv_both"}'
> ```

---

### 场景 3：开启 OSCAR、不开启 Offload（纯 NPU 显存压缩）

去掉 `--kv-transfer-config` 即可：

```bash
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --served-model-name qwen3.8 \
  --dtype bfloat16 --host 0.0.0.0 --port 1144 \
  --data-parallel-size 1 --tensor-parallel-size 4 \
  --max-model-len 262144 --max-num-seqs 128 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --trust-remote-code --async-scheduling --allowed-local-media-path / \
  --mm-processor-cache-gb 0 --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --enable-prefix-caching
```

---

### 场景 4：指定自定义旋转矩阵路径（目录空则自动生成并保存，已有则直接复用）

```bash
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --oscar-config '{"rotation_dir":"/data/oscar_rotations/qwen3.8"}' \
  ... # 其余 vllm serve 参数同场景 2 或场景 3
```

如需传入更完整的 JSON 配置，也可以先写文件再传路径：

```bash
cat > /tmp/oscar_config.json <<'EOF'
{
  "rotation_dir": "/data/oscar_rotations/qwen3.8",
  "rotation_method": "qqt_sst",
  "rotation_calibration_tokens": 30000,
  "sink_tokens": 64,
  "recent_tokens": 256,
  "k_clip_ratio": 0.96,
  "v_clip_ratio": 0.92,
  "auto_prepare_rotations": true
}
EOF

vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --oscar-config /tmp/oscar_config.json \
  ...
```

---

### 场景 5：提前离线预生成旋转矩阵 & 多机共享复用

#### 步骤 A：独立预生成（无需启动在线服务）

```bash
oscar-prepare-rotations /softwarePlatform/models_directory/Qwen3.8-27B \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --output-dir /shared/oscar_rotations/qwen3.8
```

执行完成后，`/shared/oscar_rotations/qwen3.8/` 下会生成：
- `k_rotation_qqt_r_h_pbr.pt`（可跨机器通用的 K 旋转矩阵）
- `v_rotation_sst_r_h_pbr.pt`（可跨机器通用的 V 旋转矩阵）
- `calibrated.pt` + `.oscar.complete.json`（本机完整校准产物）

#### 步骤 B：在同机或新机器启动服务直接复用（0 校准耗时）

```bash
# 方式 1：直接指向共享目录（同机直接加载；跨机/不同模型路径时自动用其中的 K/V 对 CPU 导入到本地缓存，不修改共享目录）
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --oscar-config '{"rotation_dir":"/shared/oscar_rotations/qwen3.8","auto_prepare_rotations":false}' \
  ...

# 方式 2：显式指定 K/V 文件路径导入
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --oscar-config '{"rotation_k_path":"/shared/oscar_rotations/qwen3.8/k_rotation_qqt_r_h_pbr.pt","rotation_v_path":"/shared/oscar_rotations/qwen3.8/v_rotation_sst_r_h_pbr.pt"}' \
  ...
```

---

### 场景 6 单机多副本与指定设备

[README 的启动示例和卡数表](../README.md#安装插件并用-vllm-启动单机多副本)列出了 DP、TP 各取 1、2、4、8 的组合。插件检查所选设备数量至少为 `DP × TP`，vLLM 按选择顺序分配副本。下例在 8 张可见卡中选择 4 张，两个副本分别使用物理卡 4、5 和 6、7。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar -dp 2 -tp 2 --device-ids 4,5,6,7 \
  --dtype bfloat16 --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}'
```

vLLM 0.30 为每个稠密模型副本创建独立引擎，把引擎内部的 DP 大小设为 1，并保留 `data_parallel_index`。启动时检查每条 `WORKER_TOPOLOGY` 的 `dp_index` 和 `tp_rank`。上例应出现 (0,0)、(0,1)、(1,0)、(1,1)。使用 KV 卸载时，每个副本单独收齐本组 TP 分片的回执。兼容的副本可读取已发布的外部前缀。

#### 单副本直接使用后四张卡

直接在命令前按昇腾习惯指定 `ASCEND_RT_VISIBLE_DEVICES` 即可，插件会自动同步给所有子进程（以及 offload 需要的 `CUDA_VISIBLE_DEVICES`）：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --tensor-parallel-size 4 \
  --port 7878 \
  ...
```

---

### 场景 7：免校准快速功能验证（Hadamard 旋转矩阵）

如果只是做冒烟/连通性测试，不想跑 30,000 token 校准，可临时切换为数据无关的 `hadamard`（毫秒级生成，**注意：精度低于生产默认 `qqt_sst`，不建议用于线上精度评测**）：

```bash
vllm serve /softwarePlatform/models_directory/Qwen3.8-27B \
  --enable-oscar \
  --oscar-config '{"rotation_method":"hadamard"}' \
  ...
```

---

## 五、常见问题排查

1. **`pip install .` 报错提示 `torch and torch_npu are required`**  
   忘记加 `--no-build-isolation`。请改用 `pip install --no-build-isolation .`（或 `-e .`）。
2. **`--enable-oscar with KV offload requires kv_connector='OscarAscendStoreConnector'`**  
   开启 `--enable-oscar` 时仍传了原生的 `AscendStoreConnector`。按场景 2 修改 `--kv-transfer-config` 即可。
3. **`OscarAscendStoreConnector requires --enable-oscar`**  
   未开启 `--enable-oscar` 却传了 `OscarAscendStoreConnector`。要么加上 `--enable-oscar`，要么切回原生 `AscendStoreConnector`。
4. **未设置 `VLLM_CACHE_ROOT` 会不会污染原生编译缓存？**  
   不会。开启 `--enable-oscar` 时插件会自动基于 OSCAR 源码、算子签名和配置哈希在 `VLLM_CACHE_ROOT/oscar-compile-v1/<hash>/` 下做隔离，与原生 `vllm serve` 的编译缓存互不干扰。
5. **模型/SoC/拓扑变更触发硬编码限制？**  
   详见同目录下的 [OSCAR_HARDCODED_INVENTORY.md](OSCAR_HARDCODED_INVENTORY.md)。
