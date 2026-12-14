# OSCAR vLLM Serve 插件安装与启动说明

本文介绍如何在 vLLM 和 vLLM-Ascend 0.30.0 环境中安装 OSCAR 插件，使用原生 `vllm serve` 配置单机数据并行、张量并行、MTP 和可选的 KV 卸载。插件入口独立于仓库的部署脚本。

---

## 一、安装插件

准备好 CANN 和当前 Python 环境中的 Torch、torch_npu、vLLM 与 vLLM-Ascend 0.30.0。使用现有工作区时直接在仓库根目录选择一种安装方式。新环境可以先获取发布分支。

```bash
git clone -b oscar-release-vllm-0.30.0 https://github.com/ava131/oscar-offload-vllm-ascend0.30.git
cd oscar-offload-vllm-ascend0.30
```

若设置了 `VLLM_PLUGINS`，在现有白名单中保留 `ascend,ascend_model,oscar_ascend`。卸载另需[配置 MemCache](kv_offload_v030.md)。旧脚本和插件使用不同的启动入口，见[已知问题](release_v030.md#启动入口)。

### 1. 标准安装（推荐用于生产/全新容器）

```bash
python -m pip install --no-build-isolation .
```

### 2. 开发可编辑安装（适合需要频繁改代码/算子源码的场景）

```bash
python -m pip install --no-build-isolation -e .
```

### 安装阶段自动完成的内容

1. **安装 OSCAR 最小依赖**：`cmake>=3.26`、`ninja`、`pybind11>=3`、`threadpoolctl>=3`（如环境尚未安装会自动补装）。
   - **注意**：OSCAR **不会**安装任何 KV Offload 依赖（`memcache-hybrid`、`memfabric-hybrid`、`pyzmq` 均由宿主机/基础镜像自行管理，避免覆盖厂商 SDK）。
2. **现场编译 AscendC 算子**：根据当前机器 CANN 工具链与 `torch_npu` 头文件编译 `_oscar_ascend_ops*.so` 和 `liboscar_ascend_kernels*.so`：
   - 普通 `python -m pip install --no-build-isolation .` 会将编译好的 `.so` 与签名清单一并拷入 `site-packages/oscar_ascend/_ops_artifacts/`，安装完成后即使删除源码目录也可正常运行；
   - 可编辑 `python -m pip install --no-build-isolation -e .` 保留在仓库 `build/ascendc/` 下，并在加载时继续做 `csrc/` 源码防漂移校验。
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

下表列出 `--oscar-config` 的插件默认值。TP、DP、MTP、前缀缓存和图模式由 vLLM 参数控制。`--enable-oscar` 不会把 `configs/target.json` 整份加载进来。

| 字段名 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `variant` | `"candidate" \| "baseline"` | `"candidate"` | 运行档位。`candidate` 启用完整的 BF16 对齐 + official math + striped cache + C4/C16 加速组合；`baseline` 为历史 FP32 路线（不支持 offload）。 |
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
| `auto_prepare_rotations` | `bool` | `true` | 旋转矩阵缺失时是否在首次启动阶段自动拉起独立校准子进程生成并落盘。设为 `false` 时仍可复用产物或导入 K/V，无法复用或导入才报错。 |
| `cache_dir` | `string \| null` | `null`（默认 `$XDG_CACHE_HOME/oscar_ascend/rotations` 或 `~/.cache/oscar_ascend/rotations`） | 未指定 `rotation_dir`/`rotation_artifact` 时的默认旋转矩阵缓存根目录。 |
| `sink_tokens` | `int (>=0)` | `64` | 保留全精度（BF16）的 Sink token 数量。 |
| `recent_tokens` | `int (>0)` | `256` | 保留全精度（BF16）的 Recent 滑动窗口 token 数量。 |
| `k_clip_ratio` | `float (0, 1]` | `0.96` | Key 量化裁剪比例。 |
| `v_clip_ratio` | `float (0, 1]` | `0.92` | Value 量化裁剪比例。 |
| `diagnose_guard` | `bool` | `false` | 调试用守卫诊断模式（开启后强制 eager + host sync，性能数据无效，生产请保持 `false`）。 |
| `phase_timeout_seconds` | `int (>0)` | `1800` | 校准阶段的 RPC 超时，不限制整个准备子进程的运行时间。 |
| `shutdown_timeout_seconds` | `int (>0)` | `30` | 配置中的退出等待时间，不能用它限制 CLI 校准子进程的总耗时。 |

### 旋转矩阵加载与自动生成规则

`qqt_sst` 的默认目标为 `<缓存根目录>/<模型指纹>/qqt_sst_<配方摘要>/calibrated.pt`。指定 `rotation_dir` 时以该目录为目标，指定 `rotation_artifact` 时则使用精确文件名。两者互斥。

[启动逻辑](../oscar_ascend/cli_bootstrap.py)按下面的顺序选择产物。

1. **复用已有产物**。先检查目标文件、K/V 对、完成清单和模型指纹。存在 `.oscar.pending.json` 时不复用。初检通过后直接返回，即使显式提供了另一对 K/V。运行时仍要验证产物内容和配方。
2. **导入已指定的 K/V**。同时给出 `rotation_k_path` 和 `rotation_v_path`。源文件与目标在同一目录时会转用默认缓存。要验证一对新文件，请使用独立的空目标目录。
3. **扫描目录**。只有 `rotation_dir` 会自动查找标准文件名的 K/V 对并尝试导入默认缓存。单独设置 `rotation_artifact` 不会扫描相邻文件。
4. **生成缺失产物**。没有可用产物或导入源时，`auto_prepare_rotations=true` 允许启动校准子进程。设为 `false` 可阻止自动校准。导入中遇到不兼容的文件会报错。

[模型指纹](../oscar_ascend/rotations.py)包含绝对路径、权重文件路径、大小、inode 和修改时间等信息。重新复制权重或切换挂载点可能改变指纹。[K/V 导入](../oscar_ascend/rotation_calibration.py)也会核对指纹和校准配置。导入可以省去模型前向，但[生产校验](../tools/prepare_rotations.py)会使用 NPU，读取完整产物时还可能打开 `.oscar.lock` 写锁文件。部署前确认目录权限，避免多个进程同时在同一目录生成产物。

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

## 四、启动示例

场景 1–3 是完整命令，使用端口 `1144`。旧脚本默认端口为 `8989`。下面的文本推理示例省略了旧脚本的 `--trust-remote-code` 和 `--allowed-local-media-path /`。如需加载自定义模型代码或读取本地媒体，请先确认代码来源，并限定所需的媒体目录。场景 4、5、7 中的 `--oscar-config` 参数追加到场景 2 或 3 的命令中，同一条命令只使用一份配置。

<a id="native-offload"></a>

### 场景 1　原生服务与 AscendStoreConnector 卸载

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
  --async-scheduling \
  --mm-processor-cache-gb 0 --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --enable-prefix-caching
```

---

<a id="oscar-offload"></a>

### 场景 2　OSCAR 与 MemCache 卸载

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
  --async-scheduling \
  --mm-processor-cache-gb 0 --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --enable-prefix-caching
```

配置好 MemCache 后，可以使用以下简写。
> ```bash
> --kv-transfer-config '{"kv_connector":"OscarAscendStoreConnector","kv_role":"kv_both"}'
> ```

---

<a id="oscar-local"></a>

### 场景 3　仅使用 OSCAR 本地缓存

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
  --async-scheduling \
  --mm-processor-cache-gb 0 --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --enable-prefix-caching
```

---

### 场景 4　指定旋转矩阵目录

```text
--oscar-config '{"rotation_dir":"/data/oscar_rotations/qwen3.8"}'
```

也可以把以下内容保存为 `oscar_config.json`，在启动时传入 `--oscar-config ./oscar_config.json`。

```json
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
```

---

### 场景 5　离线准备旋转矩阵

在目标环境、目标模型路径下预先校准，服务启动时使用相同的模型和配方。下面以默认 `qqt_sst` 为例。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
oscar-prepare-rotations /softwarePlatform/models_directory/Qwen3.8-27B \
  --tensor-parallel-size 4 --dtype bfloat16 \
  --output-dir /data/oscar_rotations/qwen3.8
```

正常生成后，目录中应包含 `calibrated.pt`、`.oscar.complete.json`、`k_rotation_qqt_r_h_pbr.pt` 和 `v_rotation_sst_r_h_pbr.pt`。向场景 2 或 3 的命令追加以下参数，禁止服务自动重新校准。

```text
--oscar-config '{"rotation_dir":"/data/oscar_rotations/qwen3.8","auto_prepare_rotations":false}'
```

如需导入已有的 K/V 对，下面的参数将源目录和目标目录分开。先确认模型指纹和校准配置一致。若指纹不符，应在当前模型路径重新校准。

```text
--oscar-config '{"rotation_dir":"/data/oscar_rotations/imported","rotation_k_path":"/shared/k_rotation_qqt_r_h_pbr.pt","rotation_v_path":"/shared/v_rotation_sst_r_h_pbr.pt","auto_prepare_rotations":false}'
```

---

### 场景 6　单机多副本与指定设备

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

在场景 2 或 3 的 `vllm serve` 前加上 `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7`，保持 DP1、TP4，并将 `--port 1144` 改为 `--port 7878`。

---

### 场景 7　使用 Hadamard 旋转矩阵做连通性测试

以下选项可跳过数据校准。该配置与默认 `qqt_sst` 的数值不同，不能替代正式精度评测。

```text
--oscar-config '{"rotation_method":"hadamard"}'
```

---

## 五、常见问题排查

1. **`pip install .` 报错提示 `torch and torch_npu are required`**  
   先检查当前环境能否导入 `torch` 和 `torch_npu`，再使用 `python -m pip install --no-build-isolation .`（或 `-e .`）。
2. **`--enable-oscar with KV offload requires kv_connector='OscarAscendStoreConnector'`**  
   开启 `--enable-oscar` 时仍传了原生的 `AscendStoreConnector`。按场景 2 修改 `--kv-transfer-config` 即可。
3. **`OscarAscendStoreConnector requires --enable-oscar`**  
   直接使用 vLLM 时，对照场景 1、2 检查插件开关与连接器。由旧脚本生成命令时，先看[启动入口](release_v030.md#启动入口)，避免混用两套配置。
4. **未设置 `VLLM_CACHE_ROOT` 会不会污染原生编译缓存？**  
   不会。开启 `--enable-oscar` 时插件会自动基于 OSCAR 源码、算子签名和配置哈希在 `VLLM_CACHE_ROOT/oscar-compile-v1/<hash>/` 下做隔离，与原生 `vllm serve` 的编译缓存互不干扰。
5. **模型/SoC/拓扑变更触发硬编码限制？**  
   详见同目录下的 [OSCAR_HARDCODED_INVENTORY.md](OSCAR_HARDCODED_INVENTORY.md)。
