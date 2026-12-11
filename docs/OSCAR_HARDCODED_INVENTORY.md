# OSCAR 全仓硬编码与能力边界清单

本文档记录当前分支（`oscar-release-vllm-0.30.0`）中**暂未修改**的硬编码限制与底层能力边界，方便后续在扩展新芯片、新模型、新并行拓扑或重构校准缓存时逐项定位与解除。

清单分为两部分：
- **第一部分（A–D 类）**：配置层 / 校验层 / 构建层的人为或历史遗留硬编码（后续改动成本较低）；
- **第二部分（E 类）**：底层 AscendC 算子与 Hybrid KV 内存布局的真实能力边界（需要配套改算子或分配器，不能仅删校验）。

---

## A 类：硬件 SoC 与设备选择硬编码

| # | 位置 | 当前写死内容 | 触发影响 | 后续改造建议 |
|---|---|---|---|---|
| A1 | `csrc/CMakeLists.txt:23-25` | `if(NOT SOC_VERSION STREQUAL "ascend910b4") message(FATAL_ERROR ...)` | 非 `ascend910b4`（包含 `ascend910b1/b2/b3` 及 `930`/A3 系列）在 CMake 阶段直接编译失败 | 改为仅校验非空且不为泛称 `ascend910b`，具体型号透传给 `ascendc.cmake` |
| A2 | `tools/build_ops.py:34-38` | `normalize_soc()` 正则写死 `r"ascend910b(?:[1-4]\|2c\|4-1)"` | 传入 `ascend910_93xx`（930/A3）等其他芯片名会直接抛 `ValueError` | 放开具体型号校验（仅拒绝空值与泛称 `ascend910b`） |
| A3 | `tools/build_ops.py:93-100` | `soc is None` 时强制要求环境变量 `ASCEND_RT_VISIBLE_DEVICES` 已设置才允许自动探测卡 0 | 直接调用 `python -m tools.build_ops` 且未导出 `ASCEND_RT_VISIBLE_DEVICES` 会报错（注：`setup.py` 在 `pip install` 阶段已通过自行探测/回退绕开此限制） | 改为未设置 `ASCEND_RT_VISIBLE_DEVICES` 时默认探测 `device 0` |
| A4 | `oscar_ascend/internal_breakdown.py:42`、`oscar_ascend/c16_timer_schema.py:5` | 诊断/计时收据校验硬编码 `receipt.get('soc') != 'ascend910b4'` 与 `TIME_CYCLE=50 ticks/us`（910B4 时钟） | 仅在开启内部 profiling 诊断且非 910B4 时触发 | 按实际构建清单中的 `soc` 与芯片时钟频率动态读取 |
| A5 | `tools/target_cli.py:109-112` | `target_env()` 硬编码 `len(devices) != 4` | `tools/calibrate_model_rotations.py:118` 与 `tools/prepare_rotations.py:230` 会调用 `target_env(config)`，因此 **非 4 卡（如 TP=1/2/8）执行自动校准或离线准备旋转矩阵时会直接报错** | 将 `len(devices) != 4` 改为 `len(devices) != config["tensor_parallel_size"] * config.get("data_parallel_size", 1)`（且至少 1 卡） |
| A6 | `oscar_ascend/runtime.py:476-481` | `assert_ready()` 强校验 `ASCEND_RT_VISIBLE_DEVICES == ",".join(config["devices"])` | 手动启动而不对齐 `devices` 与环境变量会抛 `OscarReadinessError`（注：新插件 `cli_bootstrap.py` 已自动对齐二者） | 后续可直接信任 vLLM/环境变量，无需在配置里再维护 `devices` 列表 |

---

## B 类：模型架构、层名与 MTP 硬编码

| # | 位置 | 当前写死内容 | 触发影响 | 后续改造建议 |
|---|---|---|---|---|
| B1 | `tools/model_config.py:18, 111-119` | `SUPPORTED_ARCHITECTURES = {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}`，且 `model_type` 仅允许 `(None, "qwen3_5_text", "qwen3_5")` | 切换到任何非 Qwen3.5/3.8 架构的新模型（即便同样是 Hybrid Full+Mamba 且 D=256），会直接被拦截报错 | 删除模型名称白名单，改为基于模型结构能力判定（存在 Full Attention + Mamba、满足算子 dtype/head_dim） |
| B2 | `tools/model_config.py:44-66, 93-95, 142-143` | 强制 `dtype == "bfloat16"`、`mamba_cache_dtype` / `mamba_ssm_cache_dtype` 仅允许 `{"auto", "bfloat16"}`、量化方式仅允许 `None` 或 `"ascend"`（ModelSlim） | 使用 FP16、FP32 Mamba 状态或其他量化格式（如 AWQ/GPTQ/FP8）时直接报错 | 量化白名单可视 vLLM-Ascend 实际支持放开；`bfloat16` 需与 E 类算子支持同步演进 |
| B3 | `oscar_ascend/runtime.py:45-52`、`oscar_ascend/rotations.py:36`、`oscar_ascend/integration/rotation_capture.py:14-16` | 层名正则写死为 `model.layers.<id>.self_attn.attn` 和 `mtp.layers.<id>.self_attn.attn` | 若其他模型架构的注意力模块命名不同（例如 `transformer.h.<id>.attn`），旋转矩阵映射和校准 hook 会报 `unrecognized target/draft FULL layer identity` | 改为通用层名发现或基于 vLLM `static_forward_context` 映射 |
| B4 | `oscar_ascend/plugin.py:675, 863`、`oscar_ascend/integration/first_draft_current_only.py:21-22`、`oscar_ascend/integration/compact_later_mtp.py:83-87` | MTP 钩子按模块路径 `vllm.model_executor.models.qwen3_5_mtp`、类名 `Qwen3_5MTP` / `Qwen3_5MultiTokenPredictor` 及 `model_type == "qwen3_5_mtp"` 精确匹配 | 换用其他 MTP 草稿模型时：`first_draft_current_only` 会自然回退为 `False`，但 `compact_later_mtp` 若被调用到会直接 `_fail()` | `compact_later_mtp` 在类不匹配时优雅退回原生 `original()`，而非硬报错 |
| B5 | `tools/target_cli.py:25-31` | 旧入口 `serve_argv()` 写死 `speculative_config` 必须为 `qwen3_5_mtp`、深度 `1..3`、`enforce_eager=true` | 仅影响旧的 `tools.target_cli` / `scripts/install_serve.sh`（新插件 `vllm serve --enable-oscar` 不走此函数） | 随旧脚本逐步废弃或放开为可选 |

---

## C 类：旋转矩阵缓存指纹与校准硬编码

| # | 位置 | 当前写死内容 | 触发影响 | 后续改造建议 |
|---|---|---|---|---|
| C1 | `oscar_ascend/rotations.py:457-491` | `model_artifact_fingerprint()` 把**模型绝对路径 `model_path`、每个权重文件的 `resolved_path`、`mtime_ns`、`inode`** 都算进了哈希 | **同一个模型**拷贝到另一台机器、挂载到不同目录、或重新复制（导致 `mtime`/`inode` 变化）时，直接拷贝的 `calibrated.pt` 会报 `model_fingerprint` 不匹配（注：新插件当前通过自动识别 `rotation_dir` 下的 `k_rotation_*.pt` + `v_rotation_*.pt` 在 CPU 侧重导来规避） | 去掉 `model_path`、`resolved_path`、`mtime_ns`、`inode`，仅保留内容无关路径的元数据（`config.json`、`model.safetensors.index.json`、相对文件名+字节大小、tokenizer/quant 描述文件 SHA256），使 `calibrated.pt` 直接跨机通用 |
| C2 | `oscar_ascend/rotations.py:83-90`、`oscar_ascend/runtime.py:847-851` | `perhead_center` 模式强校验 `global_kv_heads == tp_size`（每张 TP 卡恰好 1 个本地 KV head，原注释明确写为 `Qwen27B TP4`） | 若改为 TP2（每卡 2 KV heads）或更换 `num_key_value_heads != tp_size` 的模型，默认 `perhead_center` 会直接报错（当前临时替代方案是在 `--oscar-config` 中改为 `"rotation_variant": "shared_v1"`） | 扩展运行时与算子支持多本地 KV head 的 per-head `Rk`/`Rv`/`k_mean` 索引（`[local_kv_heads, D, D]`） |
| C3 | `oscar_ascend/integration/rotation_capture.py:50-51` | 校准阶段校验 `local_kv_heads * tp_size == global_kv_heads` | 当 `tp_size > global_kv_heads`（KV heads 复制到多卡）时无法校准 | 按全局 KV head ID 去重归并，支持复制 KV head 拓扑 |
| C4 | `oscar_ascend/rotation_calibration.py:21-23, 41-49` | 固定 `OFFICIAL_COMMIT`、recipe 版本号（2/3/4）、校准 profile 强要求 `dtype == "bfloat16"` 和 BF16 Mamba state | 非 BF16 模型校准会直接报错 | 随算子 dtype 扩展同步调整 |

---

## D 类：Offload 契约与遗留配置文件路径硬编码

| # | 位置 | 当前写死内容 | 触发影响 | 后续改造建议 |
|---|---|---|---|---|
| D1 | `oscar_ascend/offload/config.py:31-38, 54-69` | `validate_transfer_config()` 严格锁定：`kv_connector == "OscarAscendStoreConnector"`、`kv_role == "kv_both"`、`kv_load_failure_policy == "fail"`、`backend == "memcache"`、`use_layerwise == False`、`max_batch_objects in [1, 4096]`、`timeout_seconds in (0, 600]`，且不允许未知 extra 字段（如原生常用的 `lookup_rpc_port`） | 在 `vllm serve --enable-oscar` 中新插件已自动补齐缺省字段；但若扩展其他 offload 后端（如 Mooncake）或开启 layerwise 传输会被拦截 | 后续按新后端能力逐步放开白名单 |
| D2 | `oscar_ascend/offload/connector.py:126-130` | 强制 `pipeline_parallel_size == data_parallel_size == prefill_context_parallel_size == decode_context_parallel_size == 1` | 开启 DP>1、PP>1 或 CP>1 搭配 OSCAR offload 时直接报 `OffloadLifecycleError` | 在命名空间与分片键中纳入 DP/PP/CP 维度并补充跨 rank 同步 |
| D3 | `oscar_ascend/offload/transport.py:48` | `MAX_HOST_OBJECT_BYTES = 8 * 1024 * 1024`（8 MiB） | 超长上下文或层数极多导致单个 manifest 对象超过 8 MiB 时会触发上限报错 | 改为可配置或按层分片 |
| D4 | `oscar_ascend/runtime.py:343`、`oscar_ascend/plugin.py:324-325`、`oscar_ascend/timing.py:196`、`tools/prepare_rotations.py:217` | 未设置 `OSCAR_TARGET_CONFIG` 时默认回退读仓库内 `configs/target.json` | 通过新插件 `vllm serve --enable-oscar` 启动时会自动生成并注入临时会话配置，不触发该回退；仅在脱离插件直接以 `OSCAR_ENABLED=1` 启动时触发 | 彻底移除对 `configs/target.json` 的默认依赖 |

---

## E 类：底层 AscendC 算子与 Hybrid 内存布局的真实能力边界

> 以下限制来源于当前 `csrc/` AscendC 核函数实现或 Hybrid 物理页共享机制，**不能靠简单删去 Python 校验解除**，如需支持需同步开发底层算子或缓存布局。

| # | 位置 | 底层约束 | 说明 |
|---|---|---|---|
| E1 | `oscar_ascend/integration/backend.py:22`、`oscar_ascend/integration/impl.py:82`、`csrc/aligned_store_bindings.cpp:96` | **仅支持 `bfloat16`** | 所有生产旋转/量化写入与注意力核仅实现了 BF16 Q/K/V 输入输出。 |
| E2 | `oscar_ascend/runtime.py:704-705, 819-820`、`oscar_ascend/dual_region_layout.py:27-29`、`csrc/official_pipeline_attention_bindings.cpp:137, 213`、`csrc/aligned_store_bindings.cpp:102, 180` | **Candidate（striped / official）算子仅支持 `head_dim == 256`** | `TORCH_CHECK(d == 256)` 写死在 C++ 绑定与核内分块中；`head_dim = 64/128` 仅早期非 striped baseline 路径有部分定义。 |
| E3 | `oscar_ascend/integration/specs.py:121-135`、`oscar_ascend/integration/cache_release.py:74-91`、`oscar_ascend/rotations.py:499-508` | **仅支持 Hybrid（Full Attention + Mamba/GDN）模型** | OSCAR 将压缩后的 Full Attention INT2 页复用到原生 Mamba SSM 物理页空间中；纯 Dense 模型（无 Mamba 层）目前没有独立的 OSCAR 物理页分配器。 |
| E4 | `oscar_ascend/integration/backend.py:47-48`、`oscar_ascend/runtime.py:85-88`、`csrc/official_pipeline_attention_bindings.cpp:95, 142-150` | **核函数几何常量上限** | `kernel_block_size == 128`；`splits <= 32`；`cube_cores <= 32`；GQA ratio `<= 16`（小 batch decode 核要求 `<= 8`）。 |
| E5 | `oscar_ascend/runtime.py:744-745`、`csrc/kernels/*.cpp` | **昇腾 A2 架构与分块假设** | 运行时要求 `AIV >= 2 * AIC`（分离式 Cube/Vector 架构）；核函数内部分块按 A2 184 KiB 可用 Vector UB 容量及 A2 指令接口编写，迁移至新一代芯片（如 930/A3）需验证 UB/L1 与 CANN 内置头文件兼容性。 |
| E6 | `oscar_ascend/integration/impl.py:40-45, 66-67` | **注意力特性边界** | 仅支持因果 Decoder Full Attention；不支持 ALiBi、Sliding Window、Logits SoftCap、跨层 KV Sharing、MLA、CP>1，以及合并式 MTP Draft ACLGraph（MTP 需保持 `enforce_eager=true`）。 |
