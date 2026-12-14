# 历史部署与探针记录

[文档目录](README.md) · [项目首页](../README.md)

> 以下保留 fe0 和 K4 等阶段的原始命令与结果。脚本选项、打包方式和默认配置随分支变化。当前安装请看[插件指南](OSCAR_SERVE_GUIDE.md)，旧脚本的兼容性问题见[验收说明](release_v030.md)。

命令中的相对路径以仓库根目录为准。

## fe0 精度基准与历史复用实验

fe0 阶段的 candidate 在用户负载上整轮约 19 分钟，目标为 8 分钟。q4/q1/C4 共用的 fast unpack 候选采用位平面布局和 FP16 metadata 批量转换，已通过 CANN 编译及官方 CPU-debug 的 22 项测试。该阶段的目标 NPU 数值、图回放和速度仍需短探针验证。[fast unpack](fast_unpack.md)

2026-09-28 的记录显示，MTP 后两轮 q1 的历史任务分布不均。新增的调度实验使用短探针复核。

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant candidate --probe-only
```

该模式执行原算子、图回放、速度和 fast unpack 检查，随后退出，无需加载模型。q1 真机输出已逐位核对，N128/S3 和 N16384/S1 的算子耗时分别下降 69.39% 和 85.10%。短探针的结果见 `PERF_FAST_UNPACK`。显式传入 `--diagnose-q4` 可重跑已完成的 q4 诊断。[q4 诊断](q4_diagnostic.md) · [原负载记录](observation_20260928.md)

该实验以用户确认精度的 `fe0e925` 为基准。`attention_cv.cpp` 和 store/rotate/merge 内核沿用该提交，默认执行原算子。当时的 `codex/aisbench-stable` 固定在 fe0。新 C4 算子需显式启用候选模式，按原容差验证。已撤回的 AR、位图和元数据向量化均未启用。

### 一键验证候选并启动，用户自行运行 AISBench

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant candidate
```

脚本安装并编译后，先核对 fe0 数值基准，再对新旧算子做同输入逐位比较、图回放和交替 A/B 测速。全部通过后才启动候选服务，任何一项失败即退出。模型质量和 8 分钟整轮目标另用完整负载评估。

### 一键观察 fe0 的实际 AISBench 负载

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant baseline
```

也可用`--variant native`启动不含OSCAR计算逻辑的原生对照。三种模式均从`configs/target.json`生成本次有效配置，不改原文件；同卡同端口的上一服务须先停止。看到`OBSERVE_READY`后，用自己的AISBench请求端口8989、模型名`qwen3.5`。脚本不发送测试推理请求，不生成用户数据集。

仅打印关键`PERF_HISTORY_REUSE_*`和`OBSERVE_*`行，完整数据保存在本次`logs/observe-*`。采证使用有界异步NPU Event，区分同rank、同step、同stream的attention并集与其余时间；原生扣原生attention，OSCAR扣接管的FULL路径。图回放保留整图时间，图内细项标缺失。事件采样仍有扰动，不能用稀疏样本直接反推整轮墙钟。详见[端到端方案与实验边界](history_reuse_experiment.md)。

## 当时的完整部署与 K4 探针入口

以下记录对应 fe0 阶段的部署。C4 实验和外部负载采样使用上一节的 `install_observe_serve.sh`。

在 node93 的本项目目录执行这一条命令：

```bash
git pull --ff-only && bash scripts/install_probe_serve.sh
```

当时的 `configs/target.json` 配置为物理 NPU **0,1,2,3**、`ascend910b4`、TP=4、端口 **8989**，模型路径为 `/softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp`。设备和端口取自启动文档附录 A/F，各子进程都读取本轮配置。node93 使用当前 `python3`，也可用 `OSCAR_PYTHON` 指定解释器。

脚本依次安装依赖和插件、编译算子、在 NPU 上核对算子数值并运行 CV/旋转探针、准备旋转文件，再执行 TP4/MTP/长输入/图服务探针。成功回收本轮进程和 NPU 资源后，启动正式服务并发送验证请求。任一阶段失败即停止，终端显示阶段名、退出码和日志路径。各阶段输出、服务日志和 traceback 实时打印，同时写入 `logs/<本次运行>/`。启动流程已移除环境清单、原生源码扫描及 readiness 前置审计。修订见档案 #74–76/#94–98/#107/#117/#123–125。当时尚无完整设备流程的验收记录，真机 CV 数值失败见 #126。

已跑通过完整探针、只想重新编译安装并直接启动时（不运行任何测试或probe）：

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
```

直启脚本安装依赖和插件、编译算子并准备旋转文件，随后通过 `tools.target_cli` 在前台启动正式服务，与 `scripts/serve_direct.sh` 使用同一入口。任一阶段失败即退出。需要运行算子、服务探针和配对速度检查时，使用 `scripts/install_probe_serve.sh`。

在这次实验中，`--variant candidate` 生成本轮配置并启用 C4 历史复用、后续 MTP q1 调度及 fast unpack。新版本先通过上述 NPU 短探针，正式服务启动时打印 `SERVE_MODE variant=candidate C4=on Q1=on FAST_UNPACK=on`。独立 q4 profile 算子仅用于诊断。`--variant baseline` 选择 fe0。省略参数则读取当时的 `configs/target.json`，其中这些实验默认关闭。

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

**档案 #130 的真机运行完成了 128、16K、32K、50K 四个串行请求，每个生成 16 个 token，随后进入混合并发探针。** 其中 32K 和 50K 的响应仍慢。当时把历史 INT2 和当前 BF16 的逐 token 搬运改为有界分块 DMA，沿用原公式、精度阈值和 UB/GM 预算。记录未给出该改动的速度收益、完整并发及质量验收结果。日志分别标出客户端等待、host 事件、设备同步检查点和 `debug_sync` 状态。用户在原生基线也观察到 ArgSort 转 AiCPU 告警。[现场记录](../reports/target_serial_50k_progress.txt)

当前运行的采证（只读本轮进程、日志、trace和所属PID的CANN日志，不启动模型、不接触设备、不发信号）：

```bash
python3 -m tools.inspect_run --run-dir logs/20260922T053137.509986Z
```

采证结果写到该目录的 `stall-inspection.json`。停止本轮后，可用显式调试入口重跑完整流程：

```bash
bash scripts/debug_service.sh
```

它保留目标参数、全部探针和图模式，对tokens≥1024的非捕图调用增加NPU流同步检查点，逐rank记录 `phase_begin`、`waiting_for_device`、`device_completed`。`waiting_for_prior_work` 表示还在等待此前原生工作。捕图期间不会插入同步；普通入口默认关闭这些检查点。同步调试会改变调度和耗时，不能当作性能验收数据。

已配置项目 `.venv` 的本地开发机可运行 CPU 测试。

```bash
.venv/bin/python -m pytest -q
```

Mac 宿主机安装 Lima 且 `oscar` VM 已启动时，可运行：

```bash
bash scripts/validate_vm.sh
```

此命令在 Lima `oscar` VM 的独立 `/home/sunao2000.linux/gpt_new_oscar` 目录编译、链接，并运行同一份 AscendC kernel 的官方 CPU 调试器。首次配置可加 `--bootstrap`，仅安装该目录独立虚拟环境的依赖；不访问 VM 中旧项目代码。报告在 [reports/vm/validation.json](../reports/vm/validation.json)，最新一轮共61个算子用例通过，另含 MTP/padding 元数据检查。

`git pull --ff-only && bash scripts/install_probe_serve.sh` 依次启动原生和 OSCAR 服务，使用同一组合成输入比较 TTFT、TPOT、E2E 和吞吐。四路并发的输入长度分别为 20K、23K、27K、30K，每路输出 64 token。两轮均释放资源后，脚本按预设速度比值决定是否启动正式服务。终端打印阶段及资源状态、错误和最多 8 行 `PERF_*` 摘要，完整输出保存在本轮 `logs/`。单独运行 `bash scripts/probe_concurrency.sh` 可跳过完整安装与功能检查。脚本核对 Ascend C 构建签名，源码发生变化时重新编译并执行 NPU CV/旋转数值检查，随后自动比较原生和 OSCAR。正式服务打印 `OBSERVER_READY` 后，可用自己的压测程序发送 32 并发长请求。报告采集这些请求的实际流量；前面的四路合成测试只覆盖指定形状。[服务探针](service_probe.md)

配对测试独立运行原生基线。服务端错误会终止本轮测试。HTTP 日志记录客户端可见的时延，设备耗时和 MTP query 长度需从相应的设备和服务记录取得。验收所需的硬件、数值、显存及 profiler 证据见[性能协议](../benchmarks/README.md)与[分相位 profiling](profiling.md)。

算子采用独立 `ascendc_library` + 同流 direct-launch 的原生已有工程方式；交付两个共享库和带签名manifest，不安装custom OPP vendor。这一实现方式的差异见[算子设计](ascendc_design.md)。Python wheel本身不含NPU二进制，目标入口首次使用本机CANN编译。扩展保留相邻 `lib` 的运行搜索路径，loader 使用 manifest 中校验过的 kernel 绝对路径加载，不要求手工设置本项目的 `LD_LIBRARY_PATH`（档案 #125）。后续源码、工具链、参数签名及产物指纹一致时复用已有产物，跳过 CMake 配置和编译；有变化或产物损坏时重新构建。

fe0 阶段默认在 NPU 上生成 data-free Hadamard 旋转，按模型和 PR 指纹绑定产物。样本统计、旋转构造与产物校验在 `rotations.py`。目标层缺失时报错。MTP draft 按档案 #86 使用 identity 并记录告警。模型质量容差须在目标实测前确定。

设计和部署细节见[检查清单](checklist.md)、[全局设计](design.md)、[原生接缝](native_integration.md)、[运行时](runtime_implementation.md)、[参考语义](semantics.md)、[算子清单](operator_inventory.md)和[服务探针](service_probe.md)。完整的原生源码契约测试使用 `references/` 中的只读参考树。目标部署使用已安装的发行版。
