# 单服务混合长度 KV 缓存

适用目标为本仓库固定的 vLLM 和 vLLM-Ascend v0.30.0、Qwen3.8-27B、BF16、GDN、128-token 内核块。当前实现通过 CPU 合约测试，尚未完成 Ascend 真机验收。

## 启动

在 `mixed-length-oscar-perf` 分支按[安装说明](OSCAR_SERVE_GUIDE.md)安装插件，使用 [README 命令](../README.md)启动。保持一份模型、一个调度器、一套 KV 页池。每个 TP rank 管理自己对应的物理切片。

使用默认的 `candidate` 时，只加 `--enable-oscar` 即按 16K（16384 tokens）分流。已有 `--oscar-config` 时，把 `mixed_length_threshold` 合入同一个 JSON 对象或配置文件。省略字段使用默认值，显式传 JSON `null` 关闭混合分流。修改门限需要重启服务。

| 服务配置 | 首次输入 < 16384 | 首次输入 ≥ 16384 |
| --- | --- | --- |
| 省略 `--enable-oscar` | 原生 BF16 | 原生 BF16 |
| `--enable-oscar` | 原生 BF16 | OSCAR INT2 |
| `--enable-oscar --oscar-config '{"mixed_length_threshold":null}'` | OSCAR INT2 | OSCAR INT2 |

自定义门限使用正整数。若要沿用原来的 32K 门限，在启动命令中加入以下参数。

```bash
--enable-oscar --oscar-config '{"mixed_length_threshold":32768}'
```

默认混合模式在 TP0 输出 `MIXED_CONFIG mixed_length=True threshold=16384 mode=mixed`。全 OSCAR 模式输出 `MIXED_CONFIG mixed_length=False threshold=None mode=all_oscar`。JSON 中的 `null` 不加引号。旧脚本中的 `"mixed_length":false` 仍会强制全 OSCAR，启用分流时请移除此字段。

绕过 CLI 直接提供 `OSCAR_TARGET_CONFIG` 时，显式设置正整数门限可启用混合模式，显式 `null` 关闭分流。为兼容旧部署，两个字段均缺失的原始目标文件保持全 OSCAR。混合模式下原生请求与长请求共用服务初始化流程，需要完整的 OSCAR 算子和旋转权重。

按引擎首次收到的完整 prompt token 数判定，包含模板和多模态占位。分块预填充、命中前缀、MTP 草稿、抢占重入、输出跨界以及同一流式会话续写均保持首次格式。缺少最终长度的流式输入按首次提交的长度决定。当前没有在线迁移活跃请求的 KV。

## 物理页和调度

- [调度与映射](../oscar_ascend/integration/mixed_length.py)沿用同一个 BlockPool、请求页表、自由链表、引用计数、回收和写时复制队列。单线程调度器在一次请求相关的方法调用内选用对应 FULL 规格，在退出时恢复。升级 vLLM 时需复查这些调用点和线程模型。
- TP4 开启 APC 时，每个 FULL 层的物理页有 30720 字节 conv、393216 字节 SSM 和 393216 字节 padding。物理存储按三个区域分别排列。原生页在 SSM 和 padding 区分别存放 K、V，容量为 768 tokens。OSCAR 页在相同位置存放 INT2 数据和精确窗口，容量为 2304 tokens。模型和 KV backing 均只分配一次。每页仅由一个格式占用。
- TP8 复制 KV 头时，快照区放大到可容纳同一页的 K、V。默认窗口和 MTP3 下物理页由 545312 增到 605184 字节。原生每页 384 tokens，OSCAR 开启 APC 后每页 1152 tokens。此配置必须单独核算可用页数。
- 调度器和卸载组件使用物理 ID。worker 按行转换为 128-token 的内核块，跟随原生行交换与压缩。TP4 每个 BF16 页展开 6 块，每个 OSCAR 页展开 18 块。TP8 原生每页使用 3 块，跨过同页的另一半。
- 哈希从第一个块就区分格式，保留原有租户盐。相同内容跨格式不共享 FULL 或 GDN 状态。独立 APC 按各自的完整页边界命中。连接卸载时保留统一调度边界，TP4 为 2304 tokens。短前缀外部命中率可能下降。
- `OscarAscendStoreConnector` 复用原有 DDR/SSD transport 和 GDN 处理。原生 FULL 按物理页传两段 BF16，每个对象最多 16 层。OSCAR 继续使用 packed_v2。交换、恢复、TP 完整性检查及私有对象删除均保留格式。保持原有 `kv_both`、`kv_load_failure_policy=fail` 约束。

外存前缀发布时要求所有 TP rank 的完整数据就绪。回迁时先核对完整清单和前缀身份，再检查实际要读的对象。例如 TP4 本地已命中 2304 tokens，外存检查点为 4608 tokens，只需补齐后 2304 tokens 对应的 3 个 BF16 页或 1 个 INT2 页、INT2 路径的末端精确窗口，以及两条路径都需要的 4608 位置 GDN 状态。本地页的外存副本被淘汰不影响此次命中。任何 rank 缺少必要对象时，查找会继续尝试更短的检查点。已选中后才发生的必要对象丢失仍按 `kv_load_failure_policy=fail` 处理。

## 计算、图与 MTP

[Attention 分发](../oscar_ascend/integration/mixed_attention.py)在 FULL 层内部进行。纯短批调用 AscendAttentionBackendImpl，纯长批调用原有 OSCAR 算子。混合 eager 批次按完整请求拆分，连续部分使用切片，离散部分收集后写回原顺序。GDN、残差和采样顺序保持不变。

目标配置是主模型 `FULL_DECODE_ONLY`、MTP3 草稿 `enforce_eager=true`、单副本 TP4。草稿沿用主请求格式和虚拟块表。异步采样时含原生行的批次启用 Ascend 已有的长度修正，OSCAR 保留拒绝采样和槽位校验逻辑。实验性 request-window 存储与这个实现不兼容。

每个图尺寸仍区分原生、OSCAR 和混合三类，多请求图才需要混合路径。路由比例和顺序变化复用同一混合图。Eager 和 MTP 缓存按设备、流、路由和 CPU 查询边界复用索引，连续行直接切片。每轮更新有效槽位、长度和物理页表，避免引用上轮的接受位置。

### 统一解码算子

主模型混合 FULL 图在 V4、D256、GQA 比例不超过 8、每请求查询长度不超过 4 时使用统一读取。其它几何仍走原有双后端混合图。纯短批、纯长批、混合预填充和 MTP 草稿沿用各自的原始 Attention 后端。

1. 固定地址的掩码区分两类行。两套 KV 写入槽位互斥，填充保持负槽位。BF16 行先由原生 reshape_and_cache 写入。INT2 行在读取完旧窗口后写入。
2. `prepare_mixed_attention_tasks_out` 按请求边界分配任务。BF16 行使用类型 3，覆盖从第一个 token 到当前查询的因果范围。INT2 行保留 V4 的压缩历史、精确窗口和当前块三种来源。
3. `attention_cv_mixed_decode_out` 在同一轮 Cube/Vector 调度中直接读取两种格式。BF16 读取未旋转的 Q 和本行原生页，沿用 128-token 虚拟块映射。INT2 保持原旋转域。两类任务共用 FP32 累积和 LSE 合并缓冲区，无需为非参与行复制整张空页表。
4. `copy_validate_mixed_out` 在最终校验写回时为 BF16 行取合并值，为 OSCAR 行取逆旋转结果。旋转矩阵乘法仍按静态形状运行。混合图中 BF16 行的分块及归约顺序与原生 FIA 有区别，需检查生成结果、MTP 接受率和业务精度。

源代码由 `python tools/generate_mixed_decode.py` 从 V4 生成，`--check` 检查一致性。设备测试覆盖 q1、q4、跨页、重复图回放和交换路由，分别与 FP32 参考和原 V4 算子对比。当前主机仅完成 CPU 验证。

## 服务日志

`mixed-length-oscar-perf` 包含新算子。切换分支后在原昇腾环境执行 `pip install --no-build-isolation --no-deps -e .` 并重启。可在 `vllm serve` 日志中搜索 `MIXED_`。

| 记录 | 含义 |
| --- | --- |
| `MIXED_CONFIG` | TP0 加载的插件路径、配置文件、阈值和运行模式。`mode=all_oscar` 表示所有请求都使用 OSCAR。 |
| `MIXED_ROUTES` | 调度器每次汇总时打印累计注册数。来自请求上固定的路由标记，含未完成请求。对应统计 JSONL 的 `REQUEST_REGISTERED.mixed_route`。 |
| `MIXED_LATENCY` | 按请求固定路由分别汇总成功结束的非流式输入请求。TTFT 从调度器登记算到首次输出，TPOT 为首末输出间隔除以输出 token 数减一，再按请求平均。只有一个输出 token 时不计 TPOT。 |

正常请求不打印逐请求、批次、预填充、图捕获或回放明细。`MTP_DISCARD_BRIDGE` 仅由 TP0 在首次处理 OSCAR 后续草稿丢弃掩码时打印。`requests` 表示整批请求数，可能包含原生行。

生产路径已移除逐请求写入采样、回读和后台线程。不会输出旧版 `MIXED_KV` 采样告警。图输入地址、同一请求路由不变性和设备端错误状态仍会校验。

### 排查混合预填充

长请求的首次预填充与续块要分开看。拆分后按 OSCAR 子批的 CPU 长度上界和查询边界重新计算无历史后缀，同时保留设备端检查。续块及已有前缀仍需读取历史。对满足条件的批次，短解码查询可以单独执行。复用准备结果仅限同一前向上下文、同一流和同一个 OSCAR 子批对象。

`decode batches=0` 表示统计窗口内没有纯解码批次，同批仍可包含解码请求。对比纯短请求和混合负载下原生路径的 `MIXED_LATENCY`，观察长预填充对短请求的影响。聚合生成吞吐本身不能量化某个算子的耗时。

## 真机验收

先在已编译的目标环境运行真实设备对照测试。下面沿用仓库既有的测试环境变量和 configs/target.json 中的卡号，服务启动无需这些变量。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 OSCAR_RUN_NPU_TESTS=1 python -m pytest -q tests/test_mixed_perf.py
```

在同一组卡上依次启动上表三种服务。使用相同权重、TP、生成参数、图尺寸、最大长度和模型别名。用 `MIXED_ROUTES` 核对分流计数，确认服务没有设备端校验错误。可加 `--enable-prompt-tokens-details` 查看缓存 token 数。服务 URL 默认是 `http://127.0.0.1:1144`，模型别名默认是 `qwen3.8`。

依次在对应服务运行时执行下列采集命令，最后执行 compare。

```bash
python tools/verify_mixed_length.py run native native.json
python tools/verify_mixed_length.py run oscar oscar.json
python tools/verify_mixed_length.py run mixed mixed.json
python tools/verify_mixed_length.py compare native.json oscar.json mixed.json
```

自定义门限时，三条 `run` 命令都要追加相同的门限参数，例如 `--threshold 32768`。脚本需要门限至少为 2 才能构造非空短请求。`compare` 从报告读取门限。

脚本使用相同的嵌套 token ID 输入，默认覆盖 1024、16383、16384、16385，依次运行纯短、纯长、并发混排及重复请求。校验服务返回的实际输入长度，短请求按原生、长请求按全 OSCAR 逐 token 比对。输出不一致时报告首个差异位置并非零退出。报告中的 0、1 分别代表首次和重复运行。并发提交和分流汇总均无法证明长短请求命中同一执行批次。TTFT、TPOT 和生成吞吐是客户端观测值，包含传输开销与 MTP 成组返回影响。

还需开展以下独立检查。

1. 对照 eager 和图模式，反复交换长短请求比例及顺序，覆盖 q1、q4、MTP 拒绝、连续抢占、取消、重复前缀和跨界生成。检查无非法槽位、异步读旧页及异常 NaN。
2. 开启 README 的 connector。在可控内存压力下分别触发原生及 OSCAR 页的外存命中和私有交换。用卸载日志确认实际传输、恢复和清理，检查各 TP rank 的输出一致性。只重复请求可能一直命中 HBM。
3. 对同一负载记录预热后的吞吐、P50/P99 延迟、峰值 HBM、图捕获增量、实际可分配页数及 MTP 接受率。另以业务语料或长上下文任务评估准确率。边界脚本用于回归，不能代替业务精度或性能验收。
