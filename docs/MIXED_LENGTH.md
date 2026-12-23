# 单服务混合长度 KV 缓存

适用目标为本仓库固定的 vLLM 和 vLLM-Ascend v0.30.0、Qwen3.8-27B、BF16、GDN、128-token 内核块。当前实现通过 CPU 合约测试，尚未完成 Ascend 真机验收。

## 启动

在 `mixed-length-oscar` 分支按[安装说明](OSCAR_SERVE_GUIDE.md)安装插件，使用 [README 命令](../README.md)启动。保持一份模型、一个调度器、一套 KV 页池。每个 TP rank 管理自己对应的物理切片。

| 服务配置 | 首次输入 < 32768 tokens | 首次输入 ≥ 32768 tokens |
| --- | --- | --- |
| 省略 `--enable-oscar` | 原生 | 原生 |
| `--enable-oscar --oscar-config '{"mixed_length":false}'` | OSCAR | OSCAR |
| `--enable-oscar` 默认 candidate | 原生 | OSCAR |

也可把 `"mixed_length":true` 合入已有的 `--oscar-config`。绕过 CLI 自行提供 `OSCAR_TARGET_CONFIG` 的部署脚本需要在目标 JSON 内显式设置这个字段。原生请求仍与长请求共用服务初始化流程，需要完整的 OSCAR 算子和旋转权重。

按引擎首次收到的完整 prompt token 数判定，包含模板和多模态占位。分块预填充、命中前缀、MTP 草稿、抢占重入、输出跨界以及同一流式会话续写均保持首次格式。缺少最终长度的流式输入按首次提交的长度决定。当前没有在线迁移活跃请求的 KV。

## 物理页和调度

- [调度与映射](../oscar_ascend/integration/mixed_length.py)沿用同一个 BlockPool、请求页表、自由链表、引用计数、回收和写时复制队列。单线程调度器在一次请求相关的方法调用内选用对应 FULL 规格，在退出时恢复。升级 vLLM 时需复查这些调用点和线程模型。
- TP4 开启 APC 时，每个 FULL 层的物理页有 30720 字节 conv、393216 字节 SSM 和 393216 字节 padding。物理存储按三个区域分别排列。原生页在 SSM 和 padding 区分别存放 K、V，容量为 768 tokens。OSCAR 页在相同位置存放 INT2 数据和精确窗口，容量为 2304 tokens。模型和 KV backing 均只分配一次。每页仅由一个格式占用。
- TP8 复制 KV 头时，快照区放大到可容纳同一页的 K、V。默认窗口和 MTP3 下物理页由 545312 增到 605184 字节。原生每页 384 tokens，OSCAR 开启 APC 后每页 1152 tokens。此配置必须单独核算可用页数。
- 调度器和卸载组件使用物理 ID。worker 按行转换为 128-token 的内核块，跟随原生行交换与压缩。TP4 每个 BF16 页展开 6 块，每个 OSCAR 页展开 18 块。TP8 原生每页使用 3 块，跨过同页的另一半。
- 哈希从第一个块就区分格式，保留原有租户盐。相同内容跨格式不共享 FULL 或 GDN 状态。独立 APC 按各自的完整页边界命中。连接卸载时保留统一调度边界，TP4 为 2304 tokens。短前缀外部命中率可能下降。
- `OscarAscendStoreConnector` 复用原有 DDR/SSD transport 和 GDN 处理。原生 FULL 按物理页传两段 BF16，每个对象最多 16 层。OSCAR 继续使用 packed_v2。交换、恢复、TP 完整性检查及私有对象删除均保留格式。保持原有 `kv_both`、`kv_load_failure_policy=fail` 约束。

## 计算、图与 MTP

[Attention 分发](../oscar_ascend/integration/mixed_attention.py)在 FULL 层内部进行。纯短批调用 AscendAttentionBackendImpl，纯长批调用原有 OSCAR 算子。混合 eager 批次按完整请求拆分，连续部分使用切片，离散部分收集后写回原顺序。GDN、残差和采样顺序保持不变。

目标配置是主模型 `FULL_DECODE_ONLY`、MTP3 草稿 `enforce_eager=true`、单副本 TP4。草稿沿用主请求格式和虚拟块表。异步采样时含原生行的批次启用 Ascend 已有的长度修正，OSCAR 保留拒绝采样和槽位校验逻辑。实验性 request-window 存储与这个实现不兼容。

每个图尺寸区分原生、OSCAR 和混合三类，多请求图才需要混合路径。混合回放更新固定地址的掩码和槽位，屏蔽另一条路径的写操作，原生 FIA 的非参与行使用空页。图内两侧均有工作量。额外图、临时激活、混排开销和 BF16 页消耗都可能影响吞吐、峰值显存及并发容量。首次验证可将 capture sizes 缩小到 `[4,8,16,32]`，验收性能时三套配置应使用相同的尺寸集合。

## 查看请求的 KV 写入日志

若已用 `pip install -e .` 安装，拉取本分支后重启服务。混合服务自动输出以下日志，无需额外参数。可在服务日志中搜索 `MIXED_`。

| 记录 | 含义 |
| --- | --- |
| `MIXED_CONFIG` | TP0 加载的插件路径、配置文件、阈值和运行模式。`mode=all_oscar` 表示所有请求都使用 OSCAR。 |
| `MIXED_REQUEST` | TP0 收到新请求时的 ID、完整 prompt 长度和分流结果。 |
| `MIXED_BATCH` | 每种批类型首次构造真实 FULL Attention 元数据时的原生和 OSCAR 行数。 |
| `MIXED_ROUTES` | 调度器每次汇总时打印累计注册数。来自请求上固定的路由标记，含未完成请求。对应统计 JSONL 的 `REQUEST_REGISTERED.mixed_route`。 |
| `MIXED_PREFILL` | 混排预填充时主模型各子批 token 数、原生解码行数和 OSCAR 计算计划。`fresh_fia_tokens` 是可直接用 FIA 的无历史查询数，`cv_tokens` 是其余 OSCAR 查询数。两者均写入 INT2 历史页。 |
| `MIXED_KV` | 各 rank 自动记录请求对应的写入函数和有效槽位。 |
| `MIXED_GRAPH` | 按路由和图尺寸记录捕获、首次真实回放。 |
| `MIXED_LATENCY` | 按请求固定路由分别汇总成功结束的非流式输入请求。TTFT 从调度器登记算到首次输出，TPOT 为首末输出间隔除以输出 token 数减一，再按请求平均。只有一个输出 token 时不计 TPOT。 |

`ACL graph replay is active` 只能说明有图回放。`MTP_DISCARD_BRIDGE` 只在 OSCAR 参与的后续草稿步骤首次经过丢弃掩码处理时打印，`requests` 是整批请求数，可能含原生行。两者都无法证明单个请求的 KV 格式。

以下是 CPU 测试构造的一次混合批示例。两个请求的首轮采样分别有 1 和 5 个有效写入槽位。

```text
[oscar] MIXED_KV rank=0 req_id="s" prompt_tokens=32767 layer=full stage=target execution=eager batch=mixed route=native kv=BF16 writer=AscendAttentionBackendImpl.reshape_and_cache native_slots=1 oscar_slots=0 status=OK
[oscar] MIXED_KV rank=0 req_id="l" prompt_tokens=32768 layer=full stage=target execution=eager batch=mixed route=oscar kv=INT2 writer=store_aligned_int2_runs_out native_slots=0 oscar_slots=5 status=OK
```

- `MIXED_REQUEST` 记录分流决定。`MIXED_KV` 用当前批内的请求 ID 关联写入路径。每个 rank 按请求、主模型或 MTP、执行方式和批类型分别采样一次，记录首个 FULL 层。`prompt_tokens` 是完整输入长度，两个 `*_slots` 只统计这一步的非负槽位，排除填充及丢弃的草稿。
- `execution=eager` 取自实际返回的写入调用。原生检查 K、V 都是 BF16 且指向本层缓存，OSCAR 记录实际调用的 INT2 写入算子，名称随配置变化。`execution=replay` 关联该图捕获时的写入函数，回放返回后检查当前槽位缓冲区地址和有效槽位，混合图还检查输出掩码。启动捕获和预热不产生请求级成功记录。
- `status=OK` 表示采样的写入路径与输入长度一致。短请求只允许 `native_slots` 为正，长请求只允许 `oscar_slots` 为正。`MISMATCH` 提示路径或掩码不符，`NO_WRITE` 表示该行无有效槽位，`UNVERIFIED` 表示证据不足。后两者都不能作为成功证据。
- `kv=INT2` 描述 FULL 层的压缩历史 KV。OSCAR 仍使用精确窗口，当前计算也可以使用 BF16。日志不读取 KV 数值，不验证逐位内容、命中前缀的旧页或模型精度。槽位与掩码在当前流异步拷贝到锁页内存，由后台线程在拷贝完成后统计。日志可能晚于请求完成，按请求 ID 关联。队列满时会打印 `UNVERIFIED`。

### 排查混合预填充

长请求的首次预填充与续块要分开看。拆分后按 OSCAR 子批的 CPU 长度上界和查询边界重新计算无历史后缀，同时保留设备端检查。续块及已有前缀仍需读取历史。对满足条件的批次，短解码查询可以单独执行。复用准备结果仅限同一前向上下文、同一流和同一个 OSCAR 子批对象。

`decode batches=0` 表示统计窗口内没有纯解码批次，同批仍可包含解码请求。结合 `MIXED_PREFILL` 的原生解码行数及两条路径各自的 `MIXED_LATENCY` 判断长预填充对短请求的影响。聚合生成吞吐本身不能量化某个算子的耗时。

## 真机验收

在同一组卡上依次启动上表三种服务。使用相同权重、TP、生成参数、图尺寸、最大长度和模型别名。按上节检查请求级写入，再用 `MIXED_GRAPH` 确认各图尺寸的捕获和首次真实回放。可加 `--enable-prompt-tokens-details` 查看缓存 token 数。服务 URL 默认是 `http://127.0.0.1:1144`，模型别名默认是 `qwen3.8`。

依次在对应服务运行时执行下列采集命令，最后执行 compare。

```bash
python tools/verify_mixed_length.py run native native.json
python tools/verify_mixed_length.py run oscar oscar.json
python tools/verify_mixed_length.py run mixed mixed.json
python tools/verify_mixed_length.py compare native.json oscar.json mixed.json
```

脚本使用相同的嵌套 token ID 输入，覆盖 1024、32767、32768、32769，依次运行纯短、纯长、并发混排及重复请求。校验服务返回的实际输入长度，短请求按原生、长请求按全 OSCAR 逐 token 比对。输出不一致时报告首个差异位置并非零退出。报告中的 0、1 分别代表首次和重复运行。并发提交是否命中同一执行批次要通过服务日志确认。TTFT、TPOT 和生成吞吐是客户端观测值，包含传输开销与 MTP 成组返回影响。

还需开展以下独立检查。

1. 对照 eager 和图模式，反复交换长短请求比例及顺序，覆盖 q1、q4、MTP 拒绝、连续抢占、取消、重复前缀和跨界生成。检查无非法槽位、异步读旧页及异常 NaN。
2. 开启 README 的 connector。在可控内存压力下分别触发原生及 OSCAR 页的外存命中和私有交换。用卸载日志确认实际传输、恢复和清理，检查各 TP rank 的输出一致性。只重复请求可能一直命中 HBM。
3. 对同一负载记录预热后的吞吐、P50/P99 延迟、峰值 HBM、图捕获增量、实际可分配页数及 MTP 接受率。另以业务语料或长上下文任务评估准确率。边界脚本用于回归，不能代替业务精度或性能验收。
