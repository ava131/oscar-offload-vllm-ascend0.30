# vLLM 0.30 的 OSCAR 缓存卸载

本文以 Ascend 910B4 上的 Qwen3.8-27B 为例。通过 [vLLM 插件](OSCAR_SERVE_GUIDE.md) 启动时，单机稠密模型可用 DP1、2、4、8，TP 独立设置。每个引擎管理一个 TP 组，PP、PCP、DCP 均为 1。仓库脚本默认使用 TP4、DP1、MTP3、原生异步调度、16,384 token 批次预算和原生前缀缓存。插件复用 vLLM V1 connector 和 vLLM-Ascend 的 MemCache backend。MTP 卸载使用默认 SD 卷积状态布局，以便按已接受的 token 数读取连续的 conv 后缀；显式选择 DS 时会在初始化时报错。

## 启动

服务机需要可访问的 MemCache MetaService/Config Store、为各 TP worker 配置的 LocalService DRAM，以及 910B4 的 `device_rdma` 环境。已有部署可以直接加载现场 SDK 环境，指向已有的 `MMC_META_CONFIG_PATH`、`MMC_LOCAL_CONFIG_PATH`，再启动服务。使用插件安装时需自行准备 `memcache_hybrid`、MemFabric 和相关依赖。下面的配置工具在仓库根目录运行。

需新建配置时，将下列环境变量设为现场地址和容量。两个地址均使用 `tcp://主机:端口` 格式。`DRAM_GIB_PER_RANK` 是每个 LocalService 的容量。

```bash
python3 -m tools.memcache_config generate --output-dir "$MMC_CONFIG_DIR" \
  --meta-url "$META_URL" --config-store-url "$CONFIG_STORE_URL" \
  --dram-gib "$DRAM_GIB_PER_RANK"
source "$MMC_CONFIG_DIR/environment.sh"
```

需要自行运行 MetaService 时，在其所在主机以前台方式执行 `python3 -m tools.memcache_config serve-meta --config "$MMC_CONFIG_DIR/mmc-meta.conf"`。

推理机上安装插件后，按实验目的选择一组完整命令。

| 目的 | 插件开关 | 连接器 |
|---|---|---|
| [原生卸载对照](OSCAR_SERVE_GUIDE.md#native-offload) | 关闭 | `AscendStoreConnector` |
| [OSCAR 与卸载](OSCAR_SERVE_GUIDE.md#oscar-offload) | `--enable-oscar` | `OscarAscendStoreConnector`，角色 `kv_both` |
| [仅 OSCAR](OSCAR_SERVE_GUIDE.md#oscar-local) | `--enable-oscar` | 省略 `--kv-transfer-config` |

三组示例均使用端口 1144。OSCAR 卸载默认 `load_async=true`，每次 SDK 批量操作上限为 256 个对象，超时为 60 秒。原生卸载示例使用 `load_async=false`，做性能比较时应记录这个差异。旧脚本的设备、端口和校验问题见[启动入口](release_v030.md#启动入口)。

## 保存和恢复

- **请求抢占。** 在 worker 的物理页被复用前，按最近一次实际执行的 MTP 接受位置保存 FULL 页的 INT2 数据、精确窗口 K/V、位置标签，以及该位置对应的 GDN conv/SSM。各 TP rank 均完成后才可恢复该版本。私有请求的代际、版本及恢复确认用于管理页和对象的生命周期。
- **前缀复用。** 开启 APC 时，只发布可共同恢复 FULL/GDN 的已提交前缀。原生本地命中优先，外部命中可补充更长的联合前缀。模型、量化/旋转产物、布局和 TP 身份参与隔离；0.30 使用独立的布局版本。关闭 APC 时，活动请求的抢占卸载仍可工作。
- **回载。** 每个 worker 将字节读入 v0.30 分配的新物理页。异步模式下，等待接收完成的请求不参与计算，其他就绪请求可继续运行。原生接收完成机制汇聚各 rank 的回执后，请求从已提交位置继续执行。私有交换对象在恢复或请求退役后回收，共享前缀由缓存管理。已选定的活动快照若被存储驱逐或传输失败，会显式报错。

该路径不在连续 decode 的每个 token 上把整段历史转存到主机，也不改变 attention 的 INT2 读取和 BF16 计算。它能否提高吞吐，取决于工作负载的抢占和外部前缀复用，以及传输所用时间。

`load_async` 控制回载。保存快照和读取已提交状态仍有同步点，不能据此推断传输完全隐藏在计算中。实现见[连接器](../oscar_ascend/offload/connector.py)和[状态跟踪](../oscar_ascend/offload/state.py)。

## 如何判断卸载是否生效

| 日志 | 能确认的事件 | 还需核对 |
|---|---|---|
| `KV_OFFLOAD_READY` | 连接器完成初始化 | 副本、TP 组和命名空间是否符合预期 |
| `KV_OFFLOAD_PREFIX_PUBLISHED` | 调度侧收齐 TP 回执并发布前缀索引 | 后续请求是否读取了这个前缀 |
| `KV_OFFLOAD_RESTORE … kind=prefix` | 对应 rank 已读回共享前缀 | 同一请求各 rank 的 `tokens`、`dp_index` 是否一致，随后是否正常出 token |
| `KV_OFFLOAD_SWAP_SAVE` | 对应 rank 已保存抢占快照 | 是否有同请求、同代际和版本的回载 |
| `KV_OFFLOAD_RESTORE … kind=swap` | 对应 rank 已读回私有快照 | 所有 TP 分片是否齐全，恢复后生成是否正确 |

**`External prefix cache hit rate` 为 0.0% 时**，先分开看两条路径。vLLM 0.30 单独统计抢占请求的缓存活动。即便发生了 `kind=swap`，普通请求的外部前缀命中率仍可能为零。单次打印也可能受统计窗口和舍入影响。

1. 先查 `PREFIX_PUBLISHED`。启用 APC 后，连接器只在该步没有调度推测 token 且恰好结束于可发布的联合检查点时安排发布。很短的 prompt 可能没有可发布边界。已存在完整副本时会跳过重复写入。
2. 再查复用请求是否允许读取前缀，是否仍有超过本地命中长度的外部检查点。若本地缓存已经覆盖了可读范围，连接器不再查询更短的前缀。
3. 有发布但没有 `kind=prefix` 时，核对实际 token 前缀、模型与旋转产物、命名空间及各 TP 分片是否仍在。受控验证时只重置本地前缀，保留外部索引。`reset_cache()` 会切换外部前缀视图，之前发布的索引会对新查询不可见。
4. 最后按 `request`、`dp_index` 和 `rank` 汇总回载日志，对比同输入、相同采样参数下的输出。`tokens` 表示恢复到的位置，外部新增命中量还要扣除已在本地命中的部分。

### 可读前缀的上限

以 TP4、MTP3、`align`、FULL 页长 2,304 为例。[检查点策略](../oscar_ascend/integration/prefix_checkpoint.py)先保留最后一个 token 重新计算 logits，再向下取整到整页。当 FULL 组满足 `use_eagle` 且协调器没有跳过丢块时，还要回退一页。启用 `kv_both` 可能改变这个条件。

| prompt 长度 | 不回退末页 | 回退一页 |
|---:|---:|---:|
| 5,000 | 4,608 | 2,304 |
| 32,768 | 32,256 | 29,952 |

这些值是查找上限。是否实际命中还取决于检查点是否发布、完整且比本地命中更长。

## 验证

主机回归使用固定 v0.30 源码中的调度和 GDN 状态函数，覆盖物理页重映射、不同 MTP 接受长度、TP 回执、元数据 IPC、取消和清理。字节测试使用 CPU 张量和内存存储替身。

设备探针的设计目标是经真实 MemCache 在不同 NPU 地址间写入和读回六种字节分量，并检查 TP 完整性、缺键和清理。短服务探针按实际测得的页池容量触发原生抢占，比较恢复前后生成的 token ID；前缀场景还要求本地重置成功并从四个 rank 日志得到外部恢复证据。结果写入部署日志目录下的 `kv-offload.json` 和 `kv-offload-service/result.json`。直接运行 `vllm serve` 不执行这些探针。探针说明只描述检查内容，当前提交还需要对应的真机结果。
