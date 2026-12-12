# vLLM 0.30 的 OSCAR 缓存卸载

本文以 Ascend 910B4 上的 Qwen3.8-27B 为例。通过 [vLLM 插件](OSCAR_SERVE_GUIDE.md) 启动时，单机稠密模型可用 DP1、2、4、8，TP 独立设置。每个引擎管理一个 TP 组，PP、PCP、DCP 均为 1。仓库脚本默认使用 TP4、DP1、 MTP3、原生异步调度、16,384 token 批次预算和原生前缀缓存。插件复用 vLLM V1 connector 和 vLLM-Ascend 的 MemCache backend。MTP 卸载使用默认 SD 卷积状态布局，以便按已接受的 token 数读取连续的 conv 后缀；显式选择 DS 时会在初始化时报错。

## 启动

服务机需要可访问的 MemCache MetaService/Config Store、为各 TP worker 配置的 LocalService DRAM，以及 910B4 的 `device_rdma` 环境。已有部署可以直接加载现场 SDK 环境，指向已有的 `MMC_META_CONFIG_PATH`、`MMC_LOCAL_CONFIG_PATH`，再启动服务。安装阶段优先使用当前 Python 可见的 `memcache_hybrid`；使用厂商环境时也可显式设置 `OSCAR_OFFLOAD_SDK_SOURCE=installed`。

需新建配置时，将下列环境变量设为现场地址和容量。两个地址均使用 `tcp://主机:端口` 格式。`DRAM_GIB_PER_RANK` 是每个 LocalService 的容量。

```bash
python3 -m tools.memcache_config generate --output-dir "$MMC_CONFIG_DIR" \
  --meta-url "$META_URL" --config-store-url "$CONFIG_STORE_URL" \
  --dram-gib "$DRAM_GIB_PER_RANK"
source "$MMC_CONFIG_DIR/environment.sh"
```

需要自行运行 MetaService 时，在其所在主机以前台方式执行 `python3 -m tools.memcache_config serve-meta --config "$MMC_CONFIG_DIR/mmc-meta.conf"`。在推理机上选择启动入口：

| 用途 | 命令 |
|---|---|
| 直接启动，启用卸载 | `bash scripts/install_serve.sh --variant candidate` |
| 运行实际 TP4 传输和短服务探针，通过后启动 | `bash scripts/install_probe_serve.sh --variant candidate` |
| 同一 OSCAR candidate 关闭卸载 | `bash scripts/install_serve.sh --variant candidate --no-kv-offload` |

默认设备 0–3、端口 8989。直启可追加 `--rear-cards` 使用 4–7 和 7878。目标配置的 `kv_offload.load_async` 默认为 true，每次 SDK 批量操作上限为 256 个对象，超时为 60 秒。

## 保存和恢复

- **请求抢占。** 在 worker 的物理页被复用前，按最近一次实际执行的 MTP 接受位置保存 FULL 页的 INT2 数据、精确窗口 K/V、位置标签，以及该位置对应的 GDN conv/SSM。各 TP rank 均完成后才可恢复该版本。私有请求的代际、版本及恢复确认用于管理页和对象的生命周期。
- **前缀复用。** 开启 APC 时，只发布可共同恢复 FULL/GDN 的已提交前缀。原生本地命中优先，外部命中可补充更长的联合前缀。模型、量化/旋转产物、布局和 TP 身份参与隔离；0.30 使用独立的布局版本。关闭 APC 时，活动请求的抢占卸载仍可工作。
- **回载。** 每个 worker 将字节读入 v0.30 分配的新物理页。异步模式下，等待接收完成的请求不参与计算，其他就绪请求可继续运行。原生接收完成机制汇聚各 rank 的回执后，请求从已提交位置继续执行。私有交换对象在恢复或请求退役后回收，共享前缀由缓存管理。已选定的活动快照若被存储驱逐或传输失败，会显式报错。

该路径不在连续 decode 的每个 token 上把整段历史转存到主机，也不改变 attention 的 INT2 读取和 BF16 计算。它能否提高吞吐，取决于工作负载的抢占和外部前缀复用，以及传输所用时间。

## 验证

主机回归使用固定 v0.30 源码中的调度和 GDN 状态函数，覆盖物理页重映射、不同 MTP 接受长度、TP 回执、元数据 IPC、取消和清理。字节测试使用 CPU 张量和内存存储替身。

设备探针经真实 MemCache 在不同 NPU 地址间写入和读回六种字节分量，并检查 TP 完整性、缺键和清理。短服务探针按实际测得的页池容量触发原生抢占，比较恢复前后生成的 token ID；前缀场景还要求本地重置成功并从四个 rank 日志得到外部恢复证据。结果写入部署日志目录下的 `kv-offload.json` 和 `kv-offload-service/result.json`。直接启动跳过这些探针。
