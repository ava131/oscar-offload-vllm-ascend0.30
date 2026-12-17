# OSCAR Offload 存储与吞吐优化说明及日志验收指南

本文档面向人工排查与自动化测试 Agent，说明本次在 `oscar-release-vllm-0.30.0` 分支上落地的 OSCAR Offload 存储/Layout/发布策略改造、预期容量收益，以及如何通过服务端日志逐项验证改动是否生效。

> **设计原则**：零新增环境变量或 CLI 开关，保持原有框架与启动方式完全不变；通过将对象 key 升级为 `oscar-kv-v2:`、索引 key 升级为 `oscar-kv-index-v4:`，与 MemCache 中可能残留的旧版 `v1`/`v3` 缓存自然隔离。

---

## 一、本次改动清单（4 项核心优化）

| 编号 | 改动内容 | 涉及文件 | 解决的问题 |
|---|---|---|---|
| **1** | **仅在 `terminal` 和显式 `shared_prefix_boundary` 发布前缀** | `oscar_ascend/offload/connector.py` | 取消 6,912-token 中间 checkpoint 盲发，消除 4~10 倍 GDN 冗余快照与高并发写放大 |
| **2** | **FULL 页内容寻址去重 + 写入前存在性跳过 + 容忍并发 `-3006`** | `oscar_ascend/offload/plans.py`<br>`oscar_ascend/offload/connector.py`<br>`oscar_ascend/offload/transport.py` | 启用 `page_hashes` 与确定性 `prefix/data/prefix/state/<digest>`；共享前缀页自动跳过写入；DP0/DP1 并发写同一不可变 key 时 `-3006` 视为成功而不毒化 transport，消除孤儿垃圾 |
| **3** | **共享前缀仅保存端点 BF16 精确窗口（Page 0 `sink` + 尾页 `recent`）** | `oscar_ascend/offload/layout.py`<br>`oscar_ascend/offload/plans.py`<br>`oscar_ascend/offload/connector.py` | 裁掉全部非首页死零 `sink(64)` 及中间页未使用的 `recent(259)` BF16 窗口，单条 64K 窗口卸载量从 ~140~151 MiB 压到 **5.40 MiB**；私有抢占 swap 仍保留全页完整窗口确保任意非对齐位置 100% 精确恢复 |
| **4** | **按层打包大 Key（`packed_v2`）** | `oscar_ascend/offload/plans.py`<br>`oscar_ascend/offload/connector.py` | 17 层 FULL 同一逻辑页打包为 1 个 `full_packed` key（5.38 MiB/key，17 段）；Page 0 `sink`（1.07 MiB）和尾页 `recent`（4.33 MiB）各 1 个 key；48 层 GDN 按 16 层分 3 组打包（6.47 MiB/key，加载 32 段对齐原生 AscendStore）；单条 64K key 数从 **572~3,731** 降到 **31 个/卡**，彻底消除小 key slab 碎片与 SSD 小文件压力 |

---

## 二、容量与对象数预期对照（Qwen3.8-27B / TP4 / BF16 / MTP3）

以每卡 `24 GB`（`22.35 GiB`）SSD `dir_store` 硬上限、**74 条唯一 64K 前缀** 为基准：

| 场景（单 TP rank / 单卡） | 改造前（64K 实测） | 改造后（`packed_v2`） | 降幅 |
|---|---:|---:|---:|
| **单条 64K（实测均值 26 页 = 59,904 tok）** | ~922.8 MiB *(含 4.6 次重写)* | **164.66 MiB** | **-82.2% (5.6×)** |
| **单条 64K（满 28 页 = 64,512 tok）** | ~832 ~ 1,952 MiB | **175.42 MiB** | **-78.9% ~ -91.0%** |
| **单条 32K（14 页 = 32,256 tok）** | ~254 ~ 561 MiB | **100.11 MiB** | **-60.6% ~ -82.2%** |
| **74 条唯一 64K 总占用（26 页均值）** | ~66.7 GiB *(71.6 GB，远超 24 GB)* | **11.90 GiB *(12.78 GB)*** | **占 24 GB 的 53%（且可进 16 GB DRAM）** |
| **74 条唯一 64K 总占用（满 28 页）** | ~60 ~ 141 GiB | **12.68 GiB *(13.61 GB)*** | **占 24 GB 的 57%（仍可进 16 GB DRAM）** |
| **单条 64K（26 页）每卡 Key 数** | 572 ~ 3,731 个 | **31 个** *(26 packed + 1 sink + 1 recent + 3 GDN)* | **-94.6% ~ -99.2%** |
| **单条 64K（26 页）TP4 Manifest 大小** | ~177 KiB *(2,288 keys)* | **~9.8 KiB** *(124 keys)* | **-94.5%** |

---

## 三、新增与更新日志逐条说明（测试验收标准）

### 日志 1：启动就绪标识 `[oscar] KV_OFFLOAD_READY`（已更新）

* **日志样例**：
  ```text
  [oscar] KV_OFFLOAD_READY backend=memcache namespace=<64-hex> rank=0 groups=4 layout=packed_v2(full_packed+endpoint_window+gdn_chunk16) publish_policy=terminal_and_junction graph_addresses=fixed load_async=true dp_index=0
  ```
* **功能**：在 worker 注册 KV cache 完成后打印一次，确认新版本代码与新布局已加载生效。
* **验收预期**：
  * 必须包含 `layout=packed_v2(full_packed+endpoint_window+gdn_chunk16)`；
  * 必须包含 `publish_policy=terminal_and_junction`；
  * DP2 × TP4 场景下，DP0 和 DP1 共 8 个 worker 均输出该行，且所有 rank 的 `namespace` 一致。

---

### 日志 2：前缀卸载写入明细 `[oscar-offload] PREFIX_SAVE`（新增）

* **日志样例**：
  ```text
  [oscar-offload] PREFIX_SAVE dp_index=0 rank=0 tokens=59904 pages=26 keys_total=31 keys_written=31 keys_skipped=0 bytes_total=172660632 bytes_written=172660632 packed_bytes=146644992 window_bytes=5666712 gdn_bytes=20348928
  ```
  *(注：仅在每个 DP 组的 `rank=0` 打印，避免 4× 刷屏；TP4 各 rank 几何和字节数完全一致。)*
* **字段说明**：
  * `dp_index` / `rank`：DP 副本号与 TP rank（固定 `rank=0`）。
  * `tokens` / `pages`：本次发布检查点的 token 数与 FULL 物理页数（`pages = tokens / 2304`）。
  * `keys_total`：该检查点单卡总对象 key 数（`pages + 1(sink) + 1(recent) + 3(GDN) = pages + 5`）。
  * `keys_written` / `keys_skipped`：本次实际调用 `put` 写入的 key 数 / 写入前 `exists` 命中而跳过的已有 key 数。
  * `bytes_total` / `bytes_written`：该检查点单卡总字节数 / 本次实际通过 DMA 写入的字节数。
  * `packed_bytes`：所有 FULL 页 INT2 `packed` 字节总计（`pages × 17 × 331,776 B`）。
  * `window_bytes`：端点 BF16 精确窗口字节总计（Page 0 `sink` + 尾页 `recent`，与 `pages` 无关，**恒定不变**）。
  * `gdn_bytes`：3 个 GDN 打包块（48 层 `conv + ssm`）字节总计（**恒定不变**）。
* **验收预期（Qwen3.8-27B TP4）**：

| 检查点长度 | `pages` | `keys_total` | `packed_bytes` | `window_bytes` *(恒定)* | `gdn_bytes` *(恒定)* | `bytes_total` |
|---|---:|---:|---:|---:|---:|---:|
| **32K (14 页 = 32,256)** | `14` | `19` | `78,962,688` *(75.30 MiB)* | **`5,666,712`** *(5.40 MiB)* | **`20,348,928`** *(19.41 MiB)* | **`104,978,328`** *(100.11 MiB)* |
| **64K 均值 (26 页 = 59,904)** | `26` | `31` | `146,644,992` *(139.85 MiB)* | **`5,666,712`** *(5.40 MiB)* | **`20,348,928`** *(19.41 MiB)* | **`172,660,632`** *(164.66 MiB)* |
| **64K 满页 (28 页 = 64,512)** | `28` | `33` | `157,925,376` *(150.61 MiB)* | **`5,666,712`** *(5.40 MiB)* | **`20,348,928`** *(19.41 MiB)* | **`183,941,016`** *(175.42 MiB)* |

* **关键验证点**：
  1. `window_bytes` 必须恒为 **`5666712`**（约 5.40 MiB），绝不能随页数增长到 140+ MiB；
  2. `keys_total` 必须为 **`pages + 5`**（如 26 页对应 `31`，28 页对应 `33`），绝不能是几百上千；
  3. 存在共享前缀或重复写入时，`keys_skipped > 0` 且 `bytes_written < bytes_total`；
  4. **无任何 `-3006` 导致的 `TransferError` 或 worker transport 毒化报错**。

---

### 日志 3：前缀外部回载明细 `[oscar-offload] PREFIX_LOAD`（新增）

* **日志样例**：
  ```text
  [oscar-offload] PREFIX_LOAD dp_index=0 rank=0 tokens=59904 local_tokens=0 keys_loaded=31 bytes_loaded=172660632 packed_bytes=146644992 window_bytes=5666712 gdn_bytes=20348928 load_async=true
  ```
  *(注：仅在每个 DP 组的 `rank=0` 且外部前缀恢复成功后打印。)*
* **字段说明**：
  * `tokens`：本次外部命中的总前缀 token 数。
  * `local_tokens`：本地 HBM 已命中的 token 数（外部仅需补载 `[local_tokens, tokens)`）。
  * `keys_loaded` / `bytes_loaded`：实际从 MemCache 拉回的 key 数与总字节数。
  * `packed_bytes` / `window_bytes` / `gdn_bytes`：各类对象实际回载字节数。
* **验收预期**：
  * 当 `local_tokens=0`（纯外部命中 26 页）时：`keys_loaded=31`、`bytes_loaded=172660632`、`window_bytes=5666712`（与 `PREFIX_SAVE` 完全一致）；
  * 当 `local_tokens > 0`（本地 HBM 已命中前 `k` 页，如 `k >= 1`）时：自动跳过 Page 0 的 `sink` 和前 `k` 页 `packed`，此时 `window_bytes=4543776`（仅尾页 `recent`，约 4.33 MiB），`keys_loaded = (pages - k) + 1 + 3`；
  * 每次 `PREFIX_LOAD` 之后推理正常完成、无 attention `error=4` 或精度异常。

---

### 日志 4：检查点发布事件 `[oscar] KV_OFFLOAD_PREFIX_PUBLISHED`（已有，行为已变化）

* **日志样例**：
  ```text
  [oscar] KV_OFFLOAD_PREFIX_PUBLISHED tokens=59904 dp_index=0
  ```
* **验收预期（对比改造前）**：
  * **改造前**：每条 64K 会刷 4~10 条（`6912`, `9216`, `16128`, `32256`, `48384`, `59904`），305 条请求合计 1,401 次发布。
  * **改造后**：每条唯一 64K prompt **只发布 1 次 `terminal`**（即 `59904` 或 `62208` 等对应 prompt 长度的终点对齐边界；除非请求显式设置了 `shared_prefix_boundary`），**不再出现 `6912`、`16128`、`32256`、`48384` 等无意义中间发布**；第 2~5 轮重复请求直接命中外部缓存，不再重新发布（整轮 74 条唯一 prompt × 5 轮，每 DP 发布总数应接近 `<= 74` 次，而非 700+ 次）。

---

### 日志 5：周期汇总统计 `[oscar-offload] PC_SUMMARY`（已有）

* **日志样例**：
  ```text
  [oscar-offload] PC_SUMMARY dp_index=0 lookups=153 ext_hits=110 ext_tokens=6589440 local_covered=0 index_miss=43 payload_missing=0 terminal_zero=0 bypasses=0 policy_none=0 swap_resumes=0 scheduled=43 published=43 deduped=0
  ```
* **验收预期（64K 80hit / 74 条 × 5 轮）**：
  * `payload_missing`：应从改造前的 `212 + 190 = 402` 降至 **接近 0**（不再发生“索引还在、数据已被淘汰”）；
  * `ext_hits` & `ext_tokens`：从改造前的 `1` 次（0.6%）显著拉升至接近理论命中率（与 32K 80hit 表现同量级，约 70%~80%）；
  * `published`：每 DP 仅约 `<= 74`（而非改造前的 `705 / 692`）。

---

### 日志 6：MemCache 侧 `DirStore ReclaimActive`（外部组件日志）

* **验收预期**：
  * 改造前：336 次 `DirStore periodic reclaim finished: total≈25.6GB`。
  * 改造后：74 条唯一 64K 单卡仅占 **~12.8 GB**（24 GB 上限的 53%），**整轮压测预期 `ReclaimActive` 次数为 0**（或不再出现持续周期回收）。

---

## 四、给测试 Agent 的一键日志检查命令

假设服务端日志路径为 `LOG=/workspace/server_logs/64k_80hit_oscar_server.log`：

```bash
# 1. 确认新版本 packed_v2 布局与 terminal_and_junction 策略已生效
grep "KV_OFFLOAD_READY" "$LOG" | grep -E "packed_v2.*terminal_and_junction"

# 2. 抽查 PREFIX_SAVE：确认 keys_total=pages+5、window_bytes=5666712、bytes_total≈172MB(26页)
grep "\[oscar-offload\] PREFIX_SAVE" "$LOG" | head -n 10

# 3. 抽查 PREFIX_LOAD：确认外部命中正常回载且字节数匹配
grep "\[oscar-offload\] PREFIX_LOAD" "$LOG" | head -n 10

# 4. 检查发布 token 分布：应全部集中在各请求 terminal（如 59904/62208），不再有 6912/16128/32256/48384
grep "KV_OFFLOAD_PREFIX_PUBLISHED" "$LOG" | sed -E 's/.*tokens=([0-9]+).*/\1/' | sort -n | uniq -c

# 5. 查看各 DP 最终 PC_SUMMARY：核对 ext_hits 提升、payload_missing≈0、published 显著下降
grep "\[oscar-offload\] PC_SUMMARY" "$LOG" | tail -n 4

# 6. 检查 MemCache DirStore 回收次数（预期 0）及是否有任何 offload/attention 报错
grep -c "ReclaimActive" "$LOG" || true
grep -E "TransferError|OffloadLifecycleError|OscarReadinessError|error=4|-3006" "$LOG" | head -n 20
```

---

## 五、边界与注意事项

1. **私有抢占 Swap 与共享前缀的区别**：
   * 共享前缀（`version=0`）采用 `full_packed` + 端点 `sink/recent` + GDN 16 层分块打包；
   * 抢占 Swap（`version>0`）同样采用按层打包大 key（减少 key 数与清理耗时），但保留全部物理页完整窗口，确保任意非对齐抢占位置 100% 精确恢复，且恢复后立刻通过 `remove_swap` 删除，不常驻 24 GB 前缀池。
2. **关于多轮短共享前缀的边界说明**：
   * 对于完整 prompt 复用（以及显式标记了 `shared_prefix_boundary` 的前缀复用），外部恢复进 HBM 的请求只在 checkpoint 终点页有 GDN 缓存块，后续请求不会命中无窗口的中间页，安全无 `error=4` 风险；
   * 如果后续测试在 HBM 高压淘汰环境下出现多轮短前缀局部命中触发 attention `error=4`，可通过本指南中的 `PREFIX_LOAD` 日志与 `error=4` 关键字第一时间定位。
