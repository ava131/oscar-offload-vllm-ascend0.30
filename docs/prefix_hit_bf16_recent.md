# 32K 请求命中约 16K 前缀后，recent 窗口的 BF16 KV 来自哪里？

**新请求直接复用旧请求在 INT2 量化前保存的 BF16 K/V。** 在 `perf`（`codex/oscar-perf-profile@fb1a507`）上，本地命中后按页表读取这些值。在 `references/oscar`（`53dd817`）上，如果命中外部快照，卸载组件会把保存的 BF16 K/V 原样搬回目标页。两条路径都无需从 INT2 重建 recent 窗口。[perf 写入入口](../oscar_ascend/integration/official_math.py#L55-L78) · [参考实现的搬运分量及类型](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/oscar_ascend/offload/layout.py#L169-L184)

## 旧请求已经走到 32K，为什么还留着 16K 附近的 BF16？

FULL 注意力层写缓存时，会将旋转后的 BF16 K/V 写入对应物理页的窗口，同时生成压缩历史使用的 INT2 数据。每个物理页有自己的窗口槽和页内位置标记（`tags`）。旧请求继续写后面的页时，先前完整页的页尾 BF16 仍随该页保留。只要新请求取得该页的有效引用，就可以从这个页尾继续计算。GDN 检查点保存同一前缀边界的卷积和 SSM 状态，供 GDN 层续算；FULL 注意力层的 recent K/V 来自 FULL 页。[页内 BF16 写入与位置标记](../csrc/kernels/store_aligned_int2.cpp#L170-L184) · [按页读取窗口](../csrc/kernels/attention_cv_official_perf_cluster16.cpp#L730-L783) · [GDN 与 FULL 联合命中条件](prefix_checkpoint_retention_20261023.md)

## 新请求的第一个 token 会读哪些位置？

假设两个请求都长 32,768 个 token，调度器已确认可复用的前缀长度为 `C`。为说明下标，先取 `C = 16,384`，使用配置中的 `sink = 64` 和 `recent = 256`。下表按从 0 开始的位置编号，区间左闭右开。[窗口配置](../configs/target.json#L73-L74) · [prefill 的窗口分界](../csrc/kernels/attention_official_tasks.cpp#L145-L154)

| 第一个新 token 可见的位置 | 数量 | FULL 注意力读取的数据 |
| --- | ---: | --- |
| `[0, 64)` | 64 | 已保存的 BF16 sink K/V |
| `[64, 16,129)` | 16,065 | 压缩历史，在注意力计算时按块读取并反量化 INT2 |
| `[16,129, 16,384)` | 255 | 命中页的 recent 窗口，直接读取量化前保存的 BF16 K/V |
| `16,384` | 1 | 新请求本轮 prefill 刚算出的 BF16 K/V |

对第一个新 token，recent 的起点是 `C + 1 − 256 = 16,129`。因此窗口中有 **255 个已缓存 token，加上 1 个当前 token**。同一轮 prefill 内，已缓存部分的精度分界保持固定，后续新 token 按因果顺序访问本轮新算出的 K/V。[注意力读取与因果边界](../csrc/kernels/attention_cv_official_perf_cluster16.cpp#L920-L966)

## 旧 32K 请求什么时候能提供这个命中？

| 命中路径 | 实际可用的前缀 | 命中后如何取得 recent BF16 |
| --- | --- | --- |
| `perf` 本地前缀缓存 | FULL 页仍可读，且同一对齐位置的所有 GDN 组都有可用检查点 | 新请求通过自己的页表引用共享 FULL 页，读取页内 BF16 窗口 |
| `references/oscar` 外部卸载恢复 | 相同前缀和边界已有发布完成的共享快照，各 TP rank 所需数据齐全 | 将 FULL 页的 `packed`、`window_k`、`window_v`、`tags` 按原格式恢复到分配的目标页，同时恢复对应边界的 GDN 状态 |

**共享了多少输入，只决定可能命中的上限。** 例如，联合边界若按 2,304 个 token 对齐，共享 16,384 个 token 时，范围内最大的对齐位置是 `7 × 2,304 = 16,128`。只有该处的页和状态可用，才能以 `C = 16,128` 续算。此时第一个新 token 位于 16,128，读取的旧 recent 区间相应变为 `[15,873, 16,128)`。[对齐计算](../oscar_ascend/integration/prefix_checkpoint.py#L119-L132) · [工程中的 2,304 对齐实例](prefix_checkpoint_retention_20261023.md)

**外部快照还取决于发布时机。** `references/oscar` 只发布每个 prompt 最后一个可读的联合检查点。一个 32K 旧请求经过 16K，并不会因此在外部存储中留下独立的 16K 检查点。如果本地该边界的 GDN 状态已被回收，外部恢复就需要另一个请求曾在同一前缀边界发布过完整快照。[发布条件](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/oscar_ascend/offload/connector.py#L464-L475) · [外部命中查找](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/oscar_ascend/offload/connector.py#L387-L412)

## BF16 什么时候释放？释放后前缀缓存还能命中多少？

**旧请求结束后，新请求仍可能命中原来的全部前缀。** 本地 BF16 窗口是预分配 FULL 页上的内存视图。请求结束时归还页引用，显存仍属于 KV 池，直到池的底层存储释放。引用数降到零后，分配器可以把页分给别的请求。在旧哈希仍有效、页尚未复用时，新请求也可以通过前缀命中重新取得该页。[窗口的内存布局](../oscar_ascend/lifecycle.py#L82-L104) · [原生页引用与释放](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/block_pool.py#L402-L441)

沿用上面的例子，假设 32K 新请求原本可在本地命中 **16,128** 个 token。不同阶段的结果如下。

| 发生了什么 | BF16 窗口和本地命中如何变化 |
| --- | --- |
| 旧请求继续写同一张尾页 | recent 的物理槽按页内位置循环使用，容量为 `recent_tokens + speculative_tokens`。后来的写入可覆盖同页较早的 BF16 行，这些较早位置仍有 packed INT2。进入下一张页后，后续写入使用新页的槽，已填满的旧页保留自己的页尾。因此窗口滚动本身不会撤销旧完整页的前缀命中。[槽位计算](../oscar_ascend/lifecycle.py#L37-L46) · [页内写入](../csrc/kernels/store_aligned_int2.cpp#L168-L184) |
| 旧请求结束，所需 FULL 页哈希和 GDN 检查点仍可查到 | 仍可命中 **16,128**。即使旧请求是最后一个引用者，只要新请求在旧映射被撤销前到达，就可以重新使用同一份 BF16 页尾。另一个请求仍持有引用的共享页会继续保留。[原生共享与释放用例](../tests/test_prefix_caching.py#L107-L136) |
| 分配器回收了命中所需的 FULL 页并将它分配给其他内容，或该边界的 GDN 检查点已丢失 | 页复用前会先移除旧哈希。若没有其他有效副本，16,128 这个联合边界失效。新请求取仍完整的最长对齐前缀。例如 **13,824** 边界仍可用时就从那里续算，若无可用边界则本地命中 **0**。成功重置本地前缀缓存也会清除旧哈希。[驱逐与物理页复用](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/block_pool.py#L344-L391) · [重置与部分命中用例](../tests/test_prefix_caching.py#L129-L162) |

本地日志的 `Prefix cache hit rate` 按调度器查到的 token 数计账。上例中，若新请求实际只命中 13,824，它给本地统计增加 **13,824 个命中 token、32,768 个查询 token**。回收动作只影响之后的查找，已经记入统计的旧命中不会被扣回。[本地命中计数](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L216-L236)

**如果只把 BF16 内容清掉，却留下有效的页哈希，会怎样？** 这是数据损坏场景。调度器按块哈希和缓存组查找，仍可能记为命中。注意力核稍后读取 recent 行时，若位置标签不符，会记录错误码 4。如果只把 K/V 改为零而保留正确标签，零也是有限值，可以通过这两项检查，进而影响计算结果。两个场景都没有从 INT2 补回 BF16 的路径。[哈希查找](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/block_pool.py#L184-L209) · [窗口标签和数值检查](../csrc/kernels/attention_cv_official_perf_cluster16.cpp#L754-L784)

### 本地页被回收后，外部快照还能补回吗？

`references/oscar` 的共享快照有独立的生命周期。旧请求结束后，已发布的共享页仍可驻留在 MemCache 中。存储端可以在容量压力下驱逐这些页。每个 rank、每个 FULL 层的一页将 packed INT2、BF16 K、BF16 V 和 tags 合为**一个存储对象**，正常驱逐的单位是整个对象。重置外部前缀缓存会切换后续查找使用的索引视图，旧对象的字节可能仍然驻留。[FULL 页的打包单位](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/oscar_ascend/offload/connector.py#L579-L593) · [共享对象的重置与驱逐](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/docs/kv_offload_20261109.md#L159-L173)

| 外部页的状态 | 对本次请求的影响 |
| --- | --- |
| 本地只命中较短前缀，外部仍有匹配的更长完整快照 | 已命中的本地前缀继续使用，外部补回缺少的 FULL 页和边界对应的 GDN 状态。恢复的 recent 仍是快照中保存的 BF16。[恢复计划与页范围](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/oscar_ascend/offload/connector.py#L579-L605) |
| 外部查找时快照索引已消失，或所需对象已被驱逐 | 跳过这个边界，继续查找比本地命中更长的其他完整检查点。若都不可用，外部新增命中为 **0**，已取得的本地命中仍有效，其余 token 重新 prefill。[候选边界与完整性检查](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/oscar_ascend/offload/connector.py#L353-L421) |
| 调度器已选定外部命中，但实际加载时对象丢失或大小不符 | 恢复报错，部分读入的页不能交给注意力核。因此查找阶段记为命中，并不足以证明 BF16 快照已成功读回。[搬运前的尺寸检查与读取失败处理](https://github.com/smyao/oscar/blob/53dd8179a932ffee219be2cb18f26fe0204abaff/oscar_ascend/offload/transport.py#L618-L662) |
