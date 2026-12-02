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
