# 评测数据准备与离线统计

[文档目录](README.md) · [项目首页](../README.md)

下文按示例注明运行目录。`new_oscar_ascend` 是历史工作区名，使用时替换为实际仓库目录名。LongBench v2 部分用于结果统计和抽取测速子集，末节用于统计对话数据的 token 分布。

## LongBench v2 离线统计：按输入长度分析准确率与无答案回复

脚本从已完成的 AISBench 日志中查找各轮 `outputs/` 结果，在本机离线统计。默认每 **4,096 token** 分一个输入长度区间，最多使用 **8 个工作线程**。

在 AISBench 目录执行（本工程位于相邻的 `new_oscar_ascend` 目录）：

```bash
python ../new_oscar_ascend/tools/longbench_length_stats.py \
  oscar_pc_fulllongbenchv2_bench_20261113.log
```

也可在本工程目录执行，并导出 CSV：

```bash
python tools/longbench_length_stats.py /path/to/ais_bench.log \
  --bench-root /path/to/benchmark \
  --workers 8 --bin-size 4096 --csv length_stats.csv
```

`--bench-root` 指向包含 `outputs/` 的 AISBench 根目录，仅在日志中的结果路径无法直接找到或已搬迁时需要。CSV 路径必须尚不存在，以免覆盖已有报告。

终端按输入长度区间显示彩色统计表。

| 指标 | 统计口径 |
| --- | --- |
| 准确率 | 每轮先计算区间准确率，再对有样本的轮次等权平均；标出最高准确率区间 |
| 无答案数量与比例 | AISBench 提取规则未提取出 A/B/C/D 的回复；错误选项仍算已给出答案。比例按每轮区间比例等权平均 |
| 无答案回复平均输出长度 | 合并该区间各轮输出长度已知的无答案回复，再按回复数计算均值，长度包含 reasoning |
| 覆盖率与错误统计 | 显示参与轮次、可分类样本及输出长度覆盖率；末尾汇总跳过的轮次/记录、路径和原因 |

优先使用保存的输入/输出 token 数。缺少计数时，在 CPU 上用本地 tokenizer 重建：路径优先级为 **`--tokenizer` → 保存的 AISBench 模型配置 → 本工程 `configs/target.json` 的 `model`**，无需手动重复传入当前模型路径。此时需要当前 Python 环境已安装 Transformers；不加载模型权重、不下载文件。重建长度会明确标注，各轮打印输入长度最小值/最大值；原服务若使用自定义 chat template，需注意其与本地默认模板的差异。

常用选项：

- `--workers 1`：串行分析；线程数范围为 1–32。
- `--tokenizer /path/to/model`：分析其他模型时显式覆盖 tokenizer 路径。
- `--inspect`：仅查看结果文件字段结构，不打印大段 prompt。
- `--result-glob 'predictions/vllm-api-stream-chat/LongBenchv2.jsonl'`：一轮包含多个模型/数据集时指定结果。
- `--no-color`：关闭颜色；重定向输出时也会自动关闭颜色。
- `--strict`：遇到不可用记录/轮次时失败；默认跳过并在末尾报告。输出长度缺失不会删除已知的准确率或无答案统计。

无可用样本时，脚本显示 `N/A` 并返回非零状态。“无答案”按 AISBench 是否提取出选项判定。语义拒答和生成截断需另行检查。缺失记录和请求失败单列在错误汇总中。字段、分母和计分检查见[使用说明](longbench_length_stats.md)。

## 提取 LongBench v2 子集用于测速

从原始 `LongBench-v2/data.json`（JSON 数组，也支持 JSONL）抽样生成测速 JSONL，每行严格为：

```json
{"question": "完整 context + 问题 + A/B/C/D 选项", "answer": "none"}
```

在 AISBench 目录执行，随机抽取 50 条：

```bash
python ../new_oscar_ascend/tools/extract_longbench_speed.py \
  ais_bench/datasets/LongBench-v2/data.json longbench_speed.jsonl \
  --count 50 --seed 42
```

只选输入长度在 **[32768, 65536)** token 内的 20 条：

```bash
python ../new_oscar_ascend/tools/extract_longbench_speed.py \
  ais_bench/datasets/LongBench-v2/data.json longbench_speed_32k_64k.jsonl \
  --count 20 --seed 42 --min-tokens 32768 --max-tokens 65536
```

- `question` 包含 AISBench 风格的完整上下文、问题和四个选项，省略原答案标签。
- `--count` 指定确切条数，必须填写。脚本按 `--seed` 无放回抽样，并按原数据顺序输出。候选不足或字段不全时会报错。
- 长度筛选按完整 chat prompt 的 token 数进行。脚本在 CPU 上使用本地 tokenizer，直接编码原 prompt，保留原始长度。默认 tokenizer 来自本工程 `configs/target.json` 的 `model`，也可用 `--tokenizer /path/to/model` 指定。原服务若使用自定义 chat template，计数时须使用相同模板。
- 不传长度边界时只需 Python 标准库，不加载 tokenizer。JSON 数组和 JSONL 均按记录流式读取；不修改原始数据，也不覆盖已存在的输出文件。
- `answer="none"` 是测速占位值。准确率评测需要真实答案。

## Conversation dataset token statistics

On `codex/oscar-perf-profile`, run from the repository root using a Python
environment with `transformers` and the local Qwen3.8-27B tokenizer files.
The CSV path is required. This tool loads only the tokenizer, not model weights,
and does not start a service or require an NPU.

For a reproducible random sample of 10,000 independent requests:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv \
  --no-multi-turn --sample-rows 10000 --seed 42
```

For all requests, with each CSV row treated independently:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv --no-multi-turn
```

For full multi-turn analysis, omit `--no-multi-turn`:

```bash
python3 -m tools.analyze_conversations /path/to/conversations.csv
```

By default, conversations comprise all rows sharing `(user_id, context_id)`,
ordered by `create_date` and original row order, without an inactivity cutoff.
The report includes user/output token lengths, reconstructed full-prompt lengths,
added lengths, conversation turn counts, elapsed time between turns, and the number
of intervening requests. Length and gap tables show mean, median, minimum,
P10–P90, and maximum/P100. Reconstructed prompts are not measured original service
prompts. `--no-multi-turn` ignores user/context IDs, carries no history between
rows, and leaves cross-request gap and prompt-growth statistics unavailable.

The combined table has separate **Unit**, **Samples (N)**, and **Sample basis**
columns. N counts non-missing observations; it is never the number of tokens.
Mean, median, min/max, and percentiles use the unit on that metric's row.
For example (illustrative values, not measurements):

| Metric | Unit | Samples (N) | Sample basis | Mean |
| --- | --- | --- | --- | --- |
| Current user input | tokens | 100 | requests | 42.5 |
| Time between requests | seconds | 72 | turn transitions | 12.5 |
| Intervening requests | requests | 72 | turn transitions | 8 |
| Turns per conversation | turns/conversation | 28 | conversations | 3.57 |

Here, 100 requests contribute to the input-token average; **100 is not a token
length**. `N/A` means unavailable, not zero. Each metric and coverage counter is
explained directly below the tables. Coverage counters have their own units
(`rows` or `conversations`); an over-limit counter counts rows, not tokens.
First turns have no preceding-turn observation, and missing responses are
excluded, so sample counts can differ by metric. CSV column names and numeric
JSON fields remain stable; `summary.json` additionally includes
`metric_definitions` and `counter_definitions` with labels, units, and explanations.

| Argument | Behavior / default |
| --- | --- |
| `csv` | Required positional path to the input CSV. |
| `--no-multi-turn` | One conversation per row; only the `history` column is required. Default: multi-turn analysis, also requiring `user_id`, `context_id`, and `create_date`. |
| `--sample-rows N` | Uniform random sample of up to N rows without replacement. N must be positive; omitted means all rows. |
| `--seed N` | Sampling seed, default `42`. Same unchanged file and seed select the same rows across worker counts. |
| `--workers N` | CPU worker count. Default `0` uses all CPUs available to the process; `1` runs serially. Lower it to reduce CPU and RAM usage. |
| `--model PATH` | Local tokenizer/model directory. Default: `model` in `configs/target.json`, currently `/softwarePlatform/models_directory/Qwen3.8-27B`. No downloads. |
| `--output-dir PATH` | New output directory; must not already exist. Default: a timestamped directory under `reports/conversation_stats/`. |
| `--color auto\|always\|never` | Colored terminal tables; default `auto`. `NO_COLOR` disables automatic color. |

Sampling scans the whole CSV to select row numbers, then reads it again to parse
and tokenize only selected rows; it does not retain the whole file in memory.
When sampling with multi-turn analysis, histories, turn counts, and request gaps
describe **selected rows only**, not the full dataset. Use `--no-multi-turn` for
independent per-request length sampling.

Progress is printed while processing. The output directory contains `report.txt`,
`summary.json`, `turns.csv`, `conversations.csv`, and `by_turn.csv`. These contain
metrics rather than conversation text. Missing responses and malformed histories
are reported explicitly. Token lengths are never truncated to the model context
limit; over-limit counts are reported instead of repeated tokenizer warnings.

See [the detailed usage and metric definitions](conversation_statistics.md)
or run `python3 -m tools.analyze_conversations --help`.
