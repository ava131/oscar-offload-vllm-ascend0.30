#!/usr/bin/env python3
"""Filter and verify OSCAR performance optimization logs from ``server.log``.

Usage:
    python tools/check_oscar_opt_logs.py                  # reads ./server.log
    python tools/check_oscar_opt_logs.py /path/server.log # custom log path
    python tools/check_oscar_opt_logs.py server.log --json
    python tools/check_oscar_opt_logs.py server.log --require-exec
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

OPT_PREFIX = "[oscar-opt]"
LINE_PATTERN = re.compile(r"\[oscar-opt\]\s+([A-Z0-9_]+)(?:\s+(.*))?$")
KV_PATTERN = re.compile(r"([a-zA-Z0-9_]+)=('[^']*'|\"[^\"]*\"|\S+)")

OPTIMIZATION_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "id": "suite_active",
        "title": "1. 优化套件总入口激活 (oscar-optimize-gemini)",
        "ready_tags": ("OPT_SUITE_ACTIVE",),
        "exec_tags": ("OPT_SUITE_ACTIVE",),
        "required": True,
    },
    {
        "id": "guard_copy_elim",
        "title": "2. 热路径校验拷贝与 status_guard 消除",
        "ready_tags": ("OPT_SUITE_ACTIVE",),
        "exec_tags": ("OPT_GUARD_COPY_ELIM",),
        "required": True,
    },
    {
        "id": "batch_page_zero",
        "title": "3. 物理页合并段 + 批量清零 (消除 68×P 循环风暴)",
        "ready_tags": ("OPT_BATCH_PAGE_ZERO_READY",),
        "exec_tags": ("OPT_BATCH_PAGE_ZERO_EXEC",),
        "required": True,
    },
    {
        "id": "current_only_prepare_reuse",
        "title": "4. 零历史 Prefill 跨 16 层 Prepare 元数据复用",
        "ready_tags": ("OPT_SUITE_ACTIVE",),
        "exec_tags": ("OPT_CURRENT_ONLY_PREPARE_REUSE",),
        "required": False,
    },
    {
        "id": "mtp_identity_bypass",
        "title": "5. MTP 草稿层恒等旋转与零均值直通消除 (每步省 5 算子)",
        "ready_tags": ("OPT_SUITE_ACTIVE",),
        "exec_tags": ("OPT_MTP_IDENTITY_BYPASS",),
        "required": False,
    },
    {
        "id": "mtp_fused_and_compact",
        "title": "6. MTP 逻辑槽位单 Kernel 融合与后续步 N->B 行压缩",
        "ready_tags": ("OPT_SUITE_ACTIVE",),
        "exec_tags": ("OPT_MTP_FUSED_DISCARD", "OPT_MTP_COMPACT"),
        "required": False,
    },
    {
        "id": "cpp_kernels_v2",
        "title": "7. AscendC C++ 核心算子 V2 (去 V_S 阻塞 / 最小 Tile 切分 / 空 Split 短路 / 批量归并)",
        "ready_tags": ("OPT_CPP_KERNELS_V2",),
        "exec_tags": ("OPT_CPP_KERNELS_V2",),
        "required": True,
    },
    {
        "id": "wv_weight_fusion",
        "title": "8. W_v 投影权重离线预吸收 R_v 旋转 (兼容昇腾 FRACTAL_NZ，每步省 16 次 Cube GEMM)",
        "ready_tags": ("OPT_SUITE_ACTIVE",),
        "exec_tags": ("OPT_WV_WEIGHT_FUSION",),
        "required": False,
    },
    {
        "id": "qk_fused_rotation",
        "title": "9. 零额外显存 Q + 中心化 K 单次 [7*N,256]@R_k 融合旋转",
        "ready_tags": ("OPT_SUITE_ACTIVE",),
        "exec_tags": ("OPT_QK_FUSED_ROTATION",),
        "required": True,
    },
)


def _parse_scalar(raw: str) -> Any:
    if len(raw) >= 2 and ((raw[0] == "'" and raw[-1] == "'") or (raw[0] == '"' and raw[-1] == '"')):
        return raw[1:-1]
    lower = raw.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower == "none":
        return None
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_opt_log_text(text: str) -> dict[str, Any]:
    """Extract and summarize all ``[oscar-opt]`` records from server log text."""
    matched_lines: list[str] = []
    events_by_tag: dict[str, list[dict[str, Any]]] = {}
    worker_pids: set[int] = set()

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if OPT_PREFIX not in raw_line:
            continue
        match = LINE_PATTERN.search(raw_line)
        if not match:
            continue
        tag = match.group(1)
        tail = match.group(2) or ""
        fields: dict[str, Any] = {"_line": lineno}
        for key, raw_val in KV_PATTERN.findall(tail):
            fields[key] = _parse_scalar(raw_val)
        pid = fields.get("pid")
        if isinstance(pid, int):
            worker_pids.add(pid)
        matched_lines.append(f"L{lineno}: {raw_line.strip()}")
        events_by_tag.setdefault(tag, []).append(fields)

    items_report: list[dict[str, Any]] = []
    all_required_ready = True
    any_opt_detected = bool(matched_lines)

    for spec in OPTIMIZATION_ITEMS:
        exec_hits = [ev for tag in spec["exec_tags"] for ev in events_by_tag.get(tag, ())]
        ready_hits = [ev for tag in spec["ready_tags"] for ev in events_by_tag.get(tag, ())]
        if exec_hits:
            status = "active_verified"
        elif ready_hits:
            status = "ready_waiting_traffic"
        else:
            status = "missing"
            if spec["required"]:
                all_required_ready = False

        detail = _summarize_item_detail(spec["id"], events_by_tag)
        items_report.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "required": spec["required"],
                "status": status,
                "ready_count": len(ready_hits),
                "exec_count": len(exec_hits),
                "detail": detail,
            }
        )

    overall_effective = any_opt_detected and all_required_ready
    return {
        "effective": overall_effective,
        "total_opt_lines": len(matched_lines),
        "worker_pids": sorted(worker_pids),
        "tags_seen": {tag: len(rows) for tag, rows in sorted(events_by_tag.items())},
        "items": items_report,
        "matched_lines": matched_lines,
    }


def _summarize_item_detail(item_id: str, events_by_tag: dict[str, list[dict[str, Any]]]) -> str:
    if item_id == "suite_active":
        rows = events_by_tag.get("OPT_SUITE_ACTIVE", ())
        if not rows:
            return "未检测到 OPT_SUITE_ACTIVE（可能未开启 --enable-oscar 或未安装新分支）"
        branch = rows[0].get("branch", "unknown")
        return f"branch={branch}, 已激活 Worker 数={len(rows)}"

    if item_id == "guard_copy_elim":
        rows = events_by_tag.get("OPT_GUARD_COPY_ELIM", ())
        if not rows:
            return "套件已就绪，等待主模型 FULL 层请求前向触发"
        sample = rows[0]
        return (
            f"已在 {sample.get('layer')} ({sample.get('stage')}) 实跑生效: "
            f"skip_q_copy={sample.get('skipped_query_validate_copy')}, "
            f"skip_out_copy={sample.get('skipped_output_validate_copy')}, "
            f"skip_guards={sample.get('skipped_status_guards')}, "
            f"direct_inverse={sample.get('direct_output_inverse')}"
        )

    if item_id == "batch_page_zero":
        ready = events_by_tag.get("OPT_BATCH_PAGE_ZERO_READY", ())
        execs = events_by_tag.get("OPT_BATCH_PAGE_ZERO_EXEC", ())
        parts: list[str] = []
        if ready:
            r0 = ready[0]
            parts.append(
                f"初始化合并 {r0.get('raw_components')} 分量 -> "
                f"{r0.get('coalesced_zero_segs')} 清零段 + {r0.get('tag_segs')} 标签段 "
                f"(backend={r0.get('backend')})"
            )
        if execs:
            e0 = execs[0]
            parts.append(
                f"首轮清零 {e0.get('pages')} 页: 旧版 {e0.get('legacy_launches')} 次发射 -> "
                f"现仅 {e0.get('launches')} 次 (单次省 {e0.get('saved_launches')} 次)"
            )
        return "；".join(parts) if parts else "未检测到物理页批量清零初始化日志"

    if item_id == "current_only_prepare_reuse":
        rows = events_by_tag.get("OPT_CURRENT_ONLY_PREPARE_REUSE", ())
        if not rows:
            return "套件已就绪（有全新 0 历史请求 Prefill 时触发跨 16 层复用）"
        sample = rows[0]
        return (
            f"已在 {sample.get('layer')} 触发跨层复用: "
            f"fresh_tokens={sample.get('fresh_tokens')}, "
            f"skipped_prepare_kernel={sample.get('skipped_prepare_kernel')}"
        )

    if item_id == "mtp_identity_bypass":
        rows = events_by_tag.get("OPT_MTP_IDENTITY_BYPASS", ())
        if not rows:
            return "套件已就绪（开启 MTP 投机解码并处理请求后触发）"
        sample = rows[0]
        return (
            f"已在 {sample.get('layer')} 实跑生效: "
            f"每步跳过 {sample.get('skipped_ops')} 个冗余旋转/中心化算子, "
            f"direct_output_write={sample.get('direct_output_write')}"
        )

    if item_id == "mtp_fused_and_compact":
        fused = events_by_tag.get("OPT_MTP_FUSED_DISCARD", ())
        comp = events_by_tag.get("OPT_MTP_COMPACT", ())
        parts = []
        if fused:
            f0 = fused[0]
            parts.append(
                f"Fused Discard 已触发 (backend={f0.get('backend')}, "
                f"requests={f0.get('requests')}, padded_slots={f0.get('padded_slots')})"
            )
        if comp:
            c0 = comp[0]
            parts.append(
                f"MTP 行压缩已触发 ({c0.get('padded_tokens')} -> {c0.get('compacted_tokens')} tokens, "
                f"dp_size={c0.get('dp_size')}, skip_tail_guard={c0.get('skipped_tail_guard')})"
            )
        return "；".join(parts) if parts else "套件已就绪（MTP draft_index>=1 投机步触发）"

    if item_id == "cpp_kernels_v2":
        rows = events_by_tag.get("OPT_CPP_KERNELS_V2", ())
        if not rows:
            return "未检测到 OPT_CPP_KERNELS_V2（请在昇腾机器重新执行 pip install --no-build-isolation . 编译最新 C++ 算子）"
        sample = rows[0]
        return (
            f"C++ 算子 V2 已加载: kernel_opt_level={sample.get('kernel_opt_level')}, "
            f"unpack_fast={sample.get('unpack_fast')}, "
            f"task_min_tile_align={sample.get('task_min_tile_align')}, "
            f"empty_split_shortcircuit={sample.get('empty_split_shortcircuit')}, "
            f"merge_batched_dma={sample.get('merge_batched_dma')}"
        )

    if item_id == "wv_weight_fusion":
        rows = events_by_tag.get("OPT_WV_WEIGHT_FUSION", ())
        if not rows:
            return "套件已就绪（未量化 BF16 QKVParallelLinear 模型加载后自动预吸收）"
        sample = rows[0]
        return (
            f"已离线融合 {sample.get('fused_layers')}/{sample.get('target_layers')} 层 W_v 权重 "
            f"(npu_weight_formats={sample.get('npu_weight_formats')}, "
            f"每步省 {sample.get('saved_cube_gemms_per_step')} 次 Cube GEMM)"
        )

    if item_id == "qk_fused_rotation":
        rows = events_by_tag.get("OPT_QK_FUSED_ROTATION", ())
        if not rows:
            return "套件已就绪，等待主模型 FULL 层首次旋转触发"
        sample = rows[0]
        return (
            f"已实跑触发: tokens={sample.get('tokens')}, "
            f"combined_rows={sample.get('combined_rows')}, "
            f"v_pre_rotated={sample.get('v_pre_rotated')}, "
            f"backend={sample.get('backend')}"
        )

    return ""


def format_human_report(log_path: Path, report: dict[str, Any]) -> str:
    status_icon = {
        "active_verified": "✅ 已实跑生效",
        "ready_waiting_traffic": "🟡 已就绪(待请求触发)",
        "missing": "❌ 未检测到",
    }
    lines = [
        "=" * 76,
        f"OSCAR 性能优化日志核验报告 | 日志文件: {log_path}",
        "=" * 76,
        f"过滤到 [oscar-opt] 日志总行数 : {report['total_opt_lines']}",
        f"检测到的 Worker PIDs          : {report['worker_pids'] or '无'}",
        f"总体判定                      : {'✅ 优化分支已生效' if report['effective'] else '❌ 未检测到完整优化生效日志'}",
        "-" * 76,
        "分项核验明细:",
    ]
    for item in report["items"]:
        badge = status_icon[item["status"]]
        lines.append(f"  {item['title']}: {badge}")
        lines.append(f"      └─ {item['detail']}")
    lines.append("-" * 76)
    lines.append("过滤出的 [oscar-opt] 原始日志:")
    if report["matched_lines"]:
        for raw in report["matched_lines"]:
            lines.append(f"  {raw}")
    else:
        lines.append("  (未在日志中匹配到任何 [oscar-opt] 记录)")
    lines.append("=" * 76)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="从 server.log 过滤并验证 oscar-optimize-gemini 性能优化是否生效。"
    )
    parser.add_argument(
        "log_file",
        nargs="?",
        default="server.log",
        help="vLLM 服务日志文件路径（默认: ./server.log）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以结构化 JSON 格式输出核验结果",
    )
    parser.add_argument(
        "--require-exec",
        action="store_true",
        help="严格模式：要求所有必选优化不仅初始化就绪，且必须已有真实请求触发记录",
    )
    args = parser.parse_args(argv)
    log_path = Path(args.log_file)
    if not log_path.is_file():
        msg = f"错误: 找不到日志文件 {log_path.resolve()}"
        if args.json:
            print(json.dumps({"effective": False, "error": msg}, ensure_ascii=False, indent=2))
        else:
            print(msg, file=sys.stderr)
        return 2

    text = log_path.read_text(encoding="utf-8", errors="replace")
    report = parse_opt_log_text(text)
    if args.require_exec:
        req_exec_ok = all(
            item["status"] == "active_verified"
            for item in report["items"]
            if item["required"]
        )
        report["effective"] = bool(report["effective"] and req_exec_ok)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_human_report(log_path, report))
    return 0 if report["effective"] else 1


if __name__ == "__main__":
    sys.exit(main())
