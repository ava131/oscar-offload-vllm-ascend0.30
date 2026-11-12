"""Target-only functional gate for fused publication versus native NPU copy.

No performance measurement and no CPU fallback. Invalid values intentionally
exercise returned statuses, so this probe does not invoke the trapping guard.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def _fixture(dim, splits, torch):
    """Build raw FP32 patterns on CPU without canonicalizing NaN payloads."""
    rows = 17
    patterns = [
        (0x3F808000, 0xBF818000), (0, 0x80000000),
        (0x7FC12345, 0x7FC12345), (0x7FC12345, 0x7FC12345),
        (0x7FC12345, 0x7FC12345), (0x7FC12345, 0x3F800000),
        (0x7F800000, 0xFF800000), (0x7F7FFFFF, 0x7F7FFFFF),
        (0x3E800000, 0x3E800000), (0x00008000, 0x80018000),
        (0x3F800000, 0x3F800000), (0x7F7FFFFF, 0xFF7FFFFF),
        (0x3F800000, 0x3F800000), (0x3F808000, 0x3F818000),
        (1, 0x80000001), (0x3E800000, 0xBE800000), (0x3E800000, 0xBE800000),
    ]
    # int64 -> int32 wraps the unsigned bit patterns, then view is bitwise.
    partial_bits = torch.tensor(patterns, dtype=torch.int64).to(torch.int32)
    partial_bits = partial_bits.repeat(1, dim // 2)[:, None, :].repeat(1, splits, 1)
    partial_bits[5] = 0x3F800000
    partial_bits[5, :, 0] = 0x7FC12345  # quiet NaN payload
    partial_bits[5, :, 1] = 0x7FA12345  # signaling NaN payload
    partial_bits[15] = 0
    partial_bits[15, :, 0] = 0x7F7FFFFF  # cast overflow with finite FP32 row sum
    lse_bits = torch.zeros(rows, splits, dtype=torch.int32)
    lse_bits[2] = -8388608  # -inf
    lse_bits[3, 0] = 0x7FC12345
    lse_bits[4, 0] = 0x7F800000
    lse_bits[8] = 0x7F7FFFFF
    lse_bits[10, 1:] = -8388608
    partial_bits[10, 1:] = 0x7FC12345
    lse_bits[12, 1:] = -998637568  # -1000.0
    partial_bits[12, 1:] = 0x7F800000
    lse_bits[13] = -2147483648  # -0.0
    lse_bits[16, ::2] = 0x40000000
    lse_bits[16, 1::2] = 0x3FC00000
    return partial_bits.view(torch.float32), lse_bits.view(torch.float32)


def _assert_bits(expected, actual, name, torch):
    word = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    left, right = expected.view(word).cpu(), actual.view(word).cpu()
    mismatch = left.ne(right)
    if bool(mismatch.any()):
        index = tuple(int(x) for x in mismatch.nonzero()[0].tolist())
        raise AssertionError(f"{name}: raw bits differ at {index}: "
                             f"expected={int(left[index])}, actual={int(right[index])}")


def probe():
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise RuntimeError("physical NPU ownership selection is required")
    import torch
    import torch_npu  # noqa: F401
    from oscar_ascend.ops.loader import require_capabilities
    if not torch.npu.is_available():
        raise RuntimeError("merge BF16 probe requires a real NPU")
    require_capabilities({"merge_lse_out", "merge_lse_bf16_out"})
    torch.npu.set_device(0)
    ops = torch.ops.oscar_ascend_ops
    device = torch.device("npu:0")
    cases = []
    for dim in (64, 128, 256):
        for splits in (1, 3, 6, 128):
            source, source_lse = _fixture(dim, splits, torch)
            partial, partial_lse = source.to(device), source_lse.to(device)
            rows = source.shape[0]
            merged = torch.empty(rows, dim, device=device)
            outputs = [torch.empty(rows, dim, dtype=torch.bfloat16, device=device) for _ in range(2)]
            lses = [torch.empty(rows, device=device) for _ in range(2)]
            statuses = [torch.empty(rows, dtype=torch.int32, device=device) for _ in range(2)]

            def launch(which):
                if which == 0:
                    ops.merge_lse_out(partial, partial_lse, merged, lses[0], statuses[0])
                    outputs[0].copy_(merged)  # actual native NPU FP32 -> BF16 copy
                else:
                    ops.merge_lse_bf16_out(partial, partial_lse, outputs[1], lses[1], statuses[1])

            def check():
                torch.npu.synchronize()
                for name, buffers in (("BF16 output", outputs), ("FP32 LSE", lses),
                                      ("status", statuses)):
                    _assert_bits(buffers[0], buffers[1], name, torch)

            launch(0)
            launch(1)
            check()
            graphs = [torch.npu.NPUGraph(), torch.npu.NPUGraph()]
            for which, graph in enumerate(graphs):
                with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
                    launch(which)
            for shift in (1, 0):
                # Change contents at fixed addresses; both error and finite rows
                # move between cores without changing capture shapes or storage.
                partial.copy_(source.roll(shift, 0).to(device))
                partial_lse.copy_(source_lse.roll(shift, 0).to(device))
                for graph in graphs:
                    graph.replay()
                check()
            cases.append({"dim": dim, "splits": splits, "rows": rows,
                          "native_copy_bit_parity": "passed", "graph_replay": "passed"})
    return {"status": "passed", "cases": cases, "performance": "not_run",
            "full_service_acceptance": "not_run"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report, code = probe(), 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                  "device_completion": "not_established", "performance": "not_run"}
        code = 1
    from tools.phase import atomic_json
    atomic_json(args.output, report)
    print("MERGE_BF16_PROBE " + json.dumps(report, separators=(",", ":")))
    return code


if __name__ == "__main__":
    sys.exit(main())
