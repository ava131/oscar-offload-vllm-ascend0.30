"""Bounded, explicit NPU probe of the production boolean-sort patch.

No engine is inferred from a kernel name. Feed the raw captures to
tools.profile_report --analyze --engine-audit for measured placement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType


def patched_sort(torch):
    """Exercise the actual plugin wrapper without loading a model or vLLM."""
    from oscar_ascend.plugin import _patch_gdn_prefill_classification
    module = ModuleType("oscar_argsort_probe")

    def native(value):
        if value.dtype == torch.bool:
            value = value.to(torch.int32)
        return torch.argsort(value, stable=True)

    class Builder:
        def _fold_spec_sized_prefill_chunks_into_spec(self, *args):
            return args

    module._stable_argsort_for_npu = native
    module.AscendGDNAttentionMetadataBuilder = Builder
    _patch_gdn_prefill_classification(module)
    return native, module._stable_argsort_for_npu


def cases(torch, size):
    index = torch.arange(size, dtype=torch.int64)
    # Repeated values exercise stability, including integers not exactly FP32.
    return {
        "boolean": (index % 3 == 0),
        "int32": ((index % 7) + 2**24).to(torch.int32),
        "int64": (index % 7) + 2**40,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0,
                        help="logical NPU index within ASCEND_RT_VISIBLE_DEVICES")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args(argv)
    if not 1 <= args.size <= 4096 or not 1 <= args.repeats <= 32:
        parser.error("size must be 1..4096 and repeats 1..32")
    if args.output.exists():
        parser.error("output already exists; choose a fresh directory")
    import torch
    import torch_npu
    if not torch.npu.is_available():
        raise RuntimeError("real NPU required; CPU substitution is forbidden")
    torch.npu.set_device(args.device)
    native, candidate = patched_sort(torch)
    api = torch_npu.profiler
    config = api._ExperimentalConfig(
        export_type=api.ExportType.Text, profiler_level=api.ProfilerLevel.Level1,
        aic_metrics=api.AiCMetrics.PipeUtilization, data_simplification=False)
    args.output.mkdir(parents=True)
    records = []
    for name, cpu in cases(torch, args.size).items():
        expected = torch.argsort(cpu.to(torch.int32) if cpu.dtype == torch.bool else cpu,
                                 stable=True)
        value = cpu.to(f"npu:{args.device}")
        for variant, operation in (("native", native), ("candidate", candidate)):
            label = f"{name}-{variant}"
            # Compilation/warmup and validation are outside the measured region.
            for _ in range(2):
                actual = operation(value)
            torch.npu.synchronize()
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            with api.profile(
                activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
                record_shapes=True, with_stack=False, profile_memory=False,
                experimental_config=config,
                on_trace_ready=api.tensorboard_trace_handler(
                    str(args.output / label), worker_name=label,
                    analyse_flag=False, async_mode=False),
            ):
                for _ in range(args.repeats):
                    actual = operation(value)
                torch.npu.synchronize()
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            records.append({"case": label, "dtype": str(cpu.dtype),
                            "size": args.size, "repeats": args.repeats,
                            "stable_indices_exact": True,
                            "engine": "unavailable_until_export_analysis"})
    source = Path(__file__).resolve().parents[1] / "oscar_ascend/plugin.py"
    result = {"schema": "oscar_argsort_probe_v1", "device": args.device,
              "plugin_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "cases": records, "timing_claim": "none; instrumented captures only"}
    (args.output / "argsort-probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print("OSCAR_ARGSORT_PROBE " + json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
