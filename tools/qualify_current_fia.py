"""Qualify the eager current-only FIA on the selected serving cards, outside the engine.

Archive #55–69/#126/#148: check the real causal layout and full per-head LSE
before accepting the device call, with the pre-existing frozen tolerances.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import sys
import traceback
from importlib.metadata import version
from pathlib import Path

from .phase import atomic_json
from .probe_native_current_fia import _cumulative_lengths, _select_target_npu, _target_geometry, _validate_result

ROOT = Path(__file__).resolve().parents[1]
ACCEPTANCE = ROOT / "configs/acceptance.json"
# Case names label shapes. In particular, the MTP cases exercise the eager
# attention primitive with zero historical KV, not a model or draft scheduler.
CASES = {
    "single": (1,),
    "equal": (17, 17),
    "ragged": (17, 33),
    "mtp_equal": (4, 4),
    "mtp_ragged": (1, 4, 17),
    "mask_boundary": (2051, 2051),
    "long_ragged": (4095, 12289),
    "long_single": (16384,),
}
SOURCES = (
    "tools/qualify_current_fia.py", "tools/probe_native_current_fia.py",
    "oscar_ascend/ops/reference.py", "configs/acceptance.json",
    "oscar_ascend/integration/current_attention.py",
    "oscar_ascend/integration/current_fia_v2.py",
    "oscar_ascend/integration/current_only_dispatch.py",
    "oscar_ascend/integration/official_math.py",
)


def _path_for(target, mode):
    devices = target["devices"]
    if not isinstance(devices, list) or not devices or any(type(i) is not int or i < 0 for i in devices):
        raise ValueError("invalid physical device list")
    directory = Path(os.environ.get("OSCAR_CURRENT_FIA_QUAL_DIR", ROOT / "artifacts/current_fia"))
    return directory / f"{mode}-{'-'.join(map(str, devices))}.json"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(torch, target, mode):
    if target.get("soc_version", "").lower() != "ascend910b4" or target.get("dtype") != "bfloat16":
        raise ValueError("current FIA qualification requires the Ascend910B4 BF16 target")
    heads, kv_heads, dim = _target_geometry(target)
    if dim != 256:
        raise ValueError(f"expected D256, found D{dim}")
    devices = target["devices"]
    if len(set(devices)) != len(devices) or len(devices) != target["tensor_parallel_size"]:
        raise ValueError("qualification requires one selected physical device per TP rank")
    if not torch.npu.is_available() or torch.npu.device_count() != len(devices):
        raise RuntimeError(f"real visible NPU group {devices} is unavailable")
    names = [torch.npu.get_device_name(i) for i in range(len(devices))]
    if any("ascend910b4" not in name.lower().replace(" ", "") for name in names):
        raise RuntimeError(f"expected Ascend910B4, found {names}")
    import torch_npu
    # Identify the loaded runtime where available. The build signature also
    # fingerprints the modular CANN version files and toolkit used by deploy.
    cann_versions = {}
    get_version = getattr(torch_npu.npu, "get_cann_version", None)
    if get_version is not None:
        for component in ("CANN", "RUNTIME", "OPP_KERNEL", "DRIVER"):
            try:
                value = get_version(component)
            except (RuntimeError, ValueError):
                continue
            if value:
                cann_versions[component] = str(value)
    build_file = ROOT / "build/ascendc/oscar_build_signature.json"
    build = json.loads(build_file.read_text()) if build_file.is_file() else {}
    build_versions = build.get("configuration", {}).get("cann_versions", {})
    if not (cann_versions.get("CANN") or cann_versions.get("RUNTIME") or build_versions):
        raise RuntimeError("could not identify the CANN runtime or toolkit for qualification")
    driver = Path("/usr/local/Ascend/driver/version.info")
    return {
        "mode": mode, "machine": platform.node(), "physical_devices": devices,
        "device_models": names, "tp": len(devices), "geometry": [heads, kv_heads, dim],
        "stack": {name: version(name) for name in ("torch", "torch-npu", "vllm", "vllm-ascend")},
        "cann": cann_versions, "build_cann_versions": build_versions,
        "driver_file": _digest(driver) if driver.is_file() else None,
        "sources": {name: _digest(ROOT / name) for name in SOURCES},
    }


def _query_rows(length):
    if length <= 64:
        return list(range(length))
    return sorted({i for i in (0, 1, length // 2, 2047, 2048, length - 1) if i < length})


def _error_ratio(torch, result, reference, tolerance):
    actual = result.float().cpu()
    expected = reference.float()
    torch.testing.assert_close(actual, expected, atol=tolerance["atol"], rtol=tolerance["rtol"],
                               equal_nan=False)
    allowed = tolerance["atol"] + tolerance["rtol"] * expected.abs()
    return ((actual - expected).abs() / allowed).max().item()


def _run_case(torch, mode, device, geometry, lengths, tolerance, seed):
    from oscar_ascend.integration.current_attention import native_current_partial
    from oscar_ascend.integration.current_fia_v2 import current_fia_layout, current_fia_v2_out
    from oscar_ascend.ops.reference import attention

    heads, kv_heads, dim = geometry
    scale = dim ** -0.5
    tokens = sum(lengths)
    ends = tuple(_cumulative_lengths(lengths))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def inputs(head_count):
        return torch.randn((tokens, head_count, dim), generator=generator).to(torch.bfloat16)

    query, key, value = inputs(heads), inputs(kv_heads), inputs(kv_heads)
    dq, dk, dv = (src.to(device) for src in (query, key, value))
    layout = current_fia_layout(mode, ends)
    expected_layout = "TND" if mode == "c" else "BSND" if len(set(lengths)) == 1 else None
    if layout != expected_layout:
        raise RuntimeError(f"unexpected {mode} routing for {lengths}: {layout!r}")
    if layout is None:
        actual, actual_lse = native_current_partial(dq, dk, dv, ends, heads=heads,
                                                   kv_heads=kv_heads, scale=scale)
    else:
        output = torch.full_like(dq, float("nan"))
        lse = torch.full((tokens, heads, 1), float("nan"), dtype=torch.float32, device=device)
        pointers = output.data_ptr(), lse.data_ptr()
        actual, actual_lse = current_fia_v2_out(
            dq, dk, dv, ends, heads=heads, kv_heads=kv_heads, scale=scale, layout=layout,
            output=output, lse=lse, lse_scratch=torch.empty_like(lse) if layout == "BSND" else None)
        if (actual.data_ptr(), actual_lse.data_ptr()) != pointers or actual_lse.dtype != torch.float32:
            raise RuntimeError("V2 did not populate the specified BF16 output and FP32 LSE buffers")
    torch.npu.synchronize()
    _validate_result(torch, actual, actual_lse, tokens, heads, dim, device)
    max_output_ratio = max_lse_ratio = 0.
    start = 0
    for length in lengths:
        rows = _query_rows(length)
        positions = torch.tensor(rows, dtype=torch.long)
        expected = attention(query[start: start + length][positions], key[start: start + length],
                             value[start: start + length], scale=scale, causal=True,
                             query_positions=positions)
        indices = (start + positions).to(device)
        max_output_ratio = max(max_output_ratio, _error_ratio(
            torch, actual.index_select(0, indices), expected.output, tolerance))
        max_lse_ratio = max(max_lse_ratio, _error_ratio(
            torch, actual_lse.index_select(0, indices).squeeze(-1), expected.lse, tolerance))
        start += length
    return {"layout": layout or "v1", "lengths": list(lengths),
            "checked_rows": sum(len(_query_rows(n)) for n in lengths),
            "max_output_error_ratio": max_output_ratio, "max_lse_error_ratio": max_lse_ratio}


def _run_cards(torch, identity):
    acceptance = json.loads(ACCEPTANCE.read_text())
    if acceptance["frozen_before_measurement"] is not True:
        raise RuntimeError("FIA qualification requires frozen tolerances")
    evidence = {}
    for index, physical in enumerate(identity["physical_devices"]):
        torch.npu.set_device(index)
        cases = {}
        for ordinal, (case, lengths) in enumerate(CASES.items()):
            try:
                cases[case] = _run_case(torch, identity["mode"], torch.device("npu", index),
                                        identity["geometry"], lengths, acceptance["fused_attention"],
                                        seed=46774 + ordinal)
            except Exception as exc:
                raise RuntimeError(f"card={physical} case={case} lengths={lengths}: {exc}") from exc
        evidence[str(physical)] = cases
    return evidence


def _verify(record, identity):
    if record.get("status") != "passed" or record.get("identity") != identity:
        raise RuntimeError("missing, stale, or unsuccessful qualification for this stack and target")
    runs = record.get("cards", {})
    if set(runs) != {str(card) for card in identity["physical_devices"]}:
        raise RuntimeError("incomplete per-card qualification")
    for physical, cases in runs.items():
        if set(cases) != set(CASES):
            raise RuntimeError(f"incomplete cases for card {physical}")
        for name, lengths in CASES.items():
            expected = "TND" if identity["mode"] == "c" else "BSND" if len(set(lengths)) == 1 else "v1"
            case = cases[name]
            if (case.get("layout") != expected or case.get("lengths") != list(lengths)
                    or case.get("checked_rows") != sum(len(_query_rows(n)) for n in lengths)
                    or any(type(case.get(key)) not in (float, int) or not 0 <= case[key] <= 1
                           for key in ("max_output_error_ratio", "max_lse_error_ratio"))):
                raise RuntimeError(f"invalid qualification evidence for card {physical}, case {name}")


def qualify(target, mode, path, *, check=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize requalification with readers. An interrupted child leaves a
    # non-passing record, even when the previous invocation had been green.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if check else fcntl.LOCK_EX)
        if check:
            record = json.loads(path.read_text())
        else:
            atomic_json(path, {"status": "running", "mode": mode})
        try:
            _select_target_npu(target)  # Must precede torch/torch_npu device initialization.
            import torch
            import torch_npu  # noqa: F401 -- register PrivateUse1 backend
            identity = _identity(torch, target, mode)
            if not check:
                record = {"status": "passed", "identity": identity, "cards": _run_cards(torch, identity)}
            _verify(record, identity)
            if not check:
                atomic_json(path, record)
        except Exception as exc:
            if not check:
                atomic_json(path, {"status": "failed", "mode": mode, "error": str(exc)})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--mode", choices=("b", "c"), required=True)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--check", action="store_true", help="verify a cached device qualification")
    args = parser.parse_args(argv)
    try:
        target = json.loads(args.target.read_text())
        path = args.record or _path_for(target, args.mode)
        if target.get("current_fia_mode", args.mode) != args.mode:
            raise ValueError("requested mode and effective config disagree")
        qualify(target, args.mode, path, check=args.check)
    except Exception as exc:
        if not args.check:
            traceback.print_exc()
        print(f"[oscar] CURRENT_FIA_QUAL mode={args.mode} status=failed error={exc}; "
              f"qualify with scripts/install_serve.sh --variant candidate --qualify-current-fia {args.mode}",
              file=sys.stderr, flush=True)
        return 1
    print(f"[oscar] CURRENT_FIA_QUAL mode={args.mode} status=passed source="
          f"{'cache' if args.check else 'device'} devices={target['devices']} record={path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
