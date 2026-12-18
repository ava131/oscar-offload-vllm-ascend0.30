"""Standalone CLI helpers packaged with OSCAR (e.g. ``oscar-prepare-rotations``)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from .cli_bootstrap import (
    _write_session_config,
    ensure_rotations_ready,
    parse_oscar_config,
    synthesize_oscar_config,
)


def prepare_rotations_main(argv: list[str] | None = None) -> int:
    """Pre-generate or import OSCAR rotation matrices without configs/target.json."""
    parser = argparse.ArgumentParser(
        prog="oscar-prepare-rotations",
        description=(
            "Pre-generate (or import) OSCAR rotation matrices for a model so "
            "`vllm serve --enable-oscar` can reuse them with zero calibration overhead."
        ),
    )
    parser.add_argument("model_tag", nargs="?", help="Local model directory path")
    parser.add_argument("--model", dest="model", help="Local model directory path")
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--tensor-parallel-size", "-tp", type=int, default=4)
    parser.add_argument("--data-parallel-size", "-dp", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--max-model-len", type=int, default=262144)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--mamba-cache-dtype", default="bfloat16")
    parser.add_argument("--mamba-ssm-cache-dtype", default="bfloat16")
    parser.add_argument("--oscar-config", default=None, help="JSON string or path to OSCAR config JSON")
    parser.add_argument("--output-dir", default=None, help="Target directory for generated rotation files")
    parser.add_argument("--output", default=None, help="Target calibrated.pt / hadamard.pt file path")
    parser.add_argument("--import-k", default=None, help="Pre-generated k_rotation_qqt_r_h_pbr.pt to import")
    parser.add_argument("--import-v", default=None, help="Pre-generated v_rotation_sst_r_h_pbr.pt to import")
    parser.add_argument("--workers", default="auto", help="CPU worker count for offline FP64 fitting")
    args = parser.parse_args(argv)

    if args.output_dir and args.output:
        parser.error("specify at most one of --output-dir and --output")
    if bool(args.import_k) != bool(args.import_v):
        parser.error("both --import-k and --import-v are required together")

    oscar_cfg = parse_oscar_config(args.oscar_config)
    if args.output_dir:
        oscar_cfg["rotation_dir"] = args.output_dir
        oscar_cfg["rotation_artifact"] = None
    if args.output:
        oscar_cfg["rotation_artifact"] = args.output
        oscar_cfg["rotation_dir"] = None
    if args.import_k and args.import_v:
        oscar_cfg["rotation_k_path"] = args.import_k
        oscar_cfg["rotation_v_path"] = args.import_v
    if args.workers != "auto":
        oscar_cfg["rotation_workers"] = int(args.workers)
    oscar_cfg["auto_prepare_rotations"] = True

    env = dict(os.environ)
    config = synthesize_oscar_config(args, oscar_cfg, env=env, kv_offload=None, require_model=True)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(x) for x in config["devices"])
    session_path = _write_session_config(config)
    artifact = ensure_rotations_ready(config, session_path, oscar_cfg, env=env)
    print(f"[oscar] Rotation artifact ready: {artifact}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(prepare_rotations_main())
