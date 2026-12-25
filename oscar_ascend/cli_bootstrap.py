"""Standard ``vllm serve`` CLI integration and runtime bootstrap for OSCAR.

This module is stdlib-only at import time (never imports torch, torch_npu,
vllm, or vllm_ascend) so it can be hooked safely from ``vllm.general_plugins``.

CLI surface added to ``vllm serve``:
- ``--enable-oscar`` / ``--no-enable-oscar`` (default: ``False``)
- ``--oscar-config`` (JSON object string or path to a JSON file; default: ``{}``)

When ``--enable-oscar`` is disabled (the default), native ``vllm serve`` and
native ``AscendStoreConnector`` offload run untouched.
"""
from __future__ import annotations

import argparse
import atexit
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping
import uuid

from tools.device_config import resolve_visible_devices

from .integration.mixed_length import DEFAULT_THRESHOLD, mixed_length_threshold
from .offload.config import CONNECTOR as OSCAR_CONNECTOR
from .offload.config import MODULE as OSCAR_CONNECTOR_MODULE
from .offload.config import offload_options, validate_transfer_config

K_FILENAME = "k_rotation_qqt_r_h_pbr.pt"
V_FILENAME = "v_rotation_sst_r_h_pbr.pt"

DEFAULT_OSCAR_CONFIG: dict[str, Any] = {
    "variant": "candidate",
    "mixed_length": True,  # Derived below. Accept the legacy opt-out for old launch scripts.
    "mixed_length_threshold": DEFAULT_THRESHOLD,
    "attention_opts": None,
    "current_fia_mode": None,
    "rotation_dir": None,
    "rotation_artifact": None,
    "rotation_k_path": None,
    "rotation_v_path": None,
    "rotation_method": "qqt_sst",
    "rotation_variant": None,
    "rotation_calibration_tokens": 30000,
    "rotation_calibration_prompts": None,
    "rotation_workers": "auto",
    "sink_tokens": 64,
    "recent_tokens": 256,
    "k_clip_ratio": 0.96,
    "v_clip_ratio": 0.92,
    "auto_prepare_rotations": True,
    "cache_dir": None,
    "diagnose_guard": False,
    "phase_timeout_seconds": 1800,
    "shutdown_timeout_seconds": 30,
}

ALLOWED_OSCAR_CONFIG_KEYS = frozenset(DEFAULT_OSCAR_CONFIG)

CANONICAL_OFFLOAD_EXAMPLE = (
    '{"kv_connector":"OscarAscendStoreConnector",'
    '"kv_connector_module_path":"oscar_ascend.offload.connector",'
    '"kv_role":"kv_both","kv_load_failure_policy":"fail",'
    '"kv_connector_extra_config":{"enabled":true,"backend":"memcache",'
    '"use_layerwise":false,"load_async":true,"max_batch_objects":256,"timeout_seconds":60}}'
)

_session_tempdirs: list[Path] = []


def _cleanup_session_dirs() -> None:
    while _session_tempdirs:
        directory = _session_tempdirs.pop()
        shutil.rmtree(directory, ignore_errors=True)


atexit.register(_cleanup_session_dirs)


def add_oscar_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach --enable-oscar/--no-enable-oscar and --oscar-config idempotently."""
    actions = getattr(parser, "_option_string_actions", {})
    if "--enable-oscar" in actions:
        return parser
    group = parser.add_argument_group(
        title="OscarConfig",
        description="External OSCAR INT2 KV-cache compression plugin options.",
    )
    group.add_argument(
        "--enable-oscar",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable OSCAR INT2 KV-cache compression plugin (default: disabled).",
    )
    group.add_argument(
        "--oscar-config",
        type=str,
        default=None,
        help=(
            "OSCAR plugin configuration as a JSON string or path to a JSON file "
            "(default: '{}'). Controls rotation paths/auto-generation, variant, "
            f"mixed_length_threshold (default {DEFAULT_THRESHOLD} prompt tokens, null for all OSCAR), "
            "sink/recent window sizes, and clipping ratios."
        ),
    )
    return parser


def _parse_bool(value: Any, name: str) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _parse_positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if type(value) is not int or (value < 0 if allow_zero else value <= 0):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be an integer {bound}, got {value!r}")
    return value


def _parse_ratio(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in (0, 1], got {value!r}")
    result = float(value)
    if not (0.0 < result <= 1.0):
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return result


def parse_oscar_config(raw: str | Mapping[str, Any] | None) -> dict[str, Any]:
    """Parse and validate --oscar-config JSON string, file path, or mapping."""
    if raw is None:
        supplied: dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        supplied = dict(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            supplied = {}
        elif text.startswith("{"):
            try:
                loaded = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid --oscar-config JSON: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError("--oscar-config must be a JSON object")
            supplied = loaded
        else:
            path = Path(text).expanduser()
            if not path.is_file():
                raise ValueError(
                    f"--oscar-config must be a JSON object string or an existing JSON file path: {text!r}"
                )
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"failed to read --oscar-config file {path}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"--oscar-config file must contain a JSON object: {path}")
            supplied = loaded
    else:
        raise ValueError(f"unsupported --oscar-config type: {type(raw).__name__}")

    unknown = sorted(set(supplied) - ALLOWED_OSCAR_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"unknown --oscar-config keys: {unknown}; "
            f"allowed keys: {sorted(ALLOWED_OSCAR_CONFIG_KEYS)}"
        )

    config = deepcopy(DEFAULT_OSCAR_CONFIG)
    config.update(supplied)

    if config["variant"] not in ("candidate", "baseline"):
        raise ValueError(f"--oscar-config variant must be 'candidate' or 'baseline', got {config['variant']!r}")
    if config["rotation_method"] not in ("qqt_sst", "hadamard"):
        raise ValueError(
            f"--oscar-config rotation_method must be 'qqt_sst' or 'hadamard', got {config['rotation_method']!r}"
        )
    if config["rotation_variant"] not in (None, "shared_v1", "perhead_center"):
        raise ValueError(
            "--oscar-config rotation_variant must be null, 'shared_v1', or 'perhead_center', "
            f"got {config['rotation_variant']!r}"
        )
    if config["rotation_variant"] == "perhead_center" and config["rotation_method"] != "qqt_sst":
        raise ValueError("--oscar-config rotation_variant='perhead_center' requires rotation_method='qqt_sst'")
    if config["rotation_dir"] is not None and config["rotation_artifact"] is not None:
        raise ValueError("--oscar-config cannot specify both 'rotation_dir' and 'rotation_artifact'")
    for path_key in (
        "rotation_dir",
        "rotation_artifact",
        "rotation_k_path",
        "rotation_v_path",
        "rotation_calibration_prompts",
        "cache_dir",
    ):
        value = config[path_key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"--oscar-config {path_key} must be a non-empty path string or null")
    if bool(config["rotation_k_path"]) != bool(config["rotation_v_path"]):
        raise ValueError("--oscar-config requires both 'rotation_k_path' and 'rotation_v_path' together")
    if config["attention_opts"] is not None:
        if not isinstance(config["attention_opts"], str) or not config["attention_opts"].strip():
            raise ValueError("--oscar-config attention_opts must be a string like '2,3,4' or 'none'")
    if config["current_fia_mode"] not in (None, "v1", "b", "c"):
        raise ValueError(
            f"--oscar-config current_fia_mode must be null, 'v1', 'b', or 'c', got {config['current_fia_mode']!r}"
        )

    config["rotation_calibration_tokens"] = _parse_positive_int(
        config["rotation_calibration_tokens"], "rotation_calibration_tokens"
    )
    workers = config["rotation_workers"]
    if workers != "auto":
        config["rotation_workers"] = _parse_positive_int(workers, "rotation_workers")
    config["sink_tokens"] = _parse_positive_int(config["sink_tokens"], "sink_tokens", allow_zero=True)
    config["recent_tokens"] = _parse_positive_int(config["recent_tokens"], "recent_tokens")
    config["k_clip_ratio"] = _parse_ratio(config["k_clip_ratio"], "k_clip_ratio")
    config["v_clip_ratio"] = _parse_ratio(config["v_clip_ratio"], "v_clip_ratio")
    config["auto_prepare_rotations"] = _parse_bool(config["auto_prepare_rotations"], "auto_prepare_rotations")
    config["mixed_length"] = _parse_bool(config["mixed_length"], "mixed_length")
    if config["mixed_length_threshold"] is not None:
        config["mixed_length_threshold"] = _parse_positive_int(
            config["mixed_length_threshold"], "mixed_length_threshold"
        )
    config["mixed_length_threshold"] = mixed_length_threshold(config)
    config["mixed_length"] = config["mixed_length_threshold"] is not None
    config["diagnose_guard"] = _parse_bool(config["diagnose_guard"], "diagnose_guard")
    config["phase_timeout_seconds"] = _parse_positive_int(
        config["phase_timeout_seconds"], "phase_timeout_seconds"
    )
    config["shutdown_timeout_seconds"] = _parse_positive_int(
        config["shutdown_timeout_seconds"], "shutdown_timeout_seconds"
    )
    return config


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _set_field(obj: Any, key: str, value: Any) -> None:
    if isinstance(obj, dict):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _as_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump())
    if hasattr(obj, "to_dict"):
        return dict(obj.to_dict())
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return {}


def canonicalize_kv_transfer_config(kv_transfer_config: Any, *, enable_oscar: bool) -> dict[str, Any] | None:
    """Validate and normalize --kv-transfer-config for OSCAR vs native serving.

    - When OSCAR is disabled: rejects OscarAscendStoreConnector and leaves
      native connectors (e.g. AscendStoreConnector) untouched.
    - When OSCAR is enabled: requires OscarAscendStoreConnector if KV transfer
      is configured, fills canonical defaults in-place, and returns the
      validated ``kv_offload`` dictionary.
    """
    if kv_transfer_config is None:
        return None
    if isinstance(kv_transfer_config, str):
        kv_transfer_config = json.loads(kv_transfer_config)
    connector = _get_field(kv_transfer_config, "kv_connector")
    if not enable_oscar:
        if connector == OSCAR_CONNECTOR:
            raise ValueError(
                "OscarAscendStoreConnector requires --enable-oscar. "
                "Either add --enable-oscar or use native AscendStoreConnector when OSCAR is disabled."
            )
        return None

    if connector != OSCAR_CONNECTOR:
        raise ValueError(
            f"--enable-oscar with KV offload requires kv_connector={OSCAR_CONNECTOR!r}, "
            f"got {connector!r}. Use --kv-transfer-config '{CANONICAL_OFFLOAD_EXAMPLE}'"
        )

    if not _get_field(kv_transfer_config, "kv_connector_module_path"):
        _set_field(kv_transfer_config, "kv_connector_module_path", OSCAR_CONNECTOR_MODULE)
    if not _get_field(kv_transfer_config, "kv_role"):
        _set_field(kv_transfer_config, "kv_role", "kv_both")
    if not _get_field(kv_transfer_config, "kv_load_failure_policy"):
        _set_field(kv_transfer_config, "kv_load_failure_policy", "fail")

    raw_extra = _get_field(kv_transfer_config, "kv_connector_extra_config")
    extra = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}
    normalized_extra: dict[str, Any] = {}
    for key, value in extra.items():
        if key in ("enabled", "load_async", "use_layerwise"):
            normalized_extra[key] = _parse_bool(value, f"kv_connector_extra_config.{key}")
        elif key == "max_batch_objects":
            normalized_extra[key] = _parse_positive_int(value, "kv_connector_extra_config.max_batch_objects")
        elif key == "timeout_seconds":
            if isinstance(value, str):
                try:
                    value = float(value)
                    if value.is_integer():
                        value = int(value)
                except ValueError as exc:
                    raise ValueError(f"kv_connector_extra_config.timeout_seconds must be numeric, got {value!r}") from exc
            normalized_extra[key] = value
        else:
            normalized_extra[key] = value

    normalized_extra.setdefault("enabled", True)
    normalized_extra.setdefault("backend", "memcache")
    normalized_extra.setdefault("use_layerwise", False)
    normalized_extra.setdefault("load_async", True)
    normalized_extra.setdefault("max_batch_objects", 256)
    normalized_extra.setdefault("timeout_seconds", 60)

    _set_field(kv_transfer_config, "kv_connector_extra_config", normalized_extra)

    # Validate against the canonical OSCAR offload contract.
    proxy = argparse.Namespace(
        kv_connector=_get_field(kv_transfer_config, "kv_connector"),
        kv_connector_module_path=_get_field(kv_transfer_config, "kv_connector_module_path"),
        kv_role=_get_field(kv_transfer_config, "kv_role"),
        kv_load_failure_policy=_get_field(kv_transfer_config, "kv_load_failure_policy"),
        kv_connector_extra_config=_get_field(kv_transfer_config, "kv_connector_extra_config"),
    )
    validate_transfer_config(proxy)

    options = offload_options(
        {"kv_offload": {k: v for k, v in normalized_extra.items() if k != "use_layerwise"}}
    )
    assert options is not None
    return {
        "enabled": True,
        "backend": options["backend"],
        "load_async": options["load_async"],
        "max_batch_objects": options["max_batch_objects"],
        "timeout_seconds": options["timeout_seconds"],
    }


def _resolve_model_path(args: argparse.Namespace) -> str:
    model = getattr(args, "model_tag", None) or getattr(args, "model", None)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("--enable-oscar requires a local model directory via `vllm serve <model>` or `--model`")
    return model


def _resolve_served_model_name(args: argparse.Namespace, model_path: str) -> str:
    served = getattr(args, "served_model_name", None)
    if isinstance(served, (list, tuple)):
        for item in served:
            if isinstance(item, str) and item.strip():
                return item.strip()
    elif isinstance(served, str) and served.strip():
        return served.strip()
    return Path(model_path).name or model_path


def _inspect_model_json(model_path: str) -> dict[str, Any]:
    config_file = Path(model_path).expanduser() / "config.json"
    if not config_file.is_file():
        return {}
    try:
        data = json.loads(config_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _resolve_dtype(raw_dtype: Any, model_json: Mapping[str, Any]) -> str:
    dtype = str(raw_dtype or "auto").removeprefix("torch.")
    if dtype == "auto":
        text_cfg = model_json.get("text_config", model_json)
        if isinstance(text_cfg, Mapping):
            detected = text_cfg.get("dtype") or text_cfg.get("torch_dtype")
            if isinstance(detected, str) and detected:
                return detected.removeprefix("torch.")
        detected = model_json.get("dtype") or model_json.get("torch_dtype")
        if isinstance(detected, str) and detected:
            return detected.removeprefix("torch.")
        return "bfloat16"
    if dtype == "bf16":
        return "bfloat16"
    return dtype


def _normalize_compilation_config(raw: Any) -> dict[str, Any]:
    data = _as_plain_dict(raw)
    result: dict[str, Any] = {}
    sizes = data.get("cudagraph_capture_sizes")
    if isinstance(sizes, (list, tuple)) and sizes:
        result["cudagraph_capture_sizes"] = [int(x) for x in sizes]
    else:
        result["cudagraph_capture_sizes"] = []
    mode = data.get("cudagraph_mode")
    if mode is not None:
        result["cudagraph_mode"] = str(getattr(mode, "name", mode))
    for cache_field in ("cache_dir", "local_cache_dir"):
        if data.get(cache_field):
            result[cache_field] = data[cache_field]
    return result


def default_rotation_cache_base(oscar_cfg: Mapping[str, Any], env: Mapping[str, str]) -> Path:
    explicit = oscar_cfg.get("cache_dir")
    if explicit:
        return Path(str(explicit)).expanduser().resolve()
    xdg = env.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "oscar_ascend" / "rotations").resolve()


def resolve_rotation_destination(
    config: Mapping[str, Any],
    oscar_cfg: Mapping[str, Any],
    *,
    fingerprint: str,
    env: Mapping[str, str],
) -> Path:
    """Resolve the target rotation artifact path from --oscar-config or default cache."""
    method = config.get("rotation_method", "qqt_sst")
    filename = "hadamard.pt" if method == "hadamard" else "calibrated.pt"
    if oscar_cfg.get("rotation_artifact"):
        return Path(str(oscar_cfg["rotation_artifact"])).expanduser().resolve()
    if oscar_cfg.get("rotation_dir"):
        return (Path(str(oscar_cfg["rotation_dir"])).expanduser().resolve() / filename)
    return _default_cached_rotation_path(config, oscar_cfg, fingerprint=fingerprint, env=env)


def _default_cached_rotation_path(
    config: Mapping[str, Any],
    oscar_cfg: Mapping[str, Any],
    *,
    fingerprint: str,
    env: Mapping[str, str],
) -> Path:
    from .rotations import calibration_cache_identity

    cache_base = default_rotation_cache_base(oscar_cfg, env)
    if config.get("rotation_method", "qqt_sst") == "hadamard":
        return cache_base / fingerprint / "hadamard.pt"
    identity = calibration_cache_identity(config, fingerprint)
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]
    return cache_base / fingerprint / ("qqt_sst_" + digest) / "calibrated.pt"


def _complete_manifest_matches(destination: Path, *, fingerprint: str, method: str) -> bool:
    if method == "hadamard":
        return destination.is_file()
    directory = destination.parent
    complete = directory / ".oscar.complete.json"
    pending = directory / ".oscar.pending.json"
    if pending.exists() or not destination.is_file() or not complete.is_file():
        return False
    if not (directory / K_FILENAME).is_file() or not (directory / V_FILENAME).is_file():
        return False
    try:
        manifest = json.loads(complete.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(manifest, dict)
        and manifest.get("model_fingerprint") == fingerprint
        and destination.name in manifest.get("files", {})
    )


def synthesize_oscar_config(
    args: argparse.Namespace,
    oscar_cfg: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    kv_offload: dict[str, Any] | None,
    require_model: bool = True,
) -> dict[str, Any]:
    """Synthesize a complete OSCAR effective config from vllm serve CLI args."""
    from tools.model_config import apply_model_options
    from tools.serving_variants import variant_config

    model_path = _resolve_model_path(args)
    served_name = _resolve_served_model_name(args, model_path)
    model_json = _inspect_model_json(model_path)
    dtype = _resolve_dtype(getattr(args, "dtype", "auto"), model_json)

    tp_size = getattr(args, "tensor_parallel_size", 1)
    dp_size = getattr(args, "data_parallel_size", 1)
    tp_size = 1 if tp_size is None else tp_size
    dp_size = 1 if dp_size is None else dp_size
    device_ids = getattr(args, "device_ids", None)
    devices = resolve_visible_devices(tp_size, dp_size, env, device_ids)

    raw_max_model_len = getattr(args, "max_model_len", None)
    if raw_max_model_len is not None:
        max_model_len = int(raw_max_model_len)
    else:
        text_cfg = model_json.get("text_config", model_json)
        max_model_len = int(
            (text_cfg.get("max_position_embeddings") if isinstance(text_cfg, Mapping) else None)
            or model_json.get("max_position_embeddings")
            or 262144
        )

    raw_max_num_seqs = getattr(args, "max_num_seqs", None)
    max_num_seqs = int(raw_max_num_seqs) if raw_max_num_seqs is not None else 128

    raw_batched = getattr(args, "max_num_batched_tokens", None)
    use_native_token_budget = raw_batched is None

    raw_quant = getattr(args, "quantization", None)
    quantization_mode = "ascend" if raw_quant == "ascend" else "auto"

    raw_prefix = getattr(args, "enable_prefix_caching", None)
    enable_prefix_caching = bool(raw_prefix) if raw_prefix is not None else False

    raw_mamba_dtype = getattr(args, "mamba_cache_dtype", None) or "auto"
    raw_mamba_ssm_dtype = getattr(args, "mamba_ssm_cache_dtype", None) or "auto"

    spec_cfg = _as_plain_dict(getattr(args, "speculative_config", None))
    add_cfg = _as_plain_dict(getattr(args, "additional_config", None))
    hf_overrides = _as_plain_dict(getattr(args, "hf_overrides", None))
    compilation_cfg = _normalize_compilation_config(getattr(args, "compilation_config", None))

    base: dict[str, Any] = {
        "model": model_path,
        "served_model_name": served_name,
        "dtype": dtype,
        "host": getattr(args, "host", None) or "0.0.0.0",
        "port": int(getattr(args, "port", 8000) or 8000),
        "devices": devices,
        "tensor_parallel_size": tp_size,
        "data_parallel_size": dp_size,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": float(getattr(args, "gpu_memory_utilization", 0.9) or 0.9),
        "use_native_token_budget": use_native_token_budget,
        "enable_prefix_caching": enable_prefix_caching,
        "compilation_config": compilation_cfg,
        "speculative_config": spec_cfg,
        "additional_config": add_cfg,
        "hf_overrides": hf_overrides,
        "revision": getattr(args, "revision", None),
        "quantization_mode": quantization_mode,
        "mamba_cache_dtype": str(raw_mamba_dtype),
        "mamba_ssm_cache_dtype": str(raw_mamba_ssm_dtype),
        "sink_tokens": oscar_cfg["sink_tokens"],
        "recent_tokens": oscar_cfg["recent_tokens"],
        "rotation_method": oscar_cfg["rotation_method"],
        "rotation_calibration_tokens": oscar_cfg["rotation_calibration_tokens"],
        "k_clip_ratio": oscar_cfg["k_clip_ratio"],
        "v_clip_ratio": oscar_cfg["v_clip_ratio"],
        "diagnose_guard": oscar_cfg["diagnose_guard"],
        "phase_timeout_seconds": oscar_cfg["phase_timeout_seconds"],
        "shutdown_timeout_seconds": oscar_cfg["shutdown_timeout_seconds"],
    }
    if device_ids is not None:
        base["device_ids"] = list(device_ids)
    if not use_native_token_budget:
        base["max_num_batched_tokens"] = int(raw_batched)
    if oscar_cfg.get("rotation_calibration_prompts"):
        base["rotation_calibration_prompts"] = oscar_cfg["rotation_calibration_prompts"]
    if oscar_cfg.get("rotation_k_path") and oscar_cfg.get("rotation_v_path"):
        base["rotation_k_path"] = oscar_cfg["rotation_k_path"]
        base["rotation_v_path"] = oscar_cfg["rotation_v_path"]
    if kv_offload is not None:
        base["kv_offload"] = dict(kv_offload)

    if oscar_cfg["variant"] == "baseline" and kv_offload is not None:
        raise ValueError("baseline variant does not support OSCAR KV offload; use variant='candidate'")

    resolved = apply_model_options(base, require_model=require_model)
    effective = variant_config(
        resolved,
        oscar_cfg["variant"],
        attention_opts=oscar_cfg["attention_opts"],
        current_fia=oscar_cfg["current_fia_mode"],
    )

    threshold = mixed_length_threshold(oscar_cfg) if oscar_cfg["variant"] == "candidate" else None
    effective["mixed_length"] = threshold is not None
    effective["mixed_length_threshold"] = threshold
    # Preserve an explicit rotation_variant override from --oscar-config.
    if oscar_cfg.get("rotation_variant") is not None:
        effective["rotation_variant"] = oscar_cfg["rotation_variant"]
    return effective


def _run_prepare_subprocess(
    config_path: Path,
    destination: Path,
    *,
    workers: str | int,
    env: Mapping[str, str],
    import_pair: tuple[Path, Path] | None = None,
    runner=None,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "tools.prepare_rotations",
        "--config",
        str(config_path),
        "--output",
        str(destination),
        "--workers",
        str(workers),
    ]
    if import_pair is not None:
        cmd += ["--import-k", str(import_pair[0]), "--import-v", str(import_pair[1])]
    child_env = dict(env)
    child_env["OSCAR_ENABLED"] = "0"
    child_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    child_env.pop("OSCAR_ROTATION_ARTIFACT", None)
    if runner is not None:
        runner(cmd, env=child_env)
        return
    subprocess.run(cmd, env=child_env, check=True)


def ensure_rotations_ready(
    config: dict[str, Any],
    config_path: Path,
    oscar_cfg: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    runner=None,
) -> Path:
    """Resolve, reuse, import, or auto-generate the rotation artifact before engine start."""
    from .rotations import checkpoint_identity

    _, _, fingerprint = checkpoint_identity(Path(config["model"]))
    method = config.get("rotation_method", "qqt_sst")
    destination = resolve_rotation_destination(config, oscar_cfg, fingerprint=fingerprint, env=env)

    # 1. Exact artifact already present and complete at destination -> reuse immediately.
    if _complete_manifest_matches(destination, fingerprint=fingerprint, method=method):
        print(f"[oscar] Reusing rotation artifact: {destination}", flush=True)
        return destination

    # 2. Explicit K/V pair paths supplied in --oscar-config -> CPU import (no model forward).
    if oscar_cfg.get("rotation_k_path") and oscar_cfg.get("rotation_v_path"):
        k_src = Path(str(oscar_cfg["rotation_k_path"])).expanduser().resolve()
        v_src = Path(str(oscar_cfg["rotation_v_path"])).expanduser().resolve()
        if not k_src.is_file() or not v_src.is_file():
            raise ValueError(f"specified rotation K/V pair files do not exist: k={k_src}, v={v_src}")
        target = destination
        if k_src.parent == target.parent or v_src.parent == target.parent:
            target = _default_cached_rotation_path(config, oscar_cfg, fingerprint=fingerprint, env=env)
            if _complete_manifest_matches(target, fingerprint=fingerprint, method=method):
                print(f"[oscar] Reusing imported rotation artifact: {target}", flush=True)
                return target
        print(f"[oscar] Importing pre-generated rotation K/V pair into {target} (CPU-only, no calibration)...", flush=True)
        _run_prepare_subprocess(
            config_path,
            target,
            workers=oscar_cfg["rotation_workers"],
            env=env,
            import_pair=(k_src, v_src),
            runner=runner,
        )
        return target

    # 3. User pointed rotation_dir to a directory containing raw K/V pair files
    #    (e.g. copied from another machine or on read-only NFS) -> CPU import into
    #    local writable cache without running calibration or mutating rotation_dir.
    if method == "qqt_sst" and oscar_cfg.get("rotation_dir"):
        rot_dir = Path(str(oscar_cfg["rotation_dir"])).expanduser().resolve()
        dir_k = rot_dir / K_FILENAME
        dir_v = rot_dir / V_FILENAME
        if dir_k.is_file() and dir_v.is_file():
            local_target = _default_cached_rotation_path(config, oscar_cfg, fingerprint=fingerprint, env=env)
            if _complete_manifest_matches(local_target, fingerprint=fingerprint, method=method):
                print(f"[oscar] Reusing locally imported rotation artifact: {local_target}", flush=True)
                return local_target
            print(
                f"[oscar] Found pre-generated K/V pair in {rot_dir}; importing into local cache {local_target}...",
                flush=True,
            )
            _run_prepare_subprocess(
                config_path,
                local_target,
                workers=oscar_cfg["rotation_workers"],
                env=env,
                import_pair=(dir_k, dir_v),
                runner=runner,
            )
            return local_target

    # 4. Artifact missing at destination -> auto-generate if allowed, else fail with instructions.
    if not oscar_cfg["auto_prepare_rotations"]:
        raise RuntimeError(
            f"OSCAR rotation artifact missing at {destination} and auto_prepare_rotations=false. "
            f"Pre-generate it with: oscar-prepare-rotations {config['model']} "
            f"--tensor-parallel-size {config['tensor_parallel_size']} "
            f"--output {destination}"
        )

    # Recover cleanly if a prior calibration into a custom path was interrupted.
    if method == "qqt_sst" and (destination.parent / ".oscar.pending.json").exists() and destination.exists():
        destination.unlink(missing_ok=True)

    print(
        f"[oscar] Rotation artifact not found at {destination}; "
        f"auto-generating ({method}) before starting vLLM server...",
        flush=True,
    )
    _run_prepare_subprocess(
        config_path,
        destination,
        workers=oscar_cfg["rotation_workers"],
        env=env,
        runner=runner,
    )
    return destination


def _write_session_config(config: Mapping[str, Any], path: Path | None = None) -> Path:
    if path is None:
        directory = Path(tempfile.mkdtemp(prefix="oscar-serve-"))
        _session_tempdirs.append(directory)
        path = directory / f"effective-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def validate_oscar_cli_args(args: argparse.Namespace) -> None:
    """Fast host-only validation called during vllm serve argument validation."""
    enable_oscar = bool(getattr(args, "enable_oscar", False))
    raw_cfg = getattr(args, "oscar_config", None)
    kv_transfer = getattr(args, "kv_transfer_config", None)

    if not enable_oscar:
        canonicalize_kv_transfer_config(kv_transfer, enable_oscar=False)
        if raw_cfg is not None and str(raw_cfg).strip() not in ("", "{}"):
            print(
                "[oscar] Note: --oscar-config was supplied without --enable-oscar; "
                "OSCAR remains disabled (pass --enable-oscar to activate).",
                flush=True,
            )
        return

    parse_oscar_config(raw_cfg)
    canonicalize_kv_transfer_config(kv_transfer, enable_oscar=True)


def bootstrap_from_cli_args(
    args: argparse.Namespace,
    *,
    env: dict[str, str] | None = None,
    prepare_runner=None,
    activate_hooks: bool = True,
    validate_ops: bool = True,
) -> dict[str, Any] | None:
    """Bootstrap OSCAR from parsed ``vllm serve`` CLI args in Process 0.

    Returns the synthesized effective OSCAR config when enabled, or ``None``
    when ``--enable-oscar`` is False. Safe to call multiple times (idempotent
    per ``args`` instance).
    """
    if getattr(args, "_oscar_bootstrapped", False):
        return getattr(args, "_oscar_effective_config", None)

    enable_oscar = bool(getattr(args, "enable_oscar", False))
    if not enable_oscar:
        validate_oscar_cli_args(args)
        args._oscar_bootstrapped = True
        args._oscar_effective_config = None
        return None

    target_env_map = os.environ if env is None else env
    oscar_cfg = parse_oscar_config(getattr(args, "oscar_config", None))
    kv_offload = canonicalize_kv_transfer_config(
        getattr(args, "kv_transfer_config", None), enable_oscar=True
    )

    # Host-only validation of compiled AscendC operators (no torch/NPU import).
    if validate_ops:
        from .ops.loader import validate_build_artifacts

        validate_build_artifacts()

    config = synthesize_oscar_config(
        args, oscar_cfg, env=target_env_map, kv_offload=kv_offload, require_model=True
    )

    selected = ",".join(str(x) for x in config["devices"])
    # Native vLLM applies --device-ids against the original visibility mask
    # and slices the result once per DP replica. Only calibration (a separate
    # LLM without --device-ids) needs the resolved physical list as its mask.
    if "device_ids" not in config:
        target_env_map["ASCEND_RT_VISIBLE_DEVICES"] = selected

    session_path = _write_session_config(config)

    # Ensure rotation artifacts exist (reuse, CPU-import, or isolated calibration).
    rotation_path = ensure_rotations_ready(
        config, session_path, oscar_cfg,
        env=dict(target_env_map, ASCEND_RT_VISIBLE_DEVICES=selected), runner=prepare_runner
    )
    config["rotation_artifact"] = str(rotation_path)
    _write_session_config(config, session_path)

    # Isolate vLLM compile cache before torch/vLLM engine startup.
    from tools.compile_cache import select_compile_cache
    from tools.startup_threads import THREAD_ENV, serving_env

    cache_info = select_compile_cache(config, native=False, env=target_env_map)
    print("[oscar] COMPILE_CACHE " + json.dumps(cache_info, separators=(",", ":")), flush=True)

    # Match serving thread defaults without mutating unrelated env vars.
    clean_threads = serving_env(target_env_map)
    for key in THREAD_ENV:
        target_env_map.pop(key, None)
    target_env_map["OMP_NUM_THREADS"] = clean_threads["OMP_NUM_THREADS"]

    # Offload child processes require deterministic hashing and CUDA_VISIBLE_DEVICES mirror.
    if kv_offload is not None:
        target_env_map.setdefault("PYTHONHASHSEED", "0")
        target_env_map["CUDA_VISIBLE_DEVICES"] = target_env_map.get("ASCEND_RT_VISIBLE_DEVICES") or selected

    if oscar_cfg["diagnose_guard"]:
        target_env_map["OSCAR_GUARD_HOST_SYNC"] = "1"
        if hasattr(args, "enforce_eager"):
            args.enforce_eager = True

    if config.get("experimental_bf16_attention", False) and not oscar_cfg["diagnose_guard"]:
        target_env_map.pop("OSCAR_PASSIVE_TIMING_CONTROL", None)

    plugins = [p.strip() for p in target_env_map.get("VLLM_PLUGINS", "").split(",") if p.strip()]
    if plugins:
        for required in ("ascend", "ascend_model", "oscar_ascend"):
            if required not in plugins:
                plugins.append(required)
        target_env_map["VLLM_PLUGINS"] = ",".join(plugins)

    target_env_map["OSCAR_TARGET_CONFIG"] = str(session_path.resolve())
    target_env_map["OSCAR_ROTATION_ARTIFACT"] = str(rotation_path)
    target_env_map["OSCAR_ENABLED"] = "1"

    print(
        f"[oscar] ENABLED variant={oscar_cfg['variant']} "
        f"mixed_length={config['mixed_length']} mixed_length_threshold={config['mixed_length_threshold']} "
        f"current_fia={config.get('current_fia_mode', 'v1')} "
        f"offload={'on' if kv_offload else 'off'} "
        f"dp={config['data_parallel_size']} tp={config['tensor_parallel_size']} "
        f"devices={selected} rotation={rotation_path}",
        flush=True,
    )

    if activate_hooks:
        from .plugin import activate_oscar

        activate_oscar()

    args._oscar_bootstrapped = True
    args._oscar_effective_config = config
    return config
