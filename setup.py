"""Build and stage OSCAR AscendC operators during ``pip install``.

Notes:
- Offload dependencies (memcache-hybrid / memfabric-hybrid / pyzmq) are
  intentionally NOT installed by OSCAR; they belong to the host/serving image.
- On NPU hosts where ``torch`` and ``torch_npu`` are preinstalled, invoke
  ``pip install --no-build-isolation .`` (or ``-e .``) so the build sees the
  active PyTorch/torch_npu headers.
- Set ``OSCAR_SKIP_BUILD_OPS=1`` only for host-only/unit-test installations
  without CANN or NPU headers.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.develop import develop as _develop

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except ImportError:  # pragma: no cover - older setuptools fallback
    _editable_wheel = None

ROOT = Path(__file__).resolve().parent
BUILD_DEPS = ("cmake>=3.26", "ninja", "pybind11>=3", "threadpoolctl>=3")


def _skip_ops_build() -> bool:
    return os.environ.get("OSCAR_SKIP_BUILD_OPS", "").strip().lower() in {"1", "true", "yes"}


def _prepend_python_bin_to_path() -> None:
    bin_dir = str(Path(sys.executable).resolve().parent)
    current = os.environ.get("PATH", "")
    parts = current.split(os.pathsep) if current else []
    if bin_dir not in parts:
        os.environ["PATH"] = bin_dir + (os.pathsep + current if current else "")


def _ensure_build_dependencies() -> None:
    """Install missing OSCAR build tools when running under --no-build-isolation."""
    _prepend_python_bin_to_path()
    missing: list[str] = []
    if shutil.which("cmake") is None:
        missing.append("cmake>=3.26")
    if shutil.which("ninja") is None:
        missing.append("ninja")
    if importlib.util.find_spec("pybind11") is None:
        missing.append("pybind11>=3")
    if importlib.util.find_spec("threadpoolctl") is None:
        missing.append("threadpoolctl>=3")
    if not missing:
        return
    if os.environ.get("OSCAR_NO_AUTO_INSTALL_BUILD_DEPS", "").strip().lower() in {"1", "true", "yes"}:
        raise RuntimeError(
            "Missing OSCAR build dependencies: "
            + ", ".join(missing)
            + ". Install them first or unset OSCAR_NO_AUTO_INSTALL_BUILD_DEPS."
        )
    print(f"[oscar-setup] Installing missing OSCAR build dependencies: {' '.join(missing)}", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", *missing]
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Failed to install OSCAR build dependencies ("
            + ", ".join(missing)
            + "). In offline environments, pre-install them and re-run "
            "pip install --no-build-isolation ."
        )
    _prepend_python_bin_to_path()


def _detect_soc() -> str:
    # 1. Explicit OSCAR override always wins.
    explicit = os.environ.get("OSCAR_SOC_VERSION")
    if explicit and explicit.strip():
        return explicit.strip()
    # 2. Prefer actual mounted NPU hardware over a container-baked SOC_VERSION
    #    (official vllm-ascend A2 images often export SOC_VERSION=ascend910b1
    #    even when running on 910B4 hosts).
    probe = subprocess.run(
        [sys.executable, "-c", "import torch, torch_npu; print(torch.npu.get_device_name(0))"],
        text=True,
        capture_output=True,
        timeout=30,
    )
    if probe.returncode == 0 and probe.stdout.strip():
        return probe.stdout.strip().splitlines()[-1].strip()
    # 3. Fallback to container SOC_VERSION on headless/compiler-only hosts.
    env_soc = os.environ.get("SOC_VERSION")
    if env_soc and env_soc.strip():
        return env_soc.strip()
    return "ascend910b4"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_packaged_ops(build_dir: Path, stage_dir: Path) -> Path:
    """Copy compiled AscendC artifacts into an installed package directory.

    Rewrites manifest/signature paths to portable relative paths inside
    ``oscar_ascend/_ops_artifacts/`` while preserving the signed build
    configuration, signature, ABI version, capabilities, and SHA256 hashes.
    """
    manifest_src = build_dir / "build_manifest.json"
    signature_src = build_dir / "oscar_build_signature.json"
    if not manifest_src.is_file() or not signature_src.is_file():
        raise RuntimeError(f"AscendC build outputs missing in {build_dir}")
    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    signature = json.loads(signature_src.read_text(encoding="utf-8"))
    ext_src = Path(manifest["extension"]).resolve()
    kernel_src = Path(manifest["kernel_library"]).resolve()
    if not ext_src.is_file() or not kernel_src.is_file():
        raise RuntimeError(f"Compiled AscendC libraries missing: ext={ext_src}, kernel={kernel_src}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    lib_dir = stage_dir / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)

    ext_rel = ext_src.name
    kernel_rel = f"lib/{kernel_src.name}"
    ext_dst = stage_dir / ext_rel
    kernel_dst = stage_dir / kernel_rel
    shutil.copy2(ext_src, ext_dst)
    shutil.copy2(kernel_src, kernel_dst)

    hashes = {
        ext_rel: _sha256_file(ext_dst),
        kernel_rel: _sha256_file(kernel_dst),
    }

    packaged_manifest = dict(manifest)
    packaged_manifest.update(
        packaged=True,
        extension=ext_rel,
        kernel_library=kernel_rel,
        sha256=hashes,
    )
    packaged_signature = dict(signature)
    packaged_signature.update(
        packaged=True,
        extension=ext_rel,
        kernel_library=kernel_rel,
        sha256=hashes,
    )
    (stage_dir / "build_manifest.json").write_text(
        json.dumps(packaged_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    (stage_dir / "oscar_build_signature.json").write_text(
        json.dumps(packaged_signature, indent=2) + "\n",
        encoding="utf-8",
    )
    return stage_dir / "build_manifest.json"


_ops_built = False


def _build_ascendc_ops(*, stage_dir: Path | None) -> None:
    global _ops_built
    if _skip_ops_build():
        print("[oscar-setup] OSCAR_SKIP_BUILD_OPS=1: skipping AscendC operator build", flush=True)
        return
    if not _ops_built:
        if importlib.util.find_spec("torch_npu") is None or importlib.util.find_spec("torch") is None:
            raise RuntimeError(
                "torch and torch_npu are required to compile OSCAR AscendC operators during pip install. "
                "If torch/torch_npu are installed in the current environment, re-run with "
                "`pip install --no-build-isolation .` (or `-e .`). "
                "Set `OSCAR_SKIP_BUILD_OPS=1` to install host-only Python code without building operators."
            )
        _ensure_build_dependencies()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from tools.build_ops import build as build_ops

        soc = _detect_soc()
        jobs_env = os.environ.get("OSCAR_BUILD_JOBS")
        jobs = int(jobs_env) if jobs_env and jobs_env.isdigit() and int(jobs_env) > 0 else None
        print(f"[oscar-setup] Building OSCAR AscendC operators (soc={soc})...", flush=True)
        build_ops(log_dir=ROOT / "logs" / "build", timeout=1800, soc=soc, jobs=jobs)
        _ops_built = True
    if stage_dir is not None:
        manifest = stage_packaged_ops(ROOT / "build" / "ascendc", stage_dir)
        print(f"[oscar-setup] Staged packaged AscendC operators at {manifest}", flush=True)


class _OscarDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return not _skip_ops_build()


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            _build_ascendc_ops(stage_dir=None)
        else:
            stage_dir = Path(self.build_lib) / "oscar_ascend" / "_ops_artifacts"
            _build_ascendc_ops(stage_dir=stage_dir)


class develop(_develop):
    def run(self) -> None:
        _build_ascendc_ops(stage_dir=None)
        super().run()


cmdclass = {
    "build_py": build_py,
    "develop": develop,
}

if _editable_wheel is not None:
    class editable_wheel(_editable_wheel):
        def run(self) -> None:
            _build_ascendc_ops(stage_dir=None)
            super().run()

    cmdclass["editable_wheel"] = editable_wheel


setup(
    distclass=_OscarDistribution,
    cmdclass=cmdclass,
)
