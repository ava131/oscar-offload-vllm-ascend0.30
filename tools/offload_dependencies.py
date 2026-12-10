"""Select dependencies for the active interpreter without loading the Ascend SDK."""
from __future__ import annotations

import os
from importlib.util import find_spec

from oscar_ascend.offload.config import offload_options


def offload_install_dependencies(config: dict, environ=None) -> list[str]:
    if offload_options(config) is None:
        return []
    environ = os.environ if environ is None else environ
    source = environ.get("OSCAR_OFFLOAD_SDK_SOURCE")
    if source is None:
        # The vendor set_env.sh exposes the Python binding on PYTHONPATH and
        # its MemFabric libraries on the native loader path, outside pip.
        source = "installed" if find_spec("memcache_hybrid") is not None else "pip"
    if source == "installed":
        return ["pyzmq"]
    if source == "pip":
        return ["memfabric-hybrid", "memcache-hybrid", "pyzmq"]
    raise ValueError("OSCAR_OFFLOAD_SDK_SOURCE must be 'installed' or 'pip'")
