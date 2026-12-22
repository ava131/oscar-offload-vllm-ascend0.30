"""Lightweight once-per-process verification logging for OSCAR optimizations.

Stdlib-only at import time; O(1) set lookup on hot paths so already-emitted
milestones pay zero formatting or I/O overhead.
"""
from __future__ import annotations

import os
from typing import Any

PREFIX = "[oscar-opt]"
BRANCH_TAG = "oscar-optimize-gemini"

_EMITTED: set[tuple[int, str, Any]] = set()


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "none"
    text = str(value)
    if not text or any(ch.isspace() for ch in text):
        return repr(text)
    return text


def emit_opt_once(tag: str, *, key: Any = None, **fields: Any) -> bool:
    """Emit a ``[oscar-opt] <TAG> ...`` verification line once per worker PID."""
    pid = os.getpid()
    token = (pid, tag, key)
    if token in _EMITTED:
        return False
    _EMITTED.add(token)
    parts = [PREFIX, tag, f"pid={pid}"]
    for name, value in fields.items():
        parts.append(f"{name}={_format_value(value)}")
    print(" ".join(parts), flush=True)
    return True


def has_emitted(tag: str, *, key: Any = None) -> bool:
    return (os.getpid(), tag, key) in _EMITTED


def reset_opt_logs() -> None:
    """Clear process-local emission state (for unit tests)."""
    _EMITTED.clear()
