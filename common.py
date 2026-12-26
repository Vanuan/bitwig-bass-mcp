"""Shared helpers for the bass-mcp server (paths, bridge HTTP)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from bitwig_core_mcp import paths as _paths
from bitwig_core_mcp.bridge import BRIDGE_BASE, BridgeError, bridge_request as _core_bridge_request
from bitwig_core_mcp.core import project_info

_RESOLVER = _paths.PathResolver(
    base_url=BRIDGE_BASE,
    work_env_keys=(
        "BASS_MCP_WORK_DIR",
        "BASS_MCP_DSP_WORK_DIR",
        "DRUMSMCP_WORK_DIR",
        "DRUMSMCP_DSP_WORK_DIR",
    ),
    samples_env_keys=(
        "BASS_MCP_SAMPLES_DIR",
        "BITWIG_MANAGED_SAMPLES_DIR",
        "DRUMSMCP_SAMPLES_DIR",
    ),
)

WORK_DIR = _RESOLVER.work_dir()


def project_snapshot() -> dict | None:
    try:
        return project_info(base_url=BRIDGE_BASE)
    except Exception:
        return None


def samples_dir() -> Path:
    return _RESOLVER.managed_samples_dir()


def resolve_audio_path(p: str | os.PathLike) -> Path:
    """Resolve an input file inside the configured read allowlist."""
    return _RESOLVER.resolve_audio_path(p)


def resolve_output_path(p: str | os.PathLike, *, persistent: bool = False) -> Path:
    return _RESOLVER.resolve_output_path(p, persistent=persistent)


def bridge_request(method: str, path: str, query: dict | None = None,
                   body: dict | None = None, timeout: float = 30.0):
    return _core_bridge_request(
        method, path, query=query, body=body, timeout=timeout, base_url=BRIDGE_BASE
    )


def write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)!r}")


def to_db(x: float, floor: float = -120.0) -> float:
    if x is None or not math.isfinite(x) or x <= 0:
        return floor
    return max(floor, 20.0 * math.log10(x))


__all__ = [
    "BRIDGE_BASE",
    "BridgeError",
    "WORK_DIR",
    "bridge_request",
    "project_snapshot",
    "resolve_audio_path",
    "resolve_output_path",
    "samples_dir",
    "to_db",
    "write_json",
]
