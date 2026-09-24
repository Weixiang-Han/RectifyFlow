from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


ENV_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def _resolve_env(value: Any) -> Any:
    if isinstance(value, str):
        match = ENV_PATTERN.match(value)
        if match:
            return os.environ.get(match.group(1), "")
        return value
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _resolve_env(item) for key, item in value.items()}
    return value


def _resolve_paths(value: Any, base: Path, key: str = "") -> Any:
    if isinstance(value, dict):
        return {name: _resolve_paths(item, base, str(name)) for name, item in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(item, base, key) for item in value]
    if not isinstance(value, str) or not value:
        return value
    path_key = key.endswith(("_root", "_path", "_file", "_dir")) or key in {
        "output_root",
        "suite",
        "manifest",
    }
    if not path_key or urlparse(value).scheme in {"http", "https"}:
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    resolved = _resolve_env(copy.deepcopy(raw))
    return _resolve_paths(resolved, config_path.parent)


def section(config: dict[str, Any], *path: str) -> dict[str, Any]:
    value: Any = config
    for key in path:
        if not isinstance(value, dict):
            return {}
        value = value.get(key, {})
    return dict(value) if isinstance(value, dict) else {}


def require(config: dict[str, Any], dotted_key: str) -> Any:
    value: Any = config
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"missing configuration value: {dotted_key}")
        value = value[key]
    if value in (None, ""):
        raise ValueError(f"empty configuration value: {dotted_key}")
    return value
