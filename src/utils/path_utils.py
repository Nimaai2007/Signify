"""
Path resolution utilities.

Every script in this project should get its paths through `load_config()` and
`resolve_path()` rather than hardcoding strings. This is a direct fix for the
hardcoded-path collision bug that hit the earlier Signify project (a saved
model path collided with a Python package named `models`).

Usage:
    from src.utils.path_utils import load_config, resolve_path

    cfg = load_config()
    landmarks_dir = resolve_path(cfg["paths"]["landmarks_dir"])
"""

import os
from pathlib import Path
from functools import lru_cache

import yaml


def get_project_root() -> Path:
    """
    Walk up from this file until we find config/config.yaml.
    This makes path resolution independent of the current working directory
    the script happens to be launched from.
    """
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "config" / "config.yaml").exists():
            return parent
    raise FileNotFoundError(
        "Could not locate project root (no config/config.yaml found in any "
        "parent directory). Are you running this from within continu-signify?"
    )


@lru_cache(maxsize=1)
def load_config(config_path: str = None) -> dict:
    """
    Load config/config.yaml once and cache it. Pass an explicit config_path
    to override (e.g. for tests using a fixture config).
    """
    root = get_project_root()
    path = Path(config_path) if config_path else root / "config" / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at {path}")
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(relative_path: str, create: bool = False) -> Path:
    """
    Resolve a path from config.yaml relative to the project root.

    Args:
        relative_path: path string as stored in config.yaml (e.g. "data/raw/external")
        create: if True, create the directory (or parent dir for files) if missing.
    """
    root = get_project_root()
    full_path = (root / relative_path).resolve()

    if create:
        target_dir = full_path if full_path.suffix == "" else full_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)

    return full_path


def get_all_paths() -> dict:
    """Convenience helper: returns every configured path pre-resolved to an absolute Path."""
    cfg = load_config()
    return {key: resolve_path(val) for key, val in cfg["paths"].items()}
