"""Runir artifact-path normalization used by prompt rendering."""

from __future__ import annotations

from pathlib import Path

from pyrunir_mcp.enums import DumpFormat
from pyrunir_mcp.keys import Keys as RunirKeys

_ARTIFACT_FORMATS = {f".{fmt}" for fmt in DumpFormat}
_DICTIONARY_NAMES = (
    RunirKeys.FEATURES,
    RunirKeys.RULES,
    RunirKeys.ACTIONS,
    RunirKeys.ATOMS,
    RunirKeys.MODULES,
    RunirKeys.MEMORY,
)


def safe_artifact_path(value: object, artifact_root: str | None = None) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    if any(part in ("..", "") for part in path.parts):
        return None
    if path.is_absolute():
        return path.resolve().as_posix()
    if artifact_root:
        return (Path(artifact_root) / path).resolve().as_posix()
    return path.as_posix()


def with_format(path: str | None, output_format: str) -> str | None:
    """Point a Runir artifact path at the requested sibling rendering."""
    if not path:
        return None
    candidate = Path(path)
    if candidate.suffix in _ARTIFACT_FORMATS:
        return candidate.with_suffix(f".{output_format}").as_posix()
    return path


def run_dir_for(path: str | None) -> str | None:
    """Return the per-task run directory containing a witness artifact."""
    if not path:
        return None
    parents = Path(path).parents
    return parents[2].as_posix() if len(parents) >= 3 else None


def dictionary_files(run_dir: str, output_format: str) -> list[str]:
    """Return existing run-global dictionaries relative to ``run_dir``."""
    dicts_dir = Path(run_dir) / "dicts"
    if not dicts_dir.is_dir():
        return []
    return [
        f"dicts/{name}.{output_format}"
        for name in _DICTIONARY_NAMES
        if (dicts_dir / f"{name}.{output_format}").is_file()
    ]


def relative_artifact(
    value: object,
    run_dir: str,
    artifact_root: str | None,
    output_format: str,
) -> str | None:
    safe = with_format(safe_artifact_path(value, artifact_root), output_format)
    if not safe:
        return None
    try:
        return Path(safe).relative_to(run_dir).as_posix()
    except ValueError:
        return safe
