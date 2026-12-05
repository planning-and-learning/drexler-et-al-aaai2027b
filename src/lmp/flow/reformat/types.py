"""Typed payloads for reformat nodes."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NotRequired, TypedDict


class ReformatResult(TypedDict):
    ok: bool
    error: str
    tool_error: NotRequired[bool]
    repaired: NotRequired[bool]
    repair_attempts: NotRequired[int]
    repaired_path: NotRequired[Path]


class SyntaxRepairResult(TypedDict):
    ok: bool
    text: str | None
    error: str
    attempt: int
    attempt_dir: NotRequired[Path]
    scratch_path: NotRequired[Path]


ReformatRoute = Literal["ok", "replay", "parse_error", "failed"]
