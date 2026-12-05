"""Typed route payloads for execute nodes."""

from __future__ import annotations

from typing import Literal

GeneratorExecuteRoute = Literal["ok", "solved", "unsolved", "failed"]
AdversaryExecuteRoute = Literal[
    "ok", "likely", "unlikely", "inconclusive", "unsolved", "failed"
]
