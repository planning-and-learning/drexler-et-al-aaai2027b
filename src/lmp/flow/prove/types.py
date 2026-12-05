"""Typed route payloads for prove nodes."""

from __future__ import annotations

from typing import Literal

GeneratorProveRoute = Literal["solved", "unsolved", "failed"]
AdversaryProveRoute = Literal[
    "solved", "likely", "unlikely", "inconclusive", "unsolved", "failed"
]
