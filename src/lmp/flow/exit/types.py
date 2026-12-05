"""Typed route payloads for exit nodes."""

from __future__ import annotations

from typing import Literal

GeneratorExitRoute = Literal["policy"]
AdversaryExitRoute = Literal["generalize", "inconclusive", "counterexample"]
