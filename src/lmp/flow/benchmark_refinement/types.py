"""Typed route payloads for adversary benchmark phases."""

from __future__ import annotations

from typing import Literal

BenchmarkProposeRoute = Literal["ok", "retry", "failed"]
BenchmarkCreateRoute = Literal["ok", "retry", "failed"]
