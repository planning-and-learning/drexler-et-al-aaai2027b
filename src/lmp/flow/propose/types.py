"""Typed payloads for the generator propose node."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lmp.flow.contracts import GeneratorNodeShared
from lmp.runtime.harness.agent import AgentResult

ProposeRoute = Literal["default", "failed"]


@dataclass(frozen=True)
class ProposePrep:
    shared: GeneratorNodeShared
    output_dir: Path
    prompt: str


@dataclass(frozen=True)
class ProposeResult:
    agent_result: AgentResult | None
    module_program_text: str
