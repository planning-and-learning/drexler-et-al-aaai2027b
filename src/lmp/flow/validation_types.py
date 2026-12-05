"""Shared types for the execute, prove, and termination validation stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

from lmp.runtime.types import BatchRec


class ToolPrimary(TypedDict, total=False):
    successful: bool
    category: str | None
    status: str | None
    failure_category: str | None
    failing_task: str | None
    task_statuses: list[tuple[str, str | None]]
    failing_tasks: list[str]
    nonterminating_modules: list[str]
    program_status: str
    incomplete_termination_status: str
    structural_termination_num_sccs: int
    structural_termination_max_scc_features: int
    structural_termination_max_scc_boolean_features: int
    structural_termination_max_scc_numerical_features: int


class ToolResult(TypedDict, total=False):
    primary: ToolPrimary
    items: list[dict[str, Any]]
    successes: list[dict[str, Any]]
    observation: dict[str, Any]
    observations: list[dict[str, Any]]
    tool: str
    output_dir: str
    artifacts: dict[str, Any]


@dataclass
class Verdict:
    solved: bool
    counterexample: bool
    stage: str
    category: str | None = None
    traces: str = ""
    result: ToolResult | None = None
    detail: str = ""
    extras: dict[str, object] = field(default_factory=lambda: {})
    verified: bool = False


class ValidationContext(TypedDict, total=False):
    rec: BatchRec
    domain: str
    problem_dir: str
    program_path: str
    original_denominator: int
    execute_resource: int
    prove_resource: int
    execute_results: list[tuple[str, ToolResult]]
    prove_results: list[tuple[str, ToolResult]]
    index: int
