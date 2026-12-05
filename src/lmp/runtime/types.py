"""Shared runtime data shapes used by the orchestration flow."""

from __future__ import annotations

from typing import Literal, TypeAlias, TypedDict

from lmp.enums import DoneReason as DoneReason, RunCategory as RunCategory

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]

Side: TypeAlias = Literal["generator", "adversary"]


class BatchRec(TypedDict, total=False):
    name: str
    dir: str
    configs: list[JsonObject]
    base_configs: list[JsonObject]
    task_configs: dict[str, JsonObject]
    task_base_config_indices: dict[str, int]
    task_identities: dict[str, str]
    solvable: list[str]
    unsolvable: list[str]
    status: str
    reason: str | None
    role: str
    intent: str
    artifacts: JsonObject
    domain_pddl: str
    source_batches: list[JsonObject]
    tool_error: str
    rejected_tasks: list[JsonObject]
    zero_solvable_configs: int
    generator_accepts_seed: bool


class FrontierStats(TypedDict, total=False):
    batches: list[str | None]
    sizes: list[int]
    denominator: int
    proved: int
    validated: int
    resource: int


class BenchmarkProposal(TypedDict, total=False):
    verdict: str
    intent: str
    configs: list[JsonObject]
    notes: str


class CounterexampleRecord(TypedDict, total=False):
    traces: str
    result: JsonObject | None
    stage: str
    detail: str
    category: str


class ProbeTaskOutcome(TypedDict, total=False):
    execute: Literal["pass", "counterexample", "resource"]
    prove: Literal["pass", "counterexample", "resource"]



class AgentRecord(TypedDict, total=False):
    ts: float
    phase: str
    kind: str
    backend: str
    model: str | None
    returncode: int
    duration_s: float
    workspace: str | None
    prompt: str
    answer: str
    raw: str
    stderr: str
