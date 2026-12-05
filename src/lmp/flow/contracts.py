"""Typed shared-store contracts for flow phases."""

from __future__ import annotations

from pathlib import Path
from typing import NotRequired, TypedDict

from lmp.flow.validation_types import ValidationContext
from lmp.runtime.config import RunConfig
from lmp.runtime.harness.agent import AgentResult
from lmp.runtime.paths import Paths
from lmp.runtime.timing import TimingState, Timings
from lmp.runtime.types import (
    AgentRecord,
    BatchRec,
    BenchmarkProposal,
    CounterexampleRecord,
    DoneReason,
    FrontierStats,
    JsonObject,
    ProbeTaskOutcome,
)


class GeneratorScratch(TypedDict, total=False):
    ws: Path
    preamble: str
    seeded: bool
    session_id: str | None
    last_result: AgentResult
    last_ce_traces: str
    last_ce_result: object | None
    last_ce_stage: str
    last_ce_detail: str
    counterexample_note: str
    policy_note: str
    redesign_note: str
    current_refinement_dir: str


class AdversaryScratch(TypedDict, total=False):
    ws: Path
    preamble: str
    seeded: bool
    session_id: str | None
    last_result: AgentResult
    signal: str
    current_refinement_dir: str


class BaseFlowShared(TypedDict):
    config: RunConfig
    paths: Paths
    generator: GeneratorScratch
    adversary: AdversaryScratch
    current_phase: str
    previous_phase: NotRequired[str | None]
    node_steps: int
    deadline: float | None
    started_at: float
    timing_state: TimingState
    timings: NotRequired[Timings]
    repeat_failures: int
    last_failure_sig: str | None
    train_batches: list[BatchRec]
    domain_name: str
    module_program_index: int
    gan_round: int
    adversary_round: int
    adversary_inconclusive_streak: int
    adversary_task_seed_cursor: int
    generator_iters: int
    adversary_iters: int
    current_batch: BatchRec | None
    adversary_replay_pool: NotRequired[BatchRec | None]
    latest_adversary_probe_batch: NotRequired[BatchRec | None]
    adversary_generated_task_identities: set[str]
    adversary_solvable_task_identities: set[str]
    adversary_promoted_task_identities: set[str]
    adversary_learning_task_identities: set[str]
    adversary_skipped_after_cap_identities: set[str]
    adversary_skipped_after_unverifiable_cap_identities: set[str]
    adversary_task_outcomes: dict[int, dict[str, ProbeTaskOutcome]]
    adversary_replayed_module_program_indices: set[int]
    committed_module_program_index: int
    winner_module_program_index: int
    adversary_replay_active: bool
    current_module_program_text: str | None
    current_module_program_path: str | Path | None
    empty_module_program_path: NotRequired[str | Path | None]
    empty_module_program_text: NotRequired[str]
    last_counterexample: CounterexampleRecord | None
    committed_policy_path: str | None
    committed_policy_text: str | None
    patched: bool
    proved_frontier: FrontierStats
    executed_frontier: FrontierStats
    prove_result: object | None
    execute_result: object | None
    last_validation_verdict: NotRequired[object | None]
    redesign_escalations: int
    done_reason: DoneReason | None
    generator_signature: str | None
    generator_accepts_seed: bool
    generator_source_path: NotRequired[str]
    generator_source: NotRequired[str | None]
    boundary_reason: str | None
    generator_cycle: int
    adversary_cycle: int
    generator_refinement: int
    adversary_refinement: int
    current_node_output_dir: str | None
    current_trial_dir: NotRequired[str | None]
    validation_context: NotRequired[ValidationContext]
    agent_records: list[AgentRecord]
    syntax_error: NotRequired[str | None]
    pending_benchmark_proposal: NotRequired[BenchmarkProposal]
    pending_benchmark_proposal_file: NotRequired[str]
    last_benchmark_proposal: NotRequired[BenchmarkProposal | None]
    benchmark_proposal_history: NotRequired[list[JsonObject]]
    benchmark_rejection: NotRequired[str]
    final_metrics: NotRequired[JsonObject]
    winner_module_program_path: str | None
    finalize_output_dir: NotRequired[str]


class GeneratorNodeShared(BaseFlowShared, total=False):
    pass


class AdversaryNodeShared(BaseFlowShared, total=False):
    benchmark_proposal_history: list[JsonObject]
    benchmark_rejection: str
