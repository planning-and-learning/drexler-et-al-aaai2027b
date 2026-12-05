"""Deterministic timing attribution and terminal report tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from lmp.enums import DoneReason
from lmp.keys import Keys
from lmp.runtime import timing
from lmp.runtime.config import RunConfig
from lmp.runtime.reporting import render_summary
from lmp.runtime.shared import collect_metrics, write_result


def test_timing_snapshot_attributes_agentic_non_agentic_and_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter((2.0, 3.0, 5.0, 9.0, 10.0))
    monkeypatch.setattr(timing.time, "monotonic", lambda: next(clock))
    shared: dict[str, Any] = {
        "started_at": 0.0,
        "current_phase": "init",
        Keys.TIMING_STATE: timing.init_timing(0.0),
    }

    timing.transition_phase(shared)
    shared["current_phase"] = "generator:propose"
    with timing.agent_timer(shared, "generator"):
        pass
    timing.transition_phase(shared)
    shared["current_phase"] = "adversary:prove"
    snapshot = timing.snapshot_timing(shared)

    assert snapshot[Keys.GENERATOR] == {
        Keys.AGENTIC_S: 2.0,
        Keys.NON_AGENTIC_S: 5.0,
        Keys.STRUCTURAL_TERMINATION_S: 0.0,
        Keys.TOTAL_S: 7.0,
        Keys.N_AGENT_CALLS: 1,
    }
    assert snapshot[Keys.ADVERSARY] == {
        Keys.AGENTIC_S: 0.0,
        Keys.NON_AGENTIC_S: 1.0,
        Keys.STRUCTURAL_TERMINATION_S: 0.0,
        Keys.TOTAL_S: 1.0,
        Keys.N_AGENT_CALLS: 0,
    }
    assert snapshot[Keys.SHARED] == {Keys.NON_AGENTIC_S: 2.0, Keys.TOTAL_S: 2.0}
    aggregate = snapshot[Keys.AGGREGATE]
    assert aggregate[Keys.TOTAL_S] == 10.0
    assert aggregate[Keys.AGENTIC_S] == 2.0
    assert aggregate[Keys.NON_AGENTIC_S] == 8.0
    assert (
        snapshot[Keys.GENERATOR][Keys.TOTAL_S]
        + snapshot[Keys.ADVERSARY][Keys.TOTAL_S]
        + snapshot[Keys.SHARED][Keys.TOTAL_S]
        == aggregate[Keys.TOTAL_S]
    )


def test_snapshot_rounding_preserves_bucket_sums(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing.time, "monotonic", lambda: 0.014)
    timing_state = timing.TimingState(
        phase_started_at=0.014,
        phase_total_s={
            Keys.GENERATOR: 0.014,
            Keys.ADVERSARY: 0.0,
            Keys.SHARED: 0.0,
        },
        agentic_s={Keys.GENERATOR: 0.006, Keys.ADVERSARY: 0.0},
        n_agent_calls={Keys.GENERATOR: 1, Keys.ADVERSARY: 0},
    )
    timing_state.structural_termination_s = {
        Keys.GENERATOR: 0.004,
        Keys.ADVERSARY: 0.004,
    }
    shared: dict[str, Any] = {
        "started_at": 0.0,
        "current_phase": "shared",
        Keys.TIMING_STATE: timing_state,
    }

    snapshot = timing.snapshot_timing(shared)
    generator = snapshot[Keys.GENERATOR]
    aggregate = snapshot[Keys.AGGREGATE]

    assert round(generator[Keys.AGENTIC_S] + generator[Keys.NON_AGENTIC_S], 2) == generator[Keys.TOTAL_S]
    assert round(aggregate[Keys.AGENTIC_S] + aggregate[Keys.NON_AGENTIC_S], 2) == aggregate[Keys.TOTAL_S]
    assert round(
        snapshot[Keys.GENERATOR][Keys.TOTAL_S]
        + snapshot[Keys.ADVERSARY][Keys.TOTAL_S]
        + snapshot[Keys.SHARED][Keys.TOTAL_S],
        2,
    ) == aggregate[Keys.TOTAL_S]
    assert snapshot[Keys.GENERATOR][Keys.STRUCTURAL_TERMINATION_S] == 0.0
    assert snapshot[Keys.ADVERSARY][Keys.STRUCTURAL_TERMINATION_S] == 0.0
    assert aggregate[Keys.STRUCTURAL_TERMINATION_S] == 0.01


def test_failed_agent_call_is_counted_in_finally(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter((1.0, 4.0, 5.0))
    monkeypatch.setattr(timing.time, "monotonic", lambda: next(clock))
    shared: dict[str, Any] = {
        "started_at": 0.0,
        "current_phase": "generator:propose",
        Keys.TIMING_STATE: timing.init_timing(0.0),
    }

    with pytest.raises(RuntimeError, match="failed"):
        with timing.agent_timer(shared, "generator"):
            raise RuntimeError("failed")

    generator = timing.snapshot_timing(shared)[Keys.GENERATOR]
    assert generator[Keys.N_AGENT_CALLS] == 1
    assert generator[Keys.AGENTIC_S] == 3.0
    assert generator[Keys.NON_AGENTIC_S] == 2.0


def test_structural_termination_time_accumulates_failed_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter((1.0, 1.25, 2.0, 2.75, 3.0))
    monkeypatch.setattr(timing.time, "monotonic", lambda: next(clock))
    shared: dict[str, Any] = {
        "started_at": 0.0,
        "current_phase": "generator:terminate",
        Keys.TIMING_STATE: timing.init_timing(0.0),
    }

    with timing.structural_termination_timer(shared, Keys.GENERATOR) as first:
        pass
    second: timing.WallTimeSample | None = None
    with pytest.raises(RuntimeError, match="failed"):
        with timing.structural_termination_timer(shared, Keys.ADVERSARY) as sample:
            second = sample
            raise RuntimeError("failed")

    snapshot = timing.snapshot_timing(shared)
    assert first.elapsed_s == 0.25
    assert second is not None
    assert second.elapsed_s == 0.75
    assert snapshot[Keys.GENERATOR][Keys.STRUCTURAL_TERMINATION_S] == 0.25
    assert snapshot[Keys.ADVERSARY][Keys.STRUCTURAL_TERMINATION_S] == 0.75
    aggregate = snapshot[Keys.AGGREGATE]
    assert aggregate[Keys.STRUCTURAL_TERMINATION_S] == 1.0


def test_summary_has_generator_adversary_aggregate_and_winner_tables() -> None:
    timings: timing.Timings = {
        Keys.GENERATOR: {Keys.AGENTIC_S: 1.0, Keys.NON_AGENTIC_S: 2.0, Keys.STRUCTURAL_TERMINATION_S: 0.05, Keys.TOTAL_S: 3.0, Keys.N_AGENT_CALLS: 1},
        Keys.ADVERSARY: {Keys.AGENTIC_S: 4.0, Keys.NON_AGENTIC_S: 5.0, Keys.STRUCTURAL_TERMINATION_S: 0.07, Keys.TOTAL_S: 9.0, Keys.N_AGENT_CALLS: 2},
        Keys.SHARED: {Keys.NON_AGENTIC_S: 1.0, Keys.TOTAL_S: 1.0},
        Keys.AGGREGATE: {
            Keys.AGENTIC_S: 5.0,
            Keys.NON_AGENTIC_S: 8.0,
            Keys.STRUCTURAL_TERMINATION_S: 0.12,
            Keys.TOTAL_S: 13.0,
            Keys.N_AGENT_CALLS: 3,
        },
    }
    shared: dict[str, Any] = {
        "paths": SimpleNamespace(run_id="run-1"),
        "config": RunConfig(
            "blocks_3",
            solution_witness=True,
            witness_trace=False,
            plan_trace=True,
            successors=False,
            termination_witness=True,
        ),
        Keys.TIMINGS: timings,
        "domain_name": "blocks_3",
        "done_reason": "success",
        "winner_module_program_path": "/tmp/winner_module_program.txt",
        "winner_module_program_index": 2,
        Keys.MODULE_PROGRAM_INDEX: 4,
        Keys.FINAL_METRICS: {
            Keys.N_FEATURES: 10,
            Keys.N_CONCEPT_FEATURES: 3,
            Keys.N_ROLE_FEATURES: 2,
            Keys.N_BOOLEAN_FEATURES: 2,
            Keys.N_NUMERICAL_FEATURES: 3,
            Keys.FEATURE_COMPLEXITY_MAX: 3,
            Keys.FEATURE_COMPLEXITY_SUM: 5,
            Keys.N_RULES: 6,
            Keys.N_DO_RULE_BODIES: 3,
            Keys.N_SKETCH_RULE_BODIES: 1,
            Keys.N_LOAD_RULE_BODIES: 2,
            Keys.N_MEMORY_STATES: 3,
            Keys.N_CONCEPT_REGISTERS: 2,
            Keys.N_ROLE_REGISTERS: 1,
            Keys.STRUCTURAL_TERMINATION_S: 0.07,
            Keys.STRUCTURAL_TERMINATION_NUM_SCCS: 4,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES: 5,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES: 3,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES: 2,
            Keys.STRUCTURAL_TERMINATION_INCOMPLETE_STATUS: "insufficient",
        },
        Keys.PROVED_FRONTIER: {"proved": 4, "denominator": 4, "resource": 1},
        Keys.EXECUTED_FRONTIER: {"validated": 5, "denominator": 5, "resource": 0},
        Keys.GENERATOR_ITERS: 7,
        Keys.ADVERSARY_ITERS: 8,
        Keys.GAN_ROUND: 2,
        Keys.NODE_STEPS: 30,
        Keys.N_PROPOSED_CONFIGS: 1,
        Keys.N_SEEDS_ATTEMPTED: 50,
        Keys.N_INVALID_PROBES: 2,
        Keys.N_SOLVABILITY_REJECTED_PROBES: 3,
        Keys.N_SOLVABLE_PROBES: 45,
        Keys.N_EXECUTED_PROBES: 12,
        Keys.N_EXECUTION_COUNTEREXAMPLES: 2,
        Keys.N_PROOF_COUNTEREXAMPLES: 1,
        Keys.N_PROMOTED_TASKS: 3,
        Keys.N_PASSING_UNPROMOTED_PROBES: 7,
        Keys.N_RESOURCE_LIMITED_PROBES: 1,
        Keys.N_SKIPPED_AFTER_CAP_PROBES: 33,
        Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES: 34,
        Keys.N_UNIQUE_LEARNING_POOL_TASKS: 3,
        "train_batches": [{}, {}],
    }

    summary = render_summary(shared, timings)

    assert summary.count("| Metric | Value |") == 5
    assert [heading for heading in ("## Generator", "## Adversary", "## Aggregate", "## Ablation", "## Winner") if heading in summary] == [
        "## Generator",
        "## Adversary",
        "## Aggregate",
        "## Ablation",
        "## Winner",
    ]
    assert "| Solution witness | Enabled |" in summary
    assert "| Witness trace | Disabled |" in summary
    assert "| Plan trace | Enabled |" in summary
    assert "| Successor tables | Disabled |" in summary
    assert "| Termination witness | Enabled |" in summary
    for row in (
        "| Configuration hypotheses proposed | 1 |",
        "| Task-generation seeds attempted | 50 |",
        "| Invalid generated probes | 2 |",
        "| Solvability-rejected probes | 3 |",
        "| Solvable probes | 45 |",
        "| Promoted tasks | 3 |",
        "| Skipped after counterexample cap | 33 |",
        "| Skipped after unverifiable-task cap | 34 |",
        "| Unique learning-pool tasks | 3 |",
    ):
        assert row in summary
    non_winner_tables = summary.split("## Winner\n\n", 1)[0]
    winner_table = summary.split("## Winner\n\n", 1)[1]
    for row in (
        "| Artifact | winner_module_program.txt |",
        "| Artifact index | 2 |",
        "| Proved tasks | 4/4 |",
        "| Proof resource-limited tasks | 1 |",
        "| Executed tasks | 5/5 |",
        "| Execution resource-limited tasks | 0 |",
        "| Executed probes | 12 |",
        "| Execution counterexamples | 2 |",
        "| Proof counterexamples | 1 |",
        "| Passing unpromoted probes | 7 |",
        "| Resource-limited probes | 1 |",
        "| Features | 10 |",
        "| Concept features | 3 |",
        "| Role features | 2 |",
        "| Boolean features | 2 |",
        "| Numerical features | 3 |",
        "| Maximum feature complexity | 3 |",
        "| Total feature complexity | 5 |",
        "| Memory states | 3 |",
        "| Concept registers | 2 |",
        "| Role registers | 1 |",
        "| Rules | 6 |",
        "| Do rule bodies | 3 |",
        "| Sketch rule bodies | 1 |",
        "| Load rule bodies | 2 |",
    ):
        assert row not in non_winner_tables
        assert row in winner_table
    assert "| Iterations | 7 |" in summary
    assert collect_metrics(shared)[Keys.GENERATOR_ITERS] == 7
    assert "| Iterations | 8 |" in summary
    assert collect_metrics(shared)[Keys.ADVERSARY_ITERS] == 8
    assert "| Structural termination wall time | 0.12 s |" in summary
    assert "| Structural termination num SCCs | 4 |" in summary
    assert "| Structural termination max SCC features | 5 |" in summary
    assert "| Structural termination max SCC Boolean features | 3 |" in summary
    assert "| Structural termination max SCC numerical features | 2 |" in summary
    assert "| Structural termination incomplete status | insufficient |" in summary
    assert "| Total wall time | 13.00 s |" in summary
    assert "table_row" not in summary
    assert "\\\\" not in summary


def test_write_result_serializes_one_timing_snapshot_and_no_tex(shared: dict[str, Any]) -> None:
    shared["done_reason"] = "success"
    shared["winner_module_program_path"] = str(shared["paths"].final_module_program)
    shared[Keys.FINAL_METRICS] = {
        Keys.N_FEATURES: 0,
        Keys.N_CONCEPT_FEATURES: 0,
        Keys.N_ROLE_FEATURES: 0,
        Keys.N_BOOLEAN_FEATURES: 0,
        Keys.N_NUMERICAL_FEATURES: 0,
        Keys.FEATURE_COMPLEXITY_MAX: 0,
        Keys.FEATURE_COMPLEXITY_SUM: 0,
        Keys.N_RULES: 0,
        Keys.N_DO_RULE_BODIES: 0,
        Keys.N_SKETCH_RULE_BODIES: 0,
        Keys.N_LOAD_RULE_BODIES: 0,
        Keys.N_MEMORY_STATES: 0,
        Keys.N_CONCEPT_REGISTERS: 0,
        Keys.N_ROLE_REGISTERS: 0,
        Keys.STRUCTURAL_TERMINATION_S: 0.0,
        Keys.STRUCTURAL_TERMINATION_NUM_SCCS: 0,
        Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES: 0,
        Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES: 0,
        Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES: 0,
        Keys.STRUCTURAL_TERMINATION_INCOMPLETE_STATUS: "proved",
    }

    result = write_result(shared, None)

    metrics = result[Keys.METRICS]
    assert isinstance(metrics, dict)
    timings = cast(timing.Timings, metrics[Keys.TIMINGS])
    assert result[Keys.ELAPSED_S] == timings[Keys.AGGREGATE][Keys.TOTAL_S]
    assert Keys.STRUCTURAL_TERMINATION_S in timings[Keys.AGGREGATE]
    assert metrics[Keys.WINNER_MODULE_PROGRAM] == "winner_module_program.txt"
    final_metrics = cast("dict[str, object]", metrics[Keys.FINAL_METRICS])
    assert final_metrics[Keys.N_MEMORY_STATES] == 0
    assert final_metrics[Keys.N_CONCEPT_REGISTERS] == 0
    assert final_metrics[Keys.N_ROLE_REGISTERS] == 0
    assert final_metrics[Keys.N_CONCEPT_FEATURES] == 0
    assert final_metrics[Keys.N_ROLE_FEATURES] == 0
    assert final_metrics[Keys.N_BOOLEAN_FEATURES] == 0
    assert final_metrics[Keys.N_NUMERICAL_FEATURES] == 0
    assert final_metrics[Keys.N_DO_RULE_BODIES] == 0
    assert final_metrics[Keys.N_SKETCH_RULE_BODIES] == 0
    assert final_metrics[Keys.N_LOAD_RULE_BODIES] == 0
    assert final_metrics[Keys.STRUCTURAL_TERMINATION_S] == 0.0
    assert final_metrics[Keys.STRUCTURAL_TERMINATION_NUM_SCCS] == 0
    assert final_metrics[Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES] == 0
    assert final_metrics[Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES] == 0
    assert final_metrics[Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES] == 0
    assert (
        final_metrics[Keys.STRUCTURAL_TERMINATION_INCOMPLETE_STATUS]
        == "proved"
    )
    assert Keys.TIMINGS not in result
    summary = (shared["paths"].finalize_dir / "summary.md").read_text(encoding="utf-8")
    assert summary.count("| Metric | Value |") == 5
    assert not (shared["paths"].finalize_dir / "table_row.tex").exists()
    assert "final_row" not in shared["paths"].result_json.read_text(encoding="utf-8")

def test_result_uses_runtime_stage_when_current_phase_is_missing(
    shared: dict[str, Any],
) -> None:
    shared["current_phase"] = None
    shared["done_reason"] = None

    result = write_result(shared, None)

    assert result[Keys.PHASE_AT_END] == "runtime"
    error = (shared["paths"].failure_dir / "error.md").read_text(encoding="utf-8")
    assert "phase: `runtime`" in error


@pytest.mark.parametrize(
    "done_reason",
    [DoneReason.GENERATOR_CAP, DoneReason.HARNESS_TIMEOUT, None, "future_reason"],
)
def test_non_clean_result_does_not_write_success_summary(
    shared: dict[str, Any],
    done_reason: DoneReason | str | None,
) -> None:
    shared["done_reason"] = done_reason

    result = write_result(shared, None)

    metrics = result[Keys.METRICS]
    assert isinstance(metrics, dict)
    assert Keys.TIMINGS in metrics
    assert shared["paths"].failure_result_json.is_file()
    assert not (shared["paths"].finalize_dir / "summary.md").exists()
