"""Tests for typed final module-program metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyrunir_mcp.enums import IncompleteTerminationStatus

from lmp.enums import DoneReason
from lmp.flow.contracts import BaseFlowShared
from lmp.keys import Keys
from lmp.flow.finalize.node import FinalizeNode
from lmp.runtime.runir_api import (
    RunirValidationState,
    StructuralTerminationMetrics,
    validation_state,
)
from lmp.runtime.reporting import render_summary
from lmp.runtime.timing import snapshot_timing


def _record_termination_metrics(
    state: RunirValidationState,
    source: Path,
) -> None:
    state.structural_termination_metrics[source.read_text(encoding="utf-8")] = (
        StructuralTerminationMetrics(
            wall_time_s=0.12,
            num_sccs=3,
            max_scc_features=2,
            max_scc_boolean_features=1,
            max_scc_numerical_features=1,
            incomplete_status=IncompleteTerminationStatus.PROVED,
        )
    )


def _set_current_candidate(shared: BaseFlowShared) -> Path:
    candidate = shared["paths"].output_dir / "candidate.txt"
    candidate.write_text(
        """(:program
  (:entry m)
  (:module
    (:symbol m)
    (:arguments)
    (:registers (:concept c0))
    (:entry q0)
    (:memory q0)
    (:features)
    (:rules)
  )
)
""",
        encoding="utf-8",
    )
    shared["current_module_program_path"] = candidate
    state = validation_state(shared)
    state.current_candidate = state.module_program(
        shared["paths"].domain_pddl,
        candidate,
    )
    return candidate


def test_finalize_counts_all_typed_feature_categories(
    shared: BaseFlowShared,
) -> None:
    candidate = shared["paths"].output_dir / "candidate.txt"
    candidate.write_text(
        """(:program
  (:entry m)
  (:module
    (:symbol m)
    (:arguments)
    (:registers (:concept cr))
    (:entry q)
    (:memory q)
    (:features
      (:concept (:symbol c_all) (:expression (c_top)))
      (:role (:symbol r_on) (:expression (r_atomic_state "at")))
      (:boolean (:symbol b_any) (:expression (b_nonempty (c_top))))
      (:numerical (:symbol n_all) (:expression (n_count (c_top))))
    )
    ; This is not a rule: (:rule fake)
    (:rules
      (:rule
        (:symbol r0)
        (:expression
          (:source-memory q)
          (:target-memory q)
          (:load
            (:conditions)
            (:concept c_all)
            (:register (:concept cr))
          )
          (:do
            (:conditions)
            (:action "move")
            (:arguments c_all c_all)
            (:effects)
          )
          (:sketch (:conditions) (:effects))
          (:sketch (:conditions (positive b_any)) (:effects))
        )
      )
    )
  )
)
""",
        encoding="utf-8",
    )
    shared["current_module_program_path"] = candidate
    state = validation_state(shared)
    state.current_candidate = state.module_program(
        shared["paths"].domain_pddl, candidate
    )
    _record_termination_metrics(state, candidate)

    FinalizeNode().post(shared, shared, None)

    assert shared["final_metrics"][Keys.N_FEATURES] == 4
    assert shared["final_metrics"][Keys.N_CONCEPT_FEATURES] == 1
    assert shared["final_metrics"][Keys.N_ROLE_FEATURES] == 1
    assert shared["final_metrics"][Keys.N_BOOLEAN_FEATURES] == 1
    assert shared["final_metrics"][Keys.N_NUMERICAL_FEATURES] == 1
    assert shared["final_metrics"][Keys.FEATURE_COMPLEXITY_MAX] == 2
    assert shared["final_metrics"][Keys.FEATURE_COMPLEXITY_SUM] == 6
    assert shared["final_metrics"][Keys.N_RULES] == 4
    assert shared["final_metrics"][Keys.N_DO_RULE_BODIES] == 1
    assert shared["final_metrics"][Keys.N_SKETCH_RULE_BODIES] == 2
    assert shared["final_metrics"][Keys.N_LOAD_RULE_BODIES] == 1
    assert shared["final_metrics"][Keys.STRUCTURAL_TERMINATION_S] == 0.12
    assert shared["final_metrics"][Keys.STRUCTURAL_TERMINATION_NUM_SCCS] == 3
    assert shared["final_metrics"][Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES] == 2
    assert shared["final_metrics"][Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES] == 1
    assert shared["final_metrics"][Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES] == 1
    assert shared["final_metrics"][Keys.STRUCTURAL_TERMINATION_INCOMPLETE_STATUS] == "proved"


@pytest.mark.parametrize(
    "done_reason",
    [None, DoneReason.SUCCESS],
)
def test_successful_finalize_requires_structural_termination_metrics(
    shared: BaseFlowShared,
    done_reason: DoneReason | None,
) -> None:
    _set_current_candidate(shared)
    shared["done_reason"] = done_reason

    with pytest.raises(
        RuntimeError,
        match="requires structural-termination metrics",
    ):
        FinalizeNode().post(shared, shared, None)


def test_gan_cap_committed_winner_requires_structural_termination_metrics(
    shared: BaseFlowShared,
) -> None:
    candidate = _set_current_candidate(shared)
    state = validation_state(shared)
    state.committed_candidate = state.current_candidate
    shared["committed_policy_path"] = candidate
    shared["done_reason"] = DoneReason.GAN_CAP

    with pytest.raises(
        RuntimeError,
        match="requires structural-termination metrics",
    ):
        FinalizeNode().post(shared, shared, None)


def test_no_progress_finalizes_without_structural_termination_metrics(
    shared: BaseFlowShared,
) -> None:
    _set_current_candidate(shared)
    shared["done_reason"] = DoneReason.NO_PROGRESS

    FinalizeNode().post(shared, shared, None)

    metrics = shared["final_metrics"]
    termination_keys = (
        Keys.STRUCTURAL_TERMINATION_S,
        Keys.STRUCTURAL_TERMINATION_NUM_SCCS,
        Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES,
        Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES,
        Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES,
        Keys.STRUCTURAL_TERMINATION_INCOMPLETE_STATUS,
    )
    assert all(metrics[key] is None for key in termination_keys)

    winner_table = render_summary(shared, snapshot_timing(shared)).split(
        "## Winner\n\n",
        1,
    )[1]
    for metric in (
        "Structural termination wall time",
        "Structural termination num SCCs",
        "Structural termination max SCC features",
        "Structural termination max SCC Boolean features",
        "Structural termination max SCC numerical features",
        "Structural termination incomplete status",
    ):
        assert f"| {metric} | Not available |" in winner_table


def test_generator_cap_promotes_only_the_last_committed_policy(
    shared: BaseFlowShared,
) -> None:
    failed = shared["paths"].output_dir / "failed_policy.txt"
    committed = shared["paths"].output_dir / "committed_policy.txt"
    failed.write_text("(:module-program failed)\n", encoding="utf-8")
    committed.write_text(
        "(:program (:entry m) (:module (:symbol m) (:arguments) "
        "(:registers (:concept c0) (:concept c1) (:role r0)) "
        "(:entry q0) (:memory q0 q1) (:features) (:rules)))\n",
        encoding="utf-8",
    )
    shared["current_module_program_path"] = failed
    shared["committed_policy_path"] = committed
    shared["done_reason"] = DoneReason.GENERATOR_CAP
    state = validation_state(shared)
    state.committed_candidate = state.module_program(
        shared["paths"].domain_pddl, committed
    )
    _record_termination_metrics(state, committed)

    FinalizeNode().post(shared, shared, None)

    winner = Path(str(shared["winner_module_program_path"]))
    assert winner.read_text(encoding="utf-8") == committed.read_text(encoding="utf-8")
    assert shared["final_metrics"][Keys.N_MEMORY_STATES] == 2
    assert shared["final_metrics"][Keys.N_CONCEPT_REGISTERS] == 2
    assert shared["final_metrics"][Keys.N_ROLE_REGISTERS] == 1


def test_generator_cap_without_a_commit_does_not_promote_the_failed_candidate(
    shared: BaseFlowShared,
) -> None:
    failed = shared["paths"].output_dir / "failed_policy.txt"
    failed.write_text("(:module-program failed)\n", encoding="utf-8")
    shared["current_module_program_path"] = failed
    shared["committed_policy_path"] = None
    shared["done_reason"] = DoneReason.GENERATOR_CAP

    FinalizeNode().post(shared, shared, None)

    assert not shared.get("winner_module_program_path")
