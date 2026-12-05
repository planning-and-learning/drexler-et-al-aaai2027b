"""Finalize: promote the winner module program and collect terminal metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pocketflow import Node

from lmp.enums import DoneReason
from lmp.keys import Keys

from lmp.flow.contracts import BaseFlowShared
from lmp.flow.validation import sync_probe_outcome_metrics
from lmp.runtime.runir_api import (
    feature_category_counts,
    feature_metrics,
    module_program_counts,
    rule_body_counts,
    rule_count,
    validation_state,
    winner_candidate,
    winner_structural_termination_metrics,
)
from lmp.runtime.shared import enter_phase, node_output_dir, write_final_module_program

FinalizeRoute = Literal["done"]


class FinalizeNode(Node):
    def prep(self, shared: BaseFlowShared) -> BaseFlowShared:
        enter_phase(shared, "finalize")
        return shared

    def exec(self, shared: BaseFlowShared) -> None:
        return None

    def post(self, shared: BaseFlowShared, prep_res: BaseFlowShared, exec_res: None) -> FinalizeRoute:
        state = validation_state(shared)
        use_committed = (
            shared.get("done_reason") == DoneReason.GENERATOR_CAP
            or state.current_candidate is None
        )
        cur = (
            shared.get("committed_policy_path")
            if use_committed
            else shared.get("current_module_program_path")
        )
        winner_index = (
            shared["committed_module_program_index"]
            if use_committed
            else shared["module_program_index"]
        )
        shared["winner_module_program_index"] = winner_index
        sync_probe_outcome_metrics(shared, winner_index)
        winner_text = ""
        n_features = max_feature_complexity = total_feature_complexity = n_rules = 0
        n_concept_features = n_role_features = n_boolean_features = n_numerical_features = 0
        n_do_rule_bodies = n_sketch_rule_bodies = n_load_rule_bodies = 0
        structural_termination_s: float | None = None
        structural_termination_num_sccs: int | None = None
        structural_termination_max_scc_features: int | None = None
        structural_termination_max_scc_boolean_features: int | None = None
        structural_termination_max_scc_numerical_features: int | None = None
        structural_termination_incomplete_status: str | None = None
        if cur and Path(cur).exists():
            candidate = winner_candidate(
                shared,
                committed=use_committed,
            )
            winner_text = Path(cur).read_text(encoding="utf-8")
            (
                n_memory_states,
                n_concept_registers,
                n_role_registers,
            ) = module_program_counts(candidate)
            (
                n_concept_features,
                n_role_features,
                n_boolean_features,
                n_numerical_features,
            ) = feature_category_counts(candidate)
            n_features, max_feature_complexity, total_feature_complexity = (
                feature_metrics(candidate)
            )
            n_rules = rule_count(candidate)
            n_do_rule_bodies, n_sketch_rule_bodies, n_load_rule_bodies = (
                rule_body_counts(candidate)
            )
            termination = winner_structural_termination_metrics(
                shared,
                cur,
                required=shared.get("done_reason")
                in (None, DoneReason.SUCCESS, DoneReason.GAN_CAP),
            )
            if termination is not None:
                structural_termination_s = termination.wall_time_s
                structural_termination_num_sccs = termination.num_sccs
                structural_termination_max_scc_features = termination.max_scc_features
                structural_termination_max_scc_boolean_features = (
                    termination.max_scc_boolean_features
                )
                structural_termination_max_scc_numerical_features = (
                    termination.max_scc_numerical_features
                )
                structural_termination_incomplete_status = (
                    termination.incomplete_status.value
                )
            final_path = write_final_module_program(shared, winner_text)
            shared["winner_module_program_path"] = str(final_path)
        else:
            n_memory_states = n_concept_registers = n_role_registers = 0
        shared["final_metrics"] = {
            Keys.N_FEATURES: n_features,
            Keys.N_CONCEPT_FEATURES: n_concept_features,
            Keys.N_ROLE_FEATURES: n_role_features,
            Keys.N_BOOLEAN_FEATURES: n_boolean_features,
            Keys.N_NUMERICAL_FEATURES: n_numerical_features,
            Keys.FEATURE_COMPLEXITY_MAX: max_feature_complexity,
            Keys.FEATURE_COMPLEXITY_SUM: total_feature_complexity,
            Keys.N_RULES: n_rules,
            Keys.N_DO_RULE_BODIES: n_do_rule_bodies,
            Keys.N_SKETCH_RULE_BODIES: n_sketch_rule_bodies,
            Keys.N_LOAD_RULE_BODIES: n_load_rule_bodies,
            Keys.N_MEMORY_STATES: n_memory_states,
            Keys.N_CONCEPT_REGISTERS: n_concept_registers,
            Keys.N_ROLE_REGISTERS: n_role_registers,
            Keys.STRUCTURAL_TERMINATION_S: structural_termination_s,
            Keys.STRUCTURAL_TERMINATION_NUM_SCCS: (
                structural_termination_num_sccs
            ),
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES: (
                structural_termination_max_scc_features
            ),
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES: (
                structural_termination_max_scc_boolean_features
            ),
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES: (
                structural_termination_max_scc_numerical_features
            ),
            Keys.STRUCTURAL_TERMINATION_INCOMPLETE_STATUS: (
                structural_termination_incomplete_status
            ),
        }
        if not shared.get("done_reason"):
            shared["done_reason"] = (
                DoneReason.SUCCESS
                if winner_text
                else DoneReason.NO_MODULE_PROGRAM
            )
        shared["finalize_output_dir"] = str(node_output_dir(shared))
        return "done"
