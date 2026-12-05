
from __future__ import annotations

from pathlib import Path
from lmp.keys import Keys


from lmp.flow import prompts
from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.enter.types import EnterResult, EnterRoute
from lmp.runtime.common import format_counterexample_result, solvable_problem_dir
from lmp.runtime.shared import _write_json_once, _write_once, append_event, copy_problem_pool, node_output_dir
from lmp.runtime.workspace import build_workspace


def _read_module_program(shared: GeneratorNodeShared | AdversaryNodeShared) -> str:
    cur = shared.get("current_module_program_path")
    if cur and Path(cur).exists():
        return Path(cur).read_text(encoding="utf-8")
    return shared["empty_module_program_text"]


def _build_enter_workspace(shared: GeneratorNodeShared | AdversaryNodeShared, side: str) -> EnterResult:
    cfg = shared["config"]
    paths = shared["paths"]
    rec = shared.get("current_batch")
    domain = Path(rec[Keys.DOMAIN_PDDL.value]) if rec and rec.get(Keys.DOMAIN_PDDL.value) else paths.domain_pddl
    problem_dir = solvable_problem_dir(rec) if (rec and rec.get(Keys.SOLVABLE.value)) else None
    problem_names = list(rec[Keys.SOLVABLE.value]) if (rec and rec.get(Keys.SOLVABLE.value)) else []
    return build_workspace(
        side=side,
        output_dir=paths.output_dir,
        python=cfg.python,
        domain_pddl=domain,
        problem_dir=problem_dir,
        problem_names=problem_names,
        current_module_program=_read_module_program(shared),
        domain_name=cfg.domain_name,
        trial_state_budget=cfg.validation_max_num_states,
        prove_max_time_s=cfg.prove_max_time_s,
        unsolvability_classifier_file=cfg.unsolvability_classifier_file,
        validation_num_rollouts=cfg.validation_num_rollouts,
        solution_witness=cfg.solution_witness,
        witness_trace=cfg.witness_trace,
        plan_trace=cfg.plan_trace,
        successors=cfg.successors,
        termination_witness=cfg.termination_witness,
        execute_max_time_s=cfg.execute_max_time_s,
        plan_state_budget=cfg.solvability_max_num_states,
        plan_max_time=cfg.solvability_max_time_s,
        termination_max_features=cfg.termination_max_features,
        termination_use_incomplete_preprocessing=(
            cfg.termination_use_incomplete_preprocessing
        ),
    )


def exec_generator_enter(shared: GeneratorNodeShared) -> EnterResult:
    return _build_enter_workspace(shared, "generator")


def post_generator_enter(shared: GeneratorNodeShared, ws: EnterResult) -> EnterRoute:
    cfg = shared["config"]
    g = shared["generator"]
    g["ws"] = ws
    if not g.get("preamble"):
        g["preamble"] = prompts.build_generator_preamble()
    ce = shared.get("last_counterexample")
    if ce:
        result = ce.get("result")
        stage = ce.get("stage", "")
        detail = ce.get("detail", "")
        traces = (
            format_counterexample_result(
                result,
                stage=stage,
                detail=detail,
                max_evidence_per_task=cfg.validation_num_rollouts,
                output_format=cfg.output_format,
                include_witness=cfg.solution_witness,
                include_witness_trace=cfg.witness_trace,
                include_successors=cfg.successors,
                include_plan_trace=cfg.plan_trace,
                include_termination_witness=cfg.termination_witness,
            )
            if isinstance(result, dict)
            else ce.get("traces", "")
        )
        g["last_ce_traces"] = traces
        g["last_ce_result"] = result
        g["last_ce_stage"] = stage
        g["last_ce_detail"] = detail
        g["counterexample_note"] = (
            "## A counterexample batch was found by the ADVERSARY\n\n"
            f"Your committed policy failed:\n\n{traces}\n\n"
            "Address it in the phases that follow so the policy makes strict progress there."
        )
        shared["last_counterexample"] = None
    node_dir = node_output_dir(shared)
    _write_json_once(node_dir / "meta.json", {
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.MODULE_PROGRAM_INDEX: shared.get("module_program_index"),
    })
    if (ws / "module_program.txt").exists():
        _write_once(node_dir / "module_program.txt", (ws / "module_program.txt").read_text(encoding="utf-8"))
    copy_problem_pool(shared, shared.get("current_batch"), node_dir / "problem_pool")
    append_event(
        shared, "Generator Enter", "Complete",
        f"Outcome: Workspace {ws.name} is ready for adversarial round {shared.get(Keys.GAN_ROUND)}.\nNext: Propose a module program.",
    )
    return "default"


def exec_adversary_enter(shared: AdversaryNodeShared) -> EnterResult:
    return _build_enter_workspace(shared, "adversary")


def post_adversary_enter(shared: AdversaryNodeShared, ws: EnterResult) -> EnterRoute:
    d = shared["adversary"]
    d["ws"] = ws
    if not d.get("preamble"):
        d["preamble"] = prompts.build_adversary_preamble()
    node_dir = node_output_dir(shared)
    _write_json_once(node_dir / "meta.json", {
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.MODULE_PROGRAM_INDEX: shared.get("module_program_index"),
    })
    if (ws / "module_program.txt").exists():
        _write_once(node_dir / "module_program.txt", (ws / "module_program.txt").read_text(encoding="utf-8"))
    copy_problem_pool(shared, shared.get("current_batch"), node_dir / "problem_pool")
    append_event(
        shared, "Adversary Enter", "Complete",
        f"Outcome: Module program {shared.get(Keys.MODULE_PROGRAM_INDEX)} is available in workspace {ws.name}.\nNext: Propose a benchmark.",
    )
    return "default"
