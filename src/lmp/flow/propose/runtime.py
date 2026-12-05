"""Runtime logic for the generator propose phase."""

from __future__ import annotations

from lmp.enums import DoneReason
from lmp.flow.contracts import GeneratorNodeShared
from lmp.flow.propose.prompts import build_proposal_prompt
from lmp.flow.propose.types import ProposePrep, ProposeResult, ProposeRoute
from lmp.runtime.harness.agent import AgentError, AgentResult
from lmp.runtime.harness.prompts import extract_module_program
from lmp.runtime.phase_agent import run_phase_agent
from lmp.runtime.runir_api import validation_state
from lmp.runtime.shared import _write_once, append_event, node_output_dir, write_module_program


def prepare_propose(shared: GeneratorNodeShared) -> ProposePrep | None:
    cfg = shared["config"]
    if shared["generator_iters"] >= cfg.generator_max_iters:
        shared["done_reason"] = shared.get("done_reason") or DoneReason.GENERATOR_CAP
        append_event(
            shared,
            "Generator Propose",
            "Stopped",
            f"Limits: {cfg.generator_max_iters} proposals.\n"
            "Outcome: The generator proposal limit was reached.\n"
            "Next: Finalize without another agent call.",
        )
        return None
    shared["generator_iters"] += 1
    ws = shared["generator"]["ws"]
    node_dir = node_output_dir(shared)
    shared["generator"]["current_refinement_dir"] = str(node_dir.parent)
    if (ws / "module_program.txt").exists():
        _write_once(node_dir / "module_program.start.txt", (ws / "module_program.txt").read_text(encoding="utf-8"))
    prompt = build_proposal_prompt(shared)
    return ProposePrep(shared=shared, output_dir=node_dir, prompt=prompt)


def extract_proposed_module_program(shared: GeneratorNodeShared, result: AgentResult | None) -> str:
    ws = shared["generator"]["ws"]
    text = getattr(result, "text", None)
    body = extract_module_program(text) if text is not None else None
    if body is None and shared["config"].agent_dry_run_dir is not None and (ws / "module_program.txt").exists():
        body = (ws / "module_program.txt").read_text(encoding="utf-8")
    if body is None:
        raise AgentError("generator propose produced no module program return value")
    return body


def exec_propose(prep: ProposePrep) -> ProposeResult:
    shared = prep.shared
    result = run_phase_agent(shared, "generator", "propose", prep.prompt)
    body = extract_proposed_module_program(shared, result)
    return ProposeResult(agent_result=result, module_program_text=body)


def commit_generator_proposal(shared: GeneratorNodeShared, result: ProposeResult) -> int:
    ws = shared["generator"]["ws"]
    body = result.module_program_text
    (ws / "module_program.txt").write_text(body.rstrip() + "\n", encoding="utf-8")
    index = shared["module_program_index"] + 1
    path = write_module_program(shared, index, body)
    shared["module_program_index"] = index
    shared["current_module_program_text"] = body
    shared["current_module_program_path"] = path
    validation_state(shared).current_candidate = None
    shared["patched"] = True
    _write_once(node_output_dir(shared) / "module_program.end.txt", body)
    return index


def post_propose(
    shared: GeneratorNodeShared,
    prep_res: ProposePrep | None,
    exec_res: ProposeResult | None,
) -> ProposeRoute:
    if prep_res is None or exec_res is None:
        return "failed"
    index = commit_generator_proposal(shared, exec_res)
    append_event(
        shared,
        "Generator Propose",
        "Complete",
        (
            f"Outcome: Module program candidate {index} was emitted.\n"
            "Next: Reformat and validate the candidate."
        ),
    )
    return "default"
