"""Prompt construction for the generator propose phase."""

from __future__ import annotations

from pathlib import Path

from lmp.flow.contracts import GeneratorNodeShared
from lmp.runtime.common import format_counterexample_result

_PROMPT_DIR = Path(__file__).with_name("prompts")
PROPOSE = (_PROMPT_DIR / "PROPOSE.md").read_text(encoding="utf-8")


def _workspace_paths(shared: GeneratorNodeShared) -> tuple[Path, Path, list[Path]]:
    generator = shared.get("generator") or {}
    ws = Path(generator.get("ws", ""))
    domain = ws / "domain.pddl"
    module_program = ws / "module_program.txt"
    problems_dir = ws / "problems"
    problems = sorted(problems_dir.glob("*.pddl")) if problems_dir.exists() else []
    return domain, module_program, problems


def _format_problem_paths(paths: list[Path]) -> str:
    if not paths:
        return "(no current problem files found in workspace/problems)"
    return "\n".join(path.as_posix() for path in paths)


def _deadend_classifier_path(shared: GeneratorNodeShared) -> str | None:
    path = getattr(shared.get("config"), "unsolvability_classifier_file", None)
    return str(path).strip() if path else None


def _counterexample_guidance(shared: GeneratorNodeShared) -> str:
    config = shared["config"]
    evidence: list[str] = []
    comparisons: list[str] = []
    guidance: list[str] = []
    if config.solution_witness:
        evidence.append("solution-witness")
        comparisons.append("solution-witness states")
        guidance.append(
            "Use solution-witness states to locate the failed applicability or progress condition."
        )
    if config.witness_trace:
        evidence.append("witness-trace")
        comparisons.append("witness traces")
        guidance.append(
            "Use witness_trace contents to distinguish initial open states, later dead ends, and cycles. "
            "Treat successful witness traces as regression references."
        )
    if config.successors:
        evidence.append("successor")
        comparisons.append("successor frontiers")
        guidance.append("Use successor frontiers to compare available next steps.")
    if config.plan_trace:
        evidence.append("plan-trace")
        comparisons.append("plan traces")
        guidance.append(
            "Treat plan_trace files as FF planner evidence from open states: "
            "they show a task-level route to a goal, not module-program execution and "
            "not a selected module transition."
        )
    if config.termination_witness:
        evidence.append("termination-witness")
        guidance.append(
            "Use a termination-witness cycle to identify the structural ranking failure."
        )
    guidance.insert(
        0,
        f"Read the referenced {', '.join(evidence)} files needed to diagnose the failure before proposing.",
    )
    if comparisons:
        guidance.append(
            "When artifacts include hstar or hlmcut, compare them along "
            f"{', '.join(comparisons)}. hstar is exact when available; hlmcut is an "
            "admissible lower bound with hlmcut <= hstar. Explicitly mention false progress "
            "when feature deltas improve while hstar rises or hlmcut gives weaker progress "
            "signal. Treat hstar=inf as a true dead-end signal; hlmcut=inf detects a relaxed "
            "dead end and is sufficient for deadness, but finite hlmcut may miss real dead ends."
        )
    if config.solution_witness or config.witness_trace:
        guidance.append(
            "When [facts] sections appear, resolve pK aliases through the listed atoms.* "
            "dictionary; static atoms are dictionary entries and are not repeated per state."
        )
    return " ".join(guidance)


def _enabled_evidence(shared: GeneratorNodeShared) -> bool:
    config = shared.get("config")
    return any(
        (
            getattr(config, "solution_witness", False),
            getattr(config, "witness_trace", False),
            getattr(config, "plan_trace", False),
            getattr(config, "successors", False),
            getattr(config, "termination_witness", False),
        )
    )


def _counterexample_text(shared: GeneratorNodeShared) -> str:
    generator = shared.get("generator") or {}
    result = generator.get("last_ce_result")
    if isinstance(result, dict):
        config = shared["config"]
        return format_counterexample_result(
            result,
            stage=generator.get("last_ce_stage", ""),
            detail=generator.get("last_ce_detail", ""),
            max_evidence_per_task=config.validation_num_rollouts,
            output_format=config.output_format,
            include_witness=config.solution_witness,
            include_witness_trace=config.witness_trace,
            include_successors=config.successors,
            include_plan_trace=config.plan_trace,
            include_termination_witness=config.termination_witness,
        )
    return str(generator.get("last_ce_traces") or "").strip()


def build_proposal_prompt(shared: GeneratorNodeShared) -> str:
    generator = shared.get("generator") or {}
    domain_path, module_program_path, problem_paths = _workspace_paths(shared)
    deadend_classifier_path = _deadend_classifier_path(shared)
    traces = _counterexample_text(shared)
    enabled_evidence = _enabled_evidence(shared)
    context_instruction = (
        "Before emitting a module program, read the current module program, domain file, "
        "and all current problem files listed below. If a dead-end classifier path is "
        "listed, read it before proposing because its features may reveal useful dead-end "
        "structure."
    )
    if enabled_evidence:
        context_instruction += (
            " If counterexample artifact paths are listed, read as many as needed to "
            "understand the failure class and make a grounded new proposal."
        )
    parts = [
        "## Required Proposal Context",
        "",
        context_instruction,
        "",
        "## Current Module Program Path",
        "",
        "```text",
        module_program_path.as_posix(),
        "```",
        "",
        "## Domain Path",
        "",
        "```text",
        domain_path.as_posix(),
        "```",
        "",
        "## Problem Paths",
        "",
        "```text",
        _format_problem_paths(problem_paths),
        "```",
    ]
    if deadend_classifier_path:
        parts.extend([
            "",
            "## Dead-End Classifier Path",
            "",
            "Read this classifier before proposing. It is used by execute/prove to mark known dead-end states, and its declared features may reveal useful resource or reachability conditions. Its classifier language differs from the module-program language: do not copy classifier syntax, DNF expressions, or `(:classifier ...)` forms verbatim. Translate only the semantic feature ideas into valid module-program features, guards, memory, and calls.",
            "",
            "```text",
            deadend_classifier_path,
            "```",
        ])
    redesign = generator.pop("redesign_note", None)
    if redesign:
        parts.extend([
            "",
            "## Step Back And Redesign",
            "",
            str(redesign).strip(),
        ])
    if traces:
        parts.extend([
            "",
            (
                "## Current Counterexample And Artifact Paths"
                if enabled_evidence
                else "## Current Counterexample"
            ),
            "",
        ])
        if enabled_evidence:
            parts.extend([_counterexample_guidance(shared), ""])
        parts.extend([
            "```text",
            traces,
            "```",
        ])
    else:
        parts.extend([
            "",
            "## Initial Proposal",
            "",
            "No counterexample is available yet. Read the domain and all current problem files before proposing the first non-empty module program.",
        ])
    parts.append(PROPOSE)
    return "\n".join(parts)
