"""Runtime behavior for prove nodes."""

from __future__ import annotations

from lmp.flow.execute.runtime import route_generator_terminal_verdict, route_adversary_terminal_verdict
from lmp.flow.prove.types import GeneratorProveRoute, AdversaryProveRoute
from lmp.flow.validation import Verdict, run_prove_stage
from lmp.runtime.shared import append_event


def exec_generator_prove(shared) -> Verdict:
    return run_prove_stage(shared, side="generator", phase_label="generator:prove")


def exec_adversary_prove(shared) -> Verdict:
    return run_prove_stage(shared, side="adversary", phase_label="adversary:prove")


def post_generator_prove(shared, verdict: Verdict) -> GeneratorProveRoute:
    if verdict.counterexample:
        return route_generator_terminal_verdict(shared, verdict)
    shared["last_validation_verdict"] = verdict
    if verdict.extras.get("continue") == "terminate":
        append_event(
            shared, "Generator Prove", "Complete",
            f"Outcome: {verdict.detail.rstrip('.')}.\nNext: Prove structural termination.",
        )
        return "solved"
    return route_generator_terminal_verdict(shared, verdict)


def post_adversary_prove(shared, verdict: Verdict) -> AdversaryProveRoute:
    if verdict.counterexample:
        return route_adversary_terminal_verdict(shared, verdict)
    shared["last_validation_verdict"] = verdict
    if verdict.extras.get("continue") == "terminate":
        append_event(
            shared, "Adversary Prove", "Complete",
            f"Outcome: {verdict.detail.rstrip('.')}.\nNext: Prove structural termination.",
        )
        return "solved"
    return route_adversary_terminal_verdict(shared, verdict)
