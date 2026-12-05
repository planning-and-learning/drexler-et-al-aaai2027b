"""Runtime behavior for execute nodes."""

from __future__ import annotations

import hashlib
import json
from typing import Any, cast
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.enums import BenchmarkVerdictStatus, DoneReason, ToolCategory
from lmp.keys import Keys


from lmp.flow.execute.types import GeneratorExecuteRoute, AdversaryExecuteRoute
from lmp.flow.validation import Verdict, accumulate_counterexamples, run_execute_stage
from lmp.runtime.shared import append_event, note_failure_signature
from lmp.runtime.types import JsonObject


def _fingerprint_signature(verdict: Verdict) -> str | None:
    result = verdict.result
    if not isinstance(result, dict):
        return None
    fingerprints: list[dict[str, Any]] = []
    observations: list[object] = [result.get(RunirKeys.OBSERVATION)]
    combined_observations = result.get(RunirKeys.OBSERVATIONS)
    if isinstance(combined_observations, list):
        observations.extend(combined_observations)
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        fingerprint = observation.get(Keys.FINGERPRINT)
        if isinstance(fingerprint, dict):
            fingerprints.append(fingerprint)
    for item in result.get(Keys.ITEMS, []):
        if not isinstance(item, dict):
            continue
        fingerprint = item.get(Keys.FINGERPRINT)
        if isinstance(fingerprint, dict):
            fingerprints.append(fingerprint)
    if not fingerprints:
        return None
    keys = []
    seen: set[tuple[Any, ...]] = set()
    for fingerprint in fingerprints:
        key = (
            fingerprint.get(RunirKeys.KIND),
            fingerprint.get(RunirKeys.STATUS),
            fingerprint.get(Keys.PROBLEM_FILE),
            fingerprint.get(RunirKeys.CATEGORY),
            tuple(fingerprint.get(RunirKeys.WITNESS) or ()),
        )
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return "runir_fingerprint=" + json.dumps(keys, sort_keys=True, default=str)


def _generator_failure_signature(shared, verdict: Verdict) -> str:
    fingerprint_sig = _fingerprint_signature(verdict)
    if fingerprint_sig is not None:
        return f"gen|{fingerprint_sig}"
    module_program = shared.get("current_module_program_text") or ""
    return f"gen|{verdict.category}|module_program={hashlib.sha1(module_program.encode()).hexdigest()[:12]}"


def exec_generator_execute(shared) -> Verdict | None:
    return run_execute_stage(shared, side="generator", phase_label="generator:execute")


def exec_adversary_execute(shared) -> Verdict | None:
    return run_execute_stage(shared, side="adversary", phase_label="adversary:execute")


def post_generator_execute(shared, verdict: Verdict | None) -> GeneratorExecuteRoute:
    if verdict is None or verdict.solved:
        detail = "execution passed" if verdict is None else verdict.detail
        append_event(shared, "Generator Execute", "Complete", f"Outcome: {detail.rstrip('.')}.\nNext: Prove the retained tasks.")
        return "ok"
    return route_generator_terminal_verdict(shared, verdict)


def post_adversary_execute(shared, verdict: Verdict | None) -> AdversaryExecuteRoute:
    if verdict is None:
        append_event(shared, "Adversary Execute", "Complete", "Outcome: execution passed.\nNext: Prove the retained tasks.")
        return "ok"
    return route_adversary_terminal_verdict(shared, verdict)


def route_generator_terminal_verdict(shared, verdict: Verdict) -> GeneratorExecuteRoute:
    cfg = shared["config"]
    g = shared["generator"]
    stage = "Validation" if verdict.stage == "none" else verdict.stage.title()
    if verdict.solved:
        shared["last_validation_verdict"] = verdict
        append_event(shared, f"Generator {stage}", "Complete", f"Outcome: {verdict.detail.rstrip('.')}.\nNext: Commit the module program.")
        return "solved"
    g["last_ce_traces"] = verdict.traces
    g["last_ce_result"] = verdict.result
    g["last_ce_stage"] = verdict.stage
    g["last_ce_detail"] = verdict.detail
    sig = _generator_failure_signature(shared, verdict)
    if shared["generator_iters"] >= cfg.generator_max_iters:
        shared["done_reason"] = shared.get("done_reason") or DoneReason.GENERATOR_CAP
        append_event(shared, "Generator Validation", "Stopped", f"Limits: {cfg.generator_max_iters} proposals.\nOutcome: The generator proposal limit was reached.\nNext: Finalize without handing the failed module program to the adversary.")
        return "failed"
    if note_failure_signature(shared, sig):
        if shared["redesign_escalations"] < cfg.generator_max_redesign_escalations:
            shared["redesign_escalations"] += 1
            g["redesign_note"] = _redesign_note()
            shared["repeat_failures"] = 0
            shared["last_failure_sig"] = None
            append_event(shared, "Generator Validation", "Retrying", f"Attempt: {shared['redesign_escalations']} of {cfg.generator_max_redesign_escalations}.\nOutcome: The same counterexample class repeated.\nNext: Propose a redesigned module program.")
            return "unsolved"
        shared["done_reason"] = shared.get("done_reason") or DoneReason.NO_PROGRESS
        append_event(shared, "Generator Validation", "Stopped", "Outcome: The same counterexample class repeated after all redesign attempts.\nNext: Finalize.")
        return "failed"
    append_event(
        shared,
        f"Generator {stage}",
        "Routing",
        (
            f"Attempt: {shared['generator_iters']}.\n"
            f"Outcome: {verdict.detail.rstrip('.')}.\n"
            "Next: Propose a revised module program."
        ),
    )
    return "unsolved"


def route_adversary_terminal_verdict(shared, verdict: Verdict) -> AdversaryExecuteRoute:
    cfg = shared["config"]
    d = shared["adversary"]
    stage = "Validation" if verdict.stage == "none" else verdict.stage.title()
    runtime_shared = cast(dict[str, Any], shared)
    history = cast(
        list[JsonObject], runtime_shared.get("benchmark_proposal_history") or []
    )
    if history and not shared["adversary_replay_active"]:
        history[-1].update(cast(JsonObject, {
            Keys.STAGE.value: verdict.stage,
            RunirKeys.CATEGORY.value: verdict.category,
            Keys.VERIFIED.value: verdict.verified,
            Keys.DETAIL.value: verdict.detail,
            Keys.EXECUTED_FRONTIER.value: dict(
                runtime_shared.get("executed_frontier") or {}
            ),
            Keys.PROVED_FRONTIER.value: dict(
                runtime_shared.get("proved_frontier") or {}
            ),
        }))
    if verdict.category == ToolCategory.TOOL_ERROR:
        shared["adversary_replay_active"] = False
        shared["boundary_reason"] = verdict.detail
        append_event(shared, f"Adversary {stage}", "Tool Error", f"Outcome: {verdict.detail.rstrip('.')}.\nNext: Stop and report the integration error.")
        return "failed"
    if verdict.counterexample:
        shared["adversary_replay_active"] = False
        shared["last_counterexample"] = {
            "traces": verdict.traces,
            "result": verdict.result,
            "stage": verdict.stage,
            "detail": verdict.detail,
            "category": verdict.category,
        }
        promote_tasks = verdict.stage in {"execute", "prove"}
        matched = accumulate_counterexamples(
            shared, promote_tasks=promote_tasks
        )
        if promote_tasks and matched == 0:
            shared["last_counterexample"] = None
            shared["boundary_reason"] = (
                f"{verdict.stage} reported a counterexample without an explicit "
                "failing task from the staged probe batch"
            )
            append_event(
                shared,
                f"Adversary {stage}",
                "Tool Error",
                (
                    f"Outcome: {shared['boundary_reason']}.\n"
                    "Next: Stop and report the integration error."
                ),
            )
            return "failed"
        append_event(shared, f"Adversary {stage}", "Routing", f"Outcome: {verdict.detail.rstrip('.')}.\nNext: Return the counterexample to the generator.")
        return "unsolved"
    shared["last_validation_verdict"] = verdict
    if not verdict.verified:
        if shared["adversary_replay_active"]:
            shared["adversary_replay_active"] = False
            shared["done_reason"] = DoneReason.INCONCLUSIVE
            shared["boundary_reason"] = verdict.detail
            append_event(
                shared,
                "Adversary Replay",
                "Inconclusive",
                (
                    f"Outcome: Historical probe replay remained unresolved: {verdict.detail.rstrip('.')}.\n"
                    "Next: Finalize without a generalization claim."
                ),
            )
            return "inconclusive"
        shared["adversary_inconclusive_streak"] += 1
        streak = shared["adversary_inconclusive_streak"]
        shared["benchmark_rejection"] = (
            f"{verdict.detail}; propose a smaller instance of the same attack hypothesis"
        )
        if streak >= cfg.adversary_max_unverifiable_rounds:
            shared["done_reason"] = DoneReason.INCONCLUSIVE
            shared["boundary_reason"] = verdict.detail
            append_event(
                shared,
                "Adversary Validation",
                "Inconclusive",
                (
                    f"Outcome: Validation remained unresolved for {streak} "
                    "consecutive probe rounds.\n"
                    "Next: Finalize with an explicit inconclusive outcome."
                ),
            )
            return "inconclusive"
        append_event(
            shared,
            "Adversary Validation",
            "Inconclusive",
            (
                f"Outcome: {verdict.detail.rstrip('.')}; no task was promoted and "
                "the successful-round counter was not advanced.\n"
                f"Details: Inconclusive streak {streak} of "
                f"{cfg.adversary_max_unverifiable_rounds}.\n"
                "Next: Propose a smaller instance of the same attack hypothesis."
            ),
        )
        return "unlikely"

    shared["adversary_inconclusive_streak"] = 0
    if shared["adversary_replay_active"]:
        shared["adversary_replay_active"] = False
        shared["current_batch"] = shared.get("latest_adversary_probe_batch")
        append_event(
            shared,
            "Adversary Replay",
            "Complete",
            (
                "Outcome: The committed module program passed every unique historical probe.\n"
                "Next: Propose a fresh attack without advancing the successful-round counter."
            ),
        )
        return "unlikely"
    retained_resources = int(shared.get(Keys.N_RESOURCE_LIMITED_PROBES, 0))
    if retained_resources:
        shared["done_reason"] = DoneReason.INCONCLUSIVE
        shared["boundary_reason"] = (
            f"{retained_resources} canonical probe task(s) remain resource-limited"
        )
        append_event(
            shared,
            "Adversary Validation",
            "Inconclusive",
            (
                f"Outcome: {shared['boundary_reason']}; a later passing batch does not "
                "reclassify those tasks.\n"
                "Next: Finalize without a generalization claim."
            ),
        )
        return "inconclusive"
    shared["adversary_round"] += 1
    signal = d.get("signal", BenchmarkVerdictStatus.PROBE)
    if (
        signal == BenchmarkVerdictStatus.LIKELY
        or shared["adversary_round"] >= cfg.adversary_max_rounds
    ):
        why = (
            "the agent requested finalization after a conclusive passing probe"
            if signal == BenchmarkVerdictStatus.LIKELY
            else f"the {cfg.adversary_max_rounds}-round conclusive probe limit was reached"
        )
        append_event(
            shared,
            "Adversary Validation",
            "Routing",
            f"Outcome: Validation passed conclusively and {why}.\nNext: Finalize.",
        )
        return "likely"
    append_event(
        shared,
        "Adversary Validation",
        "Routing",
        (
            f"Attempt: round {shared['adversary_round']} of {cfg.adversary_max_rounds}.\n"
            "Outcome: Validation passed conclusively; the adversary requested another probe.\n"
            "Next: Refine the benchmark."
        ),
    )
    return "unlikely"


def _redesign_note() -> str:
    from lmp.flow import prompts

    return prompts.REDESIGN_NOTE
