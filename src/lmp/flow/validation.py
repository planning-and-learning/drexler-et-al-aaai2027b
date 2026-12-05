"""Stage-owned validation for Runir module programs.

The FSM nodes call the individual execute, prove, and terminate stage functions
so artifacts are node-local. ``run_validation`` remains as a lower-level helper
for tests that need to exercise the whole validation pipeline in one call.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal, cast
from pyrunir_mcp.enums import (
    IncompleteTerminationStatus,
    RunItemCategory,
    RunStatus,
)
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lmp.enums import BatchStatus, ToolCategory
from lmp.keys import Keys


from lmp.flow.contracts import BaseFlowShared
from lmp.flow.validation_types import ToolPrimary, ToolResult, ValidationContext, Verdict
from lmp.runtime.config import RunConfig
from lmp.runtime.paths import Paths
from lmp.runtime.types import BatchRec, JsonObject, ProbeTaskOutcome

from lmp.runtime.common import format_prove_traces, format_termination_traces, solvable_problem_dir
from lmp.runtime.mcp import (
    ToolError,
    is_resource_status,
    is_state_limit,
    is_time_limit,
)
from lmp.runtime.runir_api import (
    StructuralTerminationMetrics,
    run_find_solution,
    run_prove_termination,
    task_identity,
    validation_state,
)
from lmp.runtime.timing import structural_termination_timer
from lmp.runtime.shared import WatchdogStop, append_event, copy_problem_preserving_conflicts, fresh_batch_name, new_batch_rec, node_output_dir



def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise WatchdogStop("run_watchdog_s exceeded before validation call")
    return remaining

def _is_timeout_tool_error(exc: ToolError) -> bool:
    return getattr(exc, "returncode", None) == -1 and "timed out" in str(exc).lower()


def invoke_mcp(*, tool: str, args: dict[str, Any], shared: BaseFlowShared, **_kwargs: Any) -> ToolResult:
    """Route validation calls through the typed Runir API."""
    runtime_shared = cast(dict[str, Any], shared)
    if tool == "runir.ps.find_solution":
        payload, _feedback = run_find_solution(
            runtime_shared, **args, hard_timeout_seconds=_kwargs.get(Keys.TIMEOUT)
        )
        return cast(ToolResult, payload)
    if tool == "runir.ps.ext.prove_termination":
        payload, _feedback = run_prove_termination(
            runtime_shared, **args, hard_timeout_seconds=_kwargs.get(Keys.TIMEOUT)
        )
        return cast(ToolResult, payload)
    raise ValueError(f"unsupported validation tool: {tool}")





def _record_frontier_counts(
    shared: BaseFlowShared,
    rec: BatchRec,
    *,
    prove_denominator: int,
    proved: int,
    prove_resource: int,
    execute_denominator: int,
    executed: int,
    execute_resource: int,
) -> None:
    if rec.get(Keys.ROLE.value) in {"adversary_probe", "adversary_probe_pool"}:
        sync_probe_outcome_metrics(shared)
        return
    batch = rec.get(TyrKeys.NAME.value)
    batches: list[str | None] = [batch] if batch else []
    shared["proved_frontier"] = {
        "batches": batches,
        "denominator": max(prove_denominator, 0),
        "proved": max(proved, 0),
        "resource": max(prove_resource, 0),
    }
    shared["executed_frontier"] = {
        "batches": batches,
        "denominator": max(execute_denominator, 0),
        "validated": max(executed, 0),
        "resource": max(execute_resource, 0),
    }


def _task_list_summary(names: list[str], *, limit: int = 5) -> str:
    if not names:
        return "none"
    shown = ", ".join(names[:limit])
    return shown if len(names) <= limit else f"{shown}, ... (+{len(names) - limit})"


def _log_task_event(
    shared: BaseFlowShared,
    phase: str,
    heading: str,
    *,
    batch: object,
    problem_name: str,
    index: int,
    total: int,
    limits: str,
    outcome: str,
    details: str | None = None,
    next_step: str | None = None,
) -> None:
    lines = [
        f"Batch: {batch}",
        f"Input task: {problem_name} ({index} of {total})",
        f"Limits: {limits.rstrip('.')}.",
        f"Outcome: {outcome}",
    ]
    if details:
        lines.append(f"Details: {details}")
    if next_step:
        lines.append(f"Next: {next_step}")
    append_event(shared, phase, heading, "\n".join(lines))


def _log_batch_summary(
    shared: BaseFlowShared,
    phase: str,
    batch: object,
    *,
    passed: list[str],
    counterexamples: list[str],
    retained_inconclusive: list[str],
    tool_errors: int = 0,
    next_step: str,
) -> None:
    append_event(
        shared,
        phase,
        "Complete",
        (
            f"Batch: {batch}\n"
            "Outcome: Complete.\n"
            f"Passed: {len(passed)} ({_task_list_summary(passed)}).\n"
            f"Counterexamples: {len(counterexamples)} ({_task_list_summary(counterexamples)}).\n"
            f"Retained inconclusive: {len(retained_inconclusive)} "
            f"({_task_list_summary(retained_inconclusive)}).\n"
            f"Tool errors: {tool_errors}.\n"
            f"Next: {next_step}"
        ),
    )

def _fresh_trial_dir(trials: Path) -> Path:
    trials.mkdir(parents=True, exist_ok=True)
    for index in range(1, 10000):
        candidate = trials / f"trial_{index:03d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not allocate fresh trial directory under {trials}")


def _write_text_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(text)


def _write_json_once(path: Path, data: JsonObject) -> None:
    _write_text_once(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def _active_base(shared: BaseFlowShared, side: str) -> Path:
    side_dir = shared["paths"].side_dir(side)
    marker_dir = side_dir / "workspace"
    cycle = (marker_dir / ".current_cycle").read_text(encoding="utf-8").strip() if (marker_dir / ".current_cycle").exists() else ""
    refinement = (marker_dir / ".current_refinement").read_text(encoding="utf-8").strip() if (marker_dir / ".current_refinement").exists() else ""
    node = (marker_dir / ".current_node").read_text(encoding="utf-8").strip() if (marker_dir / ".current_node").exists() else ""
    if cycle and refinement and node and (side_dir / cycle / refinement).is_dir():
        return side_dir / cycle / refinement / node
    if cycle and node and (side_dir / cycle).is_dir():
        return side_dir / cycle / node
    return side_dir


def _start_trial(shared: BaseFlowShared, side: str, *, index: int, rec: BatchRec, program_path: Path, stage: str = "validation") -> Path:
    trials = _active_base(shared, side) / "trials"
    trial = _fresh_trial_dir(trials)
    n = int(trial.name.removeprefix("trial_"))
    if stage == "validation":
        (trial / "execute").mkdir()
        (trial / "prove").mkdir()
    else:
        (trial / stage).mkdir()
    try:
        _write_text_once(trial / "module_program.txt", Path(program_path).read_text(encoding="utf-8"))
    except OSError:
        pass
    _write_json_once(trial / "meta.json", {
        Keys.TRIAL: n,
        Keys.SIDE: side,
        Keys.STAGE: stage,
        Keys.MODULE_PROGRAM_INDEX: index,
        Keys.BATCH: rec.get(TyrKeys.NAME.value),
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.GENERATOR_ITERS: shared.get("generator_iters"),
        Keys.ADVERSARY_ROUND: shared.get("adversary_round"),
    })
    shared["current_trial_dir"] = str(trial)
    return trial


def _finish_trial(shared: BaseFlowShared, verdict: Verdict) -> None:
    d = shared.get("current_trial_dir")
    if not d:
        return
    try:
        _write_json_once(Path(d, "outcome.json"), {
            TyrKeys.SOLVED: verdict.solved,
            Keys.COUNTEREXAMPLE: verdict.counterexample,
            Keys.STAGE: verdict.stage,
            RunirKeys.CATEGORY: verdict.category,
            Keys.VERIFIED: verdict.verified,
            Keys.DETAIL: verdict.detail,
        })
    except OSError:
        pass


def _ctx(shared: BaseFlowShared) -> ValidationContext:
    ctx = shared.get("validation_context")
    if not isinstance(ctx, dict):
        ctx = ValidationContext()
        shared["validation_context"] = ctx
    return cast(ValidationContext, ctx)


def _set_ctx(shared: BaseFlowShared, ctx: ValidationContext) -> None:
    shared["validation_context"] = ctx


def _batch_name(rec: BatchRec) -> str:
    return rec.get(TyrKeys.NAME.value, "<batch>")


def _tool_result_or_none(value: object) -> ToolResult | None:
    return cast(ToolResult, value) if isinstance(value, dict) else None


def _setup(shared: BaseFlowShared) -> tuple[RunConfig, Paths, BatchRec | None, int]:
    return shared["config"], shared["paths"], shared.get("current_batch"), shared.get("module_program_index", 0)


def _add_probe_stat(shared: BaseFlowShared, key: Keys, amount: int = 1) -> None:
    if amount:
        shared[key] = int(shared.get(key, 0)) + amount


def _task_identity(
    shared: BaseFlowShared, rec: BatchRec, problem_name: str
) -> str:
    identities = rec.setdefault(Keys.TASK_IDENTITIES.value, {})
    identity = identities.get(problem_name)
    if identity is not None:
        return identity
    problem_dir = solvable_problem_dir(rec)
    domain = rec.get(Keys.DOMAIN_PDDL.value, str(shared["paths"].domain_pddl))
    identity = task_identity(
        cast(dict[str, Any], shared), domain, problem_dir / problem_name
    )
    identities[problem_name] = identity
    return identity


def sync_probe_outcome_metrics(
    shared: BaseFlowShared, candidate_index: int | None = None
) -> None:
    index = (
        shared["committed_module_program_index"]
        if candidate_index is None
        else candidate_index
    )
    outcomes = shared["adversary_task_outcomes"].get(index, {})
    execute_pass = {
        identity for identity, outcome in outcomes.items()
        if outcome.get("execute") == "pass"
    }
    execute_counterexamples = {
        identity for identity, outcome in outcomes.items()
        if outcome.get("execute") == "counterexample"
    }
    execute_resource = {
        identity for identity, outcome in outcomes.items()
        if outcome.get("execute") == "resource"
    }
    prove_pass = {
        identity for identity, outcome in outcomes.items()
        if outcome.get("prove") == "pass"
    }
    prove_counterexamples = {
        identity for identity, outcome in outcomes.items()
        if outcome.get("prove") == "counterexample"
    }
    prove_resource = {
        identity for identity, outcome in outcomes.items()
        if outcome.get("prove") == "resource"
    }
    batches = ["adversary_probe_pool"] if outcomes else []
    shared["executed_frontier"] = {
        "batches": batches,
        "denominator": len(execute_pass | execute_counterexamples),
        "validated": len(execute_pass),
        "resource": len(execute_resource),
    }
    shared["proved_frontier"] = {
        "batches": batches,
        "denominator": len(prove_pass | prove_counterexamples),
        "proved": len(prove_pass),
        "resource": len(prove_resource),
    }
    shared[Keys.N_EXECUTED_PROBES] = len(
        execute_pass | execute_counterexamples | execute_resource
    )
    shared[Keys.N_EXECUTION_COUNTEREXAMPLES] = len(execute_counterexamples)
    shared[Keys.N_PROOF_COUNTEREXAMPLES] = len(prove_counterexamples)
    passing = {
        identity
        for identity, outcome in outcomes.items()
        if (outcome.get("prove") or outcome.get("execute")) == "pass"
    }
    shared[Keys.N_PASSING_UNPROMOTED_PROBES] = len(
        passing - shared["adversary_promoted_task_identities"]
    )
    shared[Keys.N_RESOURCE_LIMITED_PROBES] = len(
        execute_resource | prove_resource
    )


def _record_adversary_outcome(
    shared: BaseFlowShared,
    rec: BatchRec,
    problem_name: str,
    stage: Literal["execute", "prove"],
    status: Literal["pass", "counterexample", "resource"],
) -> None:
    identity = _task_identity(shared, rec, problem_name)
    candidate = shared["committed_module_program_index"]
    outcomes = shared["adversary_task_outcomes"].setdefault(candidate, {})
    outcome = outcomes.setdefault(identity, ProbeTaskOutcome())
    if stage == "execute":
        outcome["execute"] = status
        outcome.pop("prove", None)
    else:
        outcome["prove"] = status
    sync_probe_outcome_metrics(shared, candidate)


def _record_adversary_skip(
    shared: BaseFlowShared,
    rec: BatchRec,
    problem_name: str,
    *,
    unverifiable: bool,
) -> None:
    identity = _task_identity(shared, rec, problem_name)
    if unverifiable:
        identities = shared["adversary_skipped_after_unverifiable_cap_identities"]
        key = Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES
    else:
        identities = shared["adversary_skipped_after_cap_identities"]
        key = Keys.N_SKIPPED_AFTER_CAP_PROBES
    identities.add(identity)
    shared[key] = len(identities)



def _problem_names(rec: BatchRec) -> list[str]:
    return [name for name in rec.get(Keys.SOLVABLE.value, []) if isinstance(name, str)]


def _task_base_config_index(rec: BatchRec, task: str) -> int:
    index = rec.get(Keys.TASK_BASE_CONFIG_INDICES.value, {}).get(task)
    return index if isinstance(index, int) else 0


def _task_output_dir(parent: Path, problem_name: str) -> Path:
    stem = Path(problem_name).stem or "problem"
    return parent / stem


def _primary(result: ToolResult) -> ToolPrimary:
    primary = result.get(RunirKeys.PRIMARY)
    if not isinstance(primary, dict):
        typed_primary = ToolPrimary()
        result[RunirKeys.PRIMARY] = typed_primary
        return typed_primary
    return cast(ToolPrimary, primary)


def _with_task_primary(result: ToolResult, problem_name: str) -> ToolResult:
    primary = _primary(result)
    primary.setdefault(Keys.FAILING_TASK, problem_name)
    primary.setdefault(
        Keys.TASK_STATUSES,
        [(problem_name, primary.get(RunirKeys.CATEGORY) or primary.get(RunirKeys.STATUS))],
    )
    return result


def _success_result(tool: str, task_statuses: list[tuple[str, str | None]]) -> ToolResult:
    return {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: True,
            RunirKeys.CATEGORY: RunItemCategory.SUCCESS,
            RunirKeys.STATUS: None,
            Keys.FAILING_TASK: None,
            Keys.TASK_STATUSES: task_statuses,
        },
        Keys.ITEMS: [],
        RunirKeys.TOOL: tool,
    }


_ARTIFACT_PATH_KEYS = (
    Keys.PATH,
    RunirKeys.WITNESS_PATH,
    RunirKeys.WITNESS_TRACE_PATH,
    RunirKeys.SUCCESSORS_PATH,
    RunirKeys.PLAN_TRACE_PATH,
    Keys.FACTS_PATH,
    Keys.META_PATH,
)


def _artifact_root(result: ToolResult) -> Path | None:
    output_dir = result.get(RunirKeys.OUTPUT_DIR)
    artifacts = result.get(RunirKeys.ARTIFACTS)
    if output_dir is None and isinstance(artifacts, dict):
        output_dir = artifacts.get(RunirKeys.OUTPUT_DIR)
    return Path(str(output_dir)).resolve() if output_dir else None


def _with_resolved_artifact_paths(item: dict[str, Any], result: ToolResult) -> dict[str, Any]:
    root = _artifact_root(result)
    if root is None:
        return dict(item)
    copied = dict(item)
    for key in _ARTIFACT_PATH_KEYS:
        value = copied.get(key)
        if not isinstance(value, str) or not value:
            continue
        path = Path(value)
        if not path.is_absolute() and ".." not in path.parts:
            copied[key] = (root / path).resolve().as_posix()
    return copied


def _combined_success_items(
    results: list[tuple[str, ToolResult]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for task, result in results:
        for item in result.get(RunirKeys.SUCCESSES, []):
            copied = _with_resolved_artifact_paths(item, result)
            copied.setdefault(TyrKeys.TASK, task)
            items.append(copied)
    return items


def _combined_observations(
    results: list[tuple[str, ToolResult]],
) -> list[dict[str, Any]]:
    return [
        observation
        for _task, result in results
        if isinstance((observation := result.get(RunirKeys.OBSERVATION)), dict)
    ]


def _combine_execute_failures(
    failures: list[tuple[str, ToolResult]],
    successes: list[tuple[str, ToolResult]] | None = None,
) -> ToolResult:
    task_statuses: list[tuple[str, str | None]] = []
    items: list[dict[str, Any]] = []
    categories: list[str] = []
    for task, result in failures:
        primary = _primary(result)
        status = primary.get(RunirKeys.CATEGORY) or primary.get(RunirKeys.STATUS) or RunStatus.FAILURE.name
        task_statuses.append((task, str(status)))
        categories.append(str(status))
        for item in result.get(Keys.ITEMS, []):
            copied = _with_resolved_artifact_paths(item, result)
            copied.setdefault(TyrKeys.TASK, task)
            items.append(copied)
    success_items = _combined_success_items(failures + (successes or []))
    first_status = categories[0] if categories else ToolCategory.EXEC_FAILED
    return {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: False,
            RunirKeys.CATEGORY: first_status,
            RunirKeys.STATUS: first_status,
            Keys.FAILING_TASK: failures[0][0] if failures else None,
            Keys.FAILING_TASKS: [task for task, _result in failures],
            Keys.TASK_STATUSES: task_statuses,
        },
        Keys.ITEMS: items,
        RunirKeys.SUCCESSES: success_items,
        RunirKeys.OBSERVATIONS: _combined_observations(failures),
        RunirKeys.TOOL: "runir.ps.find_solution",
    }

def _combine_prove_failures(
    failures: list[tuple[str, ToolResult]],
    success_sources: list[tuple[str, ToolResult]],
) -> ToolResult:
    task_statuses: list[tuple[str, str | None]] = []
    items: list[dict[str, Any]] = []
    categories: list[str] = []
    failure_categories: list[str] = []
    for task, result in failures:
        primary = _primary(result)
        status = primary.get(RunirKeys.CATEGORY) or primary.get(RunirKeys.STATUS) or ToolCategory.PROOF_FAILED
        failure_category = primary.get(Keys.FAILURE_CATEGORY) or status
        task_statuses.append((task, str(status)))
        categories.append(str(status))
        failure_categories.append(str(failure_category))
        for item in result.get(Keys.ITEMS, []):
            copied = _with_resolved_artifact_paths(item, result)
            copied.setdefault(TyrKeys.TASK, task)
            items.append(copied)
    first_status = categories[0] if categories else ToolCategory.PROOF_FAILED
    first_failure_category = failure_categories[0] if failure_categories else first_status
    return {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: False,
            RunirKeys.CATEGORY: first_status,
            RunirKeys.STATUS: first_status,
            Keys.FAILURE_CATEGORY: first_failure_category,
            Keys.FAILING_TASK: failures[0][0] if failures else None,
            Keys.FAILING_TASKS: [task for task, _result in failures],
            Keys.TASK_STATUSES: task_statuses,
        },
        Keys.ITEMS: items,
        RunirKeys.SUCCESSES: _combined_success_items(failures + success_sources),
        RunirKeys.OBSERVATIONS: _combined_observations(failures),
        RunirKeys.TOOL: "runir.ps.find_solution",
    }

def _resource_tasks(result: ToolResult, fallback_task: str) -> list[str]:
    primary = _primary(result)
    tasks = [
        name for name, status in primary.get(Keys.TASK_STATUSES, []) if is_resource_status(str(status))
    ]
    return tasks or [fallback_task]


def run_execute_stage(shared: BaseFlowShared, *, side: str, phase_label: str) -> Verdict | None:
    cfg, paths, rec, index = _setup(shared)
    module_program = shared.get("current_module_program_path") or shared.get("empty_module_program_path")
    if not rec or not rec.get(Keys.SOLVABLE.value):
        if side == "generator" and module_program:
            taskless_rec = rec or new_batch_rec(
                "learning_pool",
                paths.workspace_dir("generator") / "problems",
                [],
            )
            domain = Path(
                taskless_rec.get(
                    Keys.DOMAIN_PDDL.value,
                    str(paths.domain_pddl),
                )
            )
            module_program_path = Path(module_program)
            _set_ctx(
                shared,
                {
                    "rec": taskless_rec,
                    "domain": str(domain),
                    "program_path": str(module_program_path),
                    "original_denominator": 0,
                    "execute_resource": 0,
                    "prove_resource": 0,
                    "execute_results": [],
                    "index": index,
                },
            )
            result = _success_result("runir.ps.find_solution", [])
            shared["execute_result"] = result
            append_event(
                shared,
                phase_label,
                "Complete",
                (
                    "Batch: learning_pool\n"
                    "Outcome: No promoted task counterexamples require execution.\n"
                    "Next: Continue to task-independent structural termination validation."
                ),
            )
            return None
        append_event(
            shared,
            phase_label,
            "Complete",
            "Batch: none\nOutcome: No committed input tasks.\nNext: Validation complete.",
        )
        verdict = Verdict(True, False, "none", None, "", None, "no benchmark to test")
        shared["last_validation_verdict"] = verdict
        return verdict
    if not module_program:
        append_event(
            shared,
            phase_label,
            "Tool Error",
            (
                f"Batch: {_batch_name(rec)}\n"
                "Outcome: No module program file is available.\n"
                "Next: Stop validation and report the integration error."
            ),
        )
        verdict = Verdict(False, True, "execute", ToolCategory.TOOL_ERROR, "", None,
                          "no module program file available for execution")
        shared["last_validation_verdict"] = verdict
        return verdict

    domain = Path(rec.get(Keys.DOMAIN_PDDL.value, str(paths.domain_pddl)))
    problem_dir = solvable_problem_dir(rec)
    module_program_path = Path(module_program)
    original_denominator = len(rec.get(Keys.SOLVABLE.value, []))
    execute_resource = 0
    state_limit = cfg.validation_max_num_states
    seed_start = 0
    trial = _start_trial(shared, side, index=index, rec=rec, program_path=module_program_path, stage="execute")
    dump_dir = trial / "execute"
    execute_inconclusive_tasks: list[str] = []

    _set_ctx(shared, {
        "rec": rec,
        "domain": str(domain),
        "problem_dir": str(problem_dir),
        "program_path": str(module_program_path),
        "original_denominator": original_denominator,
        "execute_resource": 0,
        "prove_resource": 0,
        "execute_results": [],
        "index": index,
    })

    task_statuses: list[tuple[str, str | None]] = []
    execute_failures: list[tuple[str, ToolResult]] = []
    execute_successes: list[tuple[str, ToolResult]] = []
    execute_passed_tasks: list[str] = []
    execute_failed_tasks: list[str] = []
    executed_count = 0
    problems = list(_problem_names(rec))
    failure_cap = cfg.adversary_batch_size if side == "adversary" else len(problems) + 1
    failures_by_config: dict[int, int] = {}
    unverifiable_by_config: dict[int, int] = {}
    for problem_index, problem_name in enumerate(problems, start=1):
        config_index = _task_base_config_index(rec, problem_name)
        if side == "adversary" and failures_by_config.get(config_index, 0) >= failure_cap:
            _record_adversary_skip(
                shared, rec, problem_name, unverifiable=False
            )
            continue
        if (
            side == "adversary"
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        ):
            _record_adversary_skip(
                shared, rec, problem_name, unverifiable=True
            )
            continue
        limits = (
            f"{state_limit:,} states; {cfg.execute_max_time_s:g} s search; "
            f"{cfg.execute_max_time_s:g} s wall; {cfg.validation_num_rollouts} rollouts; seed {seed_start}."
        )
        _log_task_event(
            shared,
            phase_label,
            "Started",
            batch=_batch_name(rec),
            problem_name=problem_name,
            index=problem_index,
            total=len(problems),
            limits=limits,
            outcome="Running.",
        )
        try:
            ex = invoke_mcp(
                tool="runir.ps.find_solution",
                args={
                    Keys.DOMAIN_FILE: str(domain),
                    Keys.PROBLEM_FILE: str(problem_dir / problem_name),
                    Keys.MODULE_PROGRAM_FILE: str(module_program_path),
                    RunirKeys.OUTPUT_DIR: str(_task_output_dir(dump_dir, problem_name)),
                    Keys.CLASSIFIER_FILE: cfg.unsolvability_classifier_file,
                    RunirKeys.UNIVERSAL: False,
                    Keys.NUM_ROLLOUTS: cfg.validation_num_rollouts,
                    Keys.RANDOM_SEED_START: seed_start,
                    Keys.MAX_NUM_STATES: state_limit,
                    RunirKeys.MAX_TIME_SECONDS: cfg.execute_max_time_s,
                    "include_witness": cfg.solution_witness,
                    "include_witness_trace": cfg.witness_trace,
                    "include_plan_trace": cfg.plan_trace,
                    "include_successors": cfg.successors,
                },
                shared=shared,
                config=cfg,
                timeout=cfg.execute_max_time_s,
            )
        except ToolError as exc:
            detail = str(exc).strip()
            if getattr(exc, "artifact_dir", None) is not None:
                detail += f"\nartifact_dir={exc.artifact_dir}"
            if _is_timeout_tool_error(exc):
                execute_resource += 1
                execute_inconclusive_tasks.append(problem_name)
                _ctx(shared)["execute_resource"] = execute_resource
                if side == "adversary":
                    _record_adversary_outcome(
                        shared, rec, problem_name, "execute", "resource"
                    )
                    unverifiable_by_config[config_index] = (
                        unverifiable_by_config.get(config_index, 0) + 1
                    )
                unverifiable_cap_reached = (
                    side == "adversary"
                    and unverifiable_by_config.get(config_index, 0)
                    >= cfg.adversary_max_unverifiable_tasks
                )
                _log_task_event(
                    shared,
                    phase_label,
                    "Inconclusive",
                    batch=_batch_name(rec),
                    problem_name=problem_name,
                    index=problem_index,
                    total=len(problems),
                    limits=limits,
                    outcome=f"Retained after reaching the {cfg.execute_max_time_s:g} s wall limit.",
                    details=detail[-1200:].replace("\n", " ") or None,
                    next_step=(
                        "Stop this configuration at the unverifiable-task cap."
                        if unverifiable_cap_reached
                        else "Continue with the remaining tasks."
                    ),
                )
                continue
            shared["execute_result"] = None
            _record_frontier_counts(shared, rec, prove_denominator=0, proved=0, prove_resource=0,
                                    execute_denominator=original_denominator - execute_resource,
                                    executed=executed_count, execute_resource=execute_resource)
            _log_task_event(
                shared,
                phase_label,
                "Tool Error",
                batch=_batch_name(rec),
                problem_name=problem_name,
                index=problem_index,
                total=len(problems),
                limits=limits,
                outcome="The execution tool failed before producing a verdict.",
                details=detail[-1200:].replace("\n", " ") or "Execution failed.",
                next_step="Stop validation and report the integration error.",
            )
            _log_batch_summary(
                shared,
                phase_label,
                _batch_name(rec),
                passed=execute_passed_tasks,
                counterexamples=execute_failed_tasks,
                retained_inconclusive=execute_inconclusive_tasks,
                tool_errors=1,
                next_step="Stop validation and report the integration error.",
            )
            verdict = Verdict(False, True, "execute", ToolCategory.TOOL_ERROR, detail, None,
                              "execution tool failed before completing validation")
            shared["last_validation_verdict"] = verdict
            _finish_trial(shared, verdict)
            return verdict

        ex = _with_task_primary(ex, problem_name)
        ex_primary = _primary(ex)
        ex_status = ex_primary.get(RunirKeys.CATEGORY) or ex_primary.get(RunirKeys.STATUS)
        task_statuses.append((problem_name, str(ex_status or RunStatus.SUCCESS.name)))
        if bool(ex_primary.get(RunirKeys.SUCCESSFUL)):
            executed_count += 1
            execute_successes.append((problem_name, ex))
            execute_passed_tasks.append(problem_name)
            if side == "adversary":
                _record_adversary_outcome(
                    shared, rec, problem_name, "execute", "pass"
                )
            _log_task_event(
                shared,
                phase_label,
                "Passed",
                batch=_batch_name(rec),
                problem_name=problem_name,
                index=problem_index,
                total=len(problems),
                limits=limits,
                outcome="Passed execution.",
                next_step="Continue with the remaining tasks.",
            )
            continue

        if not is_resource_status(ex_status):
            execute_failures.append((problem_name, ex))
            execute_failed_tasks.append(problem_name)
            if side == "adversary":
                _record_adversary_outcome(
                    shared, rec, problem_name, "execute", "counterexample"
                )
                failures_by_config[config_index] = (
                    failures_by_config.get(config_index, 0) + 1
                )
            _log_task_event(
                shared,
                phase_label,
                "Counterexample",
                batch=_batch_name(rec),
                problem_name=problem_name,
                index=problem_index,
                total=len(problems),
                limits=limits,
                outcome=f"Counterexample found ({ex_status or ToolCategory.EXEC_FAILED}).",
                next_step="Continue collecting outcomes for this batch.",
            )
            continue

        time_limited = is_time_limit(ex_status)
        why = "time limit" if time_limited else "state limit"
        execute_resource += 1
        execute_inconclusive_tasks.append(problem_name)
        _ctx(shared)["execute_resource"] = execute_resource
        if side == "adversary":
            _record_adversary_outcome(
                shared, rec, problem_name, "execute", "resource"
            )
            unverifiable_by_config[config_index] = (
                unverifiable_by_config.get(config_index, 0) + 1
            )
        unverifiable_cap_reached = (
            side == "adversary"
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        )
        _log_task_event(
            shared,
            phase_label,
            "Inconclusive",
            batch=_batch_name(rec),
            problem_name=problem_name,
            index=problem_index,
            total=len(problems),
            limits=limits,
            outcome=f"Retained after reaching the {why}.",
            details=f"Tool status: {ex_status}.",
            next_step=(
                "Stop this configuration at the unverifiable-task cap."
                if unverifiable_cap_reached
                else "Continue with the remaining tasks."
            ),
        )
    _ctx(shared)["execute_results"] = execute_successes
    if execute_failures:
        _log_batch_summary(
            shared,
            phase_label,
            _batch_name(rec),
            passed=execute_passed_tasks,
            counterexamples=execute_failed_tasks,
            retained_inconclusive=execute_inconclusive_tasks,
            next_step="Route the counterexamples to the generator.",
        )
        combined = _combine_execute_failures(execute_failures, execute_successes)
        shared["execute_result"] = combined
        _record_frontier_counts(shared, rec, prove_denominator=0, proved=0, prove_resource=0,
                                execute_denominator=original_denominator - execute_resource,
                                executed=executed_count, execute_resource=execute_resource)
        traces = format_prove_traces(
            combined,
            max_evidence_per_task=cfg.validation_num_rollouts,
            output_format=cfg.output_format,
            include_witness=cfg.solution_witness,
            include_witness_trace=cfg.witness_trace,
            include_successors=cfg.successors,
            include_plan_trace=cfg.plan_trace,
        )
        failing_tasks = list(_primary(combined).get(Keys.FAILING_TASKS) or [])
        shown = ", ".join(str(task) for task in failing_tasks[:5])
        if len(failing_tasks) > 5:
            shown += f", ... (+{len(failing_tasks) - 5})"
        category = _primary(combined).get(RunirKeys.STATUS) or ToolCategory.EXEC_FAILED
        verdict = Verdict(False, True, "execute", str(category), traces, combined,
                          f"execution failed on {len(failing_tasks)} task(s): {shown}")
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict
    if execute_resource:
        _log_batch_summary(
            shared,
            phase_label,
            _batch_name(rec),
            passed=execute_passed_tasks,
            counterexamples=[],
            retained_inconclusive=execute_inconclusive_tasks,
            next_step="Ask benchmark refinement for smaller tasks.",
        )
        _record_frontier_counts(shared, rec, prove_denominator=0, proved=0,
                                prove_resource=0, execute_denominator=original_denominator,
                                executed=executed_count, execute_resource=execute_resource)
        verdict = Verdict(
            side == "adversary",
            False,
            "execute",
            ToolCategory.RESOURCE_LIMIT,
            "",
            None,
            f"execution was resource-limited on {execute_resource} task(s)",
            verified=False,
        )
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict
    _log_batch_summary(
        shared,
        phase_label,
        _batch_name(rec),
        passed=execute_passed_tasks,
        counterexamples=[],
        retained_inconclusive=execute_inconclusive_tasks,
        next_step="Prove the retained tasks.",
    )
    ex = cast(ToolResult, {
        **_success_result("runir.ps.find_solution", task_statuses),
        RunirKeys.SUCCESSES: _combined_success_items(execute_successes),
    })
    shared["execute_result"] = ex
    _finish_trial(shared, Verdict(True, False, "execute", None, "", ex, "execution passed", extras={"continue": "prove"}))
    return None


def run_prove_stage(shared: BaseFlowShared, *, side: str, phase_label: str) -> Verdict:
    cfg, paths, rec, index = _setup(shared)
    context = _ctx(shared)
    rec = context.get("rec") or rec
    module_program = context.get("program_path") or shared.get("current_module_program_path") or shared.get("empty_module_program_path")
    if (
        side == "generator"
        and rec is not None
        and not rec.get(Keys.SOLVABLE.value)
        and module_program
    ):
        result = _success_result("runir.ps.find_solution", [])
        shared["prove_result"] = result
        context["prove_results"] = []
        append_event(
            shared,
            phase_label,
            "Complete",
            (
                "Batch: learning_pool\n"
                "Outcome: No promoted task counterexamples require proof.\n"
                "Next: Prove task-independent structural termination."
            ),
        )
        verdict = Verdict(
            True,
            False,
            "prove",
            None,
            "",
            result,
            "no task proof required; termination pending",
            extras={"continue": "terminate"},
            verified=True,
        )
        shared["last_validation_verdict"] = verdict
        return verdict
    if not rec or not rec.get(Keys.SOLVABLE.value) or not module_program:
        append_event(
            shared,
            phase_label,
            "Complete",
            "Batch: none\nOutcome: No committed input tasks.\nNext: Validation complete.",
        )
        verdict = Verdict(True, False, "none", None, "", None, "no benchmark to test")
        shared["last_validation_verdict"] = verdict
        return verdict

    domain = Path(context.get("domain") or rec.get(Keys.DOMAIN_PDDL.value, str(paths.domain_pddl)))
    problem_dir = solvable_problem_dir(rec)
    module_program_path = Path(module_program)
    original_denominator = int(context.get("original_denominator", len(rec.get(Keys.SOLVABLE.value, []))))
    execute_resource = int(context.get("execute_resource", 0))
    prove_resource = int(context.get("prove_resource", 0))
    trial = _start_trial(shared, side, index=int(context.get("index", index)), rec=rec,
                         program_path=module_program_path, stage="prove")
    ce_dir = trial / "prove"
    state_limit = cfg.validation_max_num_states
    proved_count = 0
    prove_failures: list[tuple[str, ToolResult]] = []
    prove_successes: list[tuple[str, ToolResult]] = []
    prove_passed_tasks: list[str] = []
    prove_failed_tasks: list[str] = []
    prove_inconclusive_tasks: list[str] = []
    problems = list(_problem_names(rec))
    failure_cap = cfg.adversary_batch_size if side == "adversary" else len(problems) + 1
    failures_by_config: dict[int, int] = {}
    unverifiable_by_config: dict[int, int] = {}
    for problem_index, problem_name in enumerate(problems, start=1):
        if problem_name not in rec.get(Keys.SOLVABLE.value, []):
            continue
        config_index = _task_base_config_index(rec, problem_name)
        if side == "adversary" and failures_by_config.get(config_index, 0) >= failure_cap:
            _record_adversary_skip(
                shared, rec, problem_name, unverifiable=False
            )
            continue
        if (
            side == "adversary"
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        ):
            _record_adversary_skip(
                shared, rec, problem_name, unverifiable=True
            )
            continue
        limits = (
            f"{state_limit:,} states; {cfg.prove_max_time_s:g} s search; "
            f"{cfg.prove_max_time_s:g} s wall; {cfg.validation_num_rollouts} evidence slots."
        )
        _log_task_event(
            shared,
            phase_label,
            "Started",
            batch=_batch_name(rec),
            problem_name=problem_name,
            index=problem_index,
            total=len(problems),
            limits=limits,
            outcome="Running.",
        )
        try:
            pr = invoke_mcp(
                tool="runir.ps.find_solution",
                args={
                    Keys.DOMAIN_FILE: str(domain),
                    Keys.PROBLEM_FILE: str(problem_dir / problem_name),
                    Keys.MODULE_PROGRAM_FILE: str(module_program_path),
                    RunirKeys.OUTPUT_DIR: str(_task_output_dir(ce_dir, problem_name)),
                    Keys.CLASSIFIER_FILE: cfg.unsolvability_classifier_file,
                    RunirKeys.UNIVERSAL: True,
                    Keys.NUM_ROLLOUTS: cfg.validation_num_rollouts,
                    Keys.RANDOM_SEED_START: 0,
                    Keys.MAX_NUM_STATES: state_limit,
                    RunirKeys.MAX_TIME_SECONDS: cfg.prove_max_time_s,
                    "include_witness": cfg.solution_witness,
                    "include_witness_trace": cfg.witness_trace,
                    "include_plan_trace": cfg.plan_trace,
                    "include_successors": cfg.successors,
                },
                shared=shared,
                config=cfg,
                timeout=cfg.prove_max_time_s,
            )
        except ToolError as exc:
            if not _is_timeout_tool_error(exc):
                detail = str(exc).strip()
                if getattr(exc, "artifact_dir", None) is not None:
                    detail += f"\nartifact_dir={exc.artifact_dir}"
                _record_frontier_counts(
                    shared,
                    rec,
                    prove_denominator=len(rec.get(Keys.SOLVABLE.value, [])),
                    proved=proved_count,
                    prove_resource=prove_resource,
                    execute_denominator=original_denominator - execute_resource,
                    executed=original_denominator - execute_resource,
                    execute_resource=execute_resource,
                )
                _log_task_event(
                    shared,
                    phase_label,
                    "Tool Error",
                    batch=_batch_name(rec),
                    problem_name=problem_name,
                    index=problem_index,
                    total=len(problems),
                    limits=limits,
                    outcome="The proof tool failed before producing a verdict.",
                    details=detail[-1200:].replace("\n", " ") or "Proof failed.",
                    next_step="Stop validation and report the integration error.",
                )
                _log_batch_summary(
                    shared,
                    phase_label,
                    _batch_name(rec),
                    passed=prove_passed_tasks,
                    counterexamples=prove_failed_tasks,
                    retained_inconclusive=prove_inconclusive_tasks,
                    tool_errors=1,
                    next_step="Stop validation and report the integration error.",
                )
                verdict = Verdict(False, True, "prove", ToolCategory.TOOL_ERROR, detail, None,
                                  "proof tool failed before completing validation")
                shared["last_validation_verdict"] = verdict
                _finish_trial(shared, verdict)
                return verdict
            pr = cast(
                ToolResult,
                {
                    RunirKeys.PRIMARY: {
                        RunirKeys.SUCCESSFUL: False,
                        RunirKeys.CATEGORY: ToolCategory.TIMEOUT,
                        Keys.FAILURE_CATEGORY: None,
                        Keys.TASK_STATUSES: [],
                    },
                    Keys.ITEMS: [],
                },
            )

        pr = _with_task_primary(pr, problem_name)
        shared["prove_result"] = pr
        pr_primary = _primary(pr)
        pr_category = pr_primary.get(RunirKeys.CATEGORY) or (
            RunItemCategory.SUCCESS
            if pr_primary.get(RunirKeys.SUCCESSFUL)
            else pr_primary.get(RunirKeys.STATUS)
        )

        if pr_category == RunItemCategory.SUCCESS:
            proved_count += 1
            prove_successes.append((problem_name, pr))
            prove_passed_tasks.append(problem_name)
            if side == "adversary":
                _record_adversary_outcome(
                    shared, rec, problem_name, "prove", "pass"
                )
            _log_task_event(
                shared,
                phase_label,
                "Passed",
                batch=_batch_name(rec),
                problem_name=problem_name,
                index=problem_index,
                total=len(problems),
                limits=limits,
                outcome="Passed proof.",
                next_step="Continue with the remaining tasks.",
            )
            continue
        wall_timeout = pr_category == ToolCategory.TIMEOUT
        if wall_timeout or is_time_limit(str(pr_category)):
            if problem_name not in prove_inconclusive_tasks:
                prove_inconclusive_tasks.append(problem_name)
                if side == "adversary":
                    _record_adversary_outcome(
                        shared, rec, problem_name, "prove", "resource"
                    )
                    unverifiable_by_config[config_index] = (
                        unverifiable_by_config.get(config_index, 0) + 1
                    )
            prove_resource = len(prove_inconclusive_tasks)
            unverifiable_cap_reached = (
                side == "adversary"
                and unverifiable_by_config.get(config_index, 0)
                >= cfg.adversary_max_unverifiable_tasks
            )
            _log_task_event(
                shared,
                phase_label,
                "Inconclusive",
                batch=_batch_name(rec),
                problem_name=problem_name,
                index=problem_index,
                total=len(problems),
                limits=limits,
                outcome=(
                    f"Inconclusive — could not disprove within the {cfg.prove_max_time_s:g} s "
                    f"{'wall' if wall_timeout else 'search'} limit; "
                    "task marked inconclusive for this iteration."
                ),
                next_step=(
                    "Stop this configuration at the unverifiable-task cap."
                    if unverifiable_cap_reached
                    else "Continue with the remaining tasks."
                ),
            )
            continue
        if not is_resource_status(str(pr_category)):
            prove_failures.append((problem_name, pr))
            prove_failed_tasks.append(problem_name)
            if side == "adversary":
                _record_adversary_outcome(
                    shared, rec, problem_name, "prove", "counterexample"
                )
                failures_by_config[config_index] = (
                    failures_by_config.get(config_index, 0) + 1
                )
            failure_category = pr_primary.get(Keys.FAILURE_CATEGORY)
            _log_task_event(
                shared,
                phase_label,
                "Counterexample",
                batch=_batch_name(rec),
                problem_name=problem_name,
                index=problem_index,
                total=len(problems),
                limits=limits,
                outcome=f"Counterexample found ({failure_category or pr_category}).",
                details=(
                    f"{len(pr.get(Keys.ITEMS, []))} trace(s) written under "
                    f"{_task_output_dir(ce_dir, problem_name)}."
                ),
                next_step="Continue collecting outcomes for this batch.",
            )
            continue
        limit = "state limit" if is_state_limit(str(pr_category)) else "resource limit"
        too_large = _resource_tasks(pr, problem_name)
        for name in too_large:
            if name not in prove_inconclusive_tasks:
                prove_inconclusive_tasks.append(name)
                if side == "adversary":
                    _record_adversary_outcome(
                        shared, rec, name, "prove", "resource"
                    )
                    task_config_index = _task_base_config_index(rec, name)
                    unverifiable_by_config[task_config_index] = (
                        unverifiable_by_config.get(task_config_index, 0) + 1
                    )
        prove_resource = len(prove_inconclusive_tasks)
        unverifiable_cap_reached = (
            side == "adversary"
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        )
        _log_task_event(
            shared,
            phase_label,
            "Inconclusive",
            batch=_batch_name(rec),
            problem_name=problem_name,
            index=problem_index,
            total=len(problems),
            limits=limits,
            outcome=(
                f"Inconclusive — reached the {limit}; "
                "task marked inconclusive for this iteration."
            ),
            details=f"Tool status: {pr_category}.",
            next_step=(
                "Stop this configuration at the unverifiable-task cap."
                if unverifiable_cap_reached
                else "Continue with the remaining tasks."
            ),
        )
    if prove_failures:
        _log_batch_summary(
            shared,
            phase_label,
            _batch_name(rec),
            passed=prove_passed_tasks,
            counterexamples=prove_failed_tasks,
            retained_inconclusive=prove_inconclusive_tasks,
            next_step="Route the counterexamples to the generator; retry inconclusive tasks later.",
        )
        combined = _combine_prove_failures(
            prove_failures,
            prove_successes + context.get("execute_results", []),
        )
        shared["prove_result"] = combined
        _record_frontier_counts(shared, rec, prove_denominator=len(rec.get(Keys.SOLVABLE.value, [])), proved=proved_count,
                                prove_resource=prove_resource,
                                execute_denominator=original_denominator - execute_resource,
                                executed=original_denominator - execute_resource,
                                execute_resource=execute_resource)
        failure_category = _primary(combined).get(Keys.FAILURE_CATEGORY)
        traces = format_prove_traces(
            combined,
            max_evidence_per_task=cfg.validation_num_rollouts,
            output_format=cfg.output_format,
            include_witness=cfg.solution_witness,
            include_witness_trace=cfg.witness_trace,
            include_successors=cfg.successors,
            include_plan_trace=cfg.plan_trace,
        )
        failing_tasks = list(_primary(combined).get(Keys.FAILING_TASKS) or [])
        shown = ", ".join(str(task) for task in failing_tasks[:5])
        if len(failing_tasks) > 5:
            shown += f", ... (+{len(failing_tasks) - 5})"
        verdict = Verdict(False, True, "prove", failure_category, traces, combined,
                          f"proof counterexample on {len(failing_tasks)} task(s): {shown}")
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict

    context["prove_resource"] = prove_resource
    context["prove_results"] = prove_successes

    zero_solvable_configs = int(rec.get(Keys.ZERO_SOLVABLE_CONFIGS.value, 0))
    if prove_resource or zero_solvable_configs:
        _log_batch_summary(
            shared,
            phase_label,
            _batch_name(rec),
            passed=prove_passed_tasks,
            counterexamples=[],
            retained_inconclusive=prove_inconclusive_tasks,
            next_step="Ask benchmark refinement for smaller tasks.",
        )
        _record_frontier_counts(shared, rec,
                                prove_denominator=len(rec.get(Keys.SOLVABLE.value, [])),
                                proved=proved_count, prove_resource=prove_resource,
                                execute_denominator=original_denominator - execute_resource,
                                executed=original_denominator - execute_resource,
                                execute_resource=execute_resource)
        detail = (
            f"proof was resource-limited on {prove_resource} task(s)"
            if prove_resource
            else f"{zero_solvable_configs} configuration(s) yielded no solvable probe"
        )
        shared["benchmark_rejection"] = detail
        verdict = Verdict(side == "adversary", False, "prove",
                          ToolCategory.RESOURCE_LIMIT, "",
                          _tool_result_or_none(shared.get("prove_result")), detail,
                          verified=False)
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict

    _log_batch_summary(
        shared,
        phase_label,
        _batch_name(rec),
        passed=prove_passed_tasks,
        counterexamples=[],
        retained_inconclusive=[],
        next_step="Prove structural termination.",
    )
    pr = cast(ToolResult, {
        **_success_result(
            "runir.ps.find_solution",
            [(name, RunItemCategory.SUCCESS) for name in _problem_names(rec)],
        ),
        RunirKeys.SUCCESSES: _combined_success_items(
            prove_successes + context.get("execute_results", [])
        ),
    })
    shared["prove_result"] = pr
    _record_frontier_counts(shared, rec, prove_denominator=len(rec.get(Keys.SOLVABLE.value, [])),
                            proved=len(rec.get(Keys.SOLVABLE.value, [])), prove_resource=prove_resource,
                            execute_denominator=original_denominator - execute_resource,
                            executed=original_denominator - execute_resource,
                            execute_resource=execute_resource)
    verdict = Verdict(
        True,
        False,
        "prove",
        None,
        "",
        pr,
        "proved; termination pending",
        extras={"continue": "terminate"},
        verified=True,
    )
    shared["last_validation_verdict"] = verdict
    _finish_trial(shared, verdict)
    return verdict


def run_terminate_stage(shared: BaseFlowShared, *, side: str, phase_label: str) -> Verdict:
    cfg, paths, rec, index = _setup(shared)
    context = _ctx(shared)
    prior_value = shared.get("last_validation_verdict")
    prior = prior_value if isinstance(prior_value, Verdict) else None
    if prior is None or prior.counterexample or not prior.extras.get("continue"):
        return prior or Verdict(True, False, "terminate", None, "", None, "termination not required")
    rec = context.get("rec") or rec
    module_program = context.get("program_path") or shared.get("current_module_program_path") or shared.get("empty_module_program_path")
    if not rec or not module_program:
        return Verdict(True, False, "terminate", None, "", None, "no candidate to terminate")
    domain = Path(context.get("domain") or rec.get(Keys.DOMAIN_PDDL.value, str(paths.domain_pddl)))
    module_program_path = Path(module_program)
    original_denominator = int(context.get("original_denominator", len(rec.get(Keys.SOLVABLE.value, []))))
    execute_resource = int(context.get("execute_resource", 0))
    prove_resource = int(context.get("prove_resource", 0))
    trial = _start_trial(shared, side, index=int(context.get("index", index)), rec=rec,
                         program_path=module_program_path, stage="terminate")
    remaining = _remaining(shared.get("deadline"))
    term_wall = cfg.termination_timeout_s if remaining is None else min(remaining, cfg.termination_timeout_s)
    append_event(
        shared,
        phase_label,
        "Started",
        (
            f"Batch: {_batch_name(rec)}\n"
            f"Limits: {term_wall:g} s wall; {cfg.termination_max_features} features; "
            f"incomplete preprocessing "
            f"{'enabled' if cfg.termination_use_incomplete_preprocessing else 'disabled'}.\n"
            "Outcome: Running structural termination proof."
        ),
    )
    solution_successes = _combined_success_items(
        context.get("prove_results", []) + context.get("execute_results", [])
    )
    try:
        with structural_termination_timer(shared, side) as termination_sample:
            term = invoke_mcp(
                tool="runir.ps.ext.prove_termination",
                args={
                    Keys.DOMAIN_FILE: str(domain),
                    Keys.MODULE_PROGRAM_FILE: str(module_program_path),
                    RunirKeys.OUTPUT_DIR: str(trial / "terminate"),
                    RunirKeys.MAX_FEATURES: cfg.termination_max_features,
                    RunirKeys.USE_INCOMPLETE_PREPROCESSING: (
                        cfg.termination_use_incomplete_preprocessing
                    ),
                    "include_witness": cfg.termination_witness,
                },
                shared=shared,
                config=cfg,
                timeout=term_wall,
            )
    except ToolError as exc:
        _record_frontier_counts(shared, rec, prove_denominator=len(rec.get(Keys.SOLVABLE.value, [])),
                                proved=len(rec.get(Keys.SOLVABLE.value, [])), prove_resource=prove_resource,
                                execute_denominator=original_denominator - execute_resource,
                                executed=original_denominator - execute_resource,
                                execute_resource=execute_resource)
        if _is_timeout_tool_error(exc):
            detail = "termination proof timed out; structural termination is required"
            traces = detail
            if solution_successes:
                traces += "\n\nPer-task successful execution traces:\n" + format_prove_traces(
                    {RunirKeys.SUCCESSES: solution_successes},
                    max_evidence_per_task=cfg.validation_num_rollouts,
                    output_format=cfg.output_format,
                    include_witness=cfg.solution_witness,
                    include_witness_trace=cfg.witness_trace,
                    include_successors=cfg.successors,
                    include_plan_trace=cfg.plan_trace,
                )
            append_event(
                shared,
                phase_label,
                "Inconclusive",
                (
                    f"Batch: {_batch_name(rec)}\n"
                    "Outcome: Structural termination remains unverified after the wall limit.\n"
                    f"Details: The termination proof exceeded {term_wall:g} s.\n"
                    "Next: Return a repair signal."
                ),
            )
            verdict = Verdict(
                False,
                True,
                "terminate",
                ToolCategory.TERMINATION_TIMEOUT,
                traces,
                prior.result,
                detail,
            )
        elif "a residual memory component has too many relevant features" in str(exc):
            detail = (
                "structural termination feature budget exceeded: at least one "
                f"residual memory component uses more than {cfg.termination_max_features} "
                "relevant Boolean/numerical features; simplify feature dependencies "
                "within each memory-state SCC"
            )
            append_event(
                shared,
                phase_label,
                "Feature Limit",
                (
                    f"Batch: {_batch_name(rec)}\n"
                    f"Limits: {cfg.termination_max_features} relevant features per "
                    "residual memory component.\n"
                    "Outcome: Structural termination remains unverified because the "
                    "candidate exceeds the analysis feature budget.\n"
                    "Next: Reduce Boolean/numerical feature dependencies within each "
                    "memory-state SCC."
                ),
            )
            agent_detail = (
                detail
                if cfg.termination_witness
                else "structural termination validation failed"
            )
            verdict = Verdict(
                False,
                True,
                "terminate",
                ToolCategory.TERMINATION_FEATURE_LIMIT,
                agent_detail,
                prior.result,
                agent_detail,
            )
        else:
            detail = str(exc).strip() or "termination proof tool failed"
            append_event(
                shared,
                phase_label,
                "Tool Error",
                (
                    f"Batch: {_batch_name(rec)}\n"
                    "Outcome: The termination tool failed before producing a verdict.\n"
                    f"Details: {(detail[-1200:] or 'Termination proof failed.').replace(chr(10), ' ')}\n"
                    "Next: Stop validation and report the integration error."
                ),
            )
            verdict = Verdict(False, True, "terminate", ToolCategory.TOOL_ERROR, detail, None, detail)
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict
    term = cast(ToolResult, {**term, RunirKeys.SUCCESSES: solution_successes})
    term_primary = _primary(term)
    incomplete_status = IncompleteTerminationStatus(
        term_primary[RunirKeys.INCOMPLETE_TERMINATION_STATUS]
    )
    incomplete_detail = {
        IncompleteTerminationStatus.PROVED: "Incomplete termination test: proved termination.",
        IncompleteTerminationStatus.INSUFFICIENT: "Incomplete termination test: insufficient.",
        IncompleteTerminationStatus.DISABLED: "Incomplete termination test: disabled.",
    }[incomplete_status]
    if bool(term_primary.get(RunirKeys.SUCCESSFUL)):
        state = validation_state(cast(dict[str, Any], shared))
        source = module_program_path.read_text(encoding="utf-8")
        state.structural_termination_metrics[source] = (
            StructuralTerminationMetrics(
                wall_time_s=termination_sample.elapsed_s,
                num_sccs=int(
                    term_primary[Keys.STRUCTURAL_TERMINATION_NUM_SCCS]
                ),
                max_scc_features=int(
                    term_primary[Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES]
                ),
                max_scc_boolean_features=int(
                    term_primary[
                        Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES
                    ]
                ),
                max_scc_numerical_features=int(
                    term_primary[
                        Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES
                    ]
                ),
                incomplete_status=incomplete_status,
            )
        )
    if not bool(term_primary.get(RunirKeys.SUCCESSFUL)):
        _record_frontier_counts(shared, rec, prove_denominator=len(rec.get(Keys.SOLVABLE.value, [])),
                                proved=len(rec.get(Keys.SOLVABLE.value, [])), prove_resource=prove_resource,
                                execute_denominator=original_denominator - execute_resource,
                                executed=original_denominator - execute_resource,
                                execute_resource=execute_resource)
        traces = format_termination_traces(
            term,
            output_format=cfg.output_format,
            include_witness=cfg.termination_witness,
        )
        if solution_successes:
            execution_feedback = format_prove_traces(
                {RunirKeys.SUCCESSES: solution_successes},
                max_evidence_per_task=cfg.validation_num_rollouts,
                output_format=cfg.output_format,
                include_witness=cfg.solution_witness,
                include_witness_trace=cfg.witness_trace,
                include_successors=cfg.successors,
                include_plan_trace=cfg.plan_trace,
            )
            traces += "\n\nPer-task successful execution traces:\n" + execution_feedback
        modules = term_primary.get(RunirKeys.NONTERMINATING_MODULES, [])
        append_event(
            shared,
            phase_label,
            "Counterexample",
            (
                f"Batch: {_batch_name(rec)}\n"
                "Outcome: The module program does not terminate.\n"
                f"{incomplete_detail}\n"
                f"Details: Non-terminating modules: {', '.join(modules) or 'unknown'}.\n"
                "Next: Return the structural counterexample for repair."
            ),
        )
        verdict = Verdict(False, True, "terminate", ToolCategory.NON_TERMINATION, traces, term,
                          "proved but structurally non-terminating")
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict
    _record_frontier_counts(shared, rec, prove_denominator=len(rec.get(Keys.SOLVABLE.value, [])),
                            proved=len(rec.get(Keys.SOLVABLE.value, [])), prove_resource=prove_resource,
                            execute_denominator=original_denominator - execute_resource,
                            executed=original_denominator - execute_resource,
                            execute_resource=execute_resource)
    verified = prior.verified
    outcome = (
        "The module program executes, proves, and terminates."
        if verified
        else "Structural termination passed, but proof remained inconclusive for this iteration."
    )
    append_event(
        shared,
        phase_label,
        "Passed" if verified else "Inconclusive",
        (
            f"Batch: {_batch_name(rec)}\n"
            f"Outcome: {outcome}\n"
            f"{incomplete_detail}\n"
            f"Next: {'Complete validation.' if verified else 'Treat this validation round as inconclusive.'}"
        ),
    )
    detail = (
        "proved + terminates on the current validation batch"
        if verified
        else "terminates, but proof was inconclusive on at least one task for this iteration"
    )
    verdict = Verdict(True, False, "terminate", None, "", term, detail, verified=verified)
    shared["last_validation_verdict"] = verdict
    _finish_trial(shared, verdict)
    return verdict


def run_validation(shared: BaseFlowShared, *, side: str, phase_label: str) -> Verdict:
    shared["current_trial_dir"] = None
    shared["validation_context"] = {}
    verdict = run_execute_stage(shared, side=side, phase_label=f"{side}:execute")
    if verdict is not None and not verdict.extras.get("continue"):
        return verdict
    verdict = run_prove_stage(shared, side=side, phase_label=f"{side}:prove")
    if verdict.extras.get("continue"):
        return run_terminate_stage(shared, side=side, phase_label=f"{side}:terminate")
    return verdict


def _failure_task_names(result: object) -> list[str]:
    if not isinstance(result, dict):
        return []
    typed_result = cast(ToolResult, result)
    primary = _primary(typed_result)
    raw_names: list[object] = [primary.get(Keys.FAILING_TASK)]
    raw_names.extend(primary.get(Keys.FAILING_TASKS) or [])
    if not any(isinstance(value, str) and value for value in raw_names):
        for item in typed_result.get(Keys.ITEMS, []):
            raw_names.extend(
                (
                    item.get(TyrKeys.TASK),
                    item.get(Keys.PROBLEM),
                    item.get(Keys.PROBLEM_FILE),
                )
            )
    names: list[str] = []
    for value in raw_names:
        if isinstance(value, str) and value:
            name = Path(value).name
            if name and name not in names:
                names.append(name)
    return names


def _materialize_learning_pool(shared: BaseFlowShared) -> int:
    paths = shared["paths"]
    pool = paths.workspace_dir("generator") / "problems"
    pool.mkdir(parents=True, exist_ok=True)
    batches = shared["train_batches"]
    pool_by_identity: dict[str, Path] = {}
    names: list[str] = []
    configs: list[JsonObject] = []
    base_configs: list[JsonObject] = []
    task_configs: dict[str, JsonObject] = {}
    task_identities: dict[str, str] = {}
    domain_pddl = str(paths.domain_pddl)
    for batch in batches:
        if batch.get(Keys.ROLE.value) != "adversary_attack":
            continue
        source_dir = solvable_problem_dir(batch)
        exact_configs = batch.get(Keys.TASK_CONFIGS.value, {})
        base_configs.extend(batch.get(Keys.BASE_CONFIGS.value, []))
        domain_pddl = batch.get(Keys.DOMAIN_PDDL.value, domain_pddl)
        for task_name in batch.get(Keys.SOLVABLE.value, []):
            source = source_dir / task_name
            if not source.is_file():
                continue
            identity = _task_identity(shared, batch, task_name)
            copied = pool_by_identity.get(identity)
            if copied is None:
                copied = copy_problem_preserving_conflicts(
                    source, pool, task_name
                )
                if copied is None:
                    continue
                pool_by_identity[identity] = copied
            if copied.name in names:
                continue
            exact_config = exact_configs.get(task_name, {})
            names.append(copied.name)
            configs.append(exact_config)
            task_configs[copied.name] = exact_config
            task_identities[copied.name] = identity
            shared["adversary_learning_task_identities"].add(identity)

    pool_rec = new_batch_rec("learning_pool", pool, configs)
    pool_rec[Keys.BASE_CONFIGS.value] = base_configs
    pool_rec[Keys.SOLVABLE.value] = names
    pool_rec[Keys.TASK_CONFIGS.value] = task_configs
    pool_rec[Keys.TASK_IDENTITIES.value] = task_identities
    pool_rec[Keys.STATUS.value] = (
        BatchStatus.SOLVABLE if names else BatchStatus.PENDING
    )
    pool_rec[Keys.ROLE.value] = "learning_pool"
    pool_rec[Keys.DOMAIN_PDDL.value] = domain_pddl
    shared["current_batch"] = pool_rec
    shared[Keys.N_UNIQUE_LEARNING_POOL_TASKS] = len(
        shared["adversary_learning_task_identities"]
    )
    return shared[Keys.N_UNIQUE_LEARNING_POOL_TASKS]


def accumulate_counterexamples(
    shared: BaseFlowShared, *, promote_tasks: bool = True
) -> int:
    rec = shared.get("current_batch")
    counterexample = shared.get("last_counterexample")
    failing_names = (
        _failure_task_names(counterexample.get("result") if counterexample else None)
        if promote_tasks
        else []
    )
    available = set(rec.get(Keys.SOLVABLE.value, [])) if rec else set()
    src_dir = solvable_problem_dir(rec) if rec and available else None
    matched = [
        name
        for name in failing_names
        if name in available
        and src_dir is not None
        and (src_dir / name).is_file()
    ]
    if promote_tasks and not matched:
        return 0
    batches = shared["train_batches"]
    already_promoted = shared["adversary_promoted_task_identities"]

    promoted_names: list[str] = []
    if matched and src_dir is not None and rec is not None:
        promotion_root = node_output_dir(shared, "promoted_batch")
        problem_dir = promotion_root / "problems"
        solvable_dir = promotion_root / "solvable"
        problem_dir.mkdir(parents=True, exist_ok=True)
        solvable_dir.mkdir(parents=True, exist_ok=True)
        source_task_configs = rec.get(Keys.TASK_CONFIGS.value, {})
        source_task_base_config_indices = rec.get(
            Keys.TASK_BASE_CONFIG_INDICES.value, {}
        )
        promoted_configs: list[JsonObject] = []
        promoted_task_configs: dict[str, JsonObject] = {}
        promoted_task_base_config_indices: dict[str, int] = {}
        promoted_task_identities: dict[str, str] = {}
        for task_name in matched:
            source = src_dir / task_name
            identity = _task_identity(shared, rec, task_name)
            if identity in already_promoted:
                continue
            copied = copy_problem_preserving_conflicts(
                source, problem_dir, task_name
            )
            if copied is None:
                continue
            copy_problem_preserving_conflicts(source, solvable_dir, copied.name)
            already_promoted.add(identity)
            exact_config = source_task_configs.get(task_name, {})
            promoted_names.append(copied.name)
            promoted_configs.append(exact_config)
            promoted_task_configs[copied.name] = exact_config
            promoted_task_identities[copied.name] = identity
            source_config_index = source_task_base_config_indices.get(task_name)
            if source_config_index is not None:
                promoted_task_base_config_indices[copied.name] = source_config_index

        if promoted_names:
            promotion = new_batch_rec(
                fresh_batch_name(batches, "ce"),
                problem_dir,
                promoted_configs,
            )
            promotion[Keys.BASE_CONFIGS.value] = list(
                rec.get(Keys.BASE_CONFIGS.value, [])
            )
            promotion[Keys.TASK_CONFIGS.value] = promoted_task_configs
            promotion[Keys.TASK_BASE_CONFIG_INDICES.value] = (
                promoted_task_base_config_indices
            )
            promotion[Keys.TASK_IDENTITIES.value] = promoted_task_identities
            promotion[Keys.SOLVABLE.value] = promoted_names
            promotion[Keys.STATUS.value] = BatchStatus.SOLVABLE
            promotion[Keys.ROLE.value] = "adversary_attack"
            promotion[Keys.DOMAIN_PDDL.value] = rec.get(
                Keys.DOMAIN_PDDL.value, str(shared["paths"].domain_pddl)
            )
            batches.append(promotion)
            shared[Keys.N_PROMOTED_TASKS] = len(already_promoted)
            sync_probe_outcome_metrics(shared)

    pool_size = _materialize_learning_pool(shared)
    append_event(
        shared,
        "Generator Counterexample Pool",
        "Complete",
        (
            "Batch: learning_pool\n"
            f"Outcome: Promoted {len(promoted_names)} explicit failing task(s); "
            f"the unique learning pool contains {pool_size} task(s).\n"
            "Next: Propose a module program against the cumulative pool."
        ),
    )
    return len(matched)
