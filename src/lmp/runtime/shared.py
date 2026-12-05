"""Shared-store schema + helpers for the flow.

The store is a plain dict (PocketFlow's cross-node ``shared``). All loop state
lives here because PocketFlow shallow-copies node instances per step, so nodes
must stay stateless. Python owns ``run.log`` and root side-specific agent logs.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lmp.enums import BatchStatus, RunCategory
from lmp.keys import Keys


from .config import RunConfig
from .paths import Paths, make_paths
from .reporting import render_summary
from .run_result import category_for_done_reason
from .timing import Timings, init_timing, snapshot_timing, transition_phase
from .types import AgentRecord, BatchRec, JsonObject

_TRANSCRIPT_FILENAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _transcript_filename(seq: int, phase: object) -> str:
    slug = _TRANSCRIPT_FILENAME_RE.sub("_", str(phase)).strip("_") or "agent"
    return f"{seq:03d}_{slug}.md"


def _ensure_empty_once(path: Path) -> None:
    try:
        with path.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        if path.read_text(encoding="utf-8") != "":
            raise


def _write_json_once(path: Path, data: JsonObject | dict[str, object]) -> None:
    payload = json.dumps(data, indent=2, default=str) + "\n"
    with path.open("x", encoding="utf-8") as fh:
        fh.write(payload)


def init_shared(config: RunConfig) -> dict[str, Any]:
    paths = make_paths(
        config.domain_name,
        run_root=Path(config.run_root) if config.run_root else None,
        run_id=config.run_id,
    ).reserve_output_dir()
    config.run_id = paths.run_id
    paths.ensure_dirs()
    started_at = time.monotonic()
    shared: dict[str, Any] = {
        "config": config,
        "domain_name": config.domain_name,
        "paths": paths,
        # liveness / watchdog
        "current_phase": "init",
        "node_steps": 0,
        "deadline": None if config.run_watchdog_s <= 0 else time.monotonic() + config.run_watchdog_s,
        "started_at": started_at,
        Keys.TIMING_STATE: init_timing(started_at),
        "repeat_failures": 0,
        "last_failure_sig": None,
        # `train_batches` records immutable promoted-failure batches (provenance).
        # `current_batch` is either a temporary probe or the materialized learning pool.
        "train_batches": [],            # list[BatchRec]
        "current_batch": None,          # the probe or learning pool validation runs on
        "adversary_replay_pool": None,
        "latest_adversary_probe_batch": None,
        "adversary_generated_task_identities": set(),
        "adversary_solvable_task_identities": set(),
        "adversary_promoted_task_identities": set(),
        "adversary_learning_task_identities": set(),
        "adversary_skipped_after_cap_identities": set(),
        "adversary_skipped_after_unverifiable_cap_identities": set(),
        "adversary_task_outcomes": {0: {}},
        "adversary_replayed_module_program_indices": set(),
        "committed_module_program_index": 0,
        "winner_module_program_index": 0,
        "adversary_replay_active": False,
        "generator_signature": None,
        Keys.GENERATOR_ACCEPTS_SEED: False,
        # module program loop
        "module_program_index": 0,
        "current_module_program_text": None,
        "current_module_program_path": None,    # None => use initialized empty_module_program_path
        "empty_module_program_path": None,
        # ---- the two INDEPENDENT agents (generator + adversary) ----
        # Each scratch holds: session_id (resumed across the whole run), ws (stable
        # workspace dir), seeded, preamble, loop counters, last counterexample traces,
        # committed artifact. Populated by initialize.
        "generator": {},
        "adversary": {},
        # Adversarial-loop state
        "gan_round": 0,                 # generator<->adversary round-trips taken
        "adversary_round": 0,       # conclusive successful probes in the CURRENT visit
        "adversary_inconclusive_streak": 0,  # consecutive unresolved probe rounds
        "adversary_task_seed_cursor": config.adversary_task_seed_start,
        "last_counterexample": None,    # a counterexample task the adversary handed back
        "committed_policy_path": None,  # the policy the generator last committed for the adversary to test
        "committed_policy_text": None,
        # patched = policy changed since the last commit boundary (kept for finalize bookkeeping).
        "patched": False,
        # results
        "prove_result": None,
        "execute_result": None,
        # frontier
        "proved_frontier": {"sizes": [], "denominator": 0, "proved": 0, "resource": 0},
        "executed_frontier": {"sizes": [], "denominator": 0, "validated": 0, "resource": 0},
        "winner_module_program_path": None,
        "boundary_reason": None,
        # output directory cursors
        "generator_cycle": 0,
        "adversary_cycle": 0,
        "generator_refinement": 0,
        "adversary_refinement": 0,
        "current_node_output_dir": None,
        # guards
        "generator_iters": 0,       # whole-run logical generator proposals
        "adversary_iters": 0,       # whole-run logical benchmark proposals
        Keys.N_PROPOSED_CONFIGS: 0,
        Keys.N_SEEDS_ATTEMPTED: 0,
        Keys.N_INVALID_PROBES: 0,
        Keys.N_SOLVABILITY_REJECTED_PROBES: 0,
        Keys.N_SOLVABLE_PROBES: 0,
        Keys.N_EXECUTED_PROBES: 0,
        Keys.N_EXECUTION_COUNTEREXAMPLES: 0,
        Keys.N_PROOF_COUNTEREXAMPLES: 0,
        Keys.N_PROMOTED_TASKS: 0,
        Keys.N_PASSING_UNPROMOTED_PROBES: 0,
        Keys.N_RESOURCE_LIMITED_PROBES: 0,
        Keys.N_SKIPPED_AFTER_CAP_PROBES: 0,
        Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES: 0,
        Keys.N_UNIQUE_LEARNING_POOL_TASKS: 0,
        "redesign_escalations": 0,
        "done_reason": None,
        # provenance kept in memory; prompt/response files are node-local artifacts.
        "agent_records": [],
    }
    # Single live, timestamped run.log (the console stream + the append_log narrative).
    from .console import console, set_console_logfile

    set_console_logfile(paths.run_log)
    for log_path in (paths.agent_side_log("generator"), paths.agent_side_log("adversary")):
        try:
            log_path.touch(exist_ok=True)
        except OSError:
            pass
    run_budget = "unlimited" if config.run_watchdog_s <= 0 else f"{config.run_watchdog_s}s"
    console(f"run start: domain={config.domain_name} backend={config.backend} "
            f"model={config.resolved_model()} run_watchdog_s={run_budget}")
    append_log(shared, "RunConfig", json.dumps(asdict(config), indent=2, default=str))
    console(
        "ablation: "
        f"solution_witness={'enabled' if config.solution_witness else 'disabled'} "
        f"witness_trace={'enabled' if config.witness_trace else 'disabled'} "
        f"plan_trace={'enabled' if config.plan_trace else 'disabled'} "
        f"successors={'enabled' if config.successors else 'disabled'} "
        f"termination_witness={'enabled' if config.termination_witness else 'disabled'}"
    )
    return shared


def append_log(shared: object, section: str, body: str) -> None:
    """Record a narrative event into the single live ``run.log`` (timestamped header
    + indented body), interleaved with the phase/tool/agent timeline."""
    import textwrap

    from .console import console
    body = (body or "").rstrip()
    console(section if not body else f"{section}\n{textwrap.indent(body, '      ')}")


def _event_label(value: object) -> str:
    return " ".join(str(value).replace(":", " ").replace("_", " ").split()).title()


def append_event(shared: object, phase: str, outcome: str, body: str) -> None:
    append_log(shared, f"{_event_label(phase)}: {_event_label(outcome)}", body)


def _numbered_file_pair(directory: Path, stem: str) -> tuple[Path, Path]:
    slug = _TRANSCRIPT_FILENAME_RE.sub("_", stem).strip("_") or "agent"
    for index in range(1, 10000):
        suffix = "" if index == 1 else f"_{index:03d}"
        prompt = directory / f"{slug}{suffix}.prompt.md"
        response = directory / f"{slug}{suffix}.response.txt"
        if not prompt.exists() and not response.exists():
            return prompt, response
    raise RuntimeError(f"could not allocate prompt/response files under {directory}")


def write_transcript(shared: dict[str, Any], entry: AgentRecord) -> None:
    entry = {Keys.TS.value: time.time(), **entry}
    shared["agent_records"].append(entry)
    _append_agent_log(shared, entry)

    phase = str(entry.get(Keys.PHASE.value, "agent"))
    stem = phase.split(":", 1)[-1] or "agent"
    stem = _TRANSCRIPT_FILENAME_RE.sub("_", stem).strip("_") or "agent"
    node_dir = current_node_output_dir(shared)
    node_dir.mkdir(parents=True, exist_ok=True)
    prompt_path, response_path = _numbered_file_pair(node_dir, stem)
    metadata = (
        f"backend: {entry.get(Keys.BACKEND.value)}\n"
        f"model: {entry.get(Keys.MODEL.value)}\n"
        f"returncode: {entry.get(Keys.RETURN_CODE.value)}\n"
        f"duration_s: {entry.get(Keys.DURATION_S.value)}\n"
        f"workspace: {entry.get(Keys.WORKSPACE.value)}\n"
    )
    prompt_text = f"# {phase} prompt\n\n```text\n{metadata}```\n\n{entry.get(Keys.PROMPT.value, '')}\n"
    prompt_path.write_text(prompt_text, encoding="utf-8")
    response_path.write_text(str(entry.get(Keys.ANSWER.value, "")), encoding="utf-8")


def _append_agent_log(shared: dict[str, Any], entry: AgentRecord) -> None:
    phase = str(entry.get(Keys.PHASE.value, "agent"))
    side, _, _ = phase.partition(":")
    if side not in ("generator", "adversary"):
        return
    paths: Paths = shared["paths"]
    node = phase.split(":", 1)[1] if ":" in phase else phase
    cycle = shared.get(f"{side}_cycle")
    refinement = shared.get(f"{side}_refinement")
    location = []
    if cycle:
        location.append(f"cycle_{int(cycle):03d}")
    if refinement:
        location.append(f"refinement_{int(refinement):03d}")
    location.append(str(node))
    lines = [
        "",
        "=" * 88,
        f"# {phase}",
        f"location: {'/'.join(location)}",
        "=" * 88,
        f"timestamp: {entry.get(Keys.TS.value)}",
        f"kind: {entry.get(RunirKeys.KIND.value)}",
        f"backend: {entry.get(Keys.BACKEND.value)}",
        f"model: {entry.get(Keys.MODEL.value)}",
        f"returncode: {entry.get(Keys.RETURN_CODE.value)}",
        f"duration_s: {entry.get(Keys.DURATION_S.value)}",
        f"workspace: {entry.get(Keys.WORKSPACE.value)}",
        "",
        "## Prompt",
        str(entry.get(Keys.PROMPT.value, "")),
        "",
        "## Answer",
        str(entry.get(Keys.ANSWER.value, "")),
        "",
        "## Raw Backend Output",
        str(entry.get(Keys.RAW.value, "")),
        "",
        "## Backend Stderr",
        str(entry.get(Keys.STDERR.value, "")),
        "",
        "---",
        "",
    ]
    with paths.agent_side_log(side).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def _ensure_cycle(shared: dict[str, Any], side: str) -> Path:
    paths: Paths = shared["paths"]
    key = f"{side}_cycle"
    if not shared.get(key):
        shared[key] = 1
    cycle = paths.cycle_dir(side, int(shared[key]))
    cycle.mkdir(parents=True, exist_ok=True)
    return cycle


def _ensure_refinement(shared: dict[str, Any], side: str) -> Path:
    cycle = _ensure_cycle(shared, side)
    key = f"{side}_refinement"
    if not shared.get(key):
        shared[key] = 1
    ref = cycle / f"refinement_{int(shared[key]):03d}"
    ref.mkdir(parents=True, exist_ok=True)
    return ref


def _phase_output_dir(shared: dict[str, Any], phase: str) -> Path:
    paths: Paths = shared["paths"]
    if phase in ("init", "initialize"):
        return paths.initialize_dir
    if phase == "finalize":
        return paths.finalize_dir
    if ":" not in phase:
        return paths.output_dir / phase
    side, node = phase.split(":", 1)
    if side not in ("generator", "adversary"):
        return paths.output_dir / side / node
    if node == "enter":
        shared[f"{side}_cycle"] = int(shared.get(f"{side}_cycle", 0)) + 1
        shared[f"{side}_refinement"] = 0
        return paths.cycle_dir(side, int(shared[f"{side}_cycle"])) / "enter"

    previous_phase = str(shared.get("previous_phase") or "")
    previous_side, _, previous_node = previous_phase.partition(":")
    starts_generator_refinement = side == "generator" and node == "propose"
    starts_adversary_retry_refinement = (
        side == "adversary"
        and node == "benchmark_propose"
        and not (previous_side == "adversary" and previous_node == "reformat")
    )
    if node == "benchmark_refinement" or starts_generator_refinement or starts_adversary_retry_refinement:
        _ensure_cycle(shared, side)
        shared[f"{side}_refinement"] = int(shared.get(f"{side}_refinement", 0)) + 1
        return _ensure_refinement(shared, side) / node
    if node == "exit":
        return _ensure_cycle(shared, side) / "exit"
    return _ensure_refinement(shared, side) / node


def sync_workspace_markers(shared: dict[str, Any], side: str) -> None:
    ws = shared.get(side, {}).get("ws")
    if not ws:
        return
    phase = str(shared.get("current_phase") or "")
    node = phase.split(":", 1)[1] if ":" in phase else phase
    cycle = shared.get(f"{side}_cycle")
    refinement = shared.get(f"{side}_refinement")
    root = Path(ws)
    root.mkdir(parents=True, exist_ok=True)
    (root / ".current_cycle").write_text(f"cycle_{int(cycle):03d}\n" if cycle else "", encoding="utf-8")
    (root / ".current_refinement").write_text(f"refinement_{int(refinement):03d}\n" if refinement else "", encoding="utf-8")
    (root / ".current_node").write_text(f"{node}\n", encoding="utf-8")


def current_node_output_dir(shared: dict[str, Any]) -> Path:
    current = shared.get("current_node_output_dir")
    if current:
        return Path(current)
    return _phase_output_dir(shared, str(shared.get("current_phase") or "initialize"))


def node_output_dir(shared: dict[str, Any], *parts: str) -> Path:
    path = current_node_output_dir(shared)
    for part in parts:
        path = path / part
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_problem_pool(shared: dict[str, Any], rec: BatchRec | None, dest: Path) -> None:
    paths: Paths = shared["paths"]
    dest.mkdir(parents=True, exist_ok=True)
    domain = Path((rec or {}).get(Keys.DOMAIN_PDDL.value, str(paths.domain_pddl)))
    if domain.exists():
        (dest / "domain.pddl").write_text(domain.read_text(encoding="utf-8"), encoding="utf-8")

    problems = dest / "problems"
    solvable = dest / "solvable"
    problems.mkdir(exist_ok=True)
    solvable.mkdir(exist_ok=True)

    rec_dir = rec.get(Keys.DIR.value) if rec else None
    if rec_dir:
        source = Path(rec_dir)
        if source.exists():
            for path in sorted(source.glob("*.pddl")):
                copy_problem_preserving_conflicts(path, problems, path.name)
        source_solvable = solvable_problem_dir_for_copy(rec) if rec is not None else None
        if source_solvable is not None:
            for path in sorted(source_solvable.glob("*.pddl")):
                copy_problem_preserving_conflicts(path, solvable, path.name)

    _write_json_once(dest / "batches.json", {
        Keys.CURRENT_BATCH: rec,
        Keys.BATCHES: shared.get("train_batches", []),
    })


def solvable_problem_dir_for_copy(rec: BatchRec) -> Path | None:
    rec_dir = rec.get(Keys.DIR.value)
    if not rec_dir:
        return None
    batch_dir = Path(rec_dir)
    if not batch_dir.exists():
        return None
    if not rec.get(Keys.UNSOLVABLE.value):
        return batch_dir
    filtered = batch_dir.parent / f"{batch_dir.name}__solvable"
    return filtered if filtered.exists() else batch_dir


def _write_once(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = text if text.endswith("\n") else text + "\n"
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(content)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != content:
            raise
    return path


def copy_problem_preserving_conflicts(src: Path, dst_dir: Path, name: str | None = None) -> Path | None:
    """Copy a PDDL task without overwriting a different task with the same name."""
    if not src.exists():
        return None
    content = src.read_text(encoding="utf-8")
    base = Path(name or src.name)
    for index in range(1, 10000):
        suffix = "" if index == 1 else f"__{index:03d}"
        candidate = dst_dir / f"{base.stem}{suffix}{base.suffix}"
        try:
            with candidate.open("x", encoding="utf-8") as fh:
                fh.write(content)
            return candidate
        except FileExistsError:
            if candidate.read_text(encoding="utf-8") == content:
                return candidate
            continue
    raise RuntimeError(f"could not copy {src} without clobbering under {dst_dir}")


def write_module_program(shared: dict[str, Any], index: int, text: str) -> Path:
    """Persist a candidate in the active generator proposal node."""
    return _write_once(node_output_dir(shared) / "module_program.end.txt", text)


def write_final_module_program(shared: dict[str, Any], text: str) -> Path:
    """Promote the final module program; never overwrite a different existing file."""
    paths: Paths = shared["paths"]
    return _write_once(paths.final_module_program, text)



def fresh_batch_name(batches: list[BatchRec], prefix: str) -> str:
    occupied = {str(batch.get(TyrKeys.NAME.value)) for batch in batches}
    for index in range(1, 10000):
        name = f"{prefix}_{index:03d}"
        if name not in occupied:
            return name
    raise RuntimeError(f"could not allocate batch name for prefix {prefix!r}")


def new_batch_rec(name: str, problem_dir: Path, configs: list[JsonObject]) -> BatchRec:
    return {
        TyrKeys.NAME.value: name,
        Keys.DIR.value: str(problem_dir),
        Keys.CONFIGS.value: configs,
        Keys.SOLVABLE.value: [],
        Keys.UNSOLVABLE.value: [],
        Keys.STATUS.value: BatchStatus.PENDING,
        Keys.REASON.value: None,
    }


class WatchdogStop(RuntimeError):
    """Raised when the per-run wall-clock or node-step budget is exceeded."""


def enter_phase(shared: dict[str, Any], phase: str) -> None:
    """Record the current phase and enforce the step/time watchdog.

    Called at the start of every node ``prep``. Raises ``WatchdogStop`` if a
    budget is exceeded so the run ends cleanly instead of spinning/hanging.
    """
    transition_phase(shared)
    shared["previous_phase"] = shared.get("current_phase")
    shared["current_phase"] = phase
    shared["node_steps"] += 1
    out_dir = _phase_output_dir(shared, phase)
    out_dir.mkdir(parents=True, exist_ok=True)
    shared["current_node_output_dir"] = str(out_dir)
    if ":" in phase:
        sync_workspace_markers(shared, phase.split(":", 1)[0])
    config: RunConfig = shared["config"]
    from .console import console

    console(f"--> phase '{phase}' (step {shared['node_steps']}, module_program_index={shared.get('module_program_index')})")
    if shared["node_steps"] > config.run_max_node_steps:
        raise WatchdogStop(f"run_max_node_steps={config.run_max_node_steps} exceeded at phase {phase}")
    if shared["deadline"] is not None and time.monotonic() > shared["deadline"]:
        raise WatchdogStop(f"run_watchdog_s={config.run_watchdog_s} exceeded at phase {phase}")


def agent_timeout(shared: dict[str, Any]) -> float:
    """Effective timeout for an agent call: never longer than the remaining run
    budget, so a single slow/hung LLM call cannot overrun the watchdog deadline.
    """
    config: RunConfig = shared["config"]
    if shared["deadline"] is None:  # no wall-clock limit
        return config.agent_timeout_s
    remaining = shared["deadline"] - time.monotonic()
    if remaining <= 0:
        raise WatchdogStop(f"run_watchdog_s={config.run_watchdog_s} exceeded before agent call")
    return min(config.agent_timeout_s, remaining)


def note_failure_signature(shared: dict[str, Any], signature: str) -> bool:
    """Track repeated identical failures; return True if the no-progress bound is hit."""
    if signature == shared.get("last_failure_sig"):
        shared["repeat_failures"] += 1
    else:
        shared["last_failure_sig"] = signature
        shared["repeat_failures"] = 1
    return shared["repeat_failures"] >= shared["config"].generator_max_repeat_failures


def collect_metrics(shared: dict[str, Any]) -> JsonObject:
    config: RunConfig = shared["config"]
    timings_value = shared.get(Keys.TIMINGS)
    if isinstance(timings_value, dict):
        timings = cast("Timings", timings_value)
        n_agent_calls = int(timings[Keys.AGGREGATE].get(Keys.N_AGENT_CALLS, 0))
    else:
        n_agent_calls = len(shared.get("agent_records", []))
    winner = shared.get("winner_module_program_path")
    winner_filename = Path(str(winner)).name if winner else None
    return {
        Keys.DONE_REASON: shared.get("done_reason"),
        Keys.MODULE_PROGRAM_INDEX: shared.get(
            "winner_module_program_index", shared.get("module_program_index")
        ),
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.GENERATOR_ITERS: shared.get(Keys.GENERATOR_ITERS, 0),
        Keys.ADVERSARY_ITERS: shared.get(Keys.ADVERSARY_ITERS, 0),
        Keys.PATCHED: shared.get("patched"),
        Keys.NODE_STEPS: shared.get("node_steps"),
        Keys.BOUNDARY_REASON: shared.get("boundary_reason"),
        Keys.PROVED_FRONTIER: shared.get("proved_frontier"),
        Keys.EXECUTED_FRONTIER: shared.get("executed_frontier"),
        Keys.N_TRAIN_BATCHES: len(shared.get("train_batches", [])),
        Keys.N_PROPOSED_CONFIGS: shared.get(Keys.N_PROPOSED_CONFIGS, 0),
        Keys.N_SEEDS_ATTEMPTED: shared.get(Keys.N_SEEDS_ATTEMPTED, 0),
        Keys.N_INVALID_PROBES: shared.get(Keys.N_INVALID_PROBES, 0),
        Keys.N_SOLVABILITY_REJECTED_PROBES: shared.get(
            Keys.N_SOLVABILITY_REJECTED_PROBES, 0
        ),
        Keys.N_SOLVABLE_PROBES: shared.get(Keys.N_SOLVABLE_PROBES, 0),
        Keys.N_EXECUTED_PROBES: shared.get(Keys.N_EXECUTED_PROBES, 0),
        Keys.N_EXECUTION_COUNTEREXAMPLES: shared.get(
            Keys.N_EXECUTION_COUNTEREXAMPLES, 0
        ),
        Keys.N_PROOF_COUNTEREXAMPLES: shared.get(
            Keys.N_PROOF_COUNTEREXAMPLES, 0
        ),
        Keys.N_PROMOTED_TASKS: shared.get(Keys.N_PROMOTED_TASKS, 0),
        Keys.N_PASSING_UNPROMOTED_PROBES: shared.get(
            Keys.N_PASSING_UNPROMOTED_PROBES, 0
        ),
        Keys.N_RESOURCE_LIMITED_PROBES: shared.get(
            Keys.N_RESOURCE_LIMITED_PROBES, 0
        ),
        Keys.N_SKIPPED_AFTER_CAP_PROBES: shared.get(
            Keys.N_SKIPPED_AFTER_CAP_PROBES, 0
        ),
        Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES: shared.get(
            Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES, 0
        ),
        Keys.N_UNIQUE_LEARNING_POOL_TASKS: shared.get(
            Keys.N_UNIQUE_LEARNING_POOL_TASKS, 0
        ),
        Keys.N_AGENT_CALLS: n_agent_calls,
        Keys.WINNER_MODULE_PROGRAM: winner_filename,
        Keys.FINALIZE_OUTPUT_DIR: shared.get("finalize_output_dir"),
        Keys.FINAL_METRICS: shared.get("final_metrics"),
        Keys.ABLATION: {
            RunirKeys.SOLUTION_WITNESS: config.solution_witness,
            RunirKeys.WITNESS_TRACE: config.witness_trace,
            RunirKeys.PLAN_TRACE: config.plan_trace,
            RunirKeys.SUCCESSORS: config.successors,
            RunirKeys.TERMINATION_WITNESS: config.termination_witness,
        },
        Keys.TIMINGS: timings_value,
    }


def write_result(shared: dict[str, Any], failure: JsonObject | None) -> JsonObject:
    """Always-callable result dump (used in main()'s finally)."""
    paths: Paths = shared["paths"]
    timings = snapshot_timing(shared)
    shared[Keys.TIMINGS] = timings
    stage = str(shared.get("current_phase") or "runtime")
    result: JsonObject = {
        Keys.DOMAIN: shared.get("domain_name"),
        Keys.RUN_ID: paths.run_id,
        Keys.OUTPUT_DIR: str(paths.output_dir),
        Keys.PHASE_AT_END: stage,
        Keys.ELAPSED_S: timings[Keys.AGGREGATE][Keys.TOTAL_S],
        Keys.FAILURE: failure,
        Keys.METRICS: collect_metrics(shared),
    }
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    done_reason = shared.get("done_reason")
    clean_terminal = (
        failure is None and category_for_done_reason(done_reason) is RunCategory.CLEAN
    )
    result_path = paths.result_json if clean_terminal else paths.failure_result_json
    result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_once(result_path, result)
    if failure is not None:
        _write_once(
            result_path.parent / "error.md",
            f"# Failure\n\nphase: `{stage}`\n\ntype: `{failure.get(Keys.TYPE)}`\n\n{failure.get(Keys.MESSAGE, '')}",
        )
    elif not clean_terminal:
        _write_once(
            result_path.parent / "error.md",
            f"# Failure\n\nphase: `{stage}`\n\nreason: `{done_reason}`\n\n"
            f"{shared.get('benchmark_rejection') or shared.get('boundary_reason') or 'run did not complete cleanly'}",
        )
    else:
        summary = render_summary(shared, timings)
        _write_once(paths.finalize_dir / "summary.md", summary)
        append_event(shared, "Finalize", "Summary", summary)
    from .console import console

    if failure is not None:
        console(f"END: FAILURE {failure.get(Keys.TYPE)} @ {failure.get(Keys.PHASE)}: {failure.get(Keys.MESSAGE)}")
    elif not clean_terminal:
        console(f"END: FAILURE {shared.get('done_reason')}: {shared.get('boundary_reason') or 'run did not complete cleanly'}")
    else:
        console(f"END: done_reason={shared.get('done_reason')} "
                f"(elapsed {result[Keys.ELAPSED_S]}s, steps {shared.get('node_steps')})")
    return result
