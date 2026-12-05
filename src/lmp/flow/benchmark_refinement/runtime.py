"""Runtime behavior for adversary benchmark proposal and creation."""

from __future__ import annotations

import json
from pathlib import Path
from pyrunir_mcp.json_types import JsonObject as RunirJsonObject
from typing import Any, cast
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lmp.enums import BatchStatus, BenchmarkVerdictStatus, DoneReason
from lmp.keys import Keys


from lmp.flow.benchmark_refinement.types import BenchmarkCreateRoute, BenchmarkProposeRoute
from lmp.flow.contracts import AdversaryNodeShared
from lmp.runtime.common import solvable_problem_dir
from lmp.runtime.planning_api import find_satisficing_plan_result, generate_benchmark_tasks
from lmp.runtime.runir_api import task_identity
from lmp.runtime.harness.prompts import extract_json
from lmp.runtime.types import BatchRec, BenchmarkProposal, JsonObject, JsonValue
from lmp.runtime.phase_agent import run_phase_agent
from lmp.runtime.shared import (
    _write_json_once,
    append_event,
    copy_problem_preserving_conflicts,
    copy_problem_pool,
    new_batch_rec,
    node_output_dir,
)

def _node_output_dir(shared: AdversaryNodeShared) -> Path:
    return node_output_dir(shared)



def _artifact_summary(result: JsonObject | None) -> JsonObject:
    if not isinstance(result, dict):
        return {}
    artifacts_value = result.get(RunirKeys.ARTIFACTS.value)
    artifacts = artifacts_value if isinstance(artifacts_value, dict) else {}
    primary_value = result.get(RunirKeys.PRIMARY.value)
    primary = primary_value if isinstance(primary_value, dict) else {}
    summary: JsonObject = {
        RunirKeys.OUTPUT_DIR.value: result.get(RunirKeys.OUTPUT_DIR.value) or artifacts.get(RunirKeys.OUTPUT_DIR.value),
        Keys.SUMMARY_JSON.value: artifacts.get(Keys.SUMMARY_JSON.value),
        Keys.SUMMARY_MD.value: artifacts.get(Keys.SUMMARY_MD.value),
        Keys.PROMPT_SUMMARY.value: result.get(Keys.PROMPT_SUMMARY.value),
    }
    for key in (RunirKeys.SIGNATURE.value, RunirKeys.COUNTS.value, Keys.INVALID.value):
        if key in primary:
            summary[key] = primary[key]
    return summary


def _copy_text_once(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    with dst.open("x", encoding="utf-8") as fh:
        fh.write(text)



def _add_stat(shared: AdversaryNodeShared, key: Keys, amount: int) -> None:
    shared[key] = int(shared.get(key, 0)) + amount


def _probe_pool(shared: AdversaryNodeShared, domain_pddl: Path) -> BatchRec:
    existing = shared.get("adversary_replay_pool")
    if existing is not None:
        return existing
    problem_dir = shared["paths"].side_dir("adversary") / "probe_pool" / "problems"
    problem_dir.mkdir(parents=True, exist_ok=True)
    pool = new_batch_rec("adversary_probe_pool", problem_dir, [])
    pool[Keys.BASE_CONFIGS.value] = []
    pool[Keys.TASK_CONFIGS.value] = {}
    pool[Keys.TASK_BASE_CONFIG_INDICES.value] = {}
    pool[Keys.TASK_IDENTITIES.value] = {}
    pool[Keys.SOURCE_BATCHES.value] = []
    pool[Keys.STATUS.value] = BatchStatus.SOLVABLE
    pool[Keys.ROLE.value] = "adversary_probe_pool"
    pool[Keys.DOMAIN_PDDL.value] = str(domain_pddl)
    shared["adversary_replay_pool"] = pool
    return pool


def _merge_probe_batch(
    shared: AdversaryNodeShared, rec: BatchRec, domain_pddl: Path
) -> None:
    pool = _probe_pool(shared, domain_pddl)
    source_dir = solvable_problem_dir(rec)
    pool_dir = Path(pool[Keys.DIR.value])
    pool_names = pool[Keys.SOLVABLE.value]
    pool_configs = pool[Keys.CONFIGS.value]
    pool_base_configs = pool[Keys.BASE_CONFIGS.value]
    pool_task_configs = pool[Keys.TASK_CONFIGS.value]
    pool_base_indices = pool[Keys.TASK_BASE_CONFIG_INDICES.value]
    pool_identities = pool[Keys.TASK_IDENTITIES.value]
    task_configs = rec[Keys.TASK_CONFIGS.value]
    task_base_indices = rec[Keys.TASK_BASE_CONFIG_INDICES.value]
    task_identities = rec[Keys.TASK_IDENTITIES.value]
    base_offset = len(pool_base_configs)
    copied_any = False
    for name in rec[Keys.SOLVABLE.value]:
        identity = task_identities[name]
        if identity in pool_identities.values():
            continue
        copied = copy_problem_preserving_conflicts(source_dir / name, pool_dir, name)
        if copied is None:
            continue
        copied_any = True
        pool_names.append(copied.name)
        config = task_configs.get(name, {})
        pool_configs.append(config)
        pool_task_configs[copied.name] = config
        pool_base_indices[copied.name] = base_offset + task_base_indices.get(name, 0)
        pool_identities[copied.name] = identity
        shared["adversary_solvable_task_identities"].add(identity)
    if copied_any:
        pool_base_configs.extend(rec[Keys.BASE_CONFIGS.value])
        pool[Keys.SOURCE_BATCHES.value].extend(rec[Keys.SOURCE_BATCHES.value])
    shared[Keys.N_SOLVABLE_PROBES] = len(
        shared["adversary_solvable_task_identities"]
    )


def _expand_probe_configs(
    shared: AdversaryNodeShared,
    base_configs: list[JsonObject],
) -> tuple[list[JsonObject], list[int], list[JsonObject]]:
    config = shared["config"]
    accepts_seed = bool(shared.get(Keys.GENERATOR_ACCEPTS_SEED, False))
    cursor = int(
        shared.get(
            "adversary_task_seed_cursor",
            config.adversary_task_seed_start,
        )
    )
    expanded: list[JsonObject] = []
    base_indices: list[int] = []
    seed_windows: list[JsonObject] = []
    for base_index, base_config in enumerate(base_configs):
        seed_start = cursor
        seed_stop = seed_start + config.adversary_max_seed_attempts
        if accepts_seed:
            for seed in range(seed_start, seed_stop):
                expanded.append({**base_config, "seed": seed})
                base_indices.append(base_index)
            cursor = seed_stop
        else:
            expanded.append(dict(base_config))
            base_indices.append(base_index)
        seed_windows.append({
            RunirKeys.INDEX.value: base_index + 1,
            RunirKeys.CONFIG.value: base_config,
            Keys.SEED_START.value: seed_start if accepts_seed else None,
            Keys.SEED_STOP.value: seed_stop if accepts_seed else None,
        })
    if accepts_seed:
        shared["adversary_task_seed_cursor"] = cursor
        _add_stat(shared, Keys.N_SEEDS_ATTEMPTED, len(expanded))
    return expanded, base_indices, seed_windows


def stage_agentic_benchmark_batch(
    shared: AdversaryNodeShared,
    base_configs: list[JsonObject],
    *,
    intent: str = "",
) -> BatchRec:
    """Expand seedless hypotheses, archive every candidate, and stage solvable probes."""
    config = shared["config"]
    out_root = _node_output_dir(shared)
    attempt_dir = out_root / "attempts" / "attempt_001"
    generated_root = attempt_dir / "generated_batch"
    staged_dir = generated_root / "problems"
    generated_root.mkdir(parents=True, exist_ok=True)
    batch_name = f"probe_{shared.get('adversary_iters', 0):03d}"
    expanded_configs, base_indices, seed_windows = _expand_probe_configs(
        shared,
        base_configs,
    )
    rec = new_batch_rec(batch_name, staged_dir, expanded_configs)
    artifacts: JsonObject = {}
    rejected_tasks: list[JsonObject] = []
    task_configs: dict[str, JsonObject] = {}
    task_base_config_indices: dict[str, int] = {}
    task_identities: dict[str, str] = {}
    rec[Keys.ROLE.value] = "adversary_probe"
    rec[Keys.INTENT.value] = intent
    rec[Keys.STATUS.value] = BatchStatus.DISCARDED
    rec[Keys.REASON.value] = "no proposed solvable task"
    rec[Keys.REJECTED_TASKS.value] = rejected_tasks
    rec[Keys.BASE_CONFIGS.value] = base_configs
    rec[Keys.TASK_CONFIGS.value] = task_configs
    rec[Keys.TASK_BASE_CONFIG_INDICES.value] = task_base_config_indices
    rec[Keys.TASK_IDENTITIES.value] = task_identities
    rec[Keys.ZERO_SOLVABLE_CONFIGS.value] = 0
    rec[Keys.SOURCE_BATCHES.value] = seed_windows
    rec[RunirKeys.ARTIFACTS.value] = artifacts
    rec[Keys.GENERATOR_ACCEPTS_SEED.value] = bool(
        shared.get(Keys.GENERATOR_ACCEPTS_SEED, False)
    )
    shared["current_batch"] = rec

    if not base_configs:
        return rec

    _add_stat(shared, Keys.N_PROPOSED_CONFIGS, len(base_configs))
    solved_per_config = [0] * len(base_configs)
    try:
        sample = generate_benchmark_tasks(
            config,
            output_dir=attempt_dir / "sample",
            batch_name=batch_name,
            configs=expanded_configs,
        )
    except Exception as exc:
        rec[Keys.REASON.value] = "sample_generator tool failure"
        rec[Keys.TOOL_ERROR.value] = str(exc)
        append_event(
            shared,
            "Adversary Benchmark Create",
            "Tool Error",
            (
                "Outcome: Sample generation failed.\n"
                f"Details: {str(exc)[-1000:]}\n"
                "Next: Stop and report the integration error."
            ),
        )
        return rec

    sample_json = cast(RunirJsonObject, sample)
    artifacts[Keys.SAMPLE.value] = _artifact_summary(sample_json)
    primary_value = sample_json.get(RunirKeys.PRIMARY.value)
    primary = primary_value if isinstance(primary_value, dict) else {}
    invalid_value = primary.get(Keys.INVALID.value)
    invalid = invalid_value if isinstance(invalid_value, list) else []
    _add_stat(shared, Keys.N_INVALID_PROBES, len(invalid))
    for item in invalid:
        if isinstance(item, dict):
            rejected_tasks.append({
                RunirKeys.CONFIG.value: item.get(RunirKeys.CONFIG.value),
                Keys.REASON.value: item.get(Keys.REASON.value)
                or item.get(RunirKeys.ERROR_CATEGORY.value)
                or "invalid generator configuration",
            })

    domain_value = primary.get(RunirKeys.DOMAIN_PATH.value)
    problem_value = primary.get(Keys.PROBLEM_DIR.value)
    domain_pddl = (
        Path(domain_value)
        if isinstance(domain_value, str) and domain_value
        else None
    )
    problem_dir = (
        Path(problem_value)
        if isinstance(problem_value, str) and problem_value
        else None
    )
    if domain_pddl is not None and domain_pddl.exists():
        _copy_text_once(domain_pddl, generated_root / "domain.pddl")
        rec[Keys.DOMAIN_PDDL.value] = str(generated_root / "domain.pddl")

    generated: list[tuple[str, JsonObject, int]] = []
    items_value = sample_json.get(Keys.ITEMS.value)
    if isinstance(items_value, list):
        for item in items_value:
            if not isinstance(item, dict) or not item.get(TyrKeys.NAME.value):
                continue
            raw_index = item.get(RunirKeys.INDEX.value)
            if (
                not isinstance(raw_index, int)
                or not 1 <= raw_index <= len(expanded_configs)
            ):
                continue
            task_config = item.get(RunirKeys.CONFIG.value)
            generated.append((
                str(item[TyrKeys.NAME.value]),
                cast(JsonObject, dict(task_config))
                if isinstance(task_config, dict)
                else expanded_configs[raw_index - 1],
                base_indices[raw_index - 1],
            ))

    solvability_artifacts: list[JsonValue] = []
    artifacts[Keys.SOLVABILITY.value] = solvability_artifacts
    solvable_names = rec[Keys.SOLVABLE.value]
    if generated and problem_dir is not None and problem_dir.exists():
        solvability_root = attempt_dir / "solvability"
        staged_dir.mkdir(parents=True, exist_ok=True)
        solvable_dir = generated_root / "solvable"
        solvable_dir.mkdir(parents=True, exist_ok=True)
        for source_name, task_config, base_index in generated:
            source = problem_dir / source_name
            if not source.exists():
                continue
            try:
                identity = task_identity(
                    cast(dict[str, Any], shared),
                    shared["paths"].domain_pddl,
                    source,
                )
            except Exception as exc:
                rejected_tasks.append({
                    TyrKeys.TASK.value: source_name,
                    RunirKeys.CONFIG.value: task_config,
                    Keys.REASON.value: "invalid generated task",
                    Keys.DETAIL.value: str(exc),
                })
                _add_stat(shared, Keys.N_SOLVABILITY_REJECTED_PROBES, 1)
                continue
            if identity in shared["adversary_generated_task_identities"]:
                rejected_tasks.append({
                    TyrKeys.TASK.value: source_name,
                    RunirKeys.CONFIG.value: task_config,
                    Keys.REASON.value: "duplicate generated probe",
                })
                continue
            shared["adversary_generated_task_identities"].add(identity)
            try:
                solv = find_satisficing_plan_result(
                    domain_file=str(domain_pddl or shared["paths"].domain_pddl),
                    problem_file=str(source),
                    output_dir=solvability_root / source.stem,
                    max_num_states=config.solvability_max_num_states,
                    max_time_seconds=config.solvability_max_time_s,
                )
            except Exception as exc:
                rec[Keys.REASON.value] = "solvability tool failure"
                rec[Keys.TOOL_ERROR.value] = str(exc)
                append_event(
                    shared,
                    "Adversary Benchmark Create",
                    "Tool Error",
                    (
                        f"Input task: {source_name}.\n"
                        "Outcome: Solvability validation failed.\n"
                        f"Details: {str(exc)[-1000:]}\n"
                        "Next: Stop and report the integration error."
                    ),
                )
                return rec
            summary = _artifact_summary(solv)
            summary[Keys.PROBLEM.value] = source_name
            summary[RunirKeys.CONFIG.value] = task_config
            solvability_artifacts.append(summary)
            if solv.get(TyrKeys.SOLVED.value) is not True:
                rejected_tasks.append({
                    TyrKeys.TASK.value: source_name,
                    RunirKeys.CONFIG.value: task_config,
                    Keys.REASON.value: "not solved",
                })
                _add_stat(shared, Keys.N_SOLVABILITY_REJECTED_PROBES, 1)
                continue

            new_name = f"{batch_name}-{len(solvable_names) + 1:03d}.pddl"
            _copy_text_once(source, staged_dir / new_name)
            _copy_text_once(source, solvable_dir / new_name)
            solvable_names.append(new_name)
            task_configs[new_name] = task_config
            task_base_config_indices[new_name] = base_index
            task_identities[new_name] = identity
            solved_per_config[base_index] += 1

    zero_solvable_configs = sum(count == 0 for count in solved_per_config)
    rec[Keys.ZERO_SOLVABLE_CONFIGS.value] = zero_solvable_configs
    rec[Keys.STATUS.value] = BatchStatus.STAGED
    if solvable_names:
        rec[Keys.REASON.value] = (
            f"{zero_solvable_configs} configuration(s) produced no solvable probe"
            if zero_solvable_configs
            else None
        )
    else:
        rec[Keys.REASON.value] = (
            rejected_tasks[0].get(Keys.REASON.value)
            if rejected_tasks
            else "no generated task passed solvability"
        )

    _write_json_once(generated_root / "batches.json", {
        Keys.CURRENT_BATCH.value: rec,
        Keys.BATCHES.value: shared.get("train_batches", []),
    })
    shared["latest_adversary_probe_batch"] = rec
    if solvable_names:
        _merge_probe_batch(
            shared,
            rec,
            domain_pddl or shared["paths"].domain_pddl,
        )
    append_event(
        shared,
        "Adversary Benchmark Create",
        "Complete",
        (
            f"Batch: {batch_name}\n"
            f"Outcome: Staged {len(solvable_names)} solvable probe task(s) from "
            f"{len(base_configs)} seedless configuration(s); status "
            f"{rec.get(Keys.STATUS.value)}.\n"
            f"Details: {zero_solvable_configs} "
            "configuration(s) yielded no solvable probe.\n"
            "Next: Validate the staged probe batch."
        ),
    )
    return rec

def validate_benchmark_proposal(
    data: object, *, num_configs: int, allow_seed: bool = False
) -> BenchmarkProposal:
    if not isinstance(data, dict):
        raise ValueError("benchmark_propose must return a JSON object")
    proposal_data = cast(JsonObject, data)
    configs = proposal_data.get(Keys.CONFIGS.value)
    if not isinstance(configs, list) or len(configs) != num_configs:
        raise ValueError(
            f"benchmark_propose proposal must contain exactly {num_configs} config(s)"
        )
    clean_configs: list[JsonObject] = []
    for cfg in configs:
        if not isinstance(cfg, dict) or not cfg:
            continue
        clean: JsonObject = {}
        if not allow_seed and any(key.strip() == "seed" for key in cfg):
            raise ValueError(
                "benchmark_propose configs must not set orchestrator-owned seed"
            )
        for key, value in cfg.items():
            if not key.strip():
                continue
            if isinstance(value, (str, int, float, bool)) or value is None:
                clean[key] = value
        if clean:
            clean_configs.append(clean)
    if len(clean_configs) != num_configs:
        raise ValueError(
            f"benchmark_propose proposal must contain exactly {num_configs} valid config(s)"
        )
    try:
        verdict = BenchmarkVerdictStatus(
            str(proposal_data.get(Keys.VERDICT.value) or BenchmarkVerdictStatus.PROBE).upper()
        )
    except ValueError:
        verdict = BenchmarkVerdictStatus.PROBE
    return cast(BenchmarkProposal, {
        Keys.VERDICT.value: verdict,
        Keys.INTENT.value: str(
            proposal_data.get(Keys.INTENT.value)
            or proposal_data.get(Keys.NOTES.value)
            or ""
        ),
        Keys.CONFIGS.value: clean_configs,
        Keys.NOTES.value: str(proposal_data.get(Keys.NOTES.value) or ""),
    })


def exec_benchmark_propose(shared: AdversaryNodeShared) -> None:
    from lmp.flow import prompts

    run_phase_agent(shared, "adversary", "benchmark_propose", prompts.build_benchmark(shared))
    return None


def post_benchmark_propose(shared: AdversaryNodeShared) -> BenchmarkProposeRoute:
    d = shared["adversary"]
    out = _node_output_dir(shared)
    result = d.get("last_result")
    text = result.text if result is not None else ""
    raw = extract_json(text or "")
    proposal: BenchmarkProposal | None = None
    if raw is None:
        reason = "adversary benchmark agent did not return JSON"
        _write_json_once(out / "benchmark_proposal_error.json", {RunirKeys.ERROR.value: reason})
    else:
        try:
            proposal = validate_benchmark_proposal(
                json.loads(raw), num_configs=shared["config"].adversary_num_configs
            )
        except (json.JSONDecodeError, ValueError) as exc:
            reason = str(exc)
            _write_json_once(out / "benchmark_proposal_error.json", {RunirKeys.ERROR.value: reason, Keys.RAW_JSON.value: raw})
        else:
            proposal_path = out / "benchmark_proposal.json"
            _write_json_once(proposal_path, proposal)
            shared["pending_benchmark_proposal"] = proposal
            shared["pending_benchmark_proposal_file"] = str(proposal_path)
            d["signal"] = proposal.get(Keys.VERDICT.value, BenchmarkVerdictStatus.PROBE)
            _write_json_once(out / "meta.json", {
                Keys.VERDICT.value: d["signal"],
                Keys.ADVERSARY_ROUND.value: shared.get("adversary_round"),
                Keys.PROPOSAL.value: proposal,
            })
            shared["last_benchmark_proposal"] = proposal
            return "ok"

    rec: BatchRec = {
        Keys.STATUS.value: BatchStatus.REJECTED,
        Keys.REASON.value: reason,
        Keys.SOLVABLE.value: [],
    }
    d["signal"] = BenchmarkVerdictStatus.PROBE
    _write_json_once(out / "meta.json", {
        Keys.VERDICT.value: d["signal"],
        Keys.ADVERSARY_ROUND.value: shared.get("adversary_round"),
        Keys.PROPOSAL.value: None,
        Keys.BATCH.value: rec,
    })
    _record_benchmark_history(shared, proposal=None, rec=rec, out=out)
    shared["last_benchmark_proposal"] = None
    return _route_benchmark_rejection(shared, rec)


def post_benchmark_create(shared: AdversaryNodeShared) -> BenchmarkCreateRoute:
    d = shared["adversary"]
    out = _node_output_dir(shared)
    proposal = shared.pop("pending_benchmark_proposal", None)
    proposal_file = shared.pop("pending_benchmark_proposal_file", None)
    if not isinstance(proposal, dict):
        attempt_dir = out / "attempts" / "attempt_001"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        _write_json_once(attempt_dir / "meta.json", {
            Keys.ATTEMPT.value: 1,
            Keys.ADVERSARY_ROUND.value: shared.get("adversary_round"),
            Keys.PROPOSAL_FILE.value: None,
        })
        rec: BatchRec = {
            Keys.STATUS.value: BatchStatus.REJECTED,
            Keys.REASON.value: "benchmark_create missing pending proposal",
            Keys.SOLVABLE.value: [],
        }
        _write_json_once(attempt_dir / "outcome.json", rec)
        _record_benchmark_history(shared, proposal=None, rec=rec, out=out)
        return _route_benchmark_rejection(shared, rec)

    attempt_dir = out / "attempts" / "attempt_001"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    _write_json_once(attempt_dir / "meta.json", {
        Keys.ATTEMPT.value: 1,
        Keys.ADVERSARY_ROUND.value: shared.get("adversary_round"),
        Keys.PROPOSAL_FILE.value: proposal_file,
        Keys.INTENT.value: proposal.get(Keys.INTENT.value),
        Keys.CONFIGS.value: proposal.get(Keys.CONFIGS.value),
    })
    _write_json_once(attempt_dir / "benchmark_proposal.json", proposal)
    rec = stage_agentic_benchmark_batch(
        shared, proposal[Keys.CONFIGS.value], intent=proposal[Keys.INTENT.value]
    )
    d["signal"] = proposal.get(Keys.VERDICT.value, BenchmarkVerdictStatus.PROBE)
    _write_json_once(out / "meta.json", {
        Keys.VERDICT.value: d["signal"],
        Keys.ADVERSARY_ROUND.value: shared.get("adversary_round"),
        Keys.PROPOSAL.value: proposal,
        Keys.BATCH.value: rec,
    })
    _write_json_once(attempt_dir / "outcome.json", rec)
    _record_benchmark_history(shared, proposal=proposal, rec=rec, out=out, proposal_file=proposal_file)
    shared["last_benchmark_proposal"] = proposal

    if rec.get(Keys.TOOL_ERROR.value):
        shared["boundary_reason"] = str(rec[Keys.TOOL_ERROR.value])
        return "failed"

    copy_problem_pool(shared, rec, out / "probe_batch")
    num_tasks = len(rec.get(Keys.SOLVABLE.value, []))
    append_event(
        shared,
        "Adversary Benchmark",
        "Routing" if num_tasks else "Inconclusive",
        (
            f"Batch: {rec[TyrKeys.NAME.value]}\n"
            f"Outcome: Staged {num_tasks} temporary solvable probe task(s).\n"
            f"Details: Verdict: {d['signal']}; intent: "
            f"{proposal.get(Keys.INTENT.value) or '(none)'}.\n"
            + (
                "Next: Execute the module program on this probe batch."
                if num_tasks
                else "Next: Route the empty probe as unresolved and request a smaller hypothesis."
            )
        ),
    )
    return "ok"


def _record_benchmark_history(shared: AdversaryNodeShared, *, proposal: BenchmarkProposal | None,
                              rec: BatchRec, out: Path,
                              proposal_file: str | None = None) -> None:
    attempt = len(shared.setdefault("benchmark_proposal_history", [])) + 1
    proposal_configs: list[JsonValue] | None = (
        [config for config in proposal.get(Keys.CONFIGS.value, [])]
        if proposal else None
    )
    history_entry: JsonObject = {
        Keys.ATTEMPT.value: attempt,
        Keys.ADVERSARY_ROUND.value: shared.get("adversary_round"),
        Keys.STATUS.value: rec.get(Keys.STATUS.value),
        Keys.REASON.value: rec.get(Keys.REASON.value),
        Keys.INTENT.value: proposal.get(Keys.INTENT.value) if proposal else None,
        Keys.CONFIGS.value: proposal_configs,
        Keys.BASE_CONFIGS.value: list(rec.get(Keys.BASE_CONFIGS.value) or []),
        Keys.TASK_CONFIGS.value: dict(rec.get(Keys.TASK_CONFIGS.value) or {}),
        Keys.TASK_IDENTITIES.value: dict(rec.get(Keys.TASK_IDENTITIES.value) or {}),
        Keys.GENERATOR_ACCEPTS_SEED.value: rec.get(
            Keys.GENERATOR_ACCEPTS_SEED.value
        ),
        Keys.SOURCE_BATCHES.value: list(
            rec.get(Keys.SOURCE_BATCHES.value) or []
        ),
        Keys.ZERO_SOLVABLE_CONFIGS.value: rec.get(
            Keys.ZERO_SOLVABLE_CONFIGS.value, 0
        ),
        Keys.SOLVABLE.value: list(rec.get(Keys.SOLVABLE.value) or []),
        Keys.REJECTED_TASKS.value: list(rec.get(Keys.REJECTED_TASKS.value) or []),
        Keys.PROPOSAL_FILE.value: proposal_file or (str(out / "benchmark_proposal.json") if (out / "benchmark_proposal.json").exists() else None),
        Keys.BATCH_FILE.value: str(out / "attempts" / "attempt_001" / "outcome.json") if (out / "attempts" / "attempt_001" / "outcome.json").exists() else None,
        Keys.ERROR_FILE.value: str(out / "benchmark_proposal_error.json") if (out / "benchmark_proposal_error.json").exists() else None,
    }
    shared["benchmark_proposal_history"].append(history_entry)


def _route_benchmark_rejection(shared: AdversaryNodeShared, rec: BatchRec) -> BenchmarkCreateRoute:
    shared["benchmark_rejection"] = rec.get(Keys.REASON.value) or "proposal produced no solvable benchmark tasks"
    if shared["adversary_iters"] >= shared["config"].adversary_max_iters:
        shared["done_reason"] = shared.get("done_reason") or DoneReason.BENCHMARK_CAP
        append_event(
            shared, "Adversary Benchmark", "Stopped",
            (
                f"Limits: {shared['config'].adversary_max_iters} adversary iterations.\n"
                f"Outcome: {shared['benchmark_rejection']}.\n"
                "Next: Finalize without another benchmark proposal."
            ),
        )
        return "failed"
    append_event(
        shared, "Adversary Benchmark", "Retrying",
        (
            f"Attempt: {shared['adversary_iters']} of "
            f"{shared['config'].adversary_max_iters}.\n"
            f"Outcome: {shared['benchmark_rejection']}.\n"
            "Next: Ask the adversary for another proposal."
        ),
    )
    return "retry"
