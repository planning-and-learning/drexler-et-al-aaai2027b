"""Post-learning held-out task generation for later cluster evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, cast

from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lmp.enums import DoneReason, TestDataStatus
from lmp.flow.benchmark_refinement.runtime import validate_benchmark_proposal
from lmp.flow.contracts import BaseFlowShared
from lmp.keys import Keys
from lmp.model_profiles import CODEX_REASONING_EFFORTS
from lmp.runtime.harness.agent import run_read_only_agent
from lmp.runtime.harness.prompts import extract_json, render_template
from lmp.runtime.config import RunConfig
from lmp.runtime.paths import Paths, repo_root
from lmp.runtime.planning_api import generate_benchmark_tasks
from lmp.runtime.run_result import classify
from lmp.runtime.types import JsonObject

_COMMENT_RE = re.compile(r";[^\n]*")
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if value.endswith("\n") else value + "\n", encoding="utf-8")


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _config_fingerprint(config: JsonObject) -> str:
    return _fingerprint(json.dumps(config, sort_keys=True, separators=(",", ":")))


def _base_config(config: JsonObject) -> JsonObject:
    return {key: value for key, value in config.items() if key != "seed"}


def _base_config_fingerprint(config: JsonObject) -> str:
    return _config_fingerprint(_base_config(config))


def _normalized_pddl(path: Path) -> tuple[str, bool]:
    text = _COMMENT_RE.sub(" ", path.read_text(encoding="utf-8")).casefold()
    tokens = _TOKEN_RE.findall(text)
    is_problem = False
    for index in range(len(tokens) - 2):
        if tokens[index : index + 2] == ["(", "problem"]:
            tokens[index + 2] = "<problem-name>"
            is_problem = True
            break
    return " ".join(tokens), is_problem


def _pddl_fingerprint(path: Path) -> str:
    normalized, _ = _normalized_pddl(path)
    return _fingerprint(normalized)


def _as_json_object(value: object) -> JsonObject | None:
    return cast(JsonObject, value) if isinstance(value, dict) else None


def _configs(value: object) -> list[JsonObject]:
    if not isinstance(value, list):
        return []
    values = cast(list[object], value)
    return [
        config
        for item in values
        if (config := _as_json_object(item)) is not None
    ]


def _number(value: object) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def _training_index(
    shared: BaseFlowShared,
) -> tuple[JsonObject, set[str], set[str]]:
    paths = shared["paths"]
    indexed_configs: dict[str, JsonObject] = {}
    for record in shared.get("train_batches", []):
        for config in _configs(record.get(Keys.CONFIGS)):
            base = _base_config(config)
            indexed_configs.setdefault(_config_fingerprint(base), base)
    for record in shared.get("benchmark_proposal_history", []):
        for config in _configs(record.get(Keys.CONFIGS)):
            base = _base_config(config)
            indexed_configs.setdefault(_config_fingerprint(base), base)

    indexed_tasks: dict[str, str] = {}
    for problem in sorted(paths.output_dir.rglob("*.pddl")):
        relative = problem.relative_to(paths.output_dir)
        if (
            len(relative.parts) >= 2
            and relative.parts[0] == "finalize"
            and relative.parts[1].startswith("test_data")
        ):
            continue
        normalized, is_problem = _normalized_pddl(problem)
        if not is_problem:
            continue
        fingerprint = _fingerprint(normalized)
        indexed_tasks.setdefault(
            fingerprint,
            problem.relative_to(paths.output_dir).as_posix(),
        )

    index: JsonObject = {
        Keys.CONFIGS: [
            {
                RunirKeys.CONFIG: config,
                Keys.CONFIG_FINGERPRINT: fingerprint,
            }
            for fingerprint, config in indexed_configs.items()
        ],
        Keys.TASKS: [
            {
                Keys.PATH: path,
                Keys.PDDL_FINGERPRINT: fingerprint,
            }
            for fingerprint, path in indexed_tasks.items()
        ],
    }
    return index, set(indexed_configs), set(indexed_tasks)


def _unique_base_configs(configs: list[JsonObject]) -> list[JsonObject]:
    unique: dict[str, JsonObject] = {}
    for config in configs:
        base = _base_config(config)
        unique.setdefault(_config_fingerprint(base), base)
    return list(unique.values())


def _compact_proposal_history(shared: BaseFlowShared) -> list[JsonObject]:
    compact: list[JsonObject] = []
    for record in shared.get("benchmark_proposal_history", []):
        configs = _configs(record.get(Keys.BASE_CONFIGS)) or _configs(
            record.get(Keys.CONFIGS)
        )
        item = cast(
            JsonObject,
            {
                Keys.INTENT: record.get(Keys.INTENT),
                Keys.CONFIGS: _unique_base_configs(configs),
            },
        )
        for key in (Keys.STATUS, Keys.REASON, Keys.ZERO_SOLVABLE_CONFIGS):
            if record.get(key) is not None:
                item[key] = record[key]
        solvable = record.get(Keys.SOLVABLE)
        rejected = record.get(Keys.REJECTED_TASKS)
        if isinstance(solvable, list):
            item[Keys.SOLVABLE] = len(solvable)
        if isinstance(rejected, list):
            item[Keys.REJECTED_TASKS] = len(rejected)
        compact.append(item)
    return compact


def _compact_round(record: JsonObject | None) -> JsonObject:
    if record is None:
        return {}
    return cast(
        JsonObject,
        {
            Keys.PROPOSAL_ROUND: record.get(Keys.PROPOSAL_ROUND),
            Keys.CONFIGS: _unique_base_configs(_configs(record.get(Keys.CONFIGS))),
            Keys.STATUS: record.get(Keys.STATUS),
            Keys.REASON: record.get(Keys.REASON),
            Keys.ACCEPTED_COUNT: record.get(Keys.ACCEPTED_COUNT),
        },
    )


def _compact_accepted_tasks(tasks: list[JsonObject]) -> list[JsonObject]:
    grouped: dict[str, JsonObject] = {}
    for task in tasks:
        config = _as_json_object(task.get(RunirKeys.CONFIG))
        if config is None:
            continue
        base = _base_config(config)
        group = grouped.setdefault(
            _config_fingerprint(base),
            {RunirKeys.CONFIG: base, Keys.CONFIGS: []},
        )
        group_configs = group[Keys.CONFIGS]
        if isinstance(group_configs, list):
            group_configs.append(config)
    return list(grouped.values())


def _build_prompt(
    shared: BaseFlowShared,
    *,
    training_index: JsonObject,
    accepted_tasks: list[JsonObject],
    previous_test_rounds: list[JsonObject],
    proposal_round: int,
    rejection: str,
) -> str:
    paths = shared["paths"]
    winner = Path(str(shared["winner_module_program_path"]))
    persisted_source = shared.get("generator_source")
    if isinstance(persisted_source, str):
        generator_source = persisted_source
    else:
        try:
            generator_source = paths.generator_py.read_text(encoding="utf-8")
        except OSError:
            generator_source = "(unavailable)"
    return render_template(
        "test_data.md.j2",
        winner_path=winner.as_posix(),
        winner_text=winner.read_text(encoding="utf-8"),
        domain_path=paths.domain_pddl.as_posix(),
        domain_text=paths.domain_pddl.read_text(encoding="utf-8"),
        generator_path=str(shared.get("generator_source_path") or paths.generator_py),
        generator_signature=shared.get("generator_signature")
        or "make_problem(<generator config JSON>)",
        generator_source=generator_source,
        training_configs=json.dumps(
            [
                record[RunirKeys.CONFIG]
                for record in _configs(training_index.get(Keys.CONFIGS))
                if RunirKeys.CONFIG in record
            ],
            indent=2,
            sort_keys=True,
            default=str,
        ),
        proposal_history=json.dumps(
            _compact_proposal_history(shared),
            indent=2,
            sort_keys=True,
            default=str,
        ),
        accepted_tasks=json.dumps(
            _compact_accepted_tasks(accepted_tasks), indent=2, sort_keys=True
        ),
        rejection=rejection or "(none)",
        proposal_round=proposal_round,
        max_proposal_rounds=shared["config"].test_data_max_iters,
        target_count=shared["config"].test_data_target_tasks,
        accepted_count=len(accepted_tasks),
        remaining_count=shared["config"].test_data_target_tasks - len(accepted_tasks),
        batch_size=min(
            shared["config"].test_data_batch_size,
            shared["config"].test_data_target_tasks - len(accepted_tasks),
        ),
        **{
            Keys.LAST_TASK_OUTCOME.value: json.dumps(
                _compact_round(
                    previous_test_rounds[-1] if previous_test_rounds else None
                ),
                indent=2,
                sort_keys=True,
                default=str,
            )
        },
    )


def _summary(result: JsonObject) -> str:
    timings = _as_json_object(result.get(Keys.TIMINGS)) or {}
    rows = [
        ("Status", result.get(Keys.STATUS)),
        ("Target tasks", result.get(Keys.TARGET_COUNT)),
        ("Batch size", result.get(Keys.TEST_DATA_BATCH_SIZE)),
        ("Iteration limit", result.get(Keys.MAX_TEST_DATA_ITERS)),
        ("Accepted tasks", result.get(Keys.ACCEPTED_COUNT)),
        ("Proposal rounds", result.get(Keys.PROPOSAL_ROUND)),
        ("Agent calls", timings.get(Keys.N_AGENT_CALLS)),
        ("Agentic wall time", f"{_number(timings.get(Keys.AGENTIC_S)):.2f} s"),
        (
            "Non-agentic wall time",
            f"{_number(timings.get(Keys.NON_AGENTIC_S)):.2f} s",
        ),
        ("Total wall time", f"{_number(timings.get(Keys.TOTAL_S)):.2f} s"),
    ]
    reason = result.get(Keys.REASON)
    if reason is not None:
        rows.append(("Reason", str(reason).replace("|", "\\|")))
    error = result.get(RunirKeys.ERROR)
    if error is not None:
        rows.append(("Error", str(error).replace("|", "\\|")))
    table = "\n".join(
        ["| Metric | Value |", "| --- | --- |"]
        + [f"| {name} | {value} |" for name, value in rows]
    )
    return (
        "# Held-out Test Data\n\n"
        f"{table}\n\n"
        "The frozen module program was not executed, proved, or termination-checked "
        "on these tasks.\n"
    )


def generate_test_data(shared_value: dict[str, Any]) -> JsonObject:
    """Generate held-out tasks without changing sealed learning state or timings."""
    started_at = time.monotonic()
    shared = cast(BaseFlowShared, shared_value)
    agentic_s = 0.0
    agent_calls = 0
    accepted: list[JsonObject] = []
    history: list[JsonObject] = []
    proposal_round = 0
    error: str | None = None
    paths = shared["paths"]
    cfg = shared["config"]
    target_count = cfg.test_data_target_tasks
    output_dir = paths.test_data_dir

    try:
        training_index, seen_configs, seen_pddls = _training_index(shared)
        output_dir.mkdir(parents=True, exist_ok=False)
        problems_dir = output_dir / "problems"
        proposals_dir = output_dir / "proposals"
        problems_dir.mkdir()
        proposals_dir.mkdir()
        shutil.copyfile(paths.domain_pddl, output_dir / "domain.pddl")
        winner = Path(str(shared["winner_module_program_path"]))
        if not winner.is_file():
            raise FileNotFoundError("learning run has no selected module program")
        shutil.copyfile(winner, output_dir / "winner_module_program.txt")
        _write_json(output_dir / "training_index.json", training_index)

        proposed_config_fingerprints: set[str] = set()
        accepted_config_fingerprints: set[str] = set()
        rejection = ""

        for proposal_round in range(1, cfg.test_data_max_iters + 1):
            if len(accepted) >= target_count:
                break
            round_dir = proposals_dir / f"round_{proposal_round:03d}"
            round_dir.mkdir()
            prompt = _build_prompt(
                shared,
                training_index=training_index,
                accepted_tasks=accepted,
                previous_test_rounds=history,
                proposal_round=proposal_round,
                rejection=rejection,
            )
            _write_text(round_dir / "prompt.md", prompt)
            agent_started = time.monotonic()
            agent_calls += 1
            try:
                agent_result = run_read_only_agent(
                    prompt,
                    shared["config"],
                    timeout=shared["config"].agent_timeout_s,
                )
            except Exception as exc:  # noqa: BLE001 - held-out failure is isolated
                error = f"held-out adversary call failed: {exc}"
                _write_json(round_dir / "error.json", {RunirKeys.ERROR: error})
                break
            finally:
                agentic_s += max(0.0, time.monotonic() - agent_started)

            _write_text(round_dir / "response.txt", agent_result.text)
            _write_text(round_dir / "raw.txt", agent_result.raw)
            if agent_result.stderr:
                _write_text(round_dir / "stderr.txt", agent_result.stderr)

            raw = extract_json(agent_result.text)
            proposal_value: object = None
            try:
                proposal_value = json.loads(raw) if raw is not None else None
                proposal = validate_benchmark_proposal(
                    proposal_value,
                    num_configs=min(
                        cfg.test_data_batch_size,
                        target_count - len(accepted),
                    ),
                    allow_seed=True,
                )
            except (json.JSONDecodeError, ValueError) as exc:
                rejection = str(exc)
                proposal_object = _as_json_object(proposal_value)
                malformed_configs = (
                    _configs(proposal_object.get(Keys.CONFIGS))
                    if proposal_object is not None
                    else []
                )
                history.append(
                    cast(
                        JsonObject,
                        {
                            Keys.PROPOSAL_ROUND: proposal_round,
                            Keys.CONFIGS: malformed_configs,
                            Keys.STATUS: TestDataStatus.INCOMPLETE,
                            Keys.REASON: rejection,
                            Keys.ACCEPTED_COUNT: 0,
                            Keys.TASKS: [],
                        },
                    )
                )
                _write_json(
                    round_dir / "error.json",
                    {RunirKeys.ERROR: rejection},
                )
                continue
            _write_json(round_dir / "proposal.json", proposal)

            eligible: list[JsonObject] = []
            proposal_configs = proposal.get(Keys.CONFIGS, [])
            duplicate_configs = 0
            for config in proposal_configs:
                fingerprint = _config_fingerprint(config)
                if (
                    _base_config_fingerprint(config) in seen_configs
                    or fingerprint in proposed_config_fingerprints
                ):
                    duplicate_configs += 1
                    continue
                proposed_config_fingerprints.add(fingerprint)
                eligible.append(config)
            if not eligible:
                rejection = (
                    f"all {len(proposal_configs)} proposed configurations "
                    "duplicate training data or an earlier held-out proposal"
                )
                round_record = cast(
                    JsonObject,
                    {
                        Keys.PROPOSAL_ROUND: proposal_round,
                        Keys.CONFIGS: proposal_configs,
                        Keys.STATUS: TestDataStatus.INCOMPLETE,
                        Keys.REASON: rejection,
                        Keys.ACCEPTED_COUNT: 0,
                        Keys.TASKS: [],
                    },
                )
                history.append(round_record)
                _write_json(round_dir / "result.json", round_record)
                continue

            try:
                generated = generate_benchmark_tasks(
                    shared["config"],
                    output_dir=round_dir / "generation",
                    batch_name=f"test_round_{proposal_round:03d}",
                    configs=eligible,
                )
            except Exception as exc:  # noqa: BLE001 - held-out failure is isolated
                error = f"held-out task generation failed: {exc}"
                round_record = cast(
                    JsonObject,
                    {
                        Keys.PROPOSAL_ROUND: proposal_round,
                        Keys.CONFIGS: proposal_configs,
                        Keys.STATUS: TestDataStatus.ERROR,
                        Keys.REASON: error,
                        Keys.ACCEPTED_COUNT: 0,
                        Keys.TASKS: [],
                    },
                )
                history.append(round_record)
                _write_json(round_dir / "result.json", round_record)
                _write_json(round_dir / "error.json", {RunirKeys.ERROR: error})
                break
            _write_json(round_dir / "generation_result.json", generated)

            before = len(accepted)
            duplicate_pddls = 0
            items: object = generated.get(Keys.ITEMS)
            item_values = cast(list[object], items) if isinstance(items, list) else []
            for value in item_values:
                item = _as_json_object(value)
                if item is None:
                    continue
                config = _as_json_object(item.get(RunirKeys.CONFIG))
                task_path_value = item.get(RunirKeys.TASK_PATH) or item.get(Keys.PATH)
                if config is None or not isinstance(task_path_value, str):
                    continue
                config_fp = _config_fingerprint(config)
                if (
                    _base_config_fingerprint(config) in seen_configs
                    or config_fp in accepted_config_fingerprints
                ):
                    continue
                source = Path(task_path_value)
                if not source.is_file():
                    continue
                pddl_fp = _pddl_fingerprint(source)
                if pddl_fp in seen_pddls:
                    duplicate_pddls += 1
                    continue
                rank = len(accepted) + 1
                target = problems_dir / f"task_{rank:03d}.pddl"
                shutil.copyfile(source, target)
                accepted_config_fingerprints.add(config_fp)
                seen_pddls.add(pddl_fp)
                accepted.append(
                    {
                        TyrKeys.NAME: target.name,
                        Keys.PATH: f"problems/{target.name}",
                        RunirKeys.CONFIG: config,
                        Keys.CONFIG_FINGERPRINT: config_fp,
                        Keys.PDDL_FINGERPRINT: pddl_fp,
                        Keys.DIFFICULTY_RANK: rank,
                        Keys.PROPOSAL_ROUND: proposal_round,
                    }
                )
                if len(accepted) >= target_count:
                    break

            added = len(accepted) - before
            rejection = (
                f"round added {added} task(s); {duplicate_configs} duplicate "
                f"configuration(s) and {duplicate_pddls} duplicate task(s) were rejected"
            )
            round_record = cast(
                JsonObject,
                {
                    Keys.PROPOSAL_ROUND: proposal_round,
                    Keys.CONFIGS: proposal_configs,
                    Keys.STATUS: (
                        TestDataStatus.COMPLETE
                        if len(accepted) >= target_count
                        else TestDataStatus.INCOMPLETE
                    ),
                    Keys.ACCEPTED_COUNT: added,
                    Keys.REASON: rejection,
                    Keys.TASKS: accepted[before:],
                },
            )
            history.append(round_record)
            _write_json(round_dir / "result.json", round_record)
    except Exception as exc:  # noqa: BLE001 - never alter learning outcome
        error = f"held-out test-data setup failed: {exc}"

    total_s = round(max(0.0, time.monotonic() - started_at), 2)
    agentic_s = round(min(total_s, agentic_s), 2)
    status = (
        TestDataStatus.ERROR
        if error is not None
        else (
            TestDataStatus.COMPLETE
            if len(accepted) == target_count
            else TestDataStatus.INCOMPLETE
        )
    )
    result = cast(JsonObject, {
        Keys.STATUS: status,
        Keys.TARGET_COUNT: target_count,
        Keys.TEST_DATA_BATCH_SIZE: cfg.test_data_batch_size,
        Keys.MAX_TEST_DATA_ITERS: cfg.test_data_max_iters,
        Keys.ACCEPTED_COUNT: len(accepted),
        Keys.PROPOSAL_ROUND: proposal_round,
        Keys.TASKS: accepted,
        Keys.TIMINGS: {
            Keys.AGENTIC_S: agentic_s,
            Keys.NON_AGENTIC_S: round(max(0.0, total_s - agentic_s), 2),
            Keys.TOTAL_S: total_s,
            Keys.N_AGENT_CALLS: agent_calls,
        },
    })
    if status == TestDataStatus.INCOMPLETE:
        result[Keys.REASON] = (
            f"reached test_data_max_iters={cfg.test_data_max_iters} with "
            f"{len(accepted)}/{target_count} accepted tasks"
        )
    if error is not None:
        result[RunirKeys.ERROR] = error
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "result.json", result)
    _write_text(output_dir / "summary.md", _summary(result))

    from lmp.runtime.console import console

    console(f"test data: status={status} path={output_dir}")
    return result


def _read_json_object(path: Path) -> JsonObject:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return cast(JsonObject, value)


def archive_test_data(path: Path) -> Path | None:
    if not path.exists():
        return None
    result_path = path / "result.json"
    try:
        status = _read_json_object(result_path).get(Keys.STATUS)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"refusing to replace held-out data without a valid result: {path}"
        ) from exc
    if status == TestDataStatus.COMPLETE:
        raise ValueError(f"held-out test data is already complete: {path}")
    if status not in (TestDataStatus.INCOMPLETE, TestDataStatus.ERROR):
        raise ValueError(
            f"refusing to replace held-out data with status {status!r}: {path}"
        )
    for index in range(1, 10_000):
        archive = path.with_name(f"test_data.previous_{index:03d}")
        if not archive.exists():
            path.rename(archive)
            return archive
    raise RuntimeError(f"could not allocate a held-out archive beside {path}")


def _proposal_history(run_dir: Path) -> list[JsonObject]:
    history: list[JsonObject] = []
    pattern = "adversary/cycle_*/refinement_*/benchmark_propose/benchmark_proposal.json"
    for path in sorted(run_dir.glob(pattern)):
        try:
            history.append(_read_json_object(path))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
    return history


def _generator_signature(run_dir: Path) -> str | None:
    try:
        description = _read_json_object(
            run_dir / "initialize" / "generator_description.json"
        )
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    primary = _as_json_object(description.get(RunirKeys.PRIMARY))
    signature = primary.get("signature") if primary is not None else None
    return f"make_problem{signature}" if isinstance(signature, str) else None


def _module_program_for_test_data(run_dir: Path, paths: Paths) -> Path:
    if paths.final_module_program.is_file():
        return paths.final_module_program
    candidates = sorted(
        run_dir.glob(
            "generator/cycle_*/refinement_*/execute/trials/trial_*/module_program.txt"
        )
    )
    if not candidates:
        raise FileNotFoundError(
            f"run has neither a winner nor an executed module program: {run_dir}"
        )
    return candidates[-1]


def _standalone_shared(run_dir: Path, config: RunConfig) -> dict[str, Any]:
    if run_dir.parent.name != config.domain_name:
        raise ValueError(
            f"run directory must be <run-root>/{config.domain_name}/<run-id>: {run_dir}"
        )
    paths = Paths(
        root=repo_root(),
        domain_name=config.domain_name,
        run_root=run_dir.parent.parent,
        run_id=run_dir.name,
    )
    if paths.output_dir.resolve() != run_dir:
        raise ValueError(f"could not resolve run directory: {run_dir}")
    winner = _module_program_for_test_data(run_dir, paths)
    generator_source_path = run_dir / "initialize" / "generator.py"
    if not generator_source_path.is_file():
        raise FileNotFoundError(
            f"persisted generator source not found: {generator_source_path}"
        )
    generator_source = generator_source_path.read_text(encoding="utf-8")
    return {
        "paths": paths,
        "config": config,
        "domain_name": config.domain_name,
        "winner_module_program_path": str(winner),
        "generator_signature": _generator_signature(run_dir),
        "generator_source_path": str(generator_source_path),
        "generator_source": generator_source,
        "train_batches": [],
        "benchmark_proposal_history": _proposal_history(run_dir),
    }


def _positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate held-out tasks for one completed learning run.",
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("claude", "codex"))
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort", choices=CODEX_REASONING_EFFORTS)
    parser.add_argument("--python")
    parser.add_argument("--agent-timeout-s", type=float)
    parser.add_argument("--agent-dry-run-dir")
    parser.add_argument("--test-data-target-tasks", type=int)
    parser.add_argument("--test-data-batch-size", type=int)
    parser.add_argument("--test-data-max-iters", type=int)
    return parser.parse_args(argv)


def standalone_config(
    args: argparse.Namespace,
    *,
    domain_name: str,
    previous_result: JsonObject | None,
    run_dir: Path,
) -> RunConfig:
    values = vars(args).copy()
    values.pop("run_dir")
    previous = previous_result or {}
    for name, key in (
        ("test_data_target_tasks", Keys.TARGET_COUNT),
        ("test_data_batch_size", Keys.TEST_DATA_BATCH_SIZE),
        ("test_data_max_iters", Keys.MAX_TEST_DATA_ITERS),
    ):
        if name not in values and (value := _positive_int(previous.get(key))) is not None:
            values[name] = value
    values["run_root"] = str(run_dir.parent.parent)
    values["run_id"] = run_dir.name
    return RunConfig(domain_name, **values)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    try:
        result_path = run_dir / "finalize" / "result.json"
        if not result_path.is_file():
            result_path = run_dir / "failure" / "result.json"
        learning_result = _read_json_object(result_path)
        outcome = classify(learning_result)
        if not outcome.ok and not (
            outcome.done_reason == DoneReason.GENERATOR_CAP
            and learning_result.get(Keys.FAILURE) is None
        ):
            raise ValueError(
                "learning run neither finished cleanly nor reached generator_cap: "
                f"{run_dir}"
            )
        domain_name = learning_result.get(Keys.DOMAIN)
        if not isinstance(domain_name, str) or not domain_name:
            raise ValueError("learning result has no domain")
        test_data_dir = run_dir / "finalize" / "test_data"
        try:
            previous_result = _read_json_object(test_data_dir / "result.json")
        except (OSError, json.JSONDecodeError, ValueError):
            previous_result = None
        config = standalone_config(
            args,
            domain_name=domain_name,
            previous_result=previous_result,
            run_dir=run_dir,
        )
        config.validate()
        shared = _standalone_shared(run_dir, config)
        archive = archive_test_data(test_data_dir)
        if archive is not None:
            print(f"archived_test_data={archive}")
        result = generate_test_data(shared)
    except Exception as exc:  # noqa: BLE001 - CLI reports a concise terminal error
        print(f"test data error: {exc}", file=sys.stderr)
        return 2
    print(f"test_data={test_data_dir}")
    status = result.get(Keys.STATUS)
    if status == TestDataStatus.COMPLETE:
        return 0
    if status == TestDataStatus.INCOMPLETE:
        return 1
    return 2
