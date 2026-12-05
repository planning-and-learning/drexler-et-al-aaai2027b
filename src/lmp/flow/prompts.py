"""Template-backed prompts for flow agents."""

from __future__ import annotations

import json
from pathlib import Path
from pyrunir_mcp.keys import Keys as RunirKeys
from pyrunir_mcp.tables import Table, render
from pytyr_mcp.keys import Keys as TyrKeys
from lmp.flow.contracts import AdversaryNodeShared, BaseFlowShared
from lmp.keys import Keys
from lmp.runtime.common import SYNTAX_TEX
from lmp.runtime.types import JsonObject, JsonValue
from lmp.runtime.harness.prompts import agentic_rules, hard_rules, read_doc, render_template


def build_generator_preamble() -> str:
    return render_template(
        "generator_preamble.md.j2",
        agentic_rules=agentic_rules(),
        hard_rules=hard_rules(),
        syntax_tex=SYNTAX_TEX,
    )

REDESIGN_NOTE = render_template("generator_redesign.md.j2")

_OUTCOME_COLUMNS = [
    "attempt",
    "adversary_round",
    "status",
    "stage",
    "category",
    "verified",
    "solvable_tasks",
    "rejected_tasks",
    "execution_total_tasks",
    "executed_tasks",
    "execution_resource_limited_tasks",
    "proof_total_tasks",
    "proved_tasks",
    "proof_resource_limited_tasks",
]


def _read_current_artifact(shared: BaseFlowShared) -> tuple[str, str]:
    current = shared.get("current_module_program_path")
    if current and Path(current).exists():
        return str(current), Path(current).read_text(encoding="utf-8")
    return "(empty module program)", shared.get("empty_module_program_text", "")


def _problem_paths(shared: BaseFlowShared) -> list[dict[str, str]]:
    workspace = shared.get("adversary", {}).get("ws")
    if workspace is None:
        return []
    problem_dir = Path(workspace) / "problems"
    return [
        {
            Keys.BATCH.value: "learning_pool",
            TyrKeys.NAME.value: path.name,
            Keys.PATH.value: path.as_posix(),
        }
        for path in sorted(problem_dir.glob("*.pddl"))
        if path.is_file()
    ]


def _input_paths(shared: BaseFlowShared) -> dict[str, object]:
    workspace = shared.get("adversary", {}).get("ws")
    domain_path = (Path(workspace) / "domain.pddl").as_posix() if workspace else str(shared.get("paths", "") and shared["paths"].domain_pddl)
    return {Keys.DOMAIN_PDDL.value: domain_path, "problems": _problem_paths(shared)}


def _configuration_history(shared: BaseFlowShared) -> str:
    history = shared.get("benchmark_proposal_history") or []
    configs: list[JsonObject] = []
    seen: set[str] = set()
    for entry in history:
        value = entry.get(Keys.CONFIGS.value)
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            config = {key: field for key, field in item.items() if key != "seed"}
            if not config:
                continue
            identity = json.dumps(
                config, sort_keys=True, separators=(",", ":"), default=str
            )
            if identity in seen:
                continue
            seen.add(identity)
            configs.append(config)
    if not configs:
        return "(none yet)"
    columns = sorted({key for config in configs for key in config})
    rows: list[list[JsonValue]] = [
        [config.get(column) for column in columns] for config in configs
    ]
    return render(Table("configurations", columns, rows), "psv")


def _count(value: JsonValue | None) -> int:
    return len(value) if isinstance(value, list) else 0


def _frontier_value(
    outcome: JsonObject, frontier_key: Keys, value_key: str
) -> JsonValue:
    frontier = outcome.get(frontier_key.value)
    if not isinstance(frontier, dict):
        return None
    return frontier.get(value_key)


def _latest_outcome_psv(shared: BaseFlowShared) -> str:
    history = shared.get("benchmark_proposal_history") or []
    if not history:
        return "(none yet)"
    latest = history[-1]
    row: list[JsonValue] = [
        latest.get(Keys.ATTEMPT.value),
        latest.get(Keys.ADVERSARY_ROUND.value),
        latest.get(Keys.STATUS.value),
        latest.get(Keys.STAGE.value),
        latest.get(RunirKeys.CATEGORY.value),
        latest.get(Keys.VERIFIED.value),
        _count(latest.get(Keys.SOLVABLE.value)),
        _count(latest.get(Keys.REJECTED_TASKS.value)),
        _frontier_value(latest, Keys.EXECUTED_FRONTIER, "denominator"),
        _frontier_value(latest, Keys.EXECUTED_FRONTIER, "validated"),
        _frontier_value(latest, Keys.EXECUTED_FRONTIER, "resource"),
        _frontier_value(latest, Keys.PROVED_FRONTIER, "denominator"),
        _frontier_value(latest, Keys.PROVED_FRONTIER, "proved"),
        _frontier_value(latest, Keys.PROVED_FRONTIER, "resource"),
    ]
    return render(
        Table(name="outcome", columns=_OUTCOME_COLUMNS, rows=[row]), "psv"
    )


def _json_text(value: JsonValue | object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def _generator_source_context(shared: BaseFlowShared) -> dict[str, str]:
    paths = shared.get("paths")
    generator_py = getattr(paths, "generator_py", None) if paths is not None else None
    source_path = str(shared.get("generator_source_path") or generator_py or "(unknown)")
    source = shared.get("generator_source")
    if source is None and generator_py is not None:
        try:
            source = Path(generator_py).read_text(encoding="utf-8")
        except OSError:
            source = "(generator source unavailable)"
    return {Keys.PATH.value: source_path, "source": str(source or "(generator source unavailable)")}


def build_adversary_preamble() -> str:
    return render_template(
        "adversary_preamble.md.j2",
        agentic_rules=agentic_rules(),
        hard_rules=hard_rules(),
        syntax_tex=SYNTAX_TEX,
    )


def build_benchmark(shared: AdversaryNodeShared) -> str:
    path, artifact = _read_current_artifact(shared)
    cfg = shared["config"]
    return render_template(
        "adversary_benchmark.md.j2",
        current_artifact_path=path,
        current_artifact=artifact,
        input_file_paths=_json_text(_input_paths(shared)),
        input_file_contract=read_doc("INPUT_FILES.md"),
        configuration_history=_configuration_history(shared),
        generator_signature=shared.get("generator_signature") or "make_problem(<generator config JSON>)",
        generator_source=_generator_source_context(shared),
        rejection=shared.pop("benchmark_rejection", None) or "(none)",
        proved_frontier=_json_text(shared.get("proved_frontier") or {}),
        adversary_num_configs=cfg.adversary_num_configs,
        adversary_batch_size=cfg.adversary_batch_size,
        adversary_max_unverifiable_tasks=cfg.adversary_max_unverifiable_tasks,
        adversary_max_seed_attempts=cfg.adversary_max_seed_attempts,
        adversary_task_seed_cursor=shared.get(
            "adversary_task_seed_cursor", cfg.adversary_task_seed_start
        ),
        generator_accepts_seed=shared.get(Keys.GENERATOR_ACCEPTS_SEED, False),
        max_successful_benchmark_rounds=cfg.adversary_max_rounds,
        adversary_round=shared.get("adversary_round"),
        **{Keys.LAST_TASK_OUTCOME.value: _latest_outcome_psv(shared)},
    )


BENCHMARK = render_template(
    "adversary_benchmark.md.j2",
    adversary_num_configs=5,
    adversary_batch_size=1,
    adversary_max_unverifiable_tasks=5,
    adversary_max_seed_attempts=50,
    adversary_task_seed_cursor=0,
    generator_accepts_seed=False,
    input_file_contract=read_doc("INPUT_FILES.md"),
    configuration_history="(none yet)",
    generator_source={Keys.PATH.value: "(unknown)", "source": "(generator source unavailable)"},
    **{Keys.LAST_TASK_OUTCOME.value: "(none yet)"},
)
