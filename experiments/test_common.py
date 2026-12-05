from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from experiments import combine, common


def _write_run(
    archive: Path,
    domain: str,
    tasks: list[tuple[str, int]],
    *,
    run_id: str = "run-1",
    status: str = "complete",
) -> Path:
    test_data = archive / domain / run_id / "finalize" / "test_data"
    test_data.mkdir(parents=True)
    (test_data / "domain.pddl").write_text(f"(domain {domain})", encoding="utf-8")
    (test_data / "winner_module_program.txt").write_text(
        f"module program {domain}", encoding="utf-8"
    )
    for relative_path, _ in tasks:
        problem = test_data / relative_path
        problem.parent.mkdir(parents=True, exist_ok=True)
        problem.write_text(f"problem {domain}", encoding="utf-8")
    (test_data / "result.json").write_text(
        json.dumps(
            {
                "status": status,
                "tasks": [
                    {"path": relative_path, "difficulty_rank": rank}
                    for relative_path, rank in tasks
                ],
            }
        ),
        encoding="utf-8",
    )
    return test_data


def _get_tasks(
    archive: Path,
    *,
    local_smoke: bool,
) -> list[common.BenchmarkTask]:
    return common.get_benchmark_tasks(archive, local_smoke=local_smoke)


def test_discovers_ranked_tasks_and_local_smoke_suite(tmp_path: Path) -> None:
    alpha = _write_run(
        tmp_path,
        "alpha",
        [("problems/a-hard.pddl", 2), ("problems/z-small.pddl", 1)],
    )
    zeta = _write_run(
        tmp_path,
        "zeta",
        [("problems/b-hard.pddl", 2), ("problems/y-small.pddl", 1)],
    )

    tasks = _get_tasks(tmp_path, local_smoke=False)
    assert [(task.domain, task.problem_file.name) for task in tasks] == [
        ("alpha", "z-small.pddl"),
        ("alpha", "a-hard.pddl"),
        ("zeta", "y-small.pddl"),
        ("zeta", "b-hard.pddl"),
    ]
    assert tasks[0].domain_file == alpha / "domain.pddl"
    assert tasks[0].module_program_file == alpha / "winner_module_program.txt"
    assert tasks[2].domain_file == zeta / "domain.pddl"
    assert tasks[2].module_program_file == zeta / "winner_module_program.txt"

    smoke_tasks = _get_tasks(tmp_path, local_smoke=True)
    assert [(task.domain, task.problem_file.name) for task in smoke_tasks] == [
        ("alpha", "z-small.pddl"),
        ("zeta", "y-small.pddl"),
    ]


def test_reports_resource_limit_failures(tmp_path: Path) -> None:
    limited = tmp_path / "limited"
    limited.mkdir()
    (limited / "run.err").write_text("terminate called after std::bad_alloc")
    (limited / "run.log").write_text("status: OUT_OF_TIME")
    props: dict[str, object] = {}
    common.PlannerParser().parse(limited, props)
    assert props["out_of_memory"] == 1
    assert props["out_of_time"] == 1
    assert props["failure"] == 0

    driver_timeout = tmp_path / "driver-timeout"
    driver_timeout.mkdir()
    (driver_timeout / "driver.log").write_text(
        "planner exceeded wall-clock time limit: 1800s"
    )
    driver_props: dict[str, object] = {}
    common.PlannerParser().parse(driver_timeout, driver_props)
    assert driver_props["out_of_time"] == 1
    assert driver_props["failure"] == 0

    failed = tmp_path / "failed"
    failed.mkdir()
    (failed / "run.log").write_text("status: FAILURE")
    failure_props: dict[str, object] = {}
    common.PlannerParser().parse(failed, failure_props)
    assert failure_props["failure"] == 1
    assert failure_props["out_of_memory"] == 0
    assert failure_props["out_of_time"] == 0

    clean = tmp_path / "clean"
    clean.mkdir()
    clean_props: dict[str, object] = {}
    common.PlannerParser().parse(clean, clean_props)
    assert clean_props["out_of_memory"] == 0
    assert clean_props["out_of_time"] == 0
    assert clean_props["failure"] == 0
    assert "out_of_memory" in common.get_attributes()
    assert "out_of_time" in common.get_attributes()
    assert "failure" in common.get_attributes()


def test_reports_val_plan_length_limit_separately(tmp_path: Path) -> None:
    too_long = tmp_path / "too-long"
    too_long.mkdir()
    (too_long / "run.log").write_text("plan_length: 9000\n", encoding="utf-8")
    props: dict[str, object] = {}
    common.PlannerParser().parse(too_long, props)
    assert props["plan_too_long_for_val"] == 1
    assert props["invalid"] == 0
    assert props["coverage"] == 1

    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "run.log").write_text(
        "plan_length: 8999\nBad plan description!\n", encoding="utf-8"
    )
    malformed_props: dict[str, object] = {}
    common.PlannerParser().parse(malformed, malformed_props)
    assert malformed_props["plan_too_long_for_val"] == 0
    assert malformed_props["invalid"] == 1
    assert malformed_props["coverage"] == 0
    assert "plan_too_long_for_val" in common.get_attributes()


def test_planner_wall_time_overrides_internal_total_time(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.log").write_text(
        "Total time: 1.25s\n"
        "planner_wall_time: 3.500000000\n"
        "Solution found.\n",
        encoding="utf-8",
    )
    props: dict[str, object] = {}
    common.PlannerParser().parse(run, props)
    assert props["total_time"] == 3.5


def test_total_time_includes_preprocessing(tmp_path: Path) -> None:
    def parse(log: str) -> dict[str, object]:
        run = tmp_path / str(len(list(tmp_path.iterdir())))
        run.mkdir()
        (run / "run.log").write_text(log + "Solution found.\n", encoding="utf-8")
        props: dict[str, object] = {}
        common.PlannerParser().parse(run, props)
        return props

    # Fast Downward: driver time covers translator and search.
    fd = parse("[t=0.07s, 1 KB] Total time: 0.07s\nINFO     Planner time: 0.36s\n")
    assert fd["total_time"] == 0.36
    # Dual-BFWS: translator steps (nested ones excluded) plus both search phases.
    bfws = parse(
        "Parsing: [0.010s CPU, 0.010s wall-clock]\n"
        "Computing model... [0.020s CPU, 0.020s wall-clock]\n"
        "Finding invariants: [0.000s CPU, 0.005s wall-clock]\n"
        "Computing fact groups: [0.000s CPU, 0.010s wall-clock]\n"
        "Total time: 0.04\n"
        "Total time: 0.92\n"
    )
    assert abs(bfws["total_time"] - 1.0) < 1e-9


def test_rejects_multiple_runs(tmp_path: Path) -> None:
    _write_run(tmp_path, "alpha", [("problems/task.pddl", 1)], run_id="run-1")
    _write_run(tmp_path, "alpha", [("problems/task.pddl", 1)], run_id="run-2")

    with pytest.raises(RuntimeError, match="one.*run|multiple.*run"):
        _get_tasks(tmp_path, local_smoke=False)


def test_rejects_incomplete_run(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "alpha",
        [("problems/task.pddl", 1)],
        status="incomplete",
    )

    with pytest.raises(ValueError, match="complete"):
        _get_tasks(tmp_path, local_smoke=False)


def test_rejects_missing_artifact(tmp_path: Path) -> None:
    test_data = _write_run(tmp_path, "alpha", [("problems/task.pddl", 1)])
    (test_data / "winner_module_program.txt").unlink()

    with pytest.raises(FileNotFoundError, match="module program"):
        _get_tasks(tmp_path, local_smoke=False)


def test_rejects_duplicate_smallest_rank(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "alpha",
        [("problems/task-a.pddl", 1), ("problems/task-b.pddl", 1)],
    )

    with pytest.raises(ValueError, match="rank|difficulty_rank"):
        _get_tasks(tmp_path, local_smoke=True)


def test_runs_dir_defaults_and_accepts_repo_relative_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(common.RUNS_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "argv", ["siwm_ground.py"])
    assert common.get_runs_dir() == common.DEFAULT_RUNS_DIR.resolve()

    monkeypatch.setattr(
        sys,
        "argv",
        ["siwm_ground.py", "--runs-dir", "runs-aaai2027submission-obfuscated"],
    )
    selected = (common.REPO / "runs-aaai2027submission-obfuscated").resolve()
    assert common.get_runs_dir() == selected
    assert os.environ[common.RUNS_DIR_ENV_VAR] == str(selected)

    monkeypatch.setattr(sys, "argv", ["siwm_ground.py"])
    assert common.get_runs_dir() == selected


def test_combine_heldout_dir_defaults_and_accepts_repo_relative_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["combine.py"])
    assert combine.get_heldout_dir() == combine.DEFAULT_HELDOUT_DIR.resolve()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "combine.py",
            "--heldout-dir",
            "heldout-aaai2027submission-witness-trace-successors",
            "--all",
        ],
    )
    assert combine.get_heldout_dir() == (
        combine.REPO / "heldout-aaai2027submission-witness-trace-successors"
    ).resolve()


def test_tetralith_exports_runs_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(common.platform, "node", lambda: "tetralith1.nsc.liu.se")
    config = common.get_environment_config(50)
    assert isinstance(config.environment, common.TetralithEnvironment)
    assert config.environment.export == ["PATH", common.RUNS_DIR_ENV_VAR]


def test_planner_max_tasks() -> None:
    assert {key: planner["max_tasks"] for key, planner in common.PLANNERS.items()} == {
        "bfws": 100,
        "lama": 100,
        "siwm-ground": 50,
        "siwm-lifted": 50,
    }


def test_rejects_unsafe_task_path(tmp_path: Path) -> None:
    _write_run(tmp_path, "alpha", [("../task.pddl", 1)])

    with pytest.raises(ValueError, match=r"problems/\*\.pddl"):
        common.get_benchmark_tasks(tmp_path, local_smoke=False)


@pytest.mark.parametrize(
    ("planner_key", "uses_module_program"),
    [
        ("bfws", False),
        ("lama", False),
        ("siwm-ground", True),
        ("siwm-lifted", True),
    ],
)
def test_only_siwm_receives_module_program(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_key: str,
    uses_module_program: bool,
) -> None:
    archive = tmp_path / "runs"
    _write_run(archive, "alpha", [("problems/task.pddl", 1)])
    planners = tmp_path / "planners"
    planners.mkdir()
    (planners / common.PLANNERS[planner_key]["image"]).touch()
    monkeypatch.setattr(common, "get_planners_dir", lambda _: planners)

    experiment = MagicMock()
    run = experiment.add_run.return_value
    common.add_planner_runs(
        experiment,
        planner_key,
        archive,
        local_smoke=True,
        planner_time_limit=10,
        environment_name="local",
    )

    resource_names = [call.args[0] for call in run.add_resource.call_args_list]
    command = run.add_command.call_args.args[1]
    assert ("module_program" in resource_names) is uses_module_program
    assert ("{module_program}" in command) is uses_module_program
