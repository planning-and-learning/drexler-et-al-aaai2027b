from __future__ import annotations

import argparse
import json
import os
import platform
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from downward.reports.absolute import AbsoluteReport
from lab.environments import LocalEnvironment, TetralithEnvironment
from lab.experiment import ARGPARSER, Experiment
from lab.reports import Attribute, geometric_mean

from experiments.parser import PlannerParser


DIR = Path(__file__).resolve().parent
REPO = DIR.parent
DEFAULT_RUNS_DIR = REPO / "runs-aaai2027submission"
RUNS_DIR_ENV_VAR = "LMP_RUNS_DIR"
PLANNER_IMAGES = REPO.parent / "planner-images"

FULL_SUITE = "aaai2027submission"
LOCAL_SUITE = f"{FULL_SUITE}-smoke"

LOCAL_PLANNER_TIME_LIMIT = 10
REMOTE_PLANNER_TIME_LIMIT = 30 * 60
MEMORY_LIMIT = 8000


def _add_runs_dir_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path(os.environ.get(RUNS_DIR_ENV_VAR, str(DEFAULT_RUNS_DIR))),
        help=(
            "Root containing archived learning runs (default: runs-aaai2027submission)."
        ),
    )


_add_runs_dir_argument(ARGPARSER)


class PlannerConfig(TypedDict):
    algorithm: str
    image: str
    max_tasks: int
    runner: str
    uses_module_program: NotRequired[bool]


PLANNERS: dict[str, PlannerConfig] = {
    "bfws": {
        "algorithm": "dual-bfws",
        "image": "dual-bfws.sif",
        "max_tasks": 100,
        "runner": "run-bfws.sh",
    },
    "lama": {
        "algorithm": "lama-first",
        "image": "lama-first.sif",
        "max_tasks": 100,
        "runner": "run-lama.sh",
    },
    "siwm-ground": {
        "algorithm": "siwm-ground",
        "image": "siwm-ground.sif",
        "max_tasks": 50,
        "runner": "run-siwm-ground.sh",
        "uses_module_program": True,
    },
    "siwm-lifted": {
        "algorithm": "siwm-lifted",
        "image": "siwm-lifted.sif",
        "max_tasks": 50,
        "runner": "run-siwm-lifted.sh",
        "uses_module_program": True,
    },
}


@dataclass(frozen=True)
class BenchmarkTask:
    domain: str
    difficulty_rank: int
    domain_file: Path
    problem_file: Path
    module_program_file: Path


@dataclass(frozen=True)
class EnvironmentConfig:
    name: str
    environment: LocalEnvironment | TetralithEnvironment
    planner_time_limit: int


class BaseReport(AbsoluteReport):
    INFO_ATTRIBUTES = ["suite", "wall_time_limit", "memory_limit"]
    ERROR_ATTRIBUTES = [
        "suite",
        "domain",
        "problem",
        "algorithm",
        "unexplained_errors",
        "error",
        "node",
    ]


def get_environment_config(max_tasks: int) -> EnvironmentConfig:
    node = platform.node()
    remote = re.match(r"tetralith\d+.nsc.liu.se|n\d+", node)
    if remote:
        environment = TetralithEnvironment(
            setup=TetralithEnvironment.DEFAULT_SETUP,
            memory_per_cpu=f"{MEMORY_LIMIT}M",
            cpus_per_task=1,
            export=["PATH", RUNS_DIR_ENV_VAR],
            extra_options="#SBATCH --account=naiss2025-22-1245",
        )
        environment.MAX_TASKS = max_tasks
        return EnvironmentConfig(
            name="tetralith",
            environment=environment,
            planner_time_limit=REMOTE_PLANNER_TIME_LIMIT,
        )
    return EnvironmentConfig(
        name="local",
        environment=LocalEnvironment(
            processes=int(os.environ.get("LMP_LAB_PROCESSES", "4"))
        ),
        planner_time_limit=LOCAL_PLANNER_TIME_LIMIT,
    )


def get_configured_path(
    env_var: str,
    default: Path,
    description: str,
    environment_name: str,
) -> Path:
    environment_env_var = (
        f"LMP_{environment_name.upper()}_{env_var.removeprefix('LMP_')}"
    )
    value = os.environ.get(environment_env_var, os.environ.get(env_var))
    path = Path(value).expanduser() if value is not None else default
    if not path.is_absolute():
        path = REPO / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}: {path}. Set {environment_env_var} or {env_var}."
        )
    return path


def get_planners_dir(environment_name: str) -> Path:
    return get_configured_path(
        "LMP_PLANNERS_DIR",
        PLANNER_IMAGES,
        "planner image root",
        environment_name,
    )


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def read_ranked_problem_paths(result_file: Path) -> list[tuple[int, Path]]:
    require_file(result_file, "held-out result metadata")
    try:
        raw_result: object = json.loads(result_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid held-out result metadata: {result_file}: {error}"
        ) from error
    if not isinstance(raw_result, dict):
        raise ValueError(f"Held-out result metadata must be an object: {result_file}")

    result = cast(dict[str, object], raw_result)
    if result.get("status") != "complete":
        raise ValueError(f"Held-out result is not complete: {result_file}")

    raw_tasks = result.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError(f"Held-out result has no tasks: {result_file}")

    ranked_paths: list[tuple[int, Path]] = []
    for raw_task in cast(list[object], raw_tasks):
        if not isinstance(raw_task, dict):
            raise ValueError(f"Held-out task metadata must be an object: {result_file}")
        task = cast(dict[str, object], raw_task)
        raw_path = task.get("path")
        raw_rank = task.get("difficulty_rank")
        if not isinstance(raw_path, str):
            raise ValueError(f"Held-out task path must be a string: {result_file}")
        if not isinstance(raw_rank, int) or isinstance(raw_rank, bool) or raw_rank < 1:
            raise ValueError(
                f"Held-out difficulty rank must be a positive integer: {result_file}"
            )

        relative_path = Path(raw_path)
        if (
            relative_path.is_absolute()
            or relative_path.parent != Path("problems")
            or relative_path.suffix != ".pddl"
        ):
            raise ValueError(
                f"Held-out task path must match problems/*.pddl: {raw_path!r} in {result_file}"
            )
        ranked_paths.append((raw_rank, relative_path))

    ranks = [rank for rank, _ in ranked_paths]
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"Held-out difficulty ranks must be unique: {result_file}")
    if 1 not in ranks:
        raise ValueError(
            f"Held-out result has no difficulty_rank=1 task: {result_file}"
        )
    return sorted(ranked_paths)


def get_runs_dir() -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    _add_runs_dir_argument(parser)
    runs_dir = cast(Path, parser.parse_known_args()[0].runs_dir).expanduser()
    if not runs_dir.is_absolute():
        runs_dir = REPO / runs_dir
    runs_dir = runs_dir.resolve()
    os.environ[RUNS_DIR_ENV_VAR] = str(runs_dir)
    return runs_dir


def get_benchmark_tasks(runs_dir: Path, local_smoke: bool) -> list[BenchmarkTask]:
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Missing runs directory: {runs_dir}")

    domain_dirs = sorted(path for path in runs_dir.iterdir() if path.is_dir())
    if not domain_dirs:
        raise FileNotFoundError(f"No domain directories found below: {runs_dir}")

    tasks: list[BenchmarkTask] = []
    for domain_dir in domain_dirs:
        run_dirs = sorted(path for path in domain_dir.iterdir() if path.is_dir())
        if len(run_dirs) != 1:
            names = ", ".join(path.name for path in run_dirs) or "none"
            raise RuntimeError(
                f"Expected exactly one run for domain {domain_dir.name!r}, found: {names}"
            )

        test_data_dir = run_dirs[0] / "finalize" / "test_data"
        domain_file = test_data_dir / "domain.pddl"
        module_program_file = test_data_dir / "winner_module_program.txt"
        require_file(domain_file, "held-out domain")
        require_file(module_program_file, "winner module program")

        ranked_paths = read_ranked_problem_paths(test_data_dir / "result.json")
        if local_smoke:
            ranked_paths = [item for item in ranked_paths if item[0] == 1]

        for rank, relative_path in ranked_paths:
            problem_file = test_data_dir / relative_path
            require_file(problem_file, "held-out problem")
            tasks.append(
                BenchmarkTask(
                    domain=domain_dir.name,
                    difficulty_rank=rank,
                    domain_file=domain_file,
                    problem_file=problem_file,
                    module_program_file=module_program_file,
                )
            )
    return tasks


def add_planner_runs(
    exp: Experiment,
    planner_key: str,
    runs_dir: Path,
    local_smoke: bool,
    planner_time_limit: int,
    environment_name: str,
) -> None:
    planner = PLANNERS[planner_key]
    planners_dir = get_planners_dir(environment_name)

    resource_prefix = planner_key.replace("-", "_")
    image_resource = f"{resource_prefix}_image"
    runner_resource = f"{resource_prefix}_runner"
    image_path = planners_dir / planner["image"]
    runner_path = DIR / "scripts" / planner["runner"]
    require_file(image_path, "planner image")
    require_file(runner_path, "planner runner")
    exp.add_resource(image_resource, image_path, symlink=True)
    exp.add_resource(runner_resource, runner_path, symlink=True)

    tasks = get_benchmark_tasks(runs_dir, local_smoke)
    suite = LOCAL_SUITE if local_smoke else FULL_SUITE
    for task in tasks:
        run = exp.add_run()
        run.add_resource("domain", task.domain_file, symlink=True)
        run.add_resource("problem", task.problem_file, symlink=True)
        if planner.get("uses_module_program", False):
            run.add_resource("module_program", task.module_program_file, symlink=True)

        command = [
            "{" + runner_resource + "}",
            "{" + image_resource + "}",
            "{domain}",
            "{problem}",
            "plan.out",
        ]
        if planner.get("uses_module_program", False):
            command.append("{module_program}")

        algorithm = planner["algorithm"]
        run.add_command(
            algorithm,
            command,
            time_limit=None,
            wall_time_limit=planner_time_limit,
            memory_limit=MEMORY_LIMIT,
        )
        run.set_property("suite", suite)
        run.set_property("domain", task.domain)
        run.set_property("problem", task.problem_file.stem)
        run.set_property("difficulty_rank", task.difficulty_rank)
        run.set_property("algorithm", algorithm)
        run.set_property("environment", environment_name)
        run.set_property("wall_time_limit", planner_time_limit)
        run.set_property("planner_time_limit", planner_time_limit)
        run.set_property("memory_limit", MEMORY_LIMIT)
        run.set_property("id", [algorithm, suite, task.domain, task.problem_file.stem])


def make_experiment(planner_key: str) -> Experiment:
    planner = PLANNERS[planner_key]
    config = get_environment_config(planner["max_tasks"])
    runs_dir = get_runs_dir()
    exp = Experiment(environment=config.environment)
    exp.add_parser(PlannerParser())
    add_planner_runs(
        exp,
        planner_key,
        runs_dir,
        local_smoke=config.name == "local",
        planner_time_limit=config.planner_time_limit,
        environment_name=config.name,
    )
    exp.add_step("build", exp.build)
    exp.add_step("start", exp.start_runs)
    exp.add_step("parse", exp.parse)
    exp.add_fetcher(name="fetch")
    exp.add_report(BaseReport(attributes=get_attributes()), outfile="report.html")
    return exp


def get_attributes() -> list[str | Attribute]:
    return [
        "run_dir",
        "suite",
        "environment",
        "difficulty_rank",
        Attribute("coverage", min_wins=False),
        "out_of_time",
        "out_of_memory",
        "failure",
        "cost",
        "length",
        "valid",
        "invalid",
        "plan_too_long_for_val",
        Attribute("search_time", function=geometric_mean, digits=2),
        Attribute("total_time", function=geometric_mean, digits=2),
        "num_expanded",
        "num_generated",
    ]
