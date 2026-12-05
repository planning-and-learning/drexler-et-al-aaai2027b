from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import json
from pathlib import Path
import subprocess
from typing import Any, cast

import pytest

from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.enums import TestDataStatus as HeldOutStatus
from lmp.keys import Keys
from lmp.runtime.config import RunConfig
from lmp.runtime.harness.agent import AgentResult
from lmp.runtime.paths import Paths
from lmp.runtime.timing import init_timing
from lmp.runtime.types import JsonObject


def _problem(name: str, marker: str) -> str:
    return (
        f"(define (problem {name}) (:domain d) "
        f"(:objects {marker}) (:init) (:goal (and)))\n"
    )


def test_held_out_generation_is_unique_and_isolated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import lmp.runtime.test_data as test_data
    from lmp.runtime import paths as paths_module

    source_root = tmp_path / "repo"
    domain = tmp_path / "resources" / "domain.pddl"
    generator = tmp_path / "resources" / "generator.py"
    domain.parent.mkdir(parents=True)
    domain.write_text("(define (domain d))\n", encoding="utf-8")
    generator.write_text("def make_problem(size=1): ...\n", encoding="utf-8")

    def generator_domain_path(_name: str) -> Path:
        return domain

    def generator_path(_name: str) -> Path:
        return generator

    monkeypatch.setattr(paths_module, "get_generator_domain_path", generator_domain_path)
    monkeypatch.setattr(paths_module, "get_generator_path", generator_path)

    paths = Paths(
        root=source_root,
        domain_name="d",
        run_root=tmp_path / "runs",
        run_id="t",
    )
    paths.output_dir.mkdir(parents=True)
    paths.finalize_dir.mkdir()
    winner = paths.final_module_program
    winner.write_text("(:program (:modules))\n", encoding="utf-8")
    training_problem = paths.output_dir / "adversary/train/problem.pddl"
    training_problem.parent.mkdir(parents=True)
    training_problem.write_text(_problem("training", "same"), encoding="utf-8")
    learning_result = paths.finalize_dir / "result.json"
    learning_summary = paths.finalize_dir / "summary.md"
    learning_result.write_text('{"sealed": true}\n', encoding="utf-8")
    learning_summary.write_text("# sealed\n", encoding="utf-8")
    sealed = (learning_result.read_bytes(), learning_summary.read_bytes())

    original_workspace = paths.output_dir / "adversary/workspace"
    original_workspace.mkdir(parents=True)
    marker = original_workspace / "unchanged.txt"
    marker.write_text("learning\n", encoding="utf-8")

    config = RunConfig(
        "d",
        test_data_target_tasks=3,
        test_data_batch_size=2,
        test_data_max_iters=3,
    )
    timing_state = init_timing(0.0)
    shared: dict[str, Any] = {
        "paths": paths,
        "config": config,
        "winner_module_program_path": str(winner),
        "generator_signature": "(size=1)",
        "train_batches": [{Keys.CONFIGS: [{}, {}, {"size": 1}]}],
        "benchmark_proposal_history": [
            {
                Keys.INTENT: "prior-training-probe",
                Keys.CONFIGS: [{"size": 9}],
                Keys.TASK_CONFIGS: {
                    f"probe_{index:03d}.pddl": {"size": 9, "seed": index}
                    for index in range(250)
                },
                Keys.REJECTED_TASKS: [
                    {Keys.PATH: f"probe_{index:03d}.pddl"}
                    for index in range(250)
                ],
            }
        ],
        "adversary": {"ws": original_workspace, "session_id": "A1"},
        "agent_records": [],
        Keys.TIMING_STATE: timing_state,
    }

    responses: Iterator[list[JsonObject]] = iter(
        (
            [
                cast(JsonObject, {"size": 1, "seed": 99}),
                cast(JsonObject, {"size": 2}),
            ],
            [
                cast(JsonObject, {"size": 3, "seed": 30}),
                cast(JsonObject, {"size": 3, "seed": 31}),
            ],
            [cast(JsonObject, {"size": 4, "seed": 40})],
        )
    )
    prompts: list[str] = []

    def fake_agent(
        prompt: str,
        _config: RunConfig,
        timeout: float | None = None,
    ) -> AgentResult:
        del _config, timeout
        prompts.append(prompt)
        configs = next(responses)
        text = json.dumps(
            {"verdict": "PROBE", "intent": "scale", "configs": configs}
        )
        return AgentResult(text, text, prompt, "codex", "m", 0, 0.0, "A1")

    def fake_generate(
        _config: RunConfig,
        *,
        output_dir: Path,
        batch_name: str,
        configs: Sequence[Mapping[str, object]],
    ) -> dict[str, Any]:
        del _config
        problem_dir = output_dir / batch_name
        problem_dir.mkdir(parents=True)
        items: list[JsonObject] = []
        for index, candidate in enumerate(configs, 1):
            size_value = candidate.get("size")
            assert isinstance(size_value, int)
            size = size_value
            seed = candidate.get("seed")
            problem = problem_dir / f"p{index}.pddl"
            marker_name = "same" if size == 2 else f"n{size}-{seed}"
            problem.write_text(_problem(f"renamed-{size}", marker_name), encoding="utf-8")
            items.append(
                {
                    RunirKeys.CONFIG: cast(JsonObject, dict(candidate)),
                    Keys.PATH: str(problem),
                }
            )
        return {Keys.ITEMS: items}

    monkeypatch.setattr(test_data, "run_read_only_agent", fake_agent)
    monkeypatch.setattr(test_data, "generate_benchmark_tasks", fake_generate)

    result = test_data.generate_test_data(shared)

    assert result[Keys.STATUS] == HeldOutStatus.COMPLETE
    assert result[Keys.ACCEPTED_COUNT] == 3
    task_values = result.get(Keys.TASKS)
    assert isinstance(task_values, list)
    tasks: list[JsonObject] = []
    for task_value in task_values:
        assert isinstance(task_value, dict)
        tasks.append(task_value)
    assert [task.get(Keys.DIFFICULTY_RANK) for task in tasks] == [1, 2, 3]
    sizes: list[object] = []
    for task in tasks:
        task_config = task.get(RunirKeys.CONFIG)
        assert isinstance(task_config, dict)
        sizes.append(task_config.get("size"))
    assert sizes == [3, 3, 4]
    assert [task.get(Keys.PATH) for task in tasks] == [
        "problems/task_001.pddl",
        "problems/task_002.pddl",
        "problems/task_003.pddl",
    ]
    assert all(RunirKeys.TASK_PATH not in task for task in tasks)
    assert len(prompts) == 3
    assert all("prior-training-probe" in prompt for prompt in prompts)
    assert "Propose exactly 2 distinct configurations" in prompts[0]
    assert "Propose exactly 2 distinct configurations" in prompts[1]
    assert "Propose exactly 1 distinct configurations" in prompts[2]
    assert "Round: 1 of 3" in prompts[0]
    assert "Round: 3 of 3" in prompts[2]
    assert all("```pddl\n(define (domain d))" in prompt for prompt in prompts)
    assert "Last Proposed Task Outcome" in prompts[1]
    assert '"size": 1' in prompts[1]
    assert '"size": 2' in prompts[1]
    assert "round added 0 task(s)" in prompts[1]
    assert "task_001.pddl" not in prompts[2]
    assert "pddl_fingerprint" not in prompts[2]
    assert "probe_249.pddl" not in prompts[0]
    assert len(prompts[0]) < 20_000
    assert "round added 2 task(s)" in prompts[2]
    assert marker.read_text(encoding="utf-8") == "learning\n"
    assert not (original_workspace / "session.jsonl").exists()
    assert shared["agent_records"] == []
    assert shared["adversary"] == {"ws": original_workspace, "session_id": "A1"}
    assert not (paths.test_data_dir / "agent_workspace").exists()
    assert shared[Keys.TIMING_STATE] is timing_state
    assert (learning_result.read_bytes(), learning_summary.read_bytes()) == sealed
    assert (paths.test_data_dir / "domain.pddl").is_file()
    assert (paths.test_data_dir / winner.name).is_file()
    assert len(list((paths.test_data_dir / "problems").glob("*.pddl"))) == 3

    index = cast(JsonObject, json.loads(
        (paths.test_data_dir / "training_index.json").read_text(encoding="utf-8")
    ))
    indexed_tasks = index.get(Keys.TASKS)
    indexed_configs = index.get(Keys.CONFIGS)
    assert isinstance(indexed_tasks, list)
    assert isinstance(indexed_configs, list)
    assert len(indexed_tasks) == 1
    config_records = [
        cast(JsonObject, value)
        for value in cast(list[object], indexed_configs)
        if isinstance(value, dict)
    ]
    assert len(config_records) == 3
    assert sum(record.get(RunirKeys.CONFIG) == {} for record in config_records) == 1
    summary = (paths.test_data_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Batch size | 2 |" in summary
    assert "| Iteration limit | 3 |" in summary
    assert "not executed, proved, or termination-checked" in summary


def test_read_only_agent_starts_fresh_without_write_permissions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lmp.runtime.harness import agent as agent_module

    commands: list[list[str]] = []
    inputs: list[str] = []
    working_directories: list[Path] = []

    def fake_run(
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        input_value = kwargs.get("input")
        cwd_value = kwargs.get("cwd")
        assert isinstance(input_value, str)
        assert isinstance(cwd_value, str)
        inputs.append(input_value)
        working_directories.append(Path(cwd_value))
        if command[0] == "codex":
            output = Path(command[command.index("-o") + 1])
            output.write_text("codex answer", encoding="utf-8")
            stdout = '{"thread_id":"new-codex"}\n'
        else:
            stdout = json.dumps(
                {"result": "claude answer", "session_id": "new-claude"}
            )
        return subprocess.CompletedProcess(
            command,
            returncode=0,
            stdout=stdout,
            stderr="",
        )

    monkeypatch.setattr(agent_module.subprocess, "run", fake_run)
    config = RunConfig("d", backend="codex", reasoning_effort="low")

    codex_result = agent_module.run_read_only_agent(
        "complete codex context",
        config,
        timeout=1.0,
    )
    config.backend = "claude"
    claude_result = agent_module.run_read_only_agent(
        "complete claude context",
        config,
        timeout=1.0,
    )

    assert codex_result.text == "codex answer"
    assert claude_result.text == "claude answer"
    assert inputs == ["complete codex context", "complete claude context"]
    assert len(set(working_directories)) == 1
    codex_command, claude_command = commands
    assert codex_command[:2] == ["codex", "exec"]
    assert codex_command[codex_command.index("--sandbox") + 1] == "read-only"
    assert "--ephemeral" in codex_command
    assert "--ignore-user-config" in codex_command
    assert "resume" not in codex_command
    assert "workspace-write" not in codex_command
    assert claude_command[claude_command.index("--tools") + 1] == ""
    assert "--resume" not in claude_command
    assert "--permission-mode" not in claude_command
    assert "bypassPermissions" not in claude_command


def test_held_out_summary_includes_error(tmp_path: Path) -> None:
    import lmp.runtime.test_data as test_data

    paths = Paths(
        root=tmp_path / "missing-repo",
        domain_name="d",
        run_root=tmp_path / "runs",
        run_id="error",
    )
    paths.output_dir.mkdir(parents=True)
    shared: dict[str, Any] = {"paths": paths, "config": RunConfig("d")}

    result = test_data.generate_test_data(shared)

    assert result[Keys.STATUS] == HeldOutStatus.ERROR
    summary = (paths.test_data_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Error | held-out test-data setup failed:" in summary


def test_standalone_config_reuses_previous_limits(tmp_path: Path) -> None:
    import lmp.runtime.test_data as test_data

    run_dir = tmp_path / "runs" / "d" / "run"
    args = test_data.parse_args(
        ["--run-dir", str(run_dir), "--test-data-batch-size", "7"]
    )
    config = test_data.standalone_config(
        args,
        domain_name="d",
        previous_result={
            Keys.TARGET_COUNT: 31,
            Keys.TEST_DATA_BATCH_SIZE: 9,
            Keys.MAX_TEST_DATA_ITERS: 6,
        },
        run_dir=run_dir,
    )

    assert config.test_data_target_tasks == 31
    assert config.test_data_batch_size == 7
    assert config.test_data_max_iters == 6


def test_standalone_generator_cap_uses_latest_executed_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import lmp.runtime.test_data as test_data

    run_dir = tmp_path / "runs" / "d" / "run"
    (run_dir / "failure").mkdir(parents=True)
    (run_dir / "failure" / "result.json").write_text(
        json.dumps(
            {
                Keys.DOMAIN: "d",
                Keys.FAILURE: None,
                Keys.METRICS: {Keys.DONE_REASON: "generator_cap"},
            }
        ),
        encoding="utf-8",
    )
    initialize = run_dir / "initialize"
    initialize.mkdir()
    (initialize / "generator.py").write_text("def make_problem(): ...\n")
    candidates = [
        run_dir
        / "generator"
        / f"cycle_{cycle:03d}"
        / "refinement_001"
        / "execute"
        / "trials"
        / "trial_001"
        / "module_program.txt"
        for cycle in (1, 2)
    ]
    for cycle, candidate in enumerate(candidates, 1):
        candidate.parent.mkdir(parents=True)
        candidate.write_text(f"(:program p{cycle})\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    def regenerate(shared: dict[str, Any]) -> JsonObject:
        captured.update(shared)
        return {Keys.STATUS: HeldOutStatus.COMPLETE}

    def validate(_config: RunConfig) -> None:
        return None

    monkeypatch.setattr(RunConfig, "validate", validate)
    monkeypatch.setattr(test_data, "generate_test_data", regenerate)

    assert test_data.main(["--run-dir", str(run_dir)]) == 0
    assert captured["winner_module_program_path"] == str(candidates[-1])

    paths = cast(Paths, captured["paths"])
    paths.finalize_dir.mkdir(exist_ok=True)
    paths.final_module_program.write_text("(:program winner)\n", encoding="utf-8")
    captured.clear()
    assert test_data.main(["--run-dir", str(run_dir)]) == 0
    assert captured["winner_module_program_path"] == str(paths.final_module_program)


def test_standalone_archives_incomplete_and_refuses_complete(tmp_path: Path) -> None:
    import lmp.runtime.test_data as test_data

    test_data_dir = tmp_path / "finalize" / "test_data"
    test_data_dir.mkdir(parents=True)
    (test_data_dir / "result.json").write_text(
        json.dumps({Keys.STATUS: HeldOutStatus.INCOMPLETE}), encoding="utf-8"
    )
    (tmp_path / "finalize" / "test_data.previous_001").mkdir()

    archive = test_data.archive_test_data(test_data_dir)

    assert archive == tmp_path / "finalize" / "test_data.previous_002"
    assert archive is not None
    assert archive.is_dir()
    test_data_dir.mkdir()
    (test_data_dir / "result.json").write_text(
        json.dumps({Keys.STATUS: HeldOutStatus.COMPLETE}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="already complete"):
        test_data.archive_test_data(test_data_dir)

    (test_data_dir / "result.json").write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without a valid result"):
        test_data.archive_test_data(test_data_dir)


@pytest.mark.parametrize(
    ("generated_status", "expected_exit"),
    ((HeldOutStatus.COMPLETE, 0), (HeldOutStatus.ERROR, 2)),
)
def test_standalone_main_archives_then_regenerates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    generated_status: HeldOutStatus,
    expected_exit: int,
) -> None:
    import lmp.runtime.test_data as test_data

    run_dir = tmp_path / "runs" / "d" / "run"
    finalize = run_dir / "finalize"
    test_data_dir = finalize / "test_data"
    test_data_dir.mkdir(parents=True)
    (finalize / "result.json").write_text(
        json.dumps(
            {
                Keys.DOMAIN: "d",
                Keys.FAILURE: None,
                Keys.METRICS: {Keys.DONE_REASON: "success"},
            }
        ),
        encoding="utf-8",
    )
    (test_data_dir / "result.json").write_text(
        json.dumps({Keys.STATUS: HeldOutStatus.INCOMPLETE}), encoding="utf-8"
    )

    def validate(_config: RunConfig) -> None:
        return None

    def standalone_shared(_run_dir: Path, _config: RunConfig) -> dict[str, Any]:
        return {}

    def regenerate(_shared: dict[str, Any]) -> JsonObject:
        assert not test_data_dir.exists()
        test_data_dir.mkdir()
        return {Keys.STATUS: generated_status}

    monkeypatch.setattr(RunConfig, "validate", validate)
    monkeypatch.setattr(test_data, "_standalone_shared", standalone_shared)
    monkeypatch.setattr(test_data, "generate_test_data", regenerate)

    exit_code = test_data.main(["--run-dir", str(run_dir)])

    assert exit_code == expected_exit
    assert test_data_dir.is_dir()
    assert (finalize / "test_data.previous_001" / "result.json").is_file()


def test_held_out_agent_failure_stops_after_one_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import lmp.runtime.test_data as test_data

    class MinimalPaths:
        output_dir = tmp_path / "run"
        test_data_dir = output_dir / "finalize" / "test_data"
        domain_pddl = tmp_path / "domain.pddl"
        generator_py = tmp_path / "generator.py"

    MinimalPaths.output_dir.mkdir(parents=True)
    MinimalPaths.domain_pddl.write_text("(define (domain d))\n", encoding="utf-8")
    MinimalPaths.generator_py.write_text(
        "def make_problem(size=1): ...\n", encoding="utf-8"
    )
    winner = tmp_path / "winner.txt"
    winner.write_text("(:program (:modules))\n", encoding="utf-8")
    calls = 0

    def fail_agent(*_args: object, **_kwargs: object) -> AgentResult:
        nonlocal calls
        calls += 1
        raise RuntimeError("backend exited 1")

    monkeypatch.setattr(test_data, "run_read_only_agent", fail_agent)
    result = test_data.generate_test_data(
        {
            "paths": MinimalPaths(),
            "config": RunConfig("d", test_data_max_iters=5),
            "winner_module_program_path": str(winner),
            "train_batches": [],
        }
    )

    assert calls == 1
    assert result[Keys.STATUS] == HeldOutStatus.ERROR
