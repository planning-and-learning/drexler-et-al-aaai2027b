from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmp.flow.initialize.node import InitializeNode
from lmp.runtime.harness import agent as agent_mod


def test_codex_workspace_agent_uses_external_last_message_file(monkeypatch, run_config, tmp_path):
    run_config.backend = "codex"
    run_config.reasoning_effort = "low"
    monkeypatch.setenv("PYTYR_MCP_ROLE", "all")
    workspace = tmp_path / "run" / "generator"
    workspace.mkdir(parents=True)
    seen: list[Path] = []
    envs: list[dict[str, str]] = []
    cwds: list[Path] = []
    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1])
        seen.append(out)
        envs.append(kwargs["env"])
        cwds.append(Path(kwargs["cwd"]))
        out.write_text("workspace answer", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='{"thread_id":"s"}\n', stderr="")

    monkeypatch.setattr(agent_mod.subprocess, "run", fake_run)

    result = agent_mod.run_workspace_agent(workspace, "prompt", run_config, timeout=1.0)

    assert result.text == "workspace answer"
    assert seen and not seen[0].is_relative_to(workspace)
    assert not seen[0].exists()
    assert cwds == [workspace.resolve()]
    assert cmds[0][cmds[0].index("-C") + 1] == str(workspace.resolve())
    assert cmds[0][-4:] == [
        "-m", "gpt-5.6-sol",
        "-c", 'model_reasoning_effort="low"',
    ]
    path_prefix = envs[0]["PATH"].split(os.pathsep)[:1]
    assert path_prefix[0].endswith(".venv/bin")
    assert envs[0]["PYTYR_MCP_ROLE"] == "planning"
    assert "PYTYR_MCP_BENCHMARK_ROOT" not in envs[0]


def test_codex_resumed_workspace_agent_preserves_model_configuration(
    monkeypatch, run_config, tmp_path
):
    run_config.backend = "codex"
    run_config.reasoning_effort = "ultra"
    workspace = tmp_path / "run" / "generator"
    workspace.mkdir(parents=True)
    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1])
        out.write_text("workspace answer", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='{"thread_id":"resumed"}\n', stderr="")

    monkeypatch.setattr(agent_mod.subprocess, "run", fake_run)

    result = agent_mod.run_workspace_agent(
        workspace, "prompt", run_config, timeout=1.0, session_id="existing"
    )

    assert result.session_id == "resumed"
    assert cmds[0][:5] == ["codex", "exec", "resume", "existing", "--json"]
    assert "--sandbox" not in cmds[0]
    assert cmds[0][-4:] == [
        "-m", "gpt-5.6-sol",
        "-c", 'model_reasoning_effort="ultra"',
    ]


def test_codex_workspace_agent_raises_and_records_stderr(monkeypatch, run_config, tmp_path):
    run_config.backend = "codex"
    workspace = tmp_path / "run" / "generator"
    workspace.mkdir(parents=True)

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="bad codex invocation")

    monkeypatch.setattr(agent_mod.subprocess, "run", fake_run)

    with pytest.raises(agent_mod.AgentError, match="workspace session exited 1"):
        agent_mod.run_workspace_agent(workspace, "prompt", run_config, timeout=1.0)

    session = workspace / "session.jsonl"
    assert session.exists()
    assert "process.stderr" in session.read_text(encoding="utf-8")
    assert "bad codex invocation" in session.read_text(encoding="utf-8")


def test_initialize_writes_node_outputs_under_output_dir(monkeypatch, shared):
    seen: list[Path] = []
    output_dirs: list[Path] = []

    def fake_empty(_shared, _domain_file, module_program_file, output_dir):
        path = Path(module_program_file)
        seen.append(path)
        output_dirs.append(Path(output_dir))
        path.write_text("(:program (:features) (:rules))", encoding="utf-8")
        return {"primary": {"successful": True}, "items": []}

    def fake_describe(_domain_name):
        return {"primary": {"signature": "(num_couples: int, num_cars: int, num_places: int) -> str"}, "items": []}

    monkeypatch.setattr("lmp.flow.initialize.node.write_empty_module_program", fake_empty)
    monkeypatch.setattr("lmp.flow.initialize.node.describe_problem_generator", fake_describe)

    empty_path, text = InitializeNode().exec(shared)

    node_dir = shared["paths"].output_dir / "initialize"
    assert empty_path == node_dir / "empty_module_program.formatted.txt"
    assert "(:program" in text
    assert seen == [node_dir / "empty_module_program.formatted.txt"]
    assert output_dirs == [node_dir / "create_empty"]
    assert (node_dir / "empty_module_program.input.txt").exists()
    assert shared["generator_signature"].startswith("make_problem(num_couples")
    assert seen[0].exists()
