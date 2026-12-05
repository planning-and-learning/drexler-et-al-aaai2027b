from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lmp.runtime import mcp


def _config(tmp_path):
    return SimpleNamespace(
        domain_name="gripper",
        run_root=str(tmp_path / "runs"),
        run_id="unit",
        python="python",
        output_format="psv",
    )


def test_invoke_mcp_writes_invocation_artifacts_under_tool_output(monkeypatch, tmp_path):
    config = _config(tmp_path)
    tool_output = tmp_path / "runs" / "gripper" / "unit" / "tool-output"

    def fake_run(cmd, **kwargs):
        result_path = cmd[cmd.index("--result-json") + 1]
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump({"primary": {"successful": True}, "items": []}, fh)
        return SimpleNamespace(returncode=0, stdout="tool stdout", stderr="tool stderr")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    result = mcp.invoke_mcp(
        repo_name="runir-mcp",
        module="pyrunir_mcp.invoke",
        tool="runir.unit.fake_tool",
        args={"output_dir": str(tool_output), "value": 1},
        config=config,
        timeout=3.0,
    )

    assert result["primary"]["successful"] is True
    invocations = list((tool_output / "_mcp_invocations").iterdir())
    assert len(invocations) == 1
    invocation = invocations[0]
    assert (invocation / "cmd.json").is_file()
    assert json.loads((invocation / "result.json").read_text(encoding="utf-8"))["primary"]["successful"] is True
    assert (invocation / "stdout.txt").read_text(encoding="utf-8") == "tool stdout"
    assert (invocation / "stderr.txt").read_text(encoding="utf-8") == "tool stderr"
    cmd = json.loads((invocation / "cmd.json").read_text(encoding="utf-8"))
    assert cmd["args"]["output_dir"] == str(tool_output)
    assert cmd["mcp_roles"] == {"PYTYR_MCP_ROLE": "planning"}

    assert "runir-mcp/.venv" not in " ".join(cmd["cmd"])
    assert "tyr-mcp/.venv" not in " ".join(cmd["cmd"])
    assert cmd["cmd"][0] in {"pytyr-mcp-invoke", "python"}
    assert cmd["result_json"] == str(invocation / "result.json")


def test_invocation_artifact_writers_are_exclusive(tmp_path):
    text_path = tmp_path / "stdout.txt"
    json_path = tmp_path / "cmd.json"

    mcp._write_text(text_path, "first")
    mcp._write_json(json_path, {"first": True})

    with pytest.raises(FileExistsError):
        mcp._write_text(text_path, "second")
    with pytest.raises(FileExistsError):
        mcp._write_json(json_path, {"second": True})

    assert text_path.read_text(encoding="utf-8") == "first"
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"first": True}


def test_invoke_mcp_requires_node_local_output_dir(monkeypatch, tmp_path):
    config = _config(tmp_path)

    def fake_run(cmd, **kwargs):
        raise AssertionError("subprocess should not run without output_dir")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    with pytest.raises(ValueError) as excinfo:
        mcp.invoke_mcp(
            repo_name="tyr-mcp",
            module="pytyr_mcp.invoke",
            tool="tyr.unit.describe",
            args={"domain_name": "gripper"},
            config=config,
            timeout=1.0,
        )

    assert "node-local output_dir" in str(excinfo.value)
    assert not (tmp_path / "runs" / "gripper" / "unit" / "_mcp_invocations").exists()

def test_pythonpath_preserves_existing_value(monkeypatch, tmp_path):
    config = _config(tmp_path)
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["env"] = kwargs["env"]
        result_path = cmd[cmd.index("--result-json") + 1]
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump({"primary": {"successful": True}, "items": []}, fh)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setenv("PYTHONPATH", "/existing/path")
    monkeypatch.setattr(mcp, "_mcp_command_prefix", lambda *args: (["python", "-m", "fake"], "/repo/src"))
    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    mcp.invoke_mcp(
        repo_name="runir-mcp",
        module="pyrunir_mcp.invoke",
        tool="runir.unit.fake_tool",
        args={"output_dir": str(tmp_path / "runs" / "gripper" / "unit" / "tool-output")},
        config=config,
        timeout=3.0,
    )

    assert captured["env"]["PYTHONPATH"] == f"/repo/src{mcp.os.pathsep}/existing/path"
    assert captured["env"]["PYTYR_MCP_ROLE"] == "planning"


def test_invoke_mcp_failure_keeps_stdout_and_stderr(monkeypatch, tmp_path):
    config = _config(tmp_path)
    tool_output = tmp_path / "runs" / "gripper" / "unit" / "tool-output"

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=7, stdout="bad stdout", stderr="bad stderr")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    with pytest.raises(mcp.ToolError) as excinfo:
        mcp.invoke_mcp(
            repo_name="runir-mcp",
            module="pyrunir_mcp.invoke",
            tool="runir.unit.fail",
            args={"output_dir": str(tool_output)},
            config=config,
            timeout=1.0,
        )

    assert "artifact_dir=" in str(excinfo.value)
    assert "bad stderr" in str(excinfo.value)

    invocations = list((tool_output / "_mcp_invocations").iterdir())
    assert len(invocations) == 1
    invocation = invocations[0]
    assert excinfo.value.artifact_dir == invocation
    assert (invocation / "stdout.txt").read_text(encoding="utf-8") == "bad stdout"
    assert (invocation / "stderr.txt").read_text(encoding="utf-8") == "bad stderr"
    cmd = json.loads((invocation / "cmd.json").read_text(encoding="utf-8"))
    assert cmd["artifact_dir"] == str(invocation)


def test_timeout_keeps_invocation_artifacts(monkeypatch, tmp_path):
    config = _config(tmp_path)
    tool_output = tmp_path / "runs" / "gripper" / "unit" / "tool-output"

    def fake_run(cmd, **kwargs):
        raise mcp.subprocess.TimeoutExpired(cmd, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    with pytest.raises(mcp.ToolError) as excinfo:
        mcp.invoke_mcp(
            repo_name="runir-mcp",
            module="pyrunir_mcp.invoke",
            tool="runir.unit.timeout",
            args={"output_dir": str(tool_output)},
            config=config,
            timeout=2.5,
        )

    assert "timed out after 2.5s" in str(excinfo.value)
    invocations = list((tool_output / "_mcp_invocations").iterdir())
    assert len(invocations) == 1
    invocation = invocations[0]
    assert excinfo.value.artifact_dir == invocation
    assert (invocation / "stdout.txt").read_text(encoding="utf-8") == ""
    assert (invocation / "stderr.txt").read_text(encoding="utf-8") == "timed out after 2.5s"
    cmd = json.loads((invocation / "cmd.json").read_text(encoding="utf-8"))
    assert cmd["tool"] == "runir.unit.timeout"
    assert cmd["artifact_dir"] == str(invocation)


def test_successful_invocation_moves_artifacts_to_returned_output_dir(monkeypatch, tmp_path):
    config = _config(tmp_path)
    requested_output = tmp_path / "runs" / "gripper" / "unit" / "tool-output"
    actual_output = requested_output / "run-002"

    def fake_run(cmd, **kwargs):
        result_path = cmd[cmd.index("--result-json") + 1]
        actual_output.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump({"primary": {"successful": True}, "items": [], "output_dir": str(actual_output)}, fh)
        return SimpleNamespace(returncode=0, stdout="tool stdout", stderr="tool stderr")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    result = mcp.invoke_mcp(
        repo_name="runir-mcp",
        module="pyrunir_mcp.invoke",
        tool="runir.unit.fake_tool",
        args={"output_dir": str(requested_output)},
        config=config,
        timeout=3.0,
    )

    assert result["output_dir"] == str(actual_output)
    assert not (requested_output / "_mcp_invocations").exists()
    invocations = list((actual_output / "_mcp_invocations").iterdir())
    assert len(invocations) == 1
    invocation = invocations[0]
    assert (invocation / "result.json").is_file()
    assert (invocation / "stdout.txt").read_text(encoding="utf-8") == "tool stdout"
    cmd = json.loads((invocation / "cmd.json").read_text(encoding="utf-8"))
    assert cmd["args"]["output_dir"] == str(requested_output)
    assert cmd["result_json"] == str(invocation / "result.json")
    assert cmd["artifact_dir"] == str(invocation)
    assert cmd["executed_result_json"].startswith(str(requested_output / "_mcp_invocations"))


def test_returned_output_dir_must_stay_under_invocation_base(monkeypatch, tmp_path):
    config = _config(tmp_path)
    requested_output = tmp_path / "runs" / "gripper" / "unit" / "tool-output"
    escaped_output = tmp_path / "elsewhere"

    def fake_run(cmd, **kwargs):
        result_path = cmd[cmd.index("--result-json") + 1]
        escaped_output.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump({"primary": {"successful": True}, "output_dir": str(escaped_output)}, fh)
        return SimpleNamespace(returncode=0, stdout="tool stdout", stderr="")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    with pytest.raises(mcp.ToolError) as excinfo:
        mcp.invoke_mcp(
            repo_name="runir-mcp",
            module="pyrunir_mcp.invoke",
            tool="runir.unit.fake_tool",
            args={"output_dir": str(requested_output)},
            config=config,
            timeout=3.0,
        )

    assert "outside requested output tree" in str(excinfo.value)
    invocations = list((requested_output / "_mcp_invocations").iterdir())
    assert len(invocations) == 1
    assert excinfo.value.artifact_dir == invocations[0]
    assert not (escaped_output / "_mcp_invocations").exists()


def test_requested_output_dir_must_stay_under_run_output(monkeypatch, tmp_path):
    config = _config(tmp_path)
    escaped_output = tmp_path / "outside-run"

    def fake_run(cmd, **kwargs):
        raise AssertionError("subprocess should not run for an invalid output_dir")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    with pytest.raises(ValueError) as excinfo:
        mcp.invoke_mcp(
            repo_name="runir-mcp",
            module="pyrunir_mcp.invoke",
            tool="runir.unit.fake_tool",
            args={"output_dir": str(escaped_output)},
            config=config,
            timeout=3.0,
        )

    assert "active run output directory" in str(excinfo.value)
    assert not (escaped_output / "_mcp_invocations").exists()

def test_successful_invocation_moves_artifacts_from_nested_artifacts_output_dir(monkeypatch, tmp_path):
    config = _config(tmp_path)
    requested_output = tmp_path / "runs" / "gripper" / "unit" / "tool-output"
    actual_output = requested_output / "nested-run"

    def fake_run(cmd, **kwargs):
        result_path = cmd[cmd.index("--result-json") + 1]
        actual_output.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump({
                "primary": {"successful": True},
                "items": [],
                "artifacts": {"output_dir": str(actual_output)},
            }, fh)
        return SimpleNamespace(returncode=0, stdout="tool stdout", stderr="")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    result = mcp.invoke_mcp(
        repo_name="runir-mcp",
        module="pyrunir_mcp.invoke",
        tool="runir.unit.fake_tool",
        args={"output_dir": str(requested_output)},
        config=config,
        timeout=3.0,
    )

    assert result["artifacts"]["output_dir"] == str(actual_output)
    assert not (requested_output / "_mcp_invocations").exists()
    invocations = list((actual_output / "_mcp_invocations").iterdir())
    assert len(invocations) == 1
    cmd = json.loads((invocations[0] / "cmd.json").read_text(encoding="utf-8"))
    assert cmd["artifact_dir"] == str(invocations[0])
    assert cmd["result_json"] == str(invocations[0] / "result.json")


def test_nested_artifacts_output_dir_must_stay_under_invocation_base(monkeypatch, tmp_path):
    config = _config(tmp_path)
    requested_output = tmp_path / "runs" / "gripper" / "unit" / "tool-output"
    escaped_output = tmp_path / "elsewhere"

    def fake_run(cmd, **kwargs):
        result_path = cmd[cmd.index("--result-json") + 1]
        escaped_output.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump({
                "primary": {"successful": True},
                "artifacts": {"output_dir": str(escaped_output)},
            }, fh)
        return SimpleNamespace(returncode=0, stdout="tool stdout", stderr="")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)

    with pytest.raises(mcp.ToolError) as excinfo:
        mcp.invoke_mcp(
            repo_name="runir-mcp",
            module="pyrunir_mcp.invoke",
            tool="runir.unit.fake_tool",
            args={"output_dir": str(requested_output)},
            config=config,
            timeout=3.0,
        )

    assert "outside requested output tree" in str(excinfo.value)
    invocations = list((requested_output / "_mcp_invocations").iterdir())
    assert len(invocations) == 1
    assert excinfo.value.artifact_dir == invocations[0]
    assert not (escaped_output / "_mcp_invocations").exists()



def test_relocate_invocation_dir_uses_suffix_when_target_name_exists(tmp_path):
    requested_output = tmp_path / "requested"
    actual_output = requested_output / "run-002"
    invocation = requested_output / "_mcp_invocations" / "stamp-pid-tool"
    invocation.mkdir(parents=True)
    (invocation / "result.json").write_text("{}\n", encoding="utf-8")
    (invocation / "cmd.json").write_text("{}\n", encoding="utf-8")
    occupied = actual_output / "_mcp_invocations" / invocation.name
    occupied.mkdir(parents=True)
    (occupied / "cmd.json").write_text("occupied\n", encoding="utf-8")

    relocated = mcp._relocate_invocation_dir(invocation, {"output_dir": str(actual_output)})

    assert relocated == actual_output / "_mcp_invocations" / "stamp-pid-tool-002"
    assert not invocation.exists()
    assert (relocated / "result.json").is_file()
    assert (occupied / "cmd.json").read_text(encoding="utf-8") == "occupied\n"
    cmd = json.loads((relocated / "cmd.json").read_text(encoding="utf-8"))
    assert cmd["artifact_dir"] == str(relocated)
    assert cmd["result_json"] == str(relocated / "result.json")
    assert cmd["executed_result_json"].endswith("requested/_mcp_invocations/stamp-pid-tool/result.json")
