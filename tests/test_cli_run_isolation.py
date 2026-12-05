from __future__ import annotations

import importlib

import pytest


def test_parse_args_defaults_to_unique_runs_directory(monkeypatch):
    main = importlib.import_module("lmp.runtime.main")
    monkeypatch.setattr(main.time, "strftime", lambda _fmt: "20300102-030405")
    monkeypatch.setattr(main.os, "getpid", lambda: 12345)

    config = main.parse_args(["--domain_name", "gripper"])

    assert config.run_root == "runs"
    assert config.run_id == "20300102-030405-12345"


def test_parse_args_accepts_all_sol_reasoning_efforts():
    from lmp.runtime.config import CODEX_REASONING_EFFORTS
    from lmp.runtime.main import parse_args

    for effort in CODEX_REASONING_EFFORTS:
        config = parse_args([
            "--domain_name", "gripper", "--backend", "codex",
            "--reasoning_effort", effort,
        ])
        assert config.reasoning_effort == effort

    config = parse_args([
        "--domain_name", "gripper", "--backend", "codex",
        "--reasoning-effort", "low",
    ])
    assert config.reasoning_effort == "low"


def test_parse_args_preserves_explicit_run_root_and_run_id(monkeypatch, tmp_path):
    main = importlib.import_module("lmp.runtime.main")
    monkeypatch.setattr(main.time, "strftime", lambda _fmt: "unused")
    monkeypatch.setattr(main.os, "getpid", lambda: 999)

    config = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])

    assert config.run_root == str(tmp_path / "runs")
    assert config.run_id == "manual"


def test_stability_harness_launches_runtime_main(monkeypatch, tmp_path):
    from types import SimpleNamespace

    stability = importlib.import_module("lmp.runtime.stability")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=1, stderr="no result")

    monkeypatch.setattr(stability.subprocess, "run", fake_run)
    args = SimpleNamespace(
        domain_name="gripper",
        backend="claude",
        run_root=str(tmp_path / "runs"),
        run_watchdog_s=1.0,
        run_max_node_steps=2,
        model=None,
        reasoning_effort=None,
        agent_dry_run_dir=None,
        harness_timeout_s=5.0,
    )

    rec = stability._run_once(args, "rid")

    assert calls[0][0].endswith("learn-module-programs")
    assert "-m" not in calls[0]
    assert rec["result"]["failure"]["type"] == "NoResultJson"


def test_stability_harness_forwards_codex_model_configuration(monkeypatch, tmp_path):
    from types import SimpleNamespace

    stability = importlib.import_module("lmp.runtime.stability")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=1, stderr="no result")

    monkeypatch.setattr(stability.subprocess, "run", fake_run)
    args = SimpleNamespace(
        domain_name="gripper",
        backend="codex",
        run_root=str(tmp_path / "runs"),
        run_watchdog_s=1.0,
        run_max_node_steps=2,
        model="gpt-5.6-sol",
        reasoning_effort="low",
        agent_dry_run_dir=None,
        harness_timeout_s=5.0,
    )

    stability._run_once(args, "rid")

    assert ["--model", "gpt-5.6-sol"] == calls[0][
        calls[0].index("--model") : calls[0].index("--model") + 2
    ]
    assert ["--reasoning_effort", "low"] == calls[0][
        calls[0].index("--reasoning_effort") :
        calls[0].index("--reasoning_effort") + 2
    ]


def test_stability_report_json_is_newline_terminated(monkeypatch, tmp_path):
    from types import SimpleNamespace

    stability = importlib.import_module("lmp.runtime.stability")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=1, stderr="no result")

    monkeypatch.setattr(stability.subprocess, "run", fake_run)
    report = tmp_path / "report.json"

    rc = stability.main([
        "--domain_name", "gripper",
        "--runs", "1",
        "--report", str(report),
    ])

    assert rc == 1
    text = report.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert '"report_path"' in text
    command = calls[0]
    assert command[command.index("--backend") + 1] == "codex"
    assert command[command.index("--run_root") + 1] == "runs"
    assert command[command.index("--run_watchdog_s") + 1] == "3000.0"
    assert command[command.index("--run_max_node_steps") + 1] == "5000"
    assert "--model" not in command
    assert "--reasoning_effort" not in command


@pytest.mark.parametrize(
    ("generator_flag", "adversary_flag"),
    (
        ("--generator_max_iters", "--adversary_max_iters"),
        ("--generator-max-iters", "--adversary-max-iters"),
    ),
)
def test_stability_cli_accepts_phase_limit_aliases(
    monkeypatch,
    tmp_path,
    generator_flag,
    adversary_flag,
):
    from types import SimpleNamespace

    stability = importlib.import_module("lmp.runtime.stability")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=1, stderr="no result")

    monkeypatch.setattr(stability.subprocess, "run", fake_run)
    report = tmp_path / f"{generator_flag[2:]}.json"

    assert stability.main(
        [
            "--domain_name",
            "gripper",
            generator_flag,
            "7",
            adversary_flag,
            "8",
            "--report",
            str(report),
        ]
    ) == 1
    command = calls[0]
    assert command[command.index("--generator_max_iters") + 1] == "7"
    assert command[command.index("--adversary_max_iters") + 1] == "8"


def test_init_shared_allocates_fresh_directory_for_reused_run_id(tmp_path):
    shared_mod = importlib.import_module("lmp.runtime.shared")
    main = importlib.import_module("lmp.runtime.main")

    cfg1 = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])
    cfg2 = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])

    shared1 = shared_mod.init_shared(cfg1)
    shared2 = shared_mod.init_shared(cfg2)

    assert shared1["paths"].output_dir == tmp_path / "runs" / "gripper" / "manual"
    assert shared2["paths"].output_dir == tmp_path / "runs" / "gripper" / "manual-002"
    assert cfg1.run_id == "manual"
    assert cfg2.run_id == "manual-002"
    assert shared1["paths"].result_json != shared2["paths"].result_json
    assert not (shared1["paths"].output_dir / "agent_transcripts.jsonl").exists()
    assert not (shared2["paths"].output_dir / "agent_transcripts.jsonl").exists()
    assert shared1["paths"].workspace_dir("generator") == shared1["paths"].side_dir("generator") / "workspace"
    assert shared1["paths"].workspace_dir("adversary") == shared1["paths"].side_dir("adversary") / "workspace"
    assert shared1["paths"].agent_side_log("generator").exists()
    assert shared1["paths"].agent_side_log("adversary").exists()
    assert shared2["paths"].agent_side_log("generator").exists()
    assert shared2["paths"].agent_side_log("adversary").exists()
    assert not (shared1["paths"].output_dir / "agent.log").exists()
    assert not (shared2["paths"].output_dir / "agent.log").exists()


def test_stability_result_path_resolves_allocated_suffix(tmp_path):
    from types import SimpleNamespace

    stability = importlib.import_module("lmp.runtime.stability")
    args = SimpleNamespace(domain_name="gripper", run_root=str(tmp_path / "runs"))

    requested = tmp_path / "runs" / "gripper" / "manual"
    allocated = tmp_path / "runs" / "gripper" / "manual-002"
    requested.mkdir(parents=True)
    allocated.mkdir(parents=True)
    (allocated / "finalize").mkdir()
    (allocated / "finalize" / "result.json").write_text("{}")

    assert stability._result_path(args, "manual") == allocated / "finalize" / "result.json"



def test_stability_default_report_path_uses_reserved_directory(tmp_path):
    from types import SimpleNamespace

    stability = importlib.import_module("lmp.runtime.stability")
    args = SimpleNamespace(domain_name="gripper", run_root=str(tmp_path / "runs"))

    first = stability._default_report_path(args, "batch")
    second = stability._default_report_path(args, "batch")

    assert first == tmp_path / "runs" / "gripper" / "stability_batch" / "report.json"
    assert second == tmp_path / "runs" / "gripper" / "stability_batch-002" / "report.json"
    assert first.parent.is_dir()
    assert second.parent.is_dir()


def test_write_result_reports_effective_run_directory(tmp_path):
    shared_mod = importlib.import_module("lmp.runtime.shared")
    main = importlib.import_module("lmp.runtime.main")

    cfg = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])
    shared = shared_mod.init_shared(cfg)
    shared["done_reason"] = "success"

    result = shared_mod.write_result(shared, None)

    assert result["run_id"] == "manual"
    assert result["output_dir"] == str(tmp_path / "runs" / "gripper" / "manual")
    result_text = shared["paths"].result_json.read_text(encoding="utf-8")
    assert result["output_dir"] in result_text
    assert result_text.endswith("\n")


def test_run_flow_records_tool_error_artifact_dir(monkeypatch, tmp_path):
    main = importlib.import_module("lmp.runtime.main")
    mcp = importlib.import_module("lmp.runtime.mcp")

    artifact_dir = tmp_path / "runs" / "gripper" / "manual" / "_mcp_invocations" / "failed"

    class FailingFlow:
        def run(self, shared):
            shared["current_phase"] = "unit:tool"
            raise mcp.ToolError(["runir.unit.fail"], 7, "bad stderr", artifact_dir)

    monkeypatch.setattr(main, "build_flow", lambda _config: FailingFlow())
    cfg = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])

    result = main.run_flow(cfg)

    assert result["failure"]["type"] == "ToolError"
    assert result["failure"]["phase"] == "unit:tool"
    assert result["failure"]["artifact_dir"] == str(artifact_dir)
    assert result["failure"]["artifact_dir"] in result["failure"]["message"]

def test_run_identifiers_reject_path_segments(tmp_path):
    paths_mod = importlib.import_module("lmp.runtime.paths")
    main = importlib.import_module("lmp.runtime.main")

    with pytest.raises(ValueError, match="domain_name"):
        paths_mod.make_paths("../gripper", run_root=tmp_path / "runs", run_id="manual")

    cfg = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "../escape",
        "--agent-dry-run-dir", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="run_id"):
        cfg.validate()

    assert not (tmp_path / "escape").exists()
