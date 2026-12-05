from __future__ import annotations

from pathlib import Path

from lmp.runtime.harness.agent import AgentResult
from lmp.runtime.mcp import ToolError


def _seed_candidate(shared, key: str):
    path = shared["paths"].output_dir / "candidate.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("broken", encoding="utf-8")
    shared[key] = str(path)
    shared["generator"].setdefault("ws", shared["paths"].workspace_dir("generator"))
    shared["adversary"].setdefault("ws", shared["paths"].workspace_dir("adversary"))
    shared["generator"]["ws"].mkdir(parents=True, exist_ok=True)
    shared["adversary"]["ws"].mkdir(parents=True, exist_ok=True)
    return path


def test_generator_reformat_parse_error_routes_to_repair(shared, monkeypatch):
    from lmp.flow.reformat import runtime as reformat_runtime
    from lmp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_module_program_path")
    shared["config"].syntax_repair_max_attempts = 0

    def fail(_shared, _domain_file, _module_program_file, _output_dir):
        raise ToolError(["reformat"], 1, "parse failed near token")

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", fail)
    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "parse_error"
    assert shared["syntax_error"] == "parse failed near token"
    assert "parse failed" in shared["generator"]["last_ce_traces"]


def test_generator_reformat_parse_error_replaces_previous_diagnosis(shared, monkeypatch):
    from lmp.flow.reformat import runtime as reformat_runtime
    from lmp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_module_program_path")
    shared["config"].syntax_repair_max_attempts = 0
    shared["generator"]["last_ce_traces"] = "old parse error"

    def fail(_shared, _domain_file, _module_program_file, _output_dir):
        raise ToolError(["reformat"], 1, "new parse error")

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", fail)
    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "parse_error"
    assert shared["generator"]["last_ce_traces"] == "new parse error"


def test_adversary_reformat_parse_error_sets_parse_counterexample(shared, monkeypatch):
    from lmp.flow.reformat import runtime as reformat_runtime
    from lmp.flow.reformat.node import AdversaryReformatNode

    _seed_candidate(shared, "current_module_program_path")
    shared["config"].syntax_repair_max_attempts = 0

    def fail(_shared, _domain_file, _module_program_file, _output_dir):
        raise ToolError(["reformat"], 1, "parse failed near token")

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", fail)
    node = AdversaryReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "parse_error"
    assert shared["last_counterexample"]["category"] == "parse_error"
    assert shared["last_counterexample"]["detail"] == "syntax validation failed"


def test_reformat_success_uses_node_local_output(shared, monkeypatch):
    from lmp.flow.reformat import runtime as reformat_runtime
    from lmp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_module_program_path")
    calls = []

    candidate = Path(shared["current_module_program_path"])
    shared["current_module_program_text"] = "raw compact"

    def ok(_shared, _domain_file, module_program_file, output_dir):
        calls.append({"args": {"module_program_file": str(module_program_file), "output_dir": str(output_dir)}})
        candidate.write_text("formatted canonical\n", encoding="utf-8")
        return {"primary": {"successful": True}}

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", ok)
    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "ok"
    assert calls
    assert str(calls[0]["args"].get("output_dir", "")).endswith("generator/cycle_001/refinement_001/reformat/checks/check_001")
    if "output_dir" in calls[0]["args"]:
        assert Path(calls[0]["args"]["output_dir"]).is_relative_to(shared["paths"].output_dir)
    assert shared["current_module_program_text"] == "formatted canonical\n"
    assert (shared["generator"]["ws"] / "module_program.txt").read_text(encoding="utf-8") == "formatted canonical\n"


def test_reformat_syntax_repair_edits_attempt_local_scratch(shared, monkeypatch):
    from lmp.flow.reformat import repair as reformat_repair
    from lmp.flow.reformat import runtime as reformat_runtime
    from lmp.flow.reformat.node import GeneratorReformatNode

    candidate = _seed_candidate(shared, "current_module_program_path")
    candidate.write_text("broken", encoding="utf-8")
    shared["current_module_program_text"] = "broken"
    shared["config"].syntax_repair_max_attempts = 1
    shared["config"].agent_session = False
    shared["generator"]["session_id"] = "existing"
    calls = []
    repair_sessions = []

    def invoke(_shared, _domain_file, module_program_file, output_dir):
        calls.append({"args": {"module_program_file": str(module_program_file), "output_dir": str(output_dir)}})
        module_program = Path(module_program_file)
        if module_program.name == "policy.scratch.txt":
            assert module_program.read_text(encoding="utf-8") == "fixed\n"
            module_program.write_text("formatted fixed\n", encoding="utf-8")
            return {"primary": {"successful": True}}
        raise ToolError(["reformat"], 1, "parse failed near token")

    def repair_agent(workspace, prompt, config, timeout, session_id=None):
        repair_sessions.append(session_id)
        scratch = Path(workspace) / "policy.scratch.txt"
        scratch.write_text("fixed\n", encoding="utf-8")
        return AgentResult(
            text="edited policy.scratch.txt",
            raw="edited policy.scratch.txt",
            prompt=prompt,
            backend="test",
            model=None,
            returncode=0,
            duration_s=0.0,
        )

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", invoke)
    monkeypatch.setattr(reformat_repair, "run_workspace_agent", repair_agent)
    shared["generator"]["preamble"] = "DO NOT LEAK INTO REPAIR PROMPT"

    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "ok"
    node_dir = Path(shared["current_node_output_dir"])
    attempt_dir = node_dir / "repair_attempt_001"
    assert (attempt_dir / "module_program.input.txt").read_text(encoding="utf-8") == "broken"
    assert (attempt_dir / "policy.scratch.txt").read_text(encoding="utf-8") == "formatted fixed\n"
    assert (attempt_dir / "policy.diff").exists()
    repair_prompt = (attempt_dir / "repair.prompt.md").read_text(encoding="utf-8")
    assert "policy.scratch.txt" in repair_prompt
    assert "Do not create your own retry loop" in repair_prompt
    assert "Do not run shell commands" in repair_prompt
    assert (attempt_dir / "repair.response.txt").read_text(encoding="utf-8") == "edited policy.scratch.txt"
    assert "DO NOT LEAK INTO REPAIR PROMPT" not in shared["generator"]["last_result"].prompt
    assert repair_sessions == [None]
    assert shared["generator"]["session_id"] == "existing"
    assert str(calls[1]["args"]["output_dir"]).endswith("repair_attempt_001/check")
    assert (attempt_dir / "check" / "module_program.repaired.txt").read_text(encoding="utf-8") == "formatted fixed\n"

    promoted = attempt_dir / "check" / "module_program.repaired.txt"
    assert promoted.read_text(encoding="utf-8") == "formatted fixed\n"
    assert shared["current_module_program_path"] == promoted
    assert not (node_dir / "checks").exists()
    assert shared["generator"]["ws"].joinpath("module_program.txt").read_text(encoding="utf-8") == "formatted fixed\n"


def test_reformat_syntax_repair_failure_does_not_promote_scratch(shared, monkeypatch):
    from lmp.flow.reformat import repair as reformat_repair
    from lmp.flow.reformat import runtime as reformat_runtime
    from lmp.flow.reformat.node import GeneratorReformatNode

    candidate = _seed_candidate(shared, "current_module_program_path")
    candidate.write_text("broken", encoding="utf-8")
    shared["current_module_program_text"] = "broken"
    shared["config"].syntax_repair_max_attempts = 1
    calls = []

    def invoke(_shared, _domain_file, module_program_file, output_dir):
        calls.append({"args": {"module_program_file": str(module_program_file), "output_dir": str(output_dir)}})
        raise ToolError(["reformat"], 1, "still parse failed")

    def repair_agent(workspace, prompt, config, timeout, session_id=None):
        Path(workspace, "policy.scratch.txt").write_text("still broken\n", encoding="utf-8")
        return AgentResult(
            text="edited policy.scratch.txt",
            raw="edited policy.scratch.txt",
            prompt=prompt,
            backend="test",
            model=None,
            returncode=0,
            duration_s=0.0,
        )

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", invoke)
    monkeypatch.setattr(reformat_repair, "run_workspace_agent", repair_agent)

    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "parse_error"
    node_dir = Path(shared["current_node_output_dir"])
    assert len(calls) == 2
    assert str(calls[1]["args"]["output_dir"]).endswith("repair_attempt_001/check")
    assert (node_dir / "repair_attempt_001" / "policy.scratch.txt").read_text(encoding="utf-8") == "still broken\n"
    assert not (node_dir / "checks").exists()
    assert not (node_dir / "repair_attempt_001" / "check" / "module_program.repaired.txt").exists()
    assert shared["current_module_program_path"] == str(candidate)
    assert shared["current_module_program_text"] == "broken"
    assert not shared["generator"]["ws"].joinpath("module_program.txt").exists()
    log = shared["paths"].run_log.read_text(encoding="utf-8")
    assert log.count("Generator Reformat: Retrying") == 1
    assert "Generator Reformat: Rejected" in log
    assert "Next: Return the final syntax failure to reformat routing." in log
    assert "Next: Try the next bounded repair." not in log


def test_final_repair_agent_failure_is_terminal_in_log(shared, monkeypatch):
    from lmp.flow.reformat import runtime as reformat_runtime
    from lmp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_module_program_path")
    shared["config"].syntax_repair_max_attempts = 1

    def fail(_shared, _domain_file, _module_program_file, _output_dir):
        raise ToolError(["reformat"], 1, "parse failed near token")

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", fail)
    monkeypatch.setattr(
        reformat_runtime,
        "run_syntax_repair",
        lambda *_args, **_kwargs: {"ok": False, "error": "repair agent left an empty candidate"},
    )

    node = GeneratorReformatNode()
    result = node.exec(node.prep(shared))

    assert result["ok"] is False
    log = shared["paths"].run_log.read_text(encoding="utf-8")
    assert log.count("Generator Reformat: Retrying") == 1
    assert "Generator Reformat: Rejected" in log
    assert "Outcome: repair agent left an empty candidate" in log
    assert "Next: Return the final syntax failure to reformat routing." in log
    assert "Next: Try the next bounded repair." not in log
