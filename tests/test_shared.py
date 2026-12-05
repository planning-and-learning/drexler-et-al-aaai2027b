"""Tests for the shared-store guards (watchdog, no-progress, timeouts)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, fields

import pytest

import lmp.flow.validation as validation_module
import lmp.runtime.phase_agent as phase_agent_module
from lmp.flow.contracts import BaseFlowShared
import lmp.runtime.shared as shared_module
from lmp.flow.validation import _remaining, _start_trial, _write_json_once
from lmp.runtime.phase_agent import workspace_timeout
from lmp.runtime.shared import (
    WatchdogStop,
    agent_timeout,
    collect_metrics,
    enter_phase,
    fresh_batch_name,
    note_failure_signature,
    write_final_module_program,
    write_module_program,
    write_transcript,
)


class TestNoteFailureSignature:
    def test_increment_on_repeat_then_trips_at_cap(self, shared):
        shared["config"].generator_max_repeat_failures = 3
        assert note_failure_signature(shared, "sig-a") is False  # 1
        assert note_failure_signature(shared, "sig-a") is False  # 2
        assert note_failure_signature(shared, "sig-a") is True   # 3 == cap
        assert shared["repeat_failures"] == 3

    def test_reset_on_changed_signature(self, shared):
        note_failure_signature(shared, "sig-a")
        note_failure_signature(shared, "sig-a")
        assert note_failure_signature(shared, "sig-b") is False
        assert shared["repeat_failures"] == 1
        assert shared["last_failure_sig"] == "sig-b"


class TestEnterPhase:
    def test_records_phase_and_increments_steps(self, shared):
        enter_phase(shared, "grow")
        assert shared["current_phase"] == "grow"
        assert shared["node_steps"] == 1

    def test_raises_on_node_step_cap(self, shared):
        shared["config"].run_max_node_steps = 2
        enter_phase(shared, "a")
        enter_phase(shared, "b")
        with pytest.raises(WatchdogStop):
            enter_phase(shared, "c")

    def test_raises_on_deadline(self, shared):
        shared["deadline"] = time.monotonic() - 1.0
        with pytest.raises(WatchdogStop):
            enter_phase(shared, "late")


class TestAgentTimeout:
    def test_unlimited_returns_configured(self, shared):
        shared["deadline"] = None
        assert agent_timeout(shared) == shared["config"].agent_timeout_s

    def test_clamped_to_remaining_budget(self, shared, monkeypatch):
        monkeypatch.setattr(shared_module.time, "monotonic", lambda: 100.0)
        shared["config"].agent_timeout_s = 1000.0
        shared["deadline"] = 110.0
        assert agent_timeout(shared) == 10.0

    def test_raises_after_deadline(self, shared, monkeypatch):
        monkeypatch.setattr(shared_module.time, "monotonic", lambda: 100.0)
        shared["deadline"] = 100.0
        with pytest.raises(WatchdogStop):
            agent_timeout(shared)


class TestWorkspaceTimeout:
    def test_zero_is_unbounded_without_run_deadline(self, run_config):
        run_config.agent_workspace_timeout_s = 0
        assert workspace_timeout(run_config, None) is None

    def test_clamped_to_remaining_budget(self, run_config, monkeypatch):
        monkeypatch.setattr(phase_agent_module.time, "monotonic", lambda: 100.0)
        run_config.agent_workspace_timeout_s = 1000.0
        assert workspace_timeout(run_config, 110.0) == 10.0

    def test_raises_after_deadline(self, run_config, monkeypatch):
        monkeypatch.setattr(phase_agent_module.time, "monotonic", lambda: 100.0)
        with pytest.raises(WatchdogStop):
            workspace_timeout(run_config, 100.0)


def test_validation_remaining_is_exact_and_strict(monkeypatch):
    monkeypatch.setattr(validation_module.time, "monotonic", lambda: 100.0)
    assert _remaining(None) is None
    assert _remaining(110.0) == 10.0
    with pytest.raises(WatchdogStop):
        _remaining(100.0)


def test_collect_metrics_shape(shared):
    shared["done_reason"] = "success"
    shared["module_program_index"] = 4
    m = collect_metrics(shared)
    for key in ("done_reason", "module_program_index", "gan_round", "patched",
                "node_steps", "proved_frontier", "executed_frontier",
                "n_train_batches", "n_agent_calls"):
        assert key in m
    assert m["done_reason"] == "success"
    assert m["n_train_batches"] == 0
    assert m["ablation"] == {
        "solution_witness": False,
        "witness_trace": False,
        "plan_trace": False,
        "successors": False,
        "termination_witness": False,
    }
    assert (
        "ablation: solution_witness=disabled witness_trace=disabled "
        "plan_trace=disabled successors=disabled termination_witness=disabled"
        in shared["paths"].run_log.read_text(encoding="utf-8")
    )


def test_init_shared_logs_full_run_config(shared: BaseFlowShared) -> None:
    log = shared["paths"].run_log.read_text(encoding="utf-8")
    block = log.split("RunConfig\n", 1)[1].split("\n[", 1)[0]
    logged = json.loads(block)

    assert list(logged) == [field.name for field in fields(shared["config"])]
    assert logged == json.loads(json.dumps(asdict(shared["config"]), default=str))


def _activate_generator_propose_node(shared):
    ws = shared["paths"].workspace_dir("generator")
    ws.mkdir(parents=True, exist_ok=True)
    shared["generator"] = {"ws": ws}
    enter_phase(shared, "generator:enter")
    enter_phase(shared, "generator:propose")


def test_enter_writes_meta_and_problem_pool(shared):
    from lmp.flow.enter.runtime import exec_generator_enter, post_generator_enter

    paths = shared["paths"]
    domain = paths.output_dir / "domain.pddl"
    domain.write_text("(define (domain gripper))", encoding="utf-8")
    batch_dir = paths.output_dir / "seed_batch"
    batch_dir.mkdir(parents=True)
    (batch_dir / "p1.pddl").write_text("(define (problem p1))", encoding="utf-8")
    (batch_dir / "p2.pddl").write_text("(define (problem p2))", encoding="utf-8")
    rec = {
        "name": "seed_001",
        "dir": str(batch_dir),
        "domain_pddl": str(domain),
        "solvable": ["p1.pddl"],
        "unsolvable": ["p2.pddl"],
        "status": "solvable",
    }
    shared["current_batch"] = rec
    shared["train_batches"] = [rec]
    shared["empty_module_program_text"] = "(:module-program (:memory) (:features) (:rules))\n"

    enter_phase(shared, "generator:enter")
    ws = exec_generator_enter(shared)
    post_generator_enter(shared, ws)

    enter = paths.side_dir("generator") / "cycle_001" / "enter"
    assert (enter / "meta.json").is_file()
    assert (enter / "module_program.txt").is_file()
    assert (enter / "problem_pool" / "domain.pddl").read_text(encoding="utf-8") == "(define (domain gripper))"
    assert (enter / "problem_pool" / "problems" / "p1.pddl").is_file()
    assert (enter / "problem_pool" / "problems" / "p2.pddl").is_file()
    assert (enter / "problem_pool" / "solvable" / "p1.pddl").is_file()
    assert (enter / "problem_pool" / "batches.json").is_file()


def test_enter_counterexample_note_exposes_only_the_failing_task(shared):
    from lmp.flow.enter.runtime import post_generator_enter

    ws = shared["paths"].workspace_dir("generator")
    ws.mkdir(parents=True, exist_ok=True)
    shared["last_counterexample"] = {
        "result": {
            "primary": {
                "category": "open_state",
                "status": "failure",
                "failure_category": "open_state",
            },
            "observation": {"fingerprint": {"category": "open_state"}},
            "items": [{"task": "p1.pddl"}],
        },
        "stage": "prove",
        "detail": "proof counterexample (open_state)",
    }

    enter_phase(shared, "generator:enter")
    post_generator_enter(shared, ws)

    note = shared["generator"]["counterexample_note"]
    assert "- counterexample task=p1.pddl" in note
    assert "open_state" not in note
    assert "status=failure" not in note


def test_generator_propose_starts_fresh_refinement(shared):
    from lmp.flow.propose.node import GeneratorProposeNode

    ws = shared["paths"].workspace_dir("generator")
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "module_program.txt").write_text("(:program)\n", encoding="utf-8")
    shared["generator"] = {"ws": ws}
    enter_phase(shared, "generator:enter")

    first_prep = GeneratorProposeNode().prep(shared)
    second_prep = GeneratorProposeNode().prep(shared)

    first = shared["paths"].side_dir("generator") / "cycle_001" / "refinement_001"
    second = shared["paths"].side_dir("generator") / "cycle_001" / "refinement_002"
    assert first_prep.output_dir == first / "propose"
    assert second_prep.output_dir == second / "propose"
    assert (first / "propose" / "module_program.start.txt").is_file()
    assert (second / "propose" / "module_program.start.txt").is_file()


def test_write_module_program_is_idempotent_for_same_content(shared):
    _activate_generator_propose_node(shared)
    path = write_module_program(shared, 1, "(:module)\n")

    assert write_module_program(shared, 1, "(:module)") == path
    assert path.read_text(encoding="utf-8") == "(:module)\n"


def test_write_module_program_rejects_reused_index_with_different_content(shared):
    _activate_generator_propose_node(shared)
    path = write_module_program(shared, 1, "first")

    with pytest.raises(FileExistsError):
        write_module_program(shared, 1, "second")
    assert path.read_text(encoding="utf-8") == "first\n"


def test_write_final_module_program_rejects_conflicting_promotion(shared):
    path = write_final_module_program(shared, "winner")

    assert write_final_module_program(shared, "winner\n") == path
    with pytest.raises(FileExistsError):
        write_final_module_program(shared, "other")
    assert path.read_text(encoding="utf-8") == "winner\n"


def test_start_trial_uses_first_free_sparse_trial_id(shared):
    trials = shared["paths"].side_dir("adversary") / "trials"
    (trials / "trial_001").mkdir(parents=True)
    (trials / "trial_003").mkdir(parents=True)
    program = shared["paths"].output_dir / "candidate.txt"
    program.write_text("(:program)\n", encoding="utf-8")

    trial = _start_trial(shared, "adversary", index=7, rec={"name": "batch"}, program_path=program)

    assert trial == trials / "trial_002"
    assert (trial / "execute").is_dir()
    assert (trial / "prove").is_dir()
    assert (trials / "trial_003").is_dir()
    assert '"trial": 2' in (trial / "meta.json").read_text(encoding="utf-8")


def test_trial_json_writer_rejects_existing_file(tmp_path):
    path = tmp_path / "meta.json"

    _write_json_once(path, {"trial": 1})

    with pytest.raises(FileExistsError):
        _write_json_once(path, {"trial": 2})
    assert path.read_text(encoding="utf-8") == '{\n  "trial": 1\n}\n'


def test_fresh_batch_name_uses_first_free_sparse_id():
    batches = [{"name": "ce_001"}, {"name": "ce_003"}]

    assert fresh_batch_name(batches, "ce") == "ce_002"


def test_write_transcript_keeps_history_and_writes_agent_artifacts(shared):
    paths = shared["paths"]
    gen_ws = paths.workspace_dir("generator")
    ver_ws = paths.workspace_dir("adversary")
    gen_ws.mkdir(parents=True, exist_ok=True)
    ver_ws.mkdir(parents=True, exist_ok=True)
    shared["generator"]["ws"] = gen_ws
    shared["adversary"]["ws"] = ver_ws
    enter_phase(shared, "generator:enter")
    enter_phase(shared, "generator:propose")
    generator_node_dir = shared["paths"].side_dir("generator") / "cycle_001" / "refinement_001" / "propose"

    write_transcript(shared, {
        "phase": "generator:../bad/name",
        "backend": "dryrun",
        "model": "none",
        "returncode": 0,
        "duration_s": 0.1,
        "workspace": str(gen_ws),
        "prompt": "prompt",
        "answer": "answer",
        "raw": "raw-output",
        "stderr": "stderr-output",
    })
    write_transcript(shared, {
        "phase": "generator:../bad/name",
        "backend": "dryrun",
        "model": "none",
        "returncode": 0,
        "duration_s": 0.2,
        "workspace": str(gen_ws),
        "prompt": "prompt2",
        "answer": "answer2",
        "raw": "raw-output2",
        "stderr": "stderr-output2",
    })
    enter_phase(shared, "adversary:enter")
    enter_phase(shared, "adversary:benchmark_propose")
    adversary_node_dir = shared["paths"].side_dir("adversary") / "cycle_001" / "refinement_001" / "benchmark_propose"

    write_transcript(shared, {
        "phase": "adversary:benchmark_propose",
        "backend": "dryrun",
        "model": "none",
        "returncode": 0,
        "duration_s": 0.3,
        "workspace": str(ver_ws),
        "prompt": "adversary prompt",
        "answer": "adversary answer",
        "raw": "adversary raw",
        "stderr": "adversary stderr",
    })

    assert len(shared["agent_records"]) == 3
    assert shared["agent_records"][0]["phase"] == "generator:../bad/name"
    assert not (paths.output_dir / "agent_calls").exists()
    assert not (paths.side_dir("generator") / "agent_calls").exists()
    assert not (paths.output_dir / "agent_transcripts.jsonl").exists()

    generator_log = paths.agent_side_log("generator").read_text(encoding="utf-8")
    adversary_log = paths.agent_side_log("adversary").read_text(encoding="utf-8")
    assert "# generator:../bad/name" in generator_log
    assert "prompt" in generator_log
    assert "answer" in generator_log
    assert "raw-output" in generator_log
    assert "stderr-output" in generator_log
    assert "# adversary:benchmark_propose" not in generator_log
    assert "# adversary:benchmark_propose" in adversary_log
    assert "adversary prompt" in adversary_log
    assert not (paths.output_dir / "agent.log").exists()

    assert generator_node_dir is not None
    assert adversary_node_dir is not None
    assert (generator_node_dir / "bad_name.prompt.md").is_file()
    assert (generator_node_dir / "bad_name_002.prompt.md").is_file()
    assert (generator_node_dir / "bad_name.response.txt").read_text(encoding="utf-8") == "answer"
    assert (adversary_node_dir / "benchmark_propose.prompt.md").is_file()
    assert (adversary_node_dir / "benchmark_propose.response.txt").read_text(encoding="utf-8") == "adversary answer"

def test_write_result_rejects_existing_result_json(shared):
    from lmp.runtime.shared import write_result

    shared["done_reason"] = "success"
    shared["paths"].result_json.parent.mkdir(parents=True)
    shared["paths"].result_json.write_text("stale\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_result(shared, None)

    assert shared["paths"].result_json.read_text(encoding="utf-8") == "stale\n"


@pytest.mark.parametrize("done_reason", ["generator_cap", "no_progress"])
def test_write_result_routes_generator_stuck_reasons_to_failure(shared, done_reason):
    from lmp.runtime.shared import write_result

    shared["done_reason"] = done_reason
    shared["current_phase"] = "generator:execute"

    write_result(shared, None)

    assert shared["paths"].failure_result_json.is_file()
    assert not shared["paths"].result_json.exists()
    error_text = (shared["paths"].failure_result_json.parent / "error.md").read_text(encoding="utf-8")
    assert f"reason: `{done_reason}`" in error_text



def test_console_logfile_initialization_does_not_truncate(tmp_path):
    from lmp.runtime.console import console, set_console_logfile

    log = tmp_path / "run.log"
    log.write_text("existing\n", encoding="utf-8")

    set_console_logfile(log)
    console("next")

    text = log.read_text(encoding="utf-8")
    assert text.startswith("existing\n")
    assert "next" in text
