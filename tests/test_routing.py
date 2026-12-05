"""Tests for node post()/routing decisions, driven by a hand-built shared
store + a stubbed validation verdict. These pin the deterministic routing of the
generator and adversary validation gates and the sub-flow exits.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pyrunir_mcp.defaults import (
    STRUCTURAL_TERMINATION_MAX_FEATURES,
    STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
)
from pyrunir_mcp.enums import IncompleteTerminationStatus
from pyrunir_mcp.keys import Keys as RunirKeys
from pyrunir.kr.ps.ext import ModuleProgramProofStatus

from lmp.enums import BenchmarkVerdictStatus, DoneReason
from lmp.flow.execute.runtime import (
    post_adversary_execute,
    route_generator_terminal_verdict,
    route_adversary_terminal_verdict,
)
from lmp.flow.contracts import BaseFlowShared, GeneratorNodeShared
from lmp.flow.propose.node import GeneratorProposeNode
from lmp.flow.propose.prompts import build_proposal_prompt
import lmp.flow.validation as pe
from lmp.flow.validation import Verdict, run_validation
from lmp.runtime.mcp import ToolError
from lmp.flow import prompts as flow_prompts
from lmp.flow.benchmark_refinement.node import (
    AdversaryBenchmarkCreateNode,
    AdversaryBenchmarkProposeNode,
)
from lmp.flow.benchmark_refinement.runtime import (
    stage_agentic_benchmark_batch,
    validate_benchmark_proposal,
)
from lmp.flow.reformat.runtime import post_adversary_reformat
from lmp.runtime.config import RunConfig
from lmp.runtime.harness.agent import AgentResult
from lmp.keys import Keys
from lmp.runtime.runir_api import validation_state
from lmp.runtime.timing import init_timing
from lmp.flow.exit.node import AdversaryExitNode
from lmp.flow.exit.node import GeneratorExitNode
from lmp.runtime.shared import enter_phase


@pytest.fixture(autouse=True)
def _stub_termination(monkeypatch):
    """The validation gate's third stage shells out to prove_termination; stub it to
    SUCCESS by default so the routing tests exercise the prove path, not a real subprocess."""
    monkeypatch.setattr(
        pe,
        "invoke_mcp",
        lambda *a, **k: _term()
        if "termination" in k.get("tool", "")
        else (
            _pr("success")
            if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
            else _ex(True)
        ),
    )
    def synthetic_identity(_shared, _domain, problem):
        return Path(problem).read_text(encoding="utf-8")
    monkeypatch.setattr(pe, "task_identity", synthetic_identity)
    monkeypatch.setattr(
        "lmp.flow.benchmark_refinement.runtime.task_identity",
        synthetic_identity,
    )


def _solved():
    """Policy holds but the proof was INCONCLUSIVE (soft accept) -- verified=False."""
    return Verdict(True, False, "prove", None, "", None, "execution passed; proof inconclusive")


def _solved_verified():
    """Policy holds AND the proof genuinely succeeded."""
    return Verdict(True, False, "prove", None, "", None, "proved", verified=True)


def _ce(cat="open_state"):
    return Verdict(
        False,
        True,
        "prove",
        cat,
        "traces...",
        {
            "primary": {
                "failing_task": "t1.pddl",
                "failing_tasks": ["t1.pddl"],
            },
            "items": [],
        },
        f"proof counterexample ({cat})",
    )



def _ce_with_fingerprint(witness: list[str], cat="open_state"):
    return Verdict(
        False,
        True,
        "prove",
        cat,
        "traces...",
        {
            "items": [{"task": "p1.pddl"}],
            "observations": [
                {
                    "fingerprint": {
                        "kind": "ps_ext_prove",
                        "status": "failure",
                        "problem_file": "p1.pddl",
                        "category": cat,
                        "witness": witness,
                    }
                }
            ],
        },
        f"proof counterexample ({cat})",
    )


def test_task_only_failure_combination_keeps_observations_out_of_evidence_items():
    fingerprint = {
        "kind": "ps_ext_prove",
        "status": "failure",
        "problem_file": "p1.pddl",
        "category": "open_state",
        "witness": ["s1"],
    }
    combined = pe._combine_prove_failures(
        [
            (
                "p1.pddl",
                {
                    "primary": {
                        "category": "open_state",
                        "failure_category": "open_state",
                    },
                    "items": [{"task": "p1.pddl"}],
                    "observation": {"fingerprint": fingerprint},
                },
            )
        ],
        [],
    )

    assert combined["items"] == [{"task": "p1.pddl"}]
    assert combined["observations"] == [{"fingerprint": fingerprint}]


def _ce_term():
    """A structural non-termination counterexample (prove succeeded, termination did not)."""
    return Verdict(False, True, "terminate", "non_termination", "term traces...", None,
                   "proved but structurally non-terminating")


def test_generator_proposal_cap_starts_no_extra_agent_call(monkeypatch, shared):
    shared["config"].generator_max_iters = 1
    shared["generator_iters"] = 1
    monkeypatch.setattr(
        "lmp.flow.propose.node.exec_propose",
        lambda _prep: pytest.fail("generator backend must not run past the cap"),
    )
    node = GeneratorProposeNode()

    prep = node.prep(shared)
    result = node.exec(prep)

    assert prep is None
    assert result is None
    assert node.post(shared, prep, result) == "failed"
    assert shared["generator_iters"] == 1
    assert shared["done_reason"] == "generator_cap"


class TestGeneratorTerminalRouting:
    def test_solved_routes_solved(self, shared):
        shared["generator"] = {}
        assert route_generator_terminal_verdict(shared, _solved()) == "solved"

    def test_no_input_solved_log_uses_validation_phase(self, shared):
        shared["generator"] = {}
        verdict = Verdict(True, False, "none", detail="no benchmark to test")

        assert route_generator_terminal_verdict(shared, verdict) == "solved"
        adversary_error = Verdict(
            False,
            True,
            "none",
            category="tool_error",
            detail="validation tool unavailable",
        )
        assert route_adversary_terminal_verdict(shared, adversary_error) == "failed"
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Generator Validation: Complete" in log
        assert "Adversary Validation: Tool Error" in log
        assert "Generator None" not in log
        assert "Adversary None" not in log

    def test_counterexample_loops_to_propose(self, shared):
        shared["generator"] = {}
        shared["generator_iters"] = 1
        assert route_generator_terminal_verdict(shared, _ce()) == "unsolved"
        assert shared["generator_iters"] == 1
        assert shared["generator"]["last_ce_traces"] == "traces..."
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert log.index("Attempt: 1.") < log.index("Outcome: proof counterexample") < log.index(
            "Next: Propose a revised module program."
        )

    def test_non_termination_loops_to_propose(self, shared):
        # A non-termination counterexample is routed like any other CE: loop to refine.
        shared["generator"] = {}
        shared["generator_iters"] = 1
        assert route_generator_terminal_verdict(shared, _ce_term()) == "unsolved"
        assert shared["generator_iters"] == 1
        assert shared["generator"]["last_ce_traces"] == "term traces..."

    def test_iter_cap_routes_failed(self, shared):
        shared["generator"] = {}
        shared["config"].generator_max_iters = 1
        shared["generator_iters"] = 1  # the first proposal consumed the exact cap
        assert route_generator_terminal_verdict(shared, _ce()) == "failed"
        assert shared["done_reason"] == "generator_cap"

    def test_no_progress_uses_canonical_witness_fingerprint(self, shared):
        shared["generator"] = {}
        shared["config"].generator_max_repeat_failures = 2
        shared["config"].generator_max_redesign_escalations = 0
        shared["current_module_program_text"] = "same program"

        assert route_generator_terminal_verdict(shared, _ce_with_fingerprint(["s1"])) == "unsolved"
        assert shared["repeat_failures"] == 1

        # Same category and same module program, but a different canonical witness: not a repeat.
        assert route_generator_terminal_verdict(shared, _ce_with_fingerprint(["s2"])) == "unsolved"
        assert shared["repeat_failures"] == 1

        # Repeating that canonical witness hits the no-progress guard.
        assert route_generator_terminal_verdict(shared, _ce_with_fingerprint(["s2"])) == "failed"
        assert shared["done_reason"] == "no_progress"

    def test_no_progress_escalates_then_fails(self, shared):
        shared["generator"] = {}
        shared["config"].generator_max_repeat_failures = 1
        shared["config"].generator_max_redesign_escalations = 1
        # first trip: escalate (redesign), keep looping
        assert route_generator_terminal_verdict(shared, _ce("open_state")) == "unsolved"
        assert shared["redesign_escalations"] == 1
        # second trip same class: escalation budget spent -> fail locally
        assert route_generator_terminal_verdict(shared, _ce("open_state")) == "failed"
        assert shared["done_reason"] == "no_progress"



class TestGeneratorExit:
    def test_commits_policy_and_advances_round(self, shared):
        candidate = shared["paths"].side_dir("generator") / "cycle_001" / "refinement_001" / "propose" / "module_program.end.txt"
        candidate.parent.mkdir(parents=True)
        candidate_text = (
            "(:program (:entry m) (:module (:symbol m) (:arguments) "
            "(:registers) (:entry q) (:memory q) (:features) (:rules)))\n"
        )
        candidate.write_text(candidate_text, encoding="utf-8")
        shared["current_module_program_path"] = candidate
        shared["current_module_program_text"] = candidate_text
        state = validation_state(shared)
        state.current_candidate = state.module_program(shared["paths"].domain_pddl, candidate)
        shared["gan_round"] = 0
        enter_phase(shared, "generator:enter")
        enter_phase(shared, "generator:exit")
        out = GeneratorExitNode().post(shared, shared, None)
        assert out == "policy"
        assert shared["committed_policy_path"].endswith("generator/cycle_001/exit/committed_module_program.txt")
        assert Path(shared["committed_policy_path"]).read_text(encoding="utf-8") == candidate_text
        assert state.committed_candidate is state.current_candidate
        assert shared["gan_round"] == 1
        assert shared["adversary_round"] == 0


def test_new_committed_candidate_replays_historical_pool_once(shared):
    pool = _seed_pool(shared, names=("old-a.pddl", "old-b.pddl"))
    replay = dict(shared["current_batch"])
    replay["name"] = "adversary_probe_pool"
    replay["role"] = "adversary_probe_pool"
    replay["dir"] = str(pool)
    shared["adversary_replay_pool"] = replay
    shared["committed_module_program_index"] = 3

    result = {"ok": True, "error": ""}
    assert post_adversary_reformat(shared, result) == "replay"
    assert shared["current_batch"] is replay
    assert shared["adversary_replay_active"] is True
    assert post_adversary_reformat(shared, result) == "ok"


def test_successful_replay_does_not_advance_adversary_round(shared):
    latest = {"name": "latest", "solvable": []}
    shared["latest_adversary_probe_batch"] = latest
    shared["adversary_replay_active"] = True
    shared["adversary_round"] = 2

    assert route_adversary_terminal_verdict(shared, _solved_verified()) == "unlikely"
    assert shared["adversary_round"] == 2
    assert shared["current_batch"] is latest
    assert shared["adversary_replay_active"] is False


def test_final_candidate_resource_classification_is_replaced(shared):
    _seed_pool(shared, names=("t1.pddl",))
    rec = shared["current_batch"]

    pe._record_adversary_outcome(shared, rec, "t1.pddl", "execute", "resource")
    assert shared[Keys.N_RESOURCE_LIMITED_PROBES] == 1
    pe._record_adversary_outcome(shared, rec, "t1.pddl", "execute", "pass")
    assert shared[Keys.N_PASSING_UNPROMOTED_PROBES] == 1
    pe._record_adversary_outcome(shared, rec, "t1.pddl", "prove", "resource")
    assert shared[Keys.N_RESOURCE_LIMITED_PROBES] == 1
    assert shared[Keys.N_PASSING_UNPROMOTED_PROBES] == 0
    pe._record_adversary_outcome(shared, rec, "t1.pddl", "prove", "pass")
    assert shared[Keys.N_RESOURCE_LIMITED_PROBES] == 0
    assert shared[Keys.N_PASSING_UNPROMOTED_PROBES] == 1
    assert shared["executed_frontier"]["validated"] == 1
    assert shared["proved_frontier"]["proved"] == 1


def test_later_pass_cannot_hide_retained_resource_classification(shared):
    _seed_pool(shared, names=("t1.pddl",))
    rec = shared["current_batch"]
    pe._record_adversary_outcome(shared, rec, "t1.pddl", "execute", "resource")
    shared["adversary"]["signal"] = BenchmarkVerdictStatus.LIKELY

    assert route_adversary_terminal_verdict(shared, _solved_verified()) == "inconclusive"
    assert shared["done_reason"] == DoneReason.INCONCLUSIVE




class TestAdversaryBenchmarkPropose:
    def test_requires_exact_configured_batch_size(self):
        proposal = validate_benchmark_proposal({
            "verdict": "PROBE",
            "configs": [{"size": 1}, {"size": 2}],
        }, num_configs=2)
        assert proposal["configs"] == [{"size": 1}, {"size": 2}]

        for configs in ([], [{"size": 1}], [{"size": 1}, {"size": 2}, {"size": 3}]):
            with pytest.raises(ValueError, match=r"exactly 2 config\(s\)"):
                validate_benchmark_proposal({
                    "verdict": "PROBE",
                    "configs": configs,
                }, num_configs=2)

        with pytest.raises(ValueError, match="orchestrator-owned seed"):
            validate_benchmark_proposal(
                {"configs": [{"size": 1, " seed ": 7}, {"size": 2}]},
                num_configs=2,
            )

    def test_unsolved_task_retries_with_feedback(self, monkeypatch, shared):
        shared["config"].adversary_max_iters = 2
        shared["config"].adversary_num_configs = 1
        shared["adversary"] = {
            "ws": shared["paths"].workspace_dir("adversary"),
            "last_result": AgentResult(
                text='```json\n{"verdict":"PROBE","intent":"grow","configs":[{"size":2}]}\n```',
                raw="raw",
                prompt="prompt",
                backend="test",
                model=None,
                returncode=0,
                duration_s=0.0,
            ),
        }
        shared["adversary"]["ws"].mkdir(parents=True, exist_ok=True)

        def generate(_config, *, output_dir, batch_name, configs):
            del _config, batch_name
            assert configs == [{"size": 2}]
            root = Path(output_dir) / "generated"
            problems = root / "problems"
            problems.mkdir(parents=True)
            domain = root / "domain.pddl"
            task = problems / "candidate.pddl"
            domain.write_text("(define (domain d))\n", encoding="utf-8")
            task.write_text("(define (problem candidate))\n", encoding="utf-8")
            return {
                "primary": {
                    "domain_path": str(domain),
                    "problem_dir": str(problems),
                },
                "items": [{"index": 1, "name": task.name, "config": configs[0]}],
            }

        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.generate_benchmark_tasks",
            generate,
        )
        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.find_satisficing_plan_result",
            lambda **_kwargs: {"solved": False},
        )

        propose = AdversaryBenchmarkProposeNode()
        propose_prep = propose.prep(shared)
        assert propose.post(shared, propose_prep, None) == "ok"

        create = AdversaryBenchmarkCreateNode()
        create_prep = create.prep(shared)
        create_result = create.exec(create_prep)
        assert create.post(shared, create_prep, create_result) == "ok"

        batch = shared["current_batch"]
        assert batch["status"] == "staged"
        assert batch["solvable"] == []
        assert batch["reason"] == "not solved"
        assert shared["train_batches"] == []
        assert shared["done_reason"] is None
        assert shared["adversary_round"] == 0

        next_prompt = flow_prompts.build_benchmark(shared)
        assert "Immediately Previous Proposed Task Outcome" in next_prompt
        assert "size\n2" in next_prompt
        assert "not solved" not in next_prompt

    def test_seed_window_is_deterministic_and_staged(self, monkeypatch, shared):
        shared["config"].adversary_max_seed_attempts = 3
        shared[Keys.GENERATOR_ACCEPTS_SEED] = True
        windows: list[list[dict[str, object]]] = []
        shared["adversary"]["ws"] = shared["paths"].workspace_dir("adversary")
        shared["adversary"]["ws"].mkdir(parents=True, exist_ok=True)
        enter_phase(shared, "adversary:benchmark_create")

        def generate(_config, *, output_dir, batch_name, configs):
            windows.append(list(configs))
            root = Path(output_dir) / "generated"
            problems = root / "problems"
            problems.mkdir(parents=True)
            domain = root / "domain.pddl"
            domain.write_text("(define (domain d))\n", encoding="utf-8")
            for config in configs:
                seed = config["seed"]
                (problems / f"task-{seed}.pddl").write_text(
                    f"(define (problem p{seed}))\n", encoding="utf-8"
                )
            return {
                "primary": {"domain_path": str(domain), "problem_dir": str(problems)},
                "items": [
                    {
                        "index": index,
                        "name": f"task-{config['seed']}.pddl",
                        "config": config,
                    }
                    for index, config in enumerate(configs, start=1)
                ],
            }

        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.generate_benchmark_tasks", generate
        )
        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.find_satisficing_plan_result",
            lambda **_kwargs: {"solved": True},
        )

        rec = stage_agentic_benchmark_batch(
            shared, [{"size": 1}, {"size": 2}], intent="seed expansion"
        )

        assert windows == [[
                {"size": 1, "seed": 0},
                {"size": 1, "seed": 1},
                {"size": 1, "seed": 2},
                {"size": 2, "seed": 3},
                {"size": 2, "seed": 4},
                {"size": 2, "seed": 5},
        ]]
        assert rec["status"] == "staged"
        assert len(rec["solvable"]) == 6
        assert rec["source_batches"] == [
            {
                "index": 1,
                "config": {"size": 1},
                "seed_start": 0,
                "seed_stop": 3,
            },
            {
                "index": 2,
                "config": {"size": 2},
                "seed_start": 3,
                "seed_stop": 6,
            },
        ]
        assert sorted(config["seed"] for config in rec["task_configs"].values()) == list(range(6))
        assert list(rec["task_base_config_indices"].values()) == [0, 0, 0, 1, 1, 1]
        assert shared["adversary_task_seed_cursor"] == 6
        assert shared["train_batches"] == []

    def test_seedless_generator_is_called_once(self, monkeypatch, shared):
        calls: list[list[dict[str, object]]] = []

        def generate(_config, *, output_dir, batch_name, configs):
            del _config, batch_name
            calls.append(list(configs))
            root = Path(output_dir) / "generated"
            problems = root / "problems"
            problems.mkdir(parents=True)
            domain = root / "domain.pddl"
            domain.write_text("(define (domain d))\n", encoding="utf-8")
            task = problems / "task.pddl"
            task.write_text("(define (problem p))\n", encoding="utf-8")
            return {
                "primary": {
                    "domain_path": str(domain),
                    "problem_dir": str(problems),
                },
                "items": [
                    {"index": 1, "name": task.name, "config": configs[0]}
                ],
            }

        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.generate_benchmark_tasks",
            generate,
        )
        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.find_satisficing_plan_result",
            lambda **_kwargs: {"solved": True},
        )

        rec = stage_agentic_benchmark_batch(shared, [{"size": 1}])

        assert calls == [[{"size": 1}]]
        assert len(rec["solvable"]) == 1
        assert shared["adversary_task_seed_cursor"] == 0
        assert shared[Keys.N_SEEDS_ATTEMPTED] == 0

    def test_duplicate_generated_tasks_are_staged_once(self, monkeypatch, shared):
        shared["config"].adversary_max_seed_attempts = 2
        shared[Keys.GENERATOR_ACCEPTS_SEED] = True

        def generate(_config, *, output_dir, batch_name, configs):
            del _config, batch_name
            root = Path(output_dir) / "generated"
            problems = root / "problems"
            problems.mkdir(parents=True)
            domain = root / "domain.pddl"
            domain.write_text("(define (domain d))\n", encoding="utf-8")
            for index in range(2):
                (problems / f"task-{index}.pddl").write_text(
                    "(define (problem same))\n", encoding="utf-8"
                )
            return {
                "primary": {
                    "domain_path": str(domain),
                    "problem_dir": str(problems),
                },
                "items": [
                    {
                        "index": index,
                        "name": f"task-{index - 1}.pddl",
                        "config": config,
                    }
                    for index, config in enumerate(configs, start=1)
                ],
            }

        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.generate_benchmark_tasks",
            generate,
        )
        monkeypatch.setattr(
            "lmp.flow.benchmark_refinement.runtime.find_satisficing_plan_result",
            lambda **_kwargs: {"solved": True},
        )

        rec = stage_agentic_benchmark_batch(shared, [{"size": 1}])

        assert len(rec["solvable"]) == 1
        assert rec["rejected_tasks"] == [
            {
                "task": "task-1.pddl",
                "config": {"size": 1, "seed": 1},
                "reason": "duplicate generated probe",
            }
        ]
        assert rec["zero_solvable_configs"] == 0
        assert shared[Keys.N_SOLVABLE_PROBES] == 1

    def test_rejected_benchmark_at_iter_cap_fails_stuck(self, shared, tmp_path):
        shared["config"].adversary_max_iters = 1
        shared["adversary_iters"] = 1
        shared["adversary"] = {
            "last_result": AgentResult(
                text='```json\n{"configs":[]}\n```',
                raw="raw",
                prompt="prompt",
                backend="test",
                model=None,
                returncode=0,
                duration_s=0.0,
            )
        }
        out = tmp_path / "benchmark_propose"
        out.mkdir()

        from lmp.runtime.shared import enter_phase

        shared["adversary"]["ws"] = shared["paths"].workspace_dir("adversary")
        shared["adversary"]["ws"].mkdir(parents=True, exist_ok=True)
        enter_phase(shared, "adversary:enter")
        propose = AdversaryBenchmarkProposeNode()
        prep = propose.prep(shared)

        assert prep is None
        assert propose.post(shared, prep, None) == "failed"
        assert shared["done_reason"] == "benchmark_cap"


class TestAdversaryTerminalRouting:
    def test_counterexample_hands_back_to_generator(self, shared):
        shared["adversary"] = {}
        _seed_pool(shared)
        assert route_adversary_terminal_verdict(shared, _ce()) == "unsolved"
        assert shared["last_counterexample"]["traces"] == "traces..."

    def test_counterexample_snapshots_adversary_outcome(self, shared):
        shared["adversary"] = {}
        _seed_pool(shared)
        shared["benchmark_proposal_history"] = [{"status": "staged"}]
        shared["executed_frontier"] = {"validated": 2, "resource": 0}
        shared["proved_frontier"] = {"proved": 1, "resource": 1}

        assert route_adversary_terminal_verdict(shared, _ce()) == "unsolved"

        snapshot = shared["benchmark_proposal_history"][-1]
        assert snapshot["stage"] == "prove"
        assert snapshot["detail"] == "proof counterexample (open_state)"
        assert snapshot["executed_frontier"] == {"validated": 2, "resource": 0}
        assert snapshot["proved_frontier"] == {"proved": 1, "resource": 1}

    def test_non_termination_hands_back_to_generator(self, shared):
        shared["adversary"] = {}
        assert route_adversary_terminal_verdict(shared, _ce_term()) == "unsolved"
        assert shared["last_counterexample"]["category"] == "non_termination"
        assert shared["train_batches"] == []
        assert shared["current_batch"]["solvable"] == []

    def test_taskless_termination_repair_still_runs_termination(
        self, shared, monkeypatch
    ):
        _seed_pool(shared)
        shared["adversary"] = {}
        assert route_adversary_terminal_verdict(shared, _ce_term()) == "unsolved"
        calls: list[str] = []

        def fake_invoke(*_args, **kwargs):
            calls.append(kwargs["tool"])
            return _term()

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        verdict = run_validation(
            shared, side="generator", phase_label="generator:validation"
        )

        assert verdict.solved and verdict.verified
        assert calls == ["runir.ps.ext.prove_termination"]
        assert shared["current_batch"]["solvable"] == []

    def test_task_counterexample_without_staged_identity_is_tool_error(self, shared):
        shared["adversary"] = {}
        _seed_pool(shared)
        verdict = Verdict(
            False,
            True,
            "prove",
            "open_state",
            result={"primary": {}, "items": []},
            detail="proof counterexample",
        )

        assert route_adversary_terminal_verdict(shared, verdict) == "failed"
        assert "without an explicit failing task" in shared["boundary_reason"]
        assert shared["train_batches"] == []

    def test_holds_and_likely_finalizes(self, shared):
        shared["adversary"] = {"signal": "LIKELY"}
        assert route_adversary_terminal_verdict(shared, _solved_verified()) == "likely"
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "the agent requested finalization after a conclusive passing probe" in log

    def test_holds_and_probe_keeps_attacking(self, shared):
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 5
        assert route_adversary_terminal_verdict(shared, _solved_verified()) == "unlikely"
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Attempt: round 1 of 5." in log
        assert "Validation passed conclusively; the adversary requested another probe." in log
        assert "Next: Refine the benchmark." in log

    def test_resource_limited_execute_keeps_execute_snapshot(self, shared):
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 5
        shared["benchmark_proposal_history"] = [{"status": "staged"}]
        verdict = Verdict(
            True,
            False,
            "execute",
            None,
            "",
            None,
            "all tasks exceeded execute limits; nothing remained verifiable",
        )

        assert post_adversary_execute(shared, verdict) == "unlikely"
        assert shared["benchmark_proposal_history"][-1]["stage"] == "execute"

    def test_conclusive_round_cap_finalizes(self, shared):
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 1
        shared["adversary_round"] = 0  # becomes 1 (>= cap) after increment
        assert route_adversary_terminal_verdict(shared, _solved_verified()) == "likely"
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "the 1-round conclusive probe limit was reached" in log

    def test_inconclusive_streak_routes_explicitly(self, shared):
        # Execution passes but prove can't verify N rounds in a row -> finalize (can't disprove).
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 99
        shared["config"].adversary_max_unverifiable_rounds = 2
        assert route_adversary_terminal_verdict(shared, _solved()) == "unlikely"   # streak 1
        assert route_adversary_terminal_verdict(shared, _solved()) == "inconclusive"
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Validation remained unresolved for 2 consecutive probe rounds" in log
        assert shared["done_reason"] == "inconclusive"

    def test_verified_hold_resets_streak(self, shared):
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 99
        shared["config"].adversary_max_unverifiable_rounds = 2
        assert route_adversary_terminal_verdict(shared, _solved()) == "unlikely"           # streak 1
        assert route_adversary_terminal_verdict(shared, _solved_verified()) == "unlikely"  # genuine proof -> reset
        assert route_adversary_terminal_verdict(shared, _solved()) == "unlikely"           # streak back to 1, not 2
        assert shared["adversary_inconclusive_streak"] == 1



class TestAdversaryExit:
    def test_counterexample_routes_to_generator(self, shared):
        shared["last_counterexample"] = {"traces": "t"}
        shared["gan_round"] = 1
        shared["config"].gan_max_rounds = 12
        assert AdversaryExitNode().post(shared, shared, None) == "counterexample"

    def test_gan_cap_forces_generalize(self, shared):
        shared["last_counterexample"] = {"traces": "t"}
        shared["gan_round"] = 12
        shared["config"].gan_max_rounds = 12
        assert AdversaryExitNode().post(shared, shared, None) == "generalize"
        assert shared["done_reason"] == "gan_cap"

    def test_no_counterexample_generalizes(self, shared):
        shared["last_counterexample"] = None
        assert AdversaryExitNode().post(shared, shared, None) == "generalize"

    def test_inconclusive_outcome_remains_explicit(self, shared):
        shared["done_reason"] = "inconclusive"
        assert AdversaryExitNode().post(shared, shared, None) == "inconclusive"


# --- single-call resource handling in run_validation ----------------------- #
def _seed_pool(shared, names=("t1.pddl", "t2.pddl")):
    """Give the shared store a validation batch backed by real files + a sketch."""
    pool = shared["paths"].output_dir / "pool"
    pool.mkdir(parents=True, exist_ok=True)
    for n in names:
        (pool / n).write_text("(define (problem p))")
    sketch = shared["paths"].side_dir("generator") / "cycle_001" / "refinement_001" / "propose" / "module_program.end.txt"
    sketch.parent.mkdir(parents=True, exist_ok=True)
    sketch.write_text("(:program (:features) (:rules))\n")
    shared["current_module_program_path"] = str(sketch)
    shared["current_batch"] = {
        "name": "b", "dir": str(pool), "solvable": list(names),
        "unsolvable": [], "status": "solvable",
        "task_identities": {name: name for name in names},
    }
    return pool


def _ex(success, status=None, task=None):
    return {"primary": {"successful": success, "status": status, "failing_task": task}, "items": []}


def _pr(category, per_task=None):
    return {
        "primary": {
            "successful": category == "success",
            "category": category,
            "failure_category": None if category in {"success", "resource_limit"} else category,
            "task_statuses": per_task or [],
        },
        "items": [],
    }


def _term(
    success=True,
    status="TERMINATING",
    modules=None,
    incomplete_status=IncompleteTerminationStatus.PROVED,
):
    return {
        "primary": {
            "successful": success,
            "program_status": status,
            "incomplete_termination_status": incomplete_status.value,
            Keys.STRUCTURAL_TERMINATION_NUM_SCCS: 0,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES: 0,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES: 0,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES: 0,
            "nonterminating_modules": modules or [],
        },
        "items": [],
    }


class TestValidationLimits:
    @pytest.mark.parametrize("resource_stage", ("execute", "prove"))
    def test_adversary_stops_at_unverifiable_task_cap(
        self, shared, monkeypatch, resource_stage
    ):
        names = ("t1.pddl", "t2.pddl", "t3.pddl", "t4.pddl")
        _seed_pool(shared, names=names)
        shared["current_batch"][Keys.TASK_BASE_CONFIG_INDICES.value] = {
            "t1.pddl": 0,
            "t2.pddl": 0,
            "t3.pddl": 1,
            "t4.pddl": 1,
        }
        shared["config"].adversary_max_unverifiable_tasks = 1
        execute_tasks = []
        prove_tasks = []

        def fake_invoke(*_args, **kwargs):
            task = Path(kwargs["args"][Keys.PROBLEM_FILE]).name
            if kwargs["args"][RunirKeys.UNIVERSAL] is False:
                execute_tasks.append(task)
                return (
                    _ex(False, "resource_limit")
                    if resource_stage == "execute"
                    else _ex(True)
                )
            prove_tasks.append(task)
            return _pr("resource_limit")

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        verdict = run_validation(
            shared, side="adversary", phase_label="adversary:validation"
        )

        assert verdict.solved
        assert not verdict.counterexample
        assert not verdict.verified
        assert execute_tasks == (
            ["t1.pddl", "t3.pddl"]
            if resource_stage == "execute"
            else list(names)
        )
        assert prove_tasks == (
            [] if resource_stage == "execute" else ["t1.pddl", "t3.pddl"]
        )
        assert shared[Keys.N_RESOURCE_LIMITED_PROBES] == 2
        assert shared[Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES] == 2
        assert shared[Keys.N_SKIPPED_AFTER_CAP_PROBES] == 0

    def test_genuine_execute_failure_is_hard(self, shared, monkeypatch):
        _seed_pool(shared)
        monkeypatch.setattr(
            pe,
            "invoke_mcp",
            lambda *a, **k: _pr("success")
            if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
            else _ex(False, "SketchProofStatus.FAILURE", "t1.pddl"),
        )
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")
        assert v.counterexample and v.stage == "execute"
        assert shared["current_batch"]["solvable"] == ["t1.pddl", "t2.pddl"]  # nothing removed

    def test_execute_collects_all_task_counterexamples(self, shared, monkeypatch):
        pool = _seed_pool(shared, names=("t1.pddl", "t2.pddl"))
        (pool / "t2.pddl").write_text("(define (problem p2))")
        shared["config"].adversary_batch_size = 2
        calls = []

        def fake_invoke(*a, **k):
            args = k.get("args", {})
            if args.get(RunirKeys.UNIVERSAL) is False:
                task = Path(args["problem_file"]).name
                calls.append(task)
                return _ex(False, "FAILURE", task)
            return _pr("success")

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        verdict = run_validation(shared, side="adversary", phase_label="adversary:validation")

        assert verdict.counterexample and verdict.stage == "execute"
        assert calls == ["t1.pddl", "t2.pddl"]
        assert verdict.result is not None
        assert verdict.result["primary"]["failing_tasks"] == ["t1.pddl", "t2.pddl"]
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Adversary Execute: Started" in log
        assert "Adversary Execute: Counterexample" in log
        assert "Adversary Execute: Complete" in log
        assert "Input task: t1.pddl (1 of 2)" in log
        assert "Input task: t2.pddl (2 of 2)" in log
        assert "Counterexamples: 2 (t1.pddl, t2.pddl)." in log
        assert "Attempt:" not in log
        shared["last_counterexample"] = {"result": verdict.result}
        assert pe.accumulate_counterexamples(shared) == 2
        copied = sorted(p.name for p in (shared["paths"].workspace_dir("generator") / "problems").glob("*.pddl"))
        assert copied == ["t1.pddl", "t2.pddl"]
        assert (pool / "t1.pddl").exists() and (pool / "t2.pddl").exists()
        assert len(shared["train_batches"]) == 1
        assert shared["train_batches"][0]["role"] == "adversary_attack"
        assert "promoted_batch/problems" in shared["train_batches"][0]["dir"]

    def test_execute_stops_at_failure_cap_per_configuration(
        self, shared, monkeypatch
    ):
        _seed_pool(shared, names=("t1.pddl", "t2.pddl", "t3.pddl"))
        shared["current_batch"][Keys.TASK_BASE_CONFIG_INDICES.value] = {
            "t1.pddl": 0,
            "t2.pddl": 0,
            "t3.pddl": 1,
        }
        shared["config"].adversary_batch_size = 1
        calls: list[str] = []

        def fake_invoke(*_args, **kwargs):
            task = Path(kwargs["args"]["problem_file"]).name
            calls.append(task)
            return _ex(False, "FAILURE", task)

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        verdict = run_validation(
            shared, side="adversary", phase_label="adversary:validation"
        )

        assert verdict.counterexample
        assert calls == ["t1.pddl", "t3.pddl"]
        assert shared[Keys.N_SKIPPED_AFTER_CAP_PROBES] == 1

    def test_prove_stops_at_failure_cap_per_configuration(
        self, shared, monkeypatch
    ):
        pool = _seed_pool(
            shared, names=("t1.pddl", "t2.pddl", "t3.pddl")
        )
        for task in ("t1.pddl", "t2.pddl", "t3.pddl"):
            (pool / task).write_text(
                f"(define (problem {Path(task).stem}))", encoding="utf-8"
            )
        shared["current_batch"][Keys.TASK_BASE_CONFIG_INDICES.value] = {
            "t1.pddl": 0,
            "t2.pddl": 0,
            "t3.pddl": 1,
        }
        shared["config"].adversary_batch_size = 1
        proof_calls: list[str] = []

        def fake_invoke(*_args, **kwargs):
            args = kwargs["args"]
            if args.get(RunirKeys.UNIVERSAL) is False:
                return _ex(True)
            task = Path(args["problem_file"]).name
            proof_calls.append(task)
            return _pr("open_state")

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        verdict = run_validation(
            shared, side="adversary", phase_label="adversary:validation"
        )

        assert verdict.counterexample and verdict.stage == "prove"
        assert proof_calls == ["t1.pddl", "t3.pddl"]
        assert shared[Keys.N_SKIPPED_AFTER_CAP_PROBES] == 1
        assert route_adversary_terminal_verdict(shared, verdict) == "unsolved"
        assert len(shared["train_batches"]) == 1
        assert shared["train_batches"][0]["solvable"] == [
            "t1.pddl",
            "t3.pddl",
        ]
        assert shared["current_batch"]["solvable"] == [
            "t1.pddl",
            "t3.pddl",
        ]
        assert shared[Keys.N_PROMOTED_TASKS] == 2

    def test_zero_solvable_config_does_not_advance_conclusive_round(
        self, shared, monkeypatch
    ):
        _seed_pool(shared, names=("t1.pddl",))
        shared["current_batch"][Keys.BASE_CONFIGS.value] = [
            {"size": 1},
            {"size": 2},
        ]
        shared["current_batch"][Keys.ZERO_SOLVABLE_CONFIGS.value] = 1
        shared["adversary"] = {"signal": "PROBE"}
        initial_round = shared["adversary_round"]

        monkeypatch.setattr(
            pe,
            "invoke_mcp",
            lambda *_args, **kwargs: _pr("success")
            if kwargs.get("args", {}).get(RunirKeys.UNIVERSAL) is True
            else _ex(True),
        )
        verdict = run_validation(
            shared, side="adversary", phase_label="adversary:validation"
        )

        assert verdict.solved and not verdict.verified
        assert "1 configuration(s) yielded no solvable probe" in verdict.detail
        assert route_adversary_terminal_verdict(shared, verdict) == "unlikely"
        assert shared["adversary_round"] == initial_round
        assert shared["adversary_inconclusive_streak"] == 1
        assert shared["train_batches"] == []

    def test_promotion_deduplicates_task_content(self, shared):
        _seed_pool(shared, names=("t1.pddl", "t2.pddl"))
        shared["current_batch"][Keys.TASK_IDENTITIES.value] = {
            "t1.pddl": "same-task",
            "t2.pddl": "same-task",
        }
        shared["last_counterexample"] = {
            "result": {
                "primary": {
                    "failing_tasks": ["t1.pddl", "t2.pddl"],
                },
                "items": [],
            }
        }

        assert pe.accumulate_counterexamples(shared) == 2
        assert len(shared["train_batches"]) == 1
        assert len(shared["train_batches"][0]["solvable"]) == 1
        assert len(shared["current_batch"]["solvable"]) == 1
        assert shared[Keys.N_PROMOTED_TASKS] == 1

    def test_combined_execute_counterexamples_keep_per_task_artifact_roots(self, shared, monkeypatch):
        _seed_pool(shared, names=("t1.pddl", "t2.pddl"))
        shared["config"].adversary_batch_size = 2
        shared["config"].solution_witness = True

        def fake_invoke(*a, **k):
            args = k.get("args", {})
            if args.get(RunirKeys.UNIVERSAL) is False:
                task = Path(args["problem_file"]).name
                output_dir = args["output_dir"]
                return {
                    "primary": {"successful": False, "status": "FAILURE", "failing_task": task},
                    "output_dir": output_dir,
                    "items": [
                        {
                            "id": f"open-{task}",
                            "category": "open_state",
                            "path": "failures/open_state-001/witness.psv",
                            "facts_path": "failures/open_state-001/facts.psv",
                        }
                    ],
                }
            return _pr("success")

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        verdict = run_validation(shared, side="adversary", phase_label="adversary:validation")

        assert verdict.counterexample and verdict.result is not None
        paths = [item["path"] for item in verdict.result["items"]]
        assert all(Path(p).is_absolute() for p in paths)
        assert any("t1/failures/open_state-001/witness.psv" in p for p in paths)
        assert any("t2/failures/open_state-001/witness.psv" in p for p in paths)
        assert "## dir=." not in verdict.traces
        assert "facts.psv" in verdict.traces

    def test_proof_counterexample_keeps_execute_feedback_and_all_retained_tasks(
        self, shared, monkeypatch
    ):
        pool = _seed_pool(shared, names=("fails.pddl", "passes.pddl"))
        shared["config"].witness_trace = True

        def fake_invoke(*_args, **kwargs):
            args = kwargs.get("args", {})
            task = Path(args.get("problem_file", "task.pddl")).name
            output_dir = args.get("output_dir", "")
            if args.get(RunirKeys.UNIVERSAL) is False:
                return {
                    "primary": {"successful": True, "status": "success"},
                    "items": [],
                    "successes": [{
                        "kind": "success",
                        "id": f"execute-{task}",
                        "category": "success",
                        "task": task,
                        "witness_trace_path": "successes/success-001/witness_trace.psv",
                    }],
                    "output_dir": output_dir,
                }
            if args.get(RunirKeys.UNIVERSAL) is True and task == "fails.pddl":
                return {
                    "primary": {
                        "successful": False,
                        "category": "open_state",
                        "failure_category": "open_state",
                    },
                    "items": [{
                        "id": "proof-fails.pddl",
                        "category": "open_state",
                        "task": task,
                        "path": "failures/open_state-001/witness.psv",
                    }],
                    "successes": [{
                        "kind": "success",
                        "id": "proof-success-fails.pddl",
                        "category": "success",
                        "task": task,
                        "witness_trace_path": "successes/success-001/witness_trace.psv",
                    }],
                    "output_dir": output_dir,
                }
            return _pr("success")

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        verdict = run_validation(shared, side="adversary", phase_label="adversary:validation")

        assert verdict.counterexample and verdict.stage == "prove"
        assert verdict.result is not None
        assert len(verdict.result["successes"]) == 3
        assert any(
            item["id"] == "proof-success-fails.pddl"
            for item in verdict.result["successes"]
        )
        assert "proof-fails.pddl" in verdict.traces
        assert "execute-fails.pddl" not in verdict.traces
        assert "execute-passes.pddl" in verdict.traces

        shared["last_counterexample"] = {"result": verdict.result}
        assert pe.accumulate_counterexamples(shared) == 1
        copied = sorted(
            p.name
            for p in (shared["paths"].workspace_dir("generator") / "problems").glob(
                "*.pddl"
            )
        )
        assert copied == ["fails.pddl"]
        assert (pool / "passes.pddl").exists()

    def test_execute_tool_error_is_hard_counterexample(self, shared, monkeypatch):
        _seed_pool(shared)
        calls: list[bool] = []

        def fake_invoke(*a, **k):
            universal = k.get("args", {}).get(RunirKeys.UNIVERSAL)
            calls.append(bool(universal))
            if universal is False:
                raise ToolError(["tool"], 1, "Malformed symbol section :symbol")
            return _pr("success")

        monkeypatch.setattr(pe, "invoke_mcp", fake_invoke)
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert v.counterexample
        assert v.stage == "execute"
        assert v.category == "tool_error"
        assert "Malformed symbol" in v.traces
        assert calls == [False]

    def test_execute_resource_limit_is_retained_and_stops_before_proof(self, shared, monkeypatch):
        pool = _seed_pool(shared)
        states, times, problems = [], [], []

        def fake_exec(*a, **k):
            states.append(k["max_num_states"])
            times.append(k["max_time_seconds"])
            problem = Path(k["problem_file"]).name
            problems.append(problem)
            if problem == "t1.pddl":
                return _ex(False, "SketchProofStatus.OUT_OF_STATES", problem)
            return _ex(True)

        monkeypatch.setattr(
            pe,
            "invoke_mcp",
            lambda *a, **k: _term()
            if "termination" in k.get("tool", "")
            else (
                _pr("success")
                if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
                else fake_exec(**k.get("args", {}))
            ),
        )
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert problems == ["t1.pddl", "t2.pddl"]
        assert states == [shared["config"].validation_max_num_states] * 2
        assert times == [shared["config"].execute_max_time_s] * 2
        assert not v.solved and not v.counterexample
        assert shared["current_batch"]["solvable"] == ["t1.pddl", "t2.pddl"]
        assert (pool / "t1.pddl").exists()
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 2, "validated": 1, "resource": 1}
        assert shared["proved_frontier"] == {"batches": ["b"], "denominator": 0, "proved": 0, "resource": 0}

    def test_execute_time_limit_is_retained_and_checks_later_tasks(self, shared, monkeypatch):
        pool = _seed_pool(shared)
        calls = []

        def fake_exec(*a, **k):
            problem = Path(k["problem_file"]).name
            calls.append(problem)
            if problem == "t1.pddl":
                return _ex(False, "SketchProofStatus.OUT_OF_TIME", problem)
            return _ex(True)

        monkeypatch.setattr(
            pe,
            "invoke_mcp",
            lambda *a, **k: _term()
            if "termination" in k.get("tool", "")
            else (
                _pr("success")
                if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
                else fake_exec(**k.get("args", {}))
            ),
        )
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert calls == ["t1.pddl", "t2.pddl"]
        assert shared["current_batch"]["solvable"] == ["t1.pddl", "t2.pddl"]
        assert (pool / "t1.pddl").exists()
        assert not v.solved and not v.counterexample


# --- termination stage in run_validation (the third gate stage) ------------- #
class TestTerminationGate:
    def _execute_and_prove_pass(self, monkeypatch):
        # Per-test invoke_mcp fakes below provide execute/prove/termination results.
        return None

    def test_adversary_runs_execute_prove_terminate_in_order(
        self,
        shared: BaseFlowShared,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _seed_pool(shared)
        shared["config"].witness_trace = False
        shared["config"].plan_trace = False
        shared["config"].successors = False
        calls: list[str] = []
        evidence_args: list[dict[str, Any]] = []

        def fake_mcp(*_args: object, **kwargs: Any) -> dict[str, Any]:
            tool = kwargs.get("tool", "")
            if "termination" in tool:
                calls.append("terminate")
                return _term()
            args = kwargs.get("args", {})
            evidence_args.append(args)
            universal = args.get(RunirKeys.UNIVERSAL)
            calls.append("prove" if universal is True else "execute")
            return _pr("success") if universal is True else _ex(True)

        monkeypatch.setattr(pe, "invoke_mcp", fake_mcp)

        verdict = run_validation(
            shared,
            side="adversary",
            phase_label="adversary:validation",
        )

        assert verdict.solved and verdict.verified
        assert calls == ["execute", "execute", "prove", "prove", "terminate"]
        assert all(args["include_witness"] is False for args in evidence_args)
        assert all(args["include_witness_trace"] is False for args in evidence_args)
        assert all(args["include_plan_trace"] is False for args in evidence_args)
        assert all(args["include_successors"] is False for args in evidence_args)

    def test_non_termination_is_a_counterexample(self, shared, monkeypatch):
        # execute + prove pass, but the structural termination proof finds a non-terminating
        # module -> a non_termination counterexample (NOT solved).
        _seed_pool(shared)
        self._execute_and_prove_pass(monkeypatch)
        shared["config"].witness_trace = True
        def fake_mcp(*_args, **kwargs):
            tool = kwargs.get("tool", "")
            args = kwargs.get("args", {})
            if "termination" in tool:
                return _term(
                    False,
                    "NOT_TERMINATING",
                    ["m1"],
                    IncompleteTerminationStatus.INSUFFICIENT,
                )
            if args.get(RunirKeys.UNIVERSAL) is False:
                task = Path(args["problem_file"]).name
                return {
                    "primary": {"successful": True, "status": "success"},
                    "items": [],
                    "successes": [{
                        "kind": "success",
                        "id": f"execute-{task}",
                        "category": "success",
                        "task": task,
                        "witness_trace_path": "successes/success-001/witness_trace.psv",
                    }],
                    "output_dir": args["output_dir"],
                }
            return _pr("success")

        monkeypatch.setattr(pe, "invoke_mcp", fake_mcp)
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert v.counterexample and not v.solved
        assert v.stage == "terminate" and v.category == "non_termination"
        assert "Per-task successful execution traces" in v.traces
        assert "execute-t1.pddl" in v.traces
        assert "execute-t2.pddl" in v.traces
        assert v.result is not None and len(v.result["successes"]) == 2
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Incomplete termination test: insufficient." in log

    def test_termination_timeout_is_repair_signal(self, shared, monkeypatch):
        # Structural termination is required. A termination timeout must not let the
        # candidate slip through as solved/unverified.
        _seed_pool(shared)
        self._execute_and_prove_pass(monkeypatch)
        shared["config"].witness_trace = True

        def _raise(*a, **k):
            raise ToolError(["prove_termination"], -1, "timed out")

        def fake_mcp(*_args, **kwargs):
            tool = kwargs.get("tool", "")
            args = kwargs.get("args", {})
            if "termination" in tool:
                return _raise()
            if args.get(RunirKeys.UNIVERSAL) is False:
                task = Path(args["problem_file"]).name
                return {
                    "primary": {"successful": True, "status": "success"},
                    "items": [],
                    "successes": [{
                        "kind": "success",
                        "id": f"execute-{task}",
                        "category": "success",
                        "task": task,
                        "witness_trace_path": "successes/success-001/witness_trace.psv",
                    }],
                    "output_dir": args["output_dir"],
                }
            return _pr("success")

        monkeypatch.setattr(pe, "invoke_mcp", fake_mcp)
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert v.counterexample and not v.solved
        assert v.stage == "terminate" and v.category == "termination_timeout"
        assert "Per-task successful execution traces" in v.traces
        assert "execute-t1.pddl" in v.traces
        assert "execute-t2.pddl" in v.traces

    @pytest.mark.parametrize("termination_witness", [False, True])
    def test_termination_feature_limit_feedback_respects_ablation(
        self, shared, monkeypatch, termination_witness
    ):
        _seed_pool(shared)
        self._execute_and_prove_pass(monkeypatch)
        shared["config"].termination_witness = termination_witness

        def fake_mcp(*_args, **kwargs):
            if "termination" in kwargs.get("tool", ""):
                raise ToolError(
                    ["prove_termination"],
                    1,
                    "structural_termination: a residual memory component has too many relevant features.",
                )
            return (
                _pr("success")
                if kwargs.get("args", {}).get(RunirKeys.UNIVERSAL) is True
                else _ex(True)
            )

        monkeypatch.setattr(pe, "invoke_mcp", fake_mcp)
        verdict = run_validation(
            shared, side="generator", phase_label="generator:validation"
        )

        assert verdict.counterexample and not verdict.solved
        assert verdict.stage == "terminate"
        assert verdict.category == "termination_feature_limit"
        assert route_generator_terminal_verdict(shared, verdict) == "unsolved"
        assert shared["generator"]["last_ce_detail"] == verdict.detail
        if termination_witness:
            assert "more than 10 relevant Boolean/numerical features" in verdict.detail
        else:
            assert verdict.detail == "structural termination validation failed"
            assert "relevant Boolean/numerical features" not in verdict.traces
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Generator Terminate: Feature Limit" in log
        assert "Reduce Boolean/numerical feature dependencies" in log

    @pytest.mark.parametrize(
        ("use_incomplete_preprocessing", "incomplete_status", "incomplete_detail"),
        [
            (
                True,
                IncompleteTerminationStatus.PROVED,
                "Incomplete termination test: proved termination.",
            ),
            (
                True,
                IncompleteTerminationStatus.INSUFFICIENT,
                "Incomplete termination test: insufficient.",
            ),
            (
                False,
                IncompleteTerminationStatus.DISABLED,
                "Incomplete termination test: disabled.",
            ),
        ],
    )
    def test_termination_success_is_verified(
        self,
        shared,
        monkeypatch,
        use_incomplete_preprocessing,
        incomplete_status,
        incomplete_detail,
    ):
        # execute + prove + terminate all pass -> solved AND verified.
        shared["config"].termination_use_incomplete_preprocessing = (
            use_incomplete_preprocessing
        )
        _seed_pool(shared)
        self._execute_and_prove_pass(monkeypatch)
        seen = {}

        def fake_mcp(*a, **k):
            tool = k.get("tool", "")
            if "termination" in tool:
                seen["args"] = k.get("args", {})
                seen["output_dir"] = seen["args"].get("output_dir", "")
                seen["timeout"] = k.get("timeout")
                seen["calls"] = seen.get("calls", 0) + 1
                return _term(incomplete_status=incomplete_status)
            return (
                _pr("success")
                if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
                else _ex(True)
            )

        monkeypatch.setattr(pe, "invoke_mcp", fake_mcp)
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert v.solved and v.verified and v.stage == "terminate"
        assert seen["output_dir"].endswith("/terminate")
        assert seen["timeout"] == shared["config"].termination_timeout_s
        assert seen["calls"] == 1
        assert (
            seen["args"][RunirKeys.MAX_FEATURES]
            == shared["config"].termination_max_features
        )
        assert (
            seen["args"][RunirKeys.USE_INCOMPLETE_PREPROCESSING]
            is use_incomplete_preprocessing
        )
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        preprocessing = "enabled" if use_incomplete_preprocessing else "disabled"
        assert (
            f"{shared['config'].termination_max_features} features; "
            f"incomplete preprocessing {preprocessing}"
        ) in log
        assert incomplete_detail in log

    def test_prove_wall_timeout_retains_task_and_is_inconclusive(self, shared, monkeypatch):
        pool = _seed_pool(shared)
        calls = {"n": 0}

        def fake_prove(*a, **k):
            calls["n"] += 1
            if Path(k["problem_file"]).name == "t1.pddl":
                raise ToolError(["runir.ps.find_solution"], -1, "timed out")   # wall-timeout
            return _pr("success")

        monkeypatch.setattr(
            pe,
            "invoke_mcp",
            lambda *a, **k: _term()
            if "termination" in k.get("tool", "")
            else (
                fake_prove(**k.get("args", {}))
                if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
                else _ex(True)
            ),
        )
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")
        assert calls["n"] == 2     # NO bump on timeout; the remaining task is still checked
        assert v.solved and not v.verified
        assert route_adversary_terminal_verdict(shared, v) == "unlikely"
        assert shared["adversary_inconclusive_streak"] == 1
        assert shared["current_batch"]["solvable"] == ["t1.pddl", "t2.pddl"]
        assert (pool / "t1.pddl").exists()
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 2, "validated": 2, "resource": 0}
        assert shared["proved_frontier"] == {"batches": ["b"], "denominator": 2, "proved": 1, "resource": 1}
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Adversary Prove: Started" in log
        assert "Adversary Prove: Inconclusive" in log
        assert "Adversary Prove: Passed" in log
        assert "Adversary Prove: Complete" in log
        assert (
            f"could not disprove within the {shared['config'].prove_max_time_s:g} s wall limit"
            in log
        )
        assert "task marked inconclusive for this iteration" in log
        assert "Adversary Terminate" not in log

    def test_prove_resource_limit_is_single_call_per_task(self, shared, monkeypatch):
        pool = _seed_pool(shared)
        calls = []

        def fake_prove(*a, **k):
            problem = Path(k["problem_file"]).name
            calls.append((problem, k["max_num_states"]))
            status = (
                ModuleProgramProofStatus.OUT_OF_STATES
                if problem == "t1.pddl"
                else "OUT_OF_TIME"
            )
            return _pr(status, per_task=[(problem, status)])
        monkeypatch.setattr(
            pe,
            "invoke_mcp",
            lambda *a, **k: _term()
            if "termination" in k.get("tool", "")
            else (
                fake_prove(**k.get("args", {}))
                if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
                else _ex(True)
            ),
        )
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")
        assert calls == [
            ("t1.pddl", shared["config"].validation_max_num_states),
            ("t2.pddl", shared["config"].validation_max_num_states),
        ]
        assert v.solved and not v.counterexample
        assert shared["current_batch"]["solvable"] == ["t1.pddl", "t2.pddl"]
        assert (pool / "t1.pddl").exists() and (pool / "t2.pddl").exists()
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 2, "validated": 2, "resource": 0}
        assert shared["proved_frontier"] == {"batches": ["b"], "denominator": 2, "proved": 0, "resource": 2}
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert log.count("Adversary Prove: Inconclusive") == 2
        assert "reached the state limit" in log
        assert "task marked inconclusive for this iteration" in log
        assert "Adversary Prove: Counterexample" not in log


def test_execute_uses_initialized_empty_module_program(shared, monkeypatch, tmp_path):
    from lmp.flow import validation as pe
    from lmp.flow.validation import run_execute_stage

    pool = tmp_path / "pool"
    problems = pool / "problems"
    problems.mkdir(parents=True)
    domain = pool / "domain.pddl"
    problem = problems / "p.pddl"
    empty = tmp_path / "empty_module_program.formatted.txt"
    domain.write_text("(define (domain d))", encoding="utf-8")
    problem.write_text("(define (problem p))", encoding="utf-8")
    empty.write_text("(:program (:features) (:rules))", encoding="utf-8")
    shared["current_batch"] = {
        "name": "b",
        "dir": str(problems),
        "domain_pddl": str(domain),
        "solvable": ["p.pddl"],
    }
    shared["current_module_program_path"] = None
    shared["empty_module_program_path"] = empty
    seen = {}

    def fake_mcp(*, tool, args, **_kwargs):
        seen["tool"] = tool
        seen["module_program_file"] = args["module_program_file"]
        return {"primary": {"successful": False, "status": "DEAD_END"}, "items": []}

    monkeypatch.setattr(pe, "invoke_mcp", fake_mcp)

    verdict = run_execute_stage(shared, side="adversary", phase_label="adversary:execute")

    assert verdict is not None and verdict.counterexample
    assert seen["tool"] == "runir.ps.find_solution"
    assert seen["module_program_file"] == str(empty)


def _build_ws(tmp_path, side):
    from lmp.runtime.workspace import build_workspace
    dom = tmp_path / "domain.pddl"
    dom.write_text("(define (domain d))")
    return build_workspace(
        side=side, output_dir=tmp_path / f"out_{side}", python="python",
        domain_pddl=dom, problem_dir=None, problem_names=[],
        current_module_program="(:program (:features) (:rules))", domain_name="gripper",
        trial_state_budget=1000, prove_max_time_s=180.0, execute_max_time_s=30.0,
    )


def test_initial_generator_prompt_names_existing_absolute_workspace_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_config: RunConfig
) -> None:
    from lmp.runtime import phase_agent
    from lmp.runtime.workspace import build_workspace

    monkeypatch.chdir(tmp_path)
    inputs = tmp_path / "inputs"
    problems = inputs / "problems"
    problems.mkdir(parents=True)
    domain = inputs / "domain.pddl"
    problem = problems / "p.pddl"
    domain.write_text("(define (domain d))", encoding="utf-8")
    problem.write_text("(define (problem p))", encoding="utf-8")
    ws = build_workspace(
        side="generator",
        output_dir=Path("relative-output"),
        python="python",
        domain_pddl=domain,
        problem_dir=problems,
        problem_names=[problem.name],
        current_module_program="(:program (:features) (:rules))",
        domain_name="gripper",
        trial_state_budget=1000,
    )
    generator: dict[str, Any] = {"ws": ws, "preamble": "", "seeded": False}
    body = build_proposal_prompt(cast(GeneratorNodeShared, {"generator": generator, "config": run_config}))
    captured_workspaces: list[Path] = []
    captured_prompts: list[str] = []

    def fake_agent(
        workspace: Path,
        prompt: str,
        config: RunConfig,
        timeout: float | None,
        session_id: str | None = None,
    ) -> AgentResult:
        captured_workspaces.append(workspace)
        captured_prompts.append(prompt)
        return AgentResult("ok", "raw", prompt, config.backend, None, 0, 0.0, session_id)

    def fake_record(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(phase_agent, "run_workspace_agent", fake_agent)
    monkeypatch.setattr(phase_agent, "record_agent", fake_record)
    phase_agent.run_phase_agent(
        cast(dict[str, Any], {"generator": generator, "config": run_config, "deadline": None, Keys.TIMING_STATE: init_timing(0.0)}),
        "generator",
        "propose",
        body,
    )

    assert ws.is_absolute()
    assert captured_workspaces == [ws]
    prompt = captured_prompts[0]
    for path in (ws / "domain.pddl", ws / "module_program.txt", ws / "problems" / problem.name):
        assert path.is_file()
        assert path.as_posix() in prompt
    assert "first non-empty module program" in prompt



def test_workspace_prove_sh_wall_is_bounded(tmp_path):
    """The agent's own ./prove.sh must use the bounded prove_max_time_s, not an unbounded wall."""
    txt = (_build_ws(tmp_path, "adversary") / "prove.sh").read_text()
    assert "lmp.runtime.runir_cli" in txt
    assert "max_time_seconds" in txt and "180" in txt
    assert "1000000000" not in txt


def test_workspace_has_execute_first_self_check(tmp_path):
    """Both sides get an ./execute.sh mirroring the one-rollout default execute gate."""
    for side in ("generator", "adversary"):
        ws = _build_ws(tmp_path, side)
        ex = ws / "execute.sh"
        assert ex.exists(), f"{side} missing execute.sh"
        txt = ex.read_text()
        assert "lmp.runtime.runir_cli" in txt
        assert "num_rollouts" in txt and "1" in txt
        assert '"witness_trace":False' in txt
        assert '"plan_trace":False' in txt
        assert '"successors":False' in txt
        assert "output_dir" in txt and "exec_checks" in txt
        assert "max_num_states" in txt and "1000" in txt and "max_time_seconds" in txt and "30" in txt
    # common + role-specific scripts still present
    assert (_build_ws(tmp_path, "generator") / "check.sh").exists()
    assert (_build_ws(tmp_path, "adversary") / "check.sh").exists()
    assert (_build_ws(tmp_path, "adversary") / "benchmark.sh").exists()
    benchmark = (_build_ws(tmp_path, "adversary") / "benchmark.sh").read_text(encoding="utf-8")
    plan = (_build_ws(tmp_path, "adversary") / "plan.sh").read_text(encoding="utf-8")
    assert "generate_benchmark_tasks" in benchmark
    assert "find_satisficing_plan_result" in benchmark
    assert "problem_dir" in benchmark and 'item.get("name")' in benchmark
    assert "PYTYR_MCP_BENCHMARK_ROOT" not in benchmark
    assert "planning-benchmarks" not in benchmark
    assert "find_satisficing_plan_result" in plan


def test_check_script_allocates_result_artifacts_without_overwrite(tmp_path):
    ws = _build_ws(tmp_path, "generator")
    checks = ws / "checks"
    checks.mkdir(exist_ok=True)
    old = checks / "check_001"
    old.mkdir()
    (old / "result.json").write_text("old\n", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "python"
    fake.write_text(
        '#!/usr/bin/env bash\n'
        'out=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--result-json" ]; then shift; out="$1"; fi\n'
        '  shift || true\n'
        'done\n'
        '[ -n "$out" ] || { echo "{}"; exit 0; }\n'
        "echo '{\"primary\":{\"successful\":true}}' > \"$out\"\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    proc = subprocess.run(
        ["bash", "./check.sh"],
        cwd=ws,
        env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
        text=True,
        capture_output=True,
        check=True,
    )

    created = checks / "check_002"
    assert old.joinpath("result.json").read_text(encoding="utf-8") == "old\n"
    assert created.joinpath("module_program.txt").is_file()
    assert created.joinpath("result.json").read_text(encoding="utf-8") == '{"primary":{"successful":true}}\n'
    assert created.joinpath("stdout.txt").read_text(encoding="utf-8") in ("", '{"primary":{"successful":true}}\n')
    assert created.joinpath("stderr.txt").read_text(encoding="utf-8") == ""
    assert '{"primary":{"successful":true}}' in proc.stdout


def test_proposal_prompt_includes_inline_diagnosis_preamble():
    shared = {"generator": {}}

    prompt = build_proposal_prompt(shared)

    assert prompt.startswith("## Required Proposal Context")
    assert "## Current Module Program Path" in prompt
    assert "## Domain Path" in prompt
    assert "## Problem Paths" in prompt
    assert "## PHASE: PROPOSE" in prompt


def test_proposal_prompt_includes_deadend_classifier_only_when_configured(tmp_path):
    classifier = tmp_path / "winner_classifier.txt"
    classifier.write_text("(:classifier (:symbol c) (:features) (:expression (or)))\n", encoding="utf-8")

    absent = build_proposal_prompt({"generator": {}, "config": SimpleNamespace(unsolvability_classifier_file=None)})
    present = build_proposal_prompt({"generator": {}, "config": SimpleNamespace(unsolvability_classifier_file=str(classifier))})

    assert "## Dead-End Classifier Path" not in absent
    assert "## Dead-End Classifier Path" in present
    assert classifier.as_posix() in present
    assert "features may reveal useful" in present

def test_generator_authoritative_trials_write_under_active_refinement(shared):
    side_dir = shared["paths"].side_dir("generator")
    cycle = side_dir / "cycle_001"
    refinement = cycle / "refinement_001"
    refinement.mkdir(parents=True)
    ws = side_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / ".current_cycle").write_text("cycle_001\n", encoding="utf-8")
    (ws / ".current_refinement").write_text("refinement_001\n", encoding="utf-8")
    (ws / ".current_node").write_text("validation\n", encoding="utf-8")
    program = side_dir / "module_program.txt"
    program.write_text("(:program)\n", encoding="utf-8")
    rec = {"name": "batch_001"}

    trial = pe._start_trial(shared, "generator", index=1, rec=rec, program_path=program)

    assert trial == refinement / "validation" / "trials" / "trial_001"
    assert (trial / "module_program.txt").read_text(encoding="utf-8") == "(:program)\n"


def test_adversary_benchmark_script_writes_under_active_refinement(tmp_path):
    ws = _build_ws(tmp_path, "adversary")
    (ws.parent / "cycle_001" / "refinement_001").mkdir(parents=True)
    (ws / ".current_cycle").write_text("cycle_001\n", encoding="utf-8")
    (ws / ".current_refinement").write_text("refinement_001\n", encoding="utf-8")
    (ws / ".current_node").write_text("benchmark_create\n", encoding="utf-8")
    script = (ws / "benchmark.sh").read_text(encoding="utf-8")

    assert 'node_output="../$cycle/$refinement/$node"' in script
    assert 'mkdir -p "$base"' in script
    assert 'work="$base/batch_' in script


def test_workspace_scripts_write_under_active_refinement(tmp_path):
    ws = _build_ws(tmp_path, "generator")
    (ws.parent / "cycle_001" / "refinement_001").mkdir(parents=True)
    (ws / ".current_cycle").write_text("cycle_001\n", encoding="utf-8")
    (ws / ".current_refinement").write_text("refinement_001\n", encoding="utf-8")
    (ws / ".current_node").write_text("propose\n", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "python"
    fake.write_text(
        '#!/usr/bin/env bash\n'
        'out=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--result-json" ]; then shift; out="$1"; fi\n'
        '  shift || true\n'
        'done\n'
        '[ -n "$out" ] || { echo "{}"; exit 0; }\n'
        "echo '{\"primary\":{\"successful\":true}}' > \"$out\"\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    subprocess.run(
        ["bash", "./check.sh"],
        cwd=ws,
        env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
        text=True,
        capture_output=True,
        check=True,
    )

    assert (ws.parent / "cycle_001" / "refinement_001" / "propose" / "checks" / "check_001" / "result.json").is_file()
    assert not (ws / "checks").exists()


def test_plan_script_allocates_under_active_refinement_side_artifacts(tmp_path):
    ws = _build_ws(tmp_path, "generator")
    (ws.parent / "cycle_001" / "refinement_001" / "propose").mkdir(parents=True)
    (ws / ".current_cycle").write_text("cycle_001\n", encoding="utf-8")
    (ws / ".current_refinement").write_text("refinement_001\n", encoding="utf-8")
    (ws / ".current_node").write_text("propose\n", encoding="utf-8")
    problems = ws / "problems"
    problems.mkdir(exist_ok=True)
    (problems / "bench_001.pddl").write_text("(define (problem p))\n", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "python"
    fake.write_text(
        '#!/usr/bin/env bash\n'
        'out=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--result-json" ]; then shift; out="$1"; fi\n'
        '  case "$1" in *.json) out="$1";; esac\n'
        '  shift || true\n'
        'done\n'
        'if [ -z "$out" ]; then echo "{}"; exit 0; fi\n'
        "echo '{\"primary\":{\"successful\":true}}' > \"$out\"\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    subprocess.run(
        ["bash", "./plan.sh", "bench_001.pddl"],
        cwd=ws,
        env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
        text=True,
        capture_output=True,
        check=True,
    )

    created = ws.parent / "cycle_001" / "refinement_001" / "propose" / "plan_checks" / "run_001"
    assert created.joinpath("plan_result.json").read_text(encoding="utf-8") == '{"primary":{"successful":true}}\n'
    assert created.joinpath("plan_result.json").is_file()
    assert created.joinpath("problem", "bench_001.pddl").is_file()
    assert not (ws / "refinement_001").exists()
    assert not (ws / "plan_checks").exists()


def test_terminate_script_allocates_under_active_refinement_side_artifacts(tmp_path):
    ws = _build_ws(tmp_path, "generator")
    (ws.parent / "cycle_001" / "refinement_001" / "propose").mkdir(parents=True)
    (ws / ".current_cycle").write_text("cycle_001\n", encoding="utf-8")
    (ws / ".current_refinement").write_text("refinement_001\n", encoding="utf-8")
    (ws / ".current_node").write_text("propose\n", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "python"
    fake.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "${1:-}" = "-c" ]; then exec python3 "$@"; fi\n'
        'out=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--result-json" ]; then shift; out="$1"; fi\n'
        '  shift || true\n'
        'done\n'
        '[ -n "$out" ] || { echo "{}"; exit 0; }\n'
        "echo '{\"primary\":{\"successful\":true}}' > \"$out\"\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    subprocess.run(
        ["bash", "./terminate.sh"],
        cwd=ws,
        env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
        text=True,
        capture_output=True,
        check=True,
    )

    created = ws.parent / "cycle_001" / "refinement_001" / "propose" / "termination_checks" / "run_001"
    args = json.loads(created.joinpath("args.json").read_text(encoding="utf-8"))
    assert args[RunirKeys.MAX_FEATURES] == STRUCTURAL_TERMINATION_MAX_FEATURES
    assert (
        args[RunirKeys.USE_INCOMPLETE_PREPROCESSING]
        is STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING
    )
    assert created.joinpath("result.json").read_text(encoding="utf-8") == '{"primary":{"successful":true}}\n'
    assert created.joinpath("stdout.txt").read_text(encoding="utf-8") in ("", '{"primary":{"successful":true}}\n')
    assert created.joinpath("stderr.txt").read_text(encoding="utf-8") == ""
    assert not (ws / "refinement_001").exists()
    assert not (ws / "termination_checks").exists()



def test_adversary_workspace_still_has_benchmark_script(tmp_path):
    ws = _build_ws(tmp_path, "adversary")

    assert (ws / "benchmark.sh").is_file()

def test_plan_script_rejects_path_like_problem_names(tmp_path):
    ws = _build_ws(tmp_path, "adversary")

    proc = subprocess.run(
        ["bash", "./plan.sh", "../domain.pddl"],
        cwd=ws,
        text=True,
        capture_output=True,
    )

    assert proc.returncode == 2
    assert "problem name must be a file in problems/" in proc.stderr
    assert not (ws / "plan_checks").exists()


def test_workspace_scripts_route_artifacts_to_active_node(tmp_path):
    """Agent-facing helper scripts route durable artifacts to active node dirs."""
    forbidden = ("mktemp", "rm -rf", "/tmp", "mkdir -p exec_check\n", "d=\"exec_check\"", "mkdir -p termination_check\n", "d=\"termination_check\"")
    for side in ("generator", "adversary"):
        ws = _build_ws(tmp_path, side)
        scripts = sorted(ws.glob("*.sh"))
        assert scripts
        text = "\n".join(p.read_text() for p in scripts)
        for token in forbidden:
            assert token not in text
        assert "wc -l" not in text
        assert "ls -d " not in text
        assert "ls problems/bench_" not in text
        assert " | tee " not in text
        for stale in (
            "plan.out",
            "plan.err",
            "gen.out",
            "gen.err",
            "solv.out",
            "solv.err",
        ):
            assert stale not in text
        assert '--result-json "$d/result.json"' in text
        assert '>"$d/stdout.txt" 2>"$d/stderr.txt"' in text
        assert "exec_checks/run_" in text
        assert "prove_checks/run_" in text
        assert "plan_checks/run_" in text
        assert '"$work/plan_result.json"' in text
        assert '>"$work/plan_stdout.txt" 2>"$work/plan_stderr.txt"' in text
        assert 'args.json' in text
        if side == "generator":
            check = (ws / "check.sh").read_text(encoding="utf-8")
            assert "checks/check_" in check
            assert '--result-json "$d/result.json"' in check
            assert '>"$d/stdout.txt" 2>"$d/stderr.txt"' in check
            assert 'mkdir "$d" 2>/dev/null' in check
        assert 'mkdir "$d" 2>/dev/null' in text
        assert 'mkdir "$work" 2>/dev/null' in text
        assert 'mkdir -p "$d"' not in text
        assert 'mkdir -p "$work"' not in text
        assert "termination_checks/run_" in text
        assert "runir-mcp/.venv" not in text
        assert "tyr-mcp/.venv" not in text
        assert "runir-mcp/.venv/bin/python" not in text
        assert "tyr-mcp/.venv/bin/python" not in text
        assert "-m pyrunir_mcp.invoke" not in text
        assert "-m pytyr_mcp.invoke" not in text
        assert "pyrunir-mcp-invoke" not in text
        assert "pytyr-mcp-invoke" not in text
        assert "lmp.runtime.runir_cli" in text
        assert "find_satisficing_plan_result" in text
        if side == "adversary":
            assert "generated_batches" in text and "batch_" in text
            assert '"$work/gen_result.json"' in text
            assert '>"$work/gen_stdout.txt" 2>"$work/gen_stderr.txt"' in text
            assert '"$work/solv_result.json"' in text
            assert '>"$work/solv_stdout.txt" 2>"$work/solv_stderr.txt"' in text


def test_workspace_uses_direct_planning_api(tmp_path):
    for side in ("generator", "adversary"):
        ws = _build_ws(tmp_path, side)
        text = "\n".join(script.read_text(encoding="utf-8") for script in ws.glob("*.sh"))
        assert "pytyr-mcp-invoke" not in text
        assert "pytyr_mcp.invoke" not in text
        assert "find_satisficing_plan_result" in text
        if side == "adversary":
            assert "generate_benchmark_tasks" in text


def _write_run_dir(run_dir, *, fmt="psv", dictionaries=("features", "rules", "actions", "atoms"), witness_id="open_state-001"):
    """Materialize a per-task run directory: dictionaries under dicts/, artifacts under failures/<id>/."""
    run_dir.mkdir(parents=True, exist_ok=True)
    dicts_dir = run_dir / "dicts"
    dicts_dir.mkdir(parents=True, exist_ok=True)
    for name in dictionaries:
        (dicts_dir / f"{name}.{fmt}").write_text("id\n", encoding="utf-8")
    (run_dir / f"summary.{fmt}").write_text("id\n", encoding="utf-8")
    failure = run_dir / "failures" / witness_id
    failure.mkdir(parents=True, exist_ok=True)
    for kind in ("witness", "witness_trace", "successors", "plan_trace", "facts"):
        (failure / f"{kind}.{fmt}").write_text("x\n", encoding="utf-8")


def test_format_prove_traces_renders_task_only_items_without_empty_metadata():
    from lmp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {"items": [{"task": "p1.pddl"}]},
        include_witness=False,
        include_witness_trace=False,
        include_successors=False,
        include_plan_trace=False,
    )

    assert text == "- counterexample task=p1.pddl"


def test_format_prove_traces_groups_by_dir_with_dictionaries(tmp_path):
    from lmp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "task": "p1.pddl",
                    "path": str(run_dir / "failures/open_state-001/witness.psv"),
                    "witness_trace_path": str(run_dir / "failures/open_state-001/witness_trace.psv"),
                    "successors_path": str(run_dir / "failures/open_state-001/successors.psv"),
                    "plan_trace_path": str(run_dir / "failures/open_state-001/plan_trace.psv"),
                }
            ],
        }
    )

    assert f"## dir={run_dir.as_posix()}" in text
    assert "dictionaries: dicts/features.psv dicts/rules.psv dicts/actions.psv dicts/atoms.psv" in text
    assert "summary: summary.psv" in text
    assert "- open_state-001 category=open_state" in text
    assert "task=p1.pddl" in text
    # the shared failures/<id>/ dir is named once, then the (self-labeling) filenames
    assert (
        "failures/open_state-001/: witness.psv witness_trace.psv successors.psv plan_trace.psv"
        in text
    )


def test_format_prove_traces_filters_optional_evidence_independently(tmp_path):
    from lmp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)
    result = {
        "output_dir": str(tmp_path / "execute"),
        "items": [
            {
                "id": "open_state-001",
                "category": "open_state",
                "task": "p1.pddl",
                "path": str(run_dir / "failures/open_state-001/witness.psv"),
                "witness_trace_path": str(run_dir / "failures/open_state-001/witness_trace.psv"),
                "successors_path": str(
                    run_dir / "failures/open_state-001/successors.psv"
                ),
                "plan_trace_path": str(
                    run_dir / "failures/open_state-001/plan_trace.psv"
                ),
            }
        ],
    }

    without_successors = format_prove_traces(result, include_successors=False)
    assert "successors.psv" not in without_successors
    assert "plan_trace.psv" in without_successors

    without_plan_trace = format_prove_traces(result, include_plan_trace=False)
    assert "successors.psv" in without_plan_trace
    assert "plan_trace.psv" not in without_plan_trace

    without_witness_trace = format_prove_traces(
        result, include_witness_trace=False
    )
    assert "witness.psv" in without_witness_trace
    assert "witness_trace.psv" not in without_witness_trace
    assert "reference witness traces" not in without_witness_trace
    assert "successors.psv" in without_witness_trace


def test_format_prove_traces_accepts_witness_and_facts_paths(tmp_path):
    from lmp.runtime.common import format_prove_traces

    run_dir = tmp_path / "prove" / "p1"
    _write_run_dir(run_dir)

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "prove"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "task": "p1.pddl",
                    "witness_path": str(
                        run_dir / "failures/open_state-001/witness.psv"
                    ),
                    "facts_path": str(run_dir / "failures/open_state-001/facts.psv"),
                }
            ],
        }
    )

    assert f"## dir={run_dir.as_posix()}" in text
    assert "dictionaries: dicts/features.psv dicts/rules.psv dicts/actions.psv dicts/atoms.psv" in text
    assert "Static atoms are listed in `dicts/atoms.*`; per-state `[facts]` rows list only fluent/derived pK aliases." in text
    assert "failures/open_state-001/: witness.psv facts.psv" in text


def test_format_prove_traces_includes_success_references(tmp_path):
    from lmp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)
    success = run_dir / "successes" / "success-001"
    success.mkdir(parents=True, exist_ok=True)
    (success / "witness_trace.psv").write_text("x\n", encoding="utf-8")

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "task": "p1.pddl",
                    "path": str(run_dir / "failures/open_state-001/witness.psv"),
                }
            ],
            "successes": [
                {
                    "kind": "success",
                    "id": "success-001",
                    "category": "success",
                    "task": "p1.pddl",
                    "witness_trace_path": str(success / "witness_trace.psv"),
                }
            ],
        },
        max_evidence_per_task=2,
    )

    assert "- success-001 category=success (successful reference; preserve this working behavior) task=p1.pddl" in text
    assert "successes/success-001/: witness_trace.psv" in text
    without_witness_trace = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "successes": [
                {
                    "kind": "success",
                    "id": "success-001",
                    "category": "success",
                    "task": "p1.pddl",
                    "witness_trace_path": str(success / "witness_trace.psv"),
                }
            ],
        },
        include_witness_trace=False,
    )
    assert without_witness_trace == "(no counterexample traces)"



def test_format_prove_traces_caps_non_cycle_evidence_per_task(tmp_path):
    from lmp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)
    for idx in range(1, 4):
        success = run_dir / "successes" / f"success-{idx:03d}"
        success.mkdir(parents=True, exist_ok=True)
        (success / "witness_trace.psv").write_text("x\n", encoding="utf-8")

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": "p1-failure-001",
                    "category": "open_state",
                    "task": "p1.pddl",
                    "path": str(run_dir / "failures/p1-failure-001/witness.psv"),
                },
                {
                    "id": "p1-failure-002",
                    "category": "cycle",
                    "task": "p1.pddl",
                    "path": str(run_dir / "failures/p1-failure-002/witness.psv"),
                },
                {
                    "id": "p2-failure-001",
                    "category": "open_state",
                    "task": "p2.pddl",
                    "path": str(run_dir / "failures/p2-failure-001/witness.psv"),
                },
            ],
            "successes": [
                {
                    "kind": "success",
                    "id": f"{task}-success-{idx}",
                    "category": "success",
                    "task": f"{task}.pddl",
                    "witness_trace_path": str(run_dir / f"successes/success-{idx:03d}/witness_trace.psv"),
                }
                for task in ("p1", "p2")
                for idx in (1, 2)
            ],
        },
        max_evidence_per_task=2,
    )

    assert "p1-failure-001" in text
    assert "p1-failure-002" in text
    assert "p1-success-1" in text
    assert "p1-success-2" not in text
    assert "p2-failure-001" in text
    assert "p2-success-1" in text
    assert "p2-success-2" not in text


def test_format_prove_traces_explicit_none_keeps_all_prompt_evidence():
    from lmp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {
            "items": [
                {"id": f"open_state-{idx:03d}", "category": "open_state", "path": f"failures/open_state-{idx:03d}/witness.psv"}
                for idx in range(1, 7)
            ],
            "successes": [
                {"kind": "success", "id": "success-001", "category": "success", "witness_trace_path": "successes/success-001/witness_trace.psv"}
            ],
        },
        max_evidence_per_task=None,
    )

    assert "open_state-006" in text
    assert "success-001" in text


def test_format_prove_traces_honors_output_format_flag(tmp_path):
    from lmp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir, fmt="md")

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "path": str(run_dir / "failures/open_state-001/witness.psv"),
                    "witness_trace_path": str(run_dir / "failures/open_state-001/witness_trace.psv"),
                }
            ],
        },
        output_format="md",
    )

    assert "dictionaries: dicts/features.md dicts/rules.md dicts/actions.md dicts/atoms.md" in text
    assert "summary: summary.md" in text
    assert "failures/open_state-001/: witness.md witness_trace.md" in text
    assert ".psv" not in text


def test_format_prove_traces_keeps_cycle_outside_per_task_cap():
    from lmp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {
            "items": [
                {"id": "open_state-001", "category": "open_state", "path": "failures/open_state-001/witness.psv"},
                {"id": "open_state-002", "category": "open_state", "path": "failures/open_state-002/witness.psv"},
                {"id": "cycle-003", "category": "cycle", "path": "failures/cycle-003/witness.psv"},
            ]
        },
        max_evidence_per_task=2,
    )

    assert "open_state-001" in text
    assert "open_state-002" in text
    assert "cycle-003" in text


def test_format_prove_traces_can_omit_cycle_explicitly():
    from lmp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {
            "items": [
                {"id": "open_state-001", "category": "open_state", "path": "failures/open_state-001/witness.psv"},
                {"id": "cycle-002", "category": "cycle", "path": "failures/cycle-002/witness.psv"},
            ]
        },
        max_evidence_per_task=1,
        include_cycle=False,
    )

    assert "open_state-001" in text
    assert "cycle-002" not in text


def test_format_prove_traces_omits_unresolvable_paths():
    from lmp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {
            "output_dir": "/run/prove",
            "items": [
                {"id": "ok", "category": "open_state", "path": "failures/ok/witness.psv"},
                {"id": "bad-parent", "category": "open_state", "path": "../secret.psv"},
                {"id": "bad-shallow", "category": "open_state", "path": "/tmp/secret.psv"},
            ],
        },
        max_evidence_per_task=None,
    )

    # a witness must resolve to a run directory (>=3 deep); the others can't and are omitted
    assert "## dir=/run/prove" in text
    assert "failures/ok/: witness.psv" in text
    assert "../secret.psv" not in text
    assert "/tmp/secret.psv" not in text
    assert text.count("path=<omitted>") == 2


def test_format_termination_traces_renders_witness_path(tmp_path):
    from lmp.runtime.common import format_termination_traces

    run = tmp_path / "terminate"
    failure = run / "failures" / "structural_termination-001"
    failure.mkdir(parents=True, exist_ok=True)
    (failure / "witness.psv").write_text("x\n", encoding="utf-8")

    text = format_termination_traces({
        "primary": {"program_status": "non_terminating", "nonterminating_modules": ["m1"]},
        "output_dir": str(run),
        "items": [
            {"module": "m1", "category": "structural_termination",
             "path": "failures/structural_termination-001/witness.psv"},
            {"module": "m2", "category": "structural_termination", "path": "../../outside.psv"},
        ],
    })

    assert "program termination status: non_terminating" in text
    assert "non-terminating module(s): m1" in text
    assert (failure / "witness.psv").as_posix() in text
    assert "outside.psv" not in text


def test_adversary_benchmark_propose_rejects_empty_problem_pool(monkeypatch, shared):
    node = AdversaryBenchmarkProposeNode()
    ws = shared["paths"].side_dir("adversary") / "workspace"
    (ws / "problems").mkdir(parents=True, exist_ok=True)
    (ws / "domain.pddl").write_text("(define (domain gripper))", encoding="utf-8")
    (ws / "module_program.txt").write_text("", encoding="utf-8")
    shared["adversary"]["ws"] = ws

    monkeypatch.setattr(
        "lmp.flow.benchmark_refinement.runtime.run_phase_agent",
        lambda *_args, **_kwargs: AgentResult(
            "helper failed before adding problems\nVERDICT: PROBE",
            "raw",
            "prompt",
            "dry-run",
            None,
            0,
            0.1,
        ),
    )

    prep = node.prep(shared)
    node.exec(prep)
    assert node.post(shared, prep, None) == "retry"
    assert shared["current_batch"] is None
    assert shared["train_batches"] == []
    assert shared["benchmark_rejection"] == "adversary benchmark agent did not return JSON"
    assert shared["benchmark_proposal_history"][-1]["status"] == "rejected"
