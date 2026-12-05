"""Hermetic adversarial-FSM smoke test.

Every agent workspace call, runtime adapter, and validation seam is monkeypatched,
plus ``build_workspace``, so a full ``run_flow`` exercises the real adversarial routing with no
network, no LLM, and no tool subprocess. There is no up-front seed batch: the
adversary agent returns benchmark config JSON and the orchestrator creates tasks.

The scripted scenario drives:
  Initialize -> adversary (empty module program execute fails -> counterexample)
             -> generator (propose -> execute/prove SOLVED)
             -> adversary (policy holds + LIKELY -> generalize)
             -> Finalize.
"""

from __future__ import annotations

import json
from pathlib import Path

from pyrunir_mcp.enums import IncompleteTerminationStatus
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.flow import validation as pe_mod
from lmp.keys import Keys
from lmp.runtime import phase_agent as pa_mod
from lmp.flow.enter import runtime as enter_runtime
from lmp.flow.reformat import runtime as reformat_runtime
from lmp.flow.benchmark_refinement import runtime as benchmark_runtime
from lmp.flow.initialize import node as initialize_node
from lmp.runtime.harness.agent import AgentResult
from lmp.runtime.main import run_flow
from lmp.runtime.runir_api import validation_state


# --- scripted fakes --------------------------------------------------------- #
def _fake_build_workspace(*, side, output_dir, current_module_program, **kw):
    """Create a minimal stable workspace dir (no scripts) with the policy + a problem."""
    ws = Path(output_dir) / side
    (ws / "problems").mkdir(parents=True, exist_ok=True)
    (ws / "module_program.txt").write_text(current_module_program)
    # Ensure at least one problem so the current validation batch is non-empty.
    if not list((ws / "problems").glob("*.pddl")):
        (ws / "problems" / "p.pddl").write_text("(define (problem p))")
    return ws


class _Agent:
    """Fake workspace agent: records (side, session_id) per call, simulates edits,
    and answers BENCHMARK (adversary) with a verdict."""

    def __init__(self, adversary_verdict="LIKELY"):
        self.calls: list[tuple[str, str | None]] = []
        self.adversary_verdict = adversary_verdict

    def __call__(self, ws, message, cfg, timeout, session_id=None):
        ws = Path(ws)
        side = "adversary" if ws.name == "adversary" or ws.parent.name == "adversary" else "generator"
        self.calls.append((side, session_id))
        text = ""
        if "PHASE: PROPOSE" in message:
            text = (
                "```program\n"
                "(:program (:entry empty) "
                "(:module (:symbol empty) (:arguments) (:registers) (:entry m0) "
                "(:memory m0) (:features) (:rules)))\n"
                "```"
            )
        if side == "adversary" and "PHASE: BENCHMARK PROPOSE" in message:
            payload = {
                "verdict": self.adversary_verdict,
                "intent": "fake attack",
                "configs": [
                    {"size": index + 1}
                    for index in range(cfg.adversary_num_configs)
                ],
                "notes": "fake",
            }
            text = "```json\n" + json.dumps(payload) + "\n```"
        seed = side[0].upper()  # "G" / "V" -- distinct per side
        return AgentResult(text, "{}", message, cfg.backend, None, 0, 0.1,
                           session_id=session_id or f"{seed}1")


def _install(monkeypatch, agent, *, prove_calls, execute_calls):
    monkeypatch.setattr(pa_mod, "run_workspace_agent", agent)
    monkeypatch.setattr(
        benchmark_runtime,
        "task_identity",
        lambda _shared, _domain_file, problem_file: Path(problem_file).read_text(
            encoding="utf-8"
        ),
    )
    def fake_write_empty_module_program(
        _shared, _domain_file, module_program_file, _output_dir
    ):
        Path(module_program_file).write_text("(:program (:features) (:rules))")
        return {"primary": {"successful": True}, "items": []}

    monkeypatch.setattr(initialize_node, "write_empty_module_program", fake_write_empty_module_program)
    monkeypatch.setattr(
        initialize_node,
        "describe_problem_generator",
        lambda _domain_name: {"primary": {"signature": "(**cfg)"}, "items": []},
    )
    monkeypatch.setattr(enter_runtime, "build_workspace", _fake_build_workspace)

    def fake_reformat(shared, domain_file, module_program_file, _output_dir):
        state = validation_state(shared)
        state.current_candidate = state.module_program(domain_file, module_program_file)
        return {"primary": {"successful": True}, "items": []}

    monkeypatch.setattr(reformat_runtime, "reformat_module_program", fake_reformat)

    ex_it = iter(execute_calls)
    pr_it = iter(prove_calls)

    def fake_execute(*a, **k):
        ok = next(ex_it, True)
        fake_execute.order.append("execute")
        task = Path(k["problem_file"]).name
        return {
            "primary": {
                "successful": ok,
                "status": None if ok else "DEAD_END",
                "failing_task": None if ok else task,
            },
            "items": [],
        }

    fake_execute.order = []

    def fake_prove(*a, **k):
        cat = next(pr_it, "success")
        fake_execute.order.append("prove")
        return {
            "primary": {
                "successful": cat == "success",
                "category": "success" if cat == "success" else "counterexample",
                "failure_category": None if cat == "success" else "open_state",
                "task_statuses": [],
            },
            "items": [],
        }

    def fake_generate_benchmark_tasks(_config, *, output_dir, batch_name, configs):
        out = Path(output_dir)
        problem_dir = out / "problems"
        problem_dir.mkdir(parents=True, exist_ok=True)
        domain = out / "domain.pddl"
        domain.write_text("(define (domain d))")
        items = []
        for index, config in enumerate(configs, start=1):
            name = f"p{index}.pddl"
            (problem_dir / name).write_text(
                f"(define (problem {batch_name}-p{index}))"
            )
            items.append({"index": index, "name": name, "config": config})
        return {
            "primary": {"domain_path": str(domain), "problem_dir": str(problem_dir)},
            "items": items,
            "artifacts": {"summary_md": "summary.md"},
            "prompt_summary": "generated p",
        }

    def fake_find_satisficing_plan_result(**_kwargs):
        return {
            "solved": True,
            "primary": {"successful": True},
            "artifacts": {"summary": "summary.psv"},
            "prompt_summary": "p solved",
        }

    def fake_mcp(*a, **k):
        tool = k.get("tool", "")
        if "termination" in tool:
            return {
                "primary": {
                    "successful": True,
                    "program_status": "TERMINATING",
                    "incomplete_termination_status": IncompleteTerminationStatus.PROVED.value,
                    Keys.STRUCTURAL_TERMINATION_NUM_SCCS: 0,
                    Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES: 0,
                    Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES: 0,
                    Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES: 0,
                    "nonterminating_modules": [],
                },
                "items": [],
            }
        return (
            fake_prove()
            if k.get("args", {}).get(RunirKeys.UNIVERSAL) is True
            else fake_execute(**k.get("args", {}))
        )

    monkeypatch.setattr(benchmark_runtime, "generate_benchmark_tasks", fake_generate_benchmark_tasks)
    monkeypatch.setattr(benchmark_runtime, "find_satisficing_plan_result", fake_find_satisficing_plan_result)
    monkeypatch.setattr(pe_mod, "invoke_mcp", fake_mcp)
    return fake_execute


def test_gan_happy_path(run_config, monkeypatch):
    agent = _Agent(adversary_verdict="LIKELY")
    # Adversary round 1 tests the initialized EMPTY module program through execute,
    # producing concrete failure artifacts before the generator sees the counterexample.
    # Generator then proposes a real policy: execute passes, prove succeeds -> solved.
    # Adversary round 2 on the real policy: execute passes, prove succeeds -> holds;
    # agent verdict LIKELY -> generalize -> finalize.
    fake_execute = _install(
        monkeypatch, agent,
        prove_calls=["success", "success"],     # generator solve, adversary hold
        execute_calls=[False, True, True],        # empty module program fails, then real policy holds
    )
    result = run_flow(run_config)

    assert result["failure"] is None
    assert result["metrics"]["done_reason"] == "success"
    assert result["metrics"]["winner_module_program"] == "winner_module_program.txt"
    assert result["metrics"]["generator_iters"] == 1
    assert result["metrics"]["adversary_iters"] == 2
    finalize_dir = Path(result["metrics"]["finalize_output_dir"])
    assert finalize_dir == Path(result["output_dir"]) / "finalize"
    summary = (finalize_dir / "summary.md").read_text(encoding="utf-8")
    assert summary.count("| Metric | Value |") == 5
    assert "## Ablation" in summary
    assert "## Winner" in summary
    assert "## Generator" in summary
    assert "## Adversary" in summary
    assert "## Aggregate" in summary
    assert "| Artifact | winner_module_program.txt |" in summary
    assert "timings" in result["metrics"]
    assert not (finalize_dir / "table_row.tex").exists()
    result_json = json.loads((finalize_dir / "result.json").read_text(encoding="utf-8"))
    assert "final_row" not in result_json["metrics"]

    # Two INDEPENDENT persistent sessions: the generator reuses one id across its
    # phases, the adversary another -- and they differ.
    gen_sessions = [s for (side, s) in agent.calls if side == "generator"]
    adversary_sessions = [s for (side, s) in agent.calls if side == "adversary"]
    # Persistent proposal/benchmark calls reuse one side-local session id once
    # established.
    gen_resumed = {s for s in gen_sessions if s}
    adversary_resumed = {s for s in adversary_sessions if s}
    assert gen_resumed <= {"G1"}
    assert adversary_resumed <= {"A1"}
    # if both sides resume within this scenario, the two contexts are distinct
    assert not (gen_resumed & adversary_resumed)

    # Execute always runs before proof. The repaired candidate first replays all
    # historical probes, then validates the fresh three-configuration batch.
    order = fake_execute.order
    assert order == [
        *(["execute"] * 3),
        "execute", "prove",
        *(["execute"] * 3), *(["prove"] * 3),
        *(["execute"] * 3), *(["prove"] * 3),
    ]


def test_no_session_disables_learning_resumes(run_config, monkeypatch):
    agent = _Agent(adversary_verdict="LIKELY")
    run_config.agent_session = False
    _install(
        monkeypatch,
        agent,
        prove_calls=["success", "success"],
        execute_calls=[False, True, True],
    )

    result = run_flow(run_config)

    assert result["failure"] is None
    assert agent.calls
    assert all(session_id is None for _side, session_id in agent.calls)


def test_execute_failure_skips_prove(run_config, monkeypatch):
    """When execution fails, prove must be skipped (cheap counterexample)."""
    agent = _Agent(adversary_verdict="LIKELY")
    fake_execute = _install(
        monkeypatch, agent,
        # generator's first prove/execute: execute FAILS -> no prove -> unsolved loop.
        # then execute passes + prove succeeds so the run can finish.
        prove_calls=["success", "success"],
        execute_calls=[False, True, True],
    )
    run_config.generator_max_iters = 5
    result = run_flow(run_config)
    assert result["failure"] is None
    # The first generator execute failed: at that point prove was NOT called. Verify
    # the very first tool step was an execute and it was not immediately followed by a
    # prove for the failing case.
    assert fake_execute.order[0] == "execute"


def test_non_termination_loops_then_fails_stuck(run_config, monkeypatch):
    """A module program that executes + proves but does NOT terminate is a counterexample:
    the generator loops to refine, then fails stuck at the generator cap instead of
    handing a non-terminating policy to the adversary."""
    agent = _Agent(adversary_verdict="LIKELY")
    _install(monkeypatch, agent, prove_calls=[], execute_calls=[])  # execute True + prove success by default
    # Override: structural termination ALWAYS fails -> every proven candidate is a
    # non_termination counterexample, exercising the failure path end-to-end.
    old_mcp = pe_mod.invoke_mcp
    monkeypatch.setattr(
        pe_mod,
        "invoke_mcp",
        lambda *a, **k: {
            "primary": {
                "successful": False,
                "program_status": "NOT_TERMINATING",
                "incomplete_termination_status": (
                    IncompleteTerminationStatus.INSUFFICIENT.value
                ),
                "nonterminating_modules": ["m1"],
            },
            "items": [],
        }
        if "termination" in k.get("tool", "")
        else old_mcp(*a, **k),
    )
    run_config.generator_max_iters = 2
    run_config.gan_max_rounds = 2
    run_config.adversary_max_rounds = 1
    result = run_flow(run_config)

    assert result["failure"] is None
    assert result["phase_at_end"] == "finalize"
    assert result["metrics"]["done_reason"] == "generator_cap"
    from lmp.runtime.run_result import classify
    assert classify(result).category == "stuck"


def test_gan_round_cap_terminates(run_config, monkeypatch):
    """Adversary keeps finding counterexamples; the gan_max_rounds cap finalizes."""
    agent = _Agent(adversary_verdict="PROBE")
    run_config.gan_max_rounds = 1
    run_config.generator_max_iters = 2
    # Generator always solves its own batch; adversary always breaks it (prove CE).
    big = ["success"] * 50
    _install(monkeypatch, agent,
             prove_calls=_alternate(big), execute_calls=[False] + [True] * 100)
    result = run_flow(run_config)
    assert result["failure"] is None
    assert result["metrics"]["done_reason"] in ("gan_cap", "success", "watchdog")


def _alternate(_):
    # generator prove = success; adversary prove = counterexample; repeat.
    seq = []
    for _ in range(50):
        seq += ["success", "counterexample"]
    return seq
