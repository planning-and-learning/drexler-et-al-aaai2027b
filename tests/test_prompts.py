"""Characterization tests for the agent-response parsers.

These pin the *current* behavior of the regex/balance parsers — including the
subtle "last match wins" rule that handles backends (e.g. codex) echoing the
prompt before the model's own answer.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast
from lmp.flow import prompts as flow_prompts
from lmp.flow.contracts import GeneratorNodeShared
from lmp.flow.propose import prompts as propose_prompts
from lmp.runtime.config import RunConfig
from lmp.runtime.harness.prompts import (
    extract_json,
    extract_module_program,
)

PROGRAM = "(:program (:entry \"m\") (:module (:symbol m) (:registers) (:entry m0) (:memory m0) (:features) (:rules)))"


class TestExtractModuleProgram:
    def test_fenced_program_lang(self):
        text = f"prose\n```program\n{PROGRAM}\n```\nmore"
        assert extract_module_program(text) == PROGRAM

    def test_fenced_lisp_and_scheme(self):
        assert extract_module_program(f"```lisp\n{PROGRAM}\n```") == PROGRAM
        assert extract_module_program(f"```scheme\n{PROGRAM}\n```") == PROGRAM

    def test_fenced_no_lang(self):
        assert extract_module_program(f"```\n{PROGRAM}\n```") == PROGRAM

    def test_multiline_nested_program_not_truncated(self):
        body = "(:program\n  (:entry \"m\")\n  (:module\n    (:symbol m)))"
        assert extract_module_program(f"```program\n{body}\n```") == body

    def test_bare_balanced_sexpr(self):
        text = f"here it is: {PROGRAM} done"
        assert extract_module_program(text) == PROGRAM

    def test_last_match_wins_fenced(self):
        # codex-echo: the prompt (with an example program) precedes the answer.
        first = "(:program (:entry \"a\"))"
        text = f"```program\n{first}\n```\n...\n```program\n{PROGRAM}\n```"
        assert extract_module_program(text) == PROGRAM

    def test_unbalanced_tail_falls_back_to_earlier(self):
        good = "(:program (:entry \"m\"))"
        # later occurrence is truncated (unbalanced); scanner falls back earlier.
        text = f"{good}\nthen a broken one: (:program (:entry \"m\""
        assert extract_module_program(text) == good

    def test_no_program_returns_none(self):
        assert extract_module_program("no policy here at all") is None


class TestExtractJson:
    def test_fenced_json(self):
        assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_nested_object_via_balance_scanner(self):
        text = 'prefix {"a": {"b": [1, 2]}, "c": 3} suffix'
        assert extract_json(text) == '{"a": {"b": [1, 2]}, "c": 3}'

    def test_brace_inside_string_is_ignored(self):
        text = '{"k": "a } b", "n": 1}'
        assert extract_json(text) == text

    def test_escaped_quote_in_string(self):
        text = '{"k": "she said \\"hi\\" }", "n": 1}'
        assert extract_json(text) == text

    def test_no_json_returns_none(self):
        assert extract_json("no object here") is None


def test_agent_prompts_are_declarative_and_contextual():
    combined = "\n".join([
        flow_prompts.build_generator_preamble(),
        flow_prompts.build_adversary_preamble(),
        flow_prompts.BENCHMARK,
    ])

    assert "Return one fenced JSON object" in combined
    assert "Latest Benchmark Artifacts" not in combined
    assert "Previous Benchmark Proposals" not in combined
    assert "Rejection From Previous Proposal" in combined
    assert "Generator Source" in combined
    assert "max_successful_benchmark_rounds" in combined
    assert "exactly 5" in combined
    assert "Do not run" in combined
    assert "call MCP" in combined
    assert "exec_checks/run_NNN/" not in combined
    assert "small accepted diagnostic batch" not in combined
    assert "Do not run tools." not in flow_prompts.REDESIGN_NOTE
    assert "read only explicitly named evidence" in flow_prompts.REDESIGN_NOTE
    assert "\\documentclass" in combined
    assert "at most four concept registers and at most four role" in combined
    assert "\\section{Termination}" in combined


def test_generator_propose_prompt_allows_redesign_and_keeps_phase_contract_crisp():
    combined = "\n".join([
        flow_prompts.build_generator_preamble(),
        propose_prompts.PROPOSE,
    ])

    assert "one complete revised Runir module program" in combined
    assert "Do not edit files" in combined
    assert "successful traces as regression references" not in combined
    assert "local bug or a wrong high-level abstraction" in combined
    assert "Wrong:" not in combined
    assert "Adaption:" not in combined
    assert "prefer a redesign with a simpler invariant" in combined
    assert "Use memory states, registers, and calls" in combined
    assert "Top goal: Generality" in combined
    assert "Soft goal 1: Total syntactic feature complexity" in combined
    assert "Soft goal 2: Memory-state control" in combined
    assert "Soft goal 3: Interpretable termination" in combined
    assert (
        "sum of the DL constructor-node counts of all declared feature expressions"
        in combined
    )
    assert "maximize control flow through memory states" in combined
    assert "termination proof becomes maximally efficient" in combined
    assert "prefer rules with Do bodies over rules with Sketch bodies" in combined
    assert "0-step" not in propose_prompts.PROPOSE
    assert "directly into a full" not in propose_prompts.PROPOSE
    assert "Every module, feature, and rule declaration" not in combined
    assert ":description" not in combined


def test_module_document_states_objective_hierarchy():
    document = (
        Path(__file__).parents[1] / "docs" / "module-syntax-semantics.tex"
    ).read_text(encoding="utf-8")

    assert r"\textbf{Top goal: Generality}" in document
    assert r"\textbf{Soft goal 1: Total syntactic feature complexity}" in document
    assert r"\textbf{Soft goal 2: Memory-state control}" in document
    assert r"\textbf{Soft goal 3: Interpretable termination}" in document
    assert "sum of the DL constructor-node counts" in document
    assert "maximize control flow through memory states" in document
    assert "termination proof becomes maximally efficient" in document
    assert "prefer rules with Do bodies over rules with Sketch bodies" in document


def test_generator_propose_prompt_explains_plan_trace_and_facts(tmp_path):
    ws = tmp_path / "ws"
    (ws / "problems").mkdir(parents=True)
    (ws / "domain.pddl").write_text("(define (domain d))", encoding="utf-8")
    (ws / "module_program.txt").write_text(PROGRAM, encoding="utf-8")
    (ws / "problems" / "p1.pddl").write_text("(define (problem p1))", encoding="utf-8")

    prompt = propose_prompts.build_proposal_prompt({
        "generator": {
            "ws": ws.as_posix(),
            "last_ce_traces": (
                "dictionaries: dicts/features.psv dicts/atoms.psv\n"
                "failures/open_state-001/: witness.psv witness_trace.psv successors.psv plan_trace.psv\n"
                "[plan] uses delta; [states] has feature values; [facts] has pK aliases"
            ),
        },
        "config": RunConfig(
            domain_name="hiking_binary",
            witness_trace=True,
            plan_trace=True,
            successors=True,
        ),
    })

    assert "plan_trace files as FF planner evidence" in prompt
    assert "Use witness_trace contents" in prompt
    assert "witness traces" in prompt
    assert "successful witness traces as regression references" in prompt
    assert "not module-program execution" in prompt
    assert "not a selected module transition" in prompt
    assert "successor" in prompt
    assert "plan traces" in prompt
    assert "[facts] sections" in prompt
    assert "atoms.* dictionary" in prompt
    assert "static atoms" in prompt
    assert "plan_trace.psv" in prompt
    assert "dicts/atoms.psv" in prompt


def test_generator_propose_prompt_omits_disabled_evidence_guidance(tmp_path):
    ws = tmp_path / "ws"
    (ws / "problems").mkdir(parents=True)
    (ws / "domain.pddl").write_text("(define (domain d))", encoding="utf-8")
    (ws / "module_program.txt").write_text(PROGRAM, encoding="utf-8")

    prompt = propose_prompts.build_proposal_prompt(
        {
            "generator": {
                "ws": ws.as_posix(),
                "last_ce_traces": "failures/open_state-001/: witness.psv facts.psv",
            },
            "config": RunConfig(
                domain_name="hiking_binary",
                witness_trace=False,
                successors=False,
                plan_trace=False,
            ),
        }
    )

    assert "successor" not in prompt
    assert "witness_trace" not in prompt
    assert "witness traces" not in prompt
    assert "plan_trace" not in prompt
    assert "plan-trace" not in prompt
    assert "plan traces" not in prompt
    assert "hstar or hlmcut" not in prompt
    assert "[facts] sections" not in prompt


def test_all_off_prompt_exposes_only_the_failing_task(tmp_path):
    ws = tmp_path / "ws"
    (ws / "problems").mkdir(parents=True)
    (ws / "domain.pddl").write_text("(define (domain d))", encoding="utf-8")
    (ws / "module_program.txt").write_text(PROGRAM, encoding="utf-8")
    (ws / "problems" / "task.pddl").write_text(
        "(define (problem task))", encoding="utf-8"
    )
    run = tmp_path / "run"
    failure = run / "failures" / "open-001"
    result = {
        "primary": {
            "category": "open_state",
            "status": "failure",
            "failure_category": "open_state",
        },
        "observation": {
            "fingerprint": {
                "category": "open_state",
                "status": "failure",
            }
        },
        "items": [{"task": "task.pddl"}],
    }
    config = RunConfig(domain_name="hiking_binary")
    solution_prompt = propose_prompts.build_proposal_prompt(
        {
            "generator": {
                "ws": ws,
                "last_ce_result": result,
                "last_ce_stage": "prove",
                "last_ce_detail": "proof failed",
                "last_ce_traces": "STALE_PREFORMATTED_MARKER",
            },
            "config": config,
        }
    )
    termination_prompt = propose_prompts.build_proposal_prompt(
        {
            "generator": {
                "ws": ws,
                "last_ce_result": {
                    "tool": "runir.ps.ext.prove_termination",
                    "primary": {
                        "program_status": "non_terminating",
                        "nonterminating_modules": ["main"],
                    },
                    "items": [
                        {
                            "module": "main",
                            "category": "structural_termination",
                            "path": (
                                failure / "TERMINATION_WITNESS_MARKER.psv"
                            ).as_posix(),
                        }
                    ],
                },
                "last_ce_stage": "terminate",
                "last_ce_detail": "structurally non-terminating",
            },
            "config": config,
        }
    )

    combined = solution_prompt + termination_prompt
    assert "- counterexample task=task.pddl" in solution_prompt
    assert "open_state" not in solution_prompt
    assert "status=failure" not in solution_prompt
    assert "result.json" not in solution_prompt
    assert "program termination status: non_terminating" in termination_prompt
    assert "non-terminating module(s): main" in termination_prompt
    for marker in (
        "SOLUTION_PATH_MARKER",
        "SOLUTION_WITNESS_MARKER",
        "WITNESS_TRACE_MARKER",
        "SUCCESSORS_MARKER",
        "PLAN_TRACE_MARKER",
        "FACTS_MARKER",
        "TERMINATION_WITNESS_MARKER",
        "STALE_PREFORMATTED_MARKER",
    ):
        assert marker not in combined
    assert "## Current Counterexample And Artifact Paths" not in combined


def test_scope_is_text_only_and_orchestrated():
    from lmp.runtime.harness.prompts import agentic_rules

    text = agentic_rules()
    assert "Read-only/declarative contract" in text
    assert "files or artifact roots explicitly named" in text
    assert "read-only file inspection commands" in text
    assert "do not execute commands" in text
    assert "call tools" in text
    assert "invoke MCP" in text
    assert "Return the requested value" in text
    assert "If a prompt names domain or problem paths" in text
    assert "you must read them before proposing" in text
    assert "counterexample or artifact paths" in text
    assert "predicates, actions, arities, objects, initial facts" in text
    assert "goal literals" in text
    assert "The orchestrator writes files" in text
    assert "runs every MCP tool" in text
    assert "Declarative outputs only" in text


def test_adversary_benchmark_prompt_includes_generator_signature():
    prompt = flow_prompts.build_benchmark({
        "config": RunConfig(domain_name="hiking_binary", adversary_batch_size=2),
        "generator_signature": "make_problem(num_couples: int, num_cars: int, num_places: int, seed: int | None = None) -> str | None",
        "benchmark_proposal_history": [{
            "attempt": 2,
            "adversary_round": 1,
            "status": "staged",
            "configs": [
                {"num_couples": 2, "num_cars": 1, "num_places": 3, "seed": 7},
                {"num_couples": 2, "num_cars": 1, "num_places": 3, "seed": 8},
            ],
            "task_identities": {"attack-001.pddl": "DO_NOT_PROMPT_FULL_TASK"},
            "batch_file": "DO_NOT_PROMPT_BATCH_OUTCOME.json",
            "proposal_file": "DO_NOT_PROMPT_PROPOSAL.json",
            "error_file": "DO_NOT_PROMPT_ERROR.json",
            "solvable": ["attack-001.pddl"],
            "stage": "prove",
            "category": "resource_limit",
            "verified": False,
            "detail": "proof reached the state limit",
            "executed_frontier": {"denominator": 1, "validated": 1, "resource": 0},
            "proved_frontier": {"denominator": 1, "proved": 0, "resource": 1},
        }],
        "last_validation_verdict": SimpleNamespace(
            stage="terminate",
            category=None,
            verified=True,
            detail="later generator validation must not overwrite adversary feedback",
        ),
        "executed_frontier": {"validated": 99, "resource": 0},
        "proved_frontier": {"proved": 99, "resource": 0},
        "adversary_round": 0,
    })

    assert "Generator Signature" in prompt
    assert "num_couples" in prompt
    assert "Do not invent aliases" in prompt
    assert "exactly 3" in prompt
    assert "until 2 distinct" in prompt
    assert "next_task_seed: 0" in prompt
    assert "max_seed_attempts_per_config: 30" in prompt
    assert "## Configuration History" in prompt
    assert "```psv\nnum_cars|num_couples|num_places\n1|2|3\n```" in prompt
    assert "Immediately Previous Proposed Task Outcome" in prompt
    assert "2|1|staged|prove|resource_limit|F|1|0|1|1|0|1|0|1" in prompt
    assert "attack-001.pddl" not in prompt
    assert "proof reached the state limit" not in prompt
    assert "later generator validation" not in prompt
    assert "DO_NOT_PROMPT_FULL_TASK" not in prompt
    assert "DO_NOT_PROMPT_BATCH_OUTCOME" not in prompt
    assert "DO_NOT_PROMPT_PROPOSAL" not in prompt
    assert "DO_NOT_PROMPT_ERROR" not in prompt


def test_rejected_task_outcome_omits_stale_validation_verdict():
    prompt = flow_prompts.build_benchmark({
        "config": RunConfig(domain_name="hiking_binary"),
        "benchmark_proposal_history": [{
            "attempt": 1,
            "status": "rejected",
            "reason": "generator rejected the config",
            "configs": [{"num_couples": 9}],
        }],
        "benchmark_rejection": "generator rejected the config",
        "last_validation_verdict": SimpleNamespace(
            stage="prove",
            category=None,
            verified=True,
            detail="stale proof from an earlier task",
        ),
        "executed_frontier": {"validated": 99},
        "proved_frontier": {"proved": 99},
        "adversary_round": 0,
    })

    outcome = prompt.split("## Immediately Previous Proposed Task Outcome", 1)[1].split(
        "## Rejection From Previous Proposal", 1
    )[0]
    assert "generator rejected the config" not in outcome
    assert "stale proof from an earlier task" not in outcome
    assert "generator rejected the config" in prompt.split(
        "## Rejection From Previous Proposal", 1
    )[1]


def test_adversary_benchmark_prompt_includes_only_promoted_workspace_problem_paths(tmp_path):
    domain = tmp_path / "domain.pddl"
    domain.write_text("(define (domain hiking))", encoding="utf-8")
    problem_dir = tmp_path / "problems"
    problem_dir.mkdir()
    (problem_dir / "p1.pddl").write_text("(define (problem p1))", encoding="utf-8")
    (problem_dir / "p2.pddl").write_text("(define (problem p2))", encoding="utf-8")
    workspace = tmp_path / "adversary" / "workspace"
    workspace_problems = workspace / "problems"
    workspace_problems.mkdir(parents=True)
    (workspace / "domain.pddl").write_text(domain.read_text(encoding="utf-8"), encoding="utf-8")
    promoted = workspace_problems / "promoted.pddl"
    promoted.write_text("(define (problem promoted))", encoding="utf-8")

    prompt = flow_prompts.build_benchmark({
        "config": RunConfig(domain_name="hiking_binary"),
        "paths": type("Paths", (), {"domain_pddl": domain})(),
        "adversary": {"ws": workspace},
        "generator_signature": "make_problem(num_couples: int, num_cars: int, num_places: int) -> str",
        "benchmark_proposal_history": [],
        "proved_frontier": {},
        "adversary_round": 0,
        "current_batch": {
            "name": "b",
            "dir": str(problem_dir),
            "solvable": ["p1.pddl", "p2.pddl"],
            "unsolvable": [],
            "configs": [{"num_couples": 1}],
            "status": "solvable",
        },
        "train_batches": [],
    })

    assert "Input File Paths" in prompt
    assert str(workspace / "domain.pddl") in prompt
    assert str(promoted) in prompt
    assert str(problem_dir / "p1.pddl") not in prompt
    assert str(problem_dir / "p2.pddl") not in prompt
    assert "Input File Contract" in prompt
    assert "must read the domain file and every listed problem file" in prompt
    assert "available predicates" in prompt
    assert "goal literals" in prompt
    assert "(define (problem p1))" not in prompt


def test_generator_propose_prompt_carries_real_runir_artifact_paths_without_raw_tables(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "problems").mkdir(parents=True)
    (ws / "domain.pddl").write_text("(define (domain d))", encoding="utf-8")
    (ws / "module_program.txt").write_text(PROGRAM, encoding="utf-8")
    (ws / "problems" / "p1.pddl").write_text("(define (problem p1))", encoding="utf-8")
    traces = (
        f"artifact_root={tmp_path / 'runir-ext'}\n"
        f"## dir={tmp_path / 'runir-ext'}\n"
        "dictionaries: dicts/actions.psv dicts/atoms.psv dicts/modules.psv dicts/memory.psv\n"
        "summary: summary.psv\n"
        "- open_state-001 category=open_state task=test-1.pddl\n"
        "    failures/open_state-001/: witness.psv witness_trace.psv successors.psv plan_trace.psv"
    )

    prompt = propose_prompts.build_proposal_prompt(cast(GeneratorNodeShared, {
        "generator": {"ws": ws.as_posix(), "last_ce_traces": traces},
        "config": RunConfig(
            domain_name="gripper",
            witness_trace=True,
            plan_trace=True,
            successors=True,
        ),
    }))

    assert "## Current Counterexample And Artifact Paths" in prompt
    assert "artifact_root=" in prompt
    assert "dicts/modules.psv" in prompt
    assert "dicts/memory.psv" in prompt
    assert "failures/open_state-001/: witness.psv witness_trace.psv successors.psv plan_trace.psv" in prompt
    assert "not module-program execution" in prompt
    assert "[state]" not in prompt
    assert "state|module|memory" not in prompt
