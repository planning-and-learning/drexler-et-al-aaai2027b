from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pyrunir_mcp.defaults import (
    STRUCTURAL_TERMINATION_MAX_FEATURES,
    STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
)
from pyrunir_mcp.enums import IncompleteTerminationStatus
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.keys import Keys
from lmp.runtime import runir_api
from lmp.runtime import runir_cli
from lmp.runtime.config import RunConfig
from lmp.runtime.mcp import is_resource_status, is_state_limit, is_time_limit
from lmp.runtime.planning_api import (
    find_satisficing_plan_result,
    generate_benchmark_tasks,
)
from lmp.runtime.runir_api import (
    _manifest_failure_items,
    _manifest_success_items,
    _run_failure_item,
    _solution_payload,
    reformat_module_program,
    write_empty_module_program,
)


@pytest.mark.parametrize(
    ("args", "error"),
    [({}, KeyError), ({RunirKeys.UNIVERSAL: "false"}, ValueError)],
)
def test_runir_cli_requires_boolean_universal(args, error):
    with pytest.raises(error):
        runir_cli._find_solution(args)


@pytest.mark.parametrize(
    "key",
    (
        RunirKeys.SOLUTION_WITNESS,
        RunirKeys.WITNESS_TRACE,
        RunirKeys.PLAN_TRACE,
        RunirKeys.SUCCESSORS,
        RunirKeys.TERMINATION_WITNESS,
    ),
)
def test_runir_cli_requires_boolean_ablation_flags(key):
    with pytest.raises(ValueError, match="must be a boolean"):
        runir_cli._optional_boolean({key: "false"}, key)


def test_current_local_api_contract(tmp_path):
    requested = tmp_path / "sample"
    requested.mkdir()
    (requested / "manifest.json").write_text("{}\n", encoding="utf-8")

    generated = generate_benchmark_tasks(
        RunConfig(domain_name="gripper"),
        output_dir=requested,
        batch_name="batch",
        configs=[{"num_balls": 1}],
    )

    actual = Path(generated["output_dir"])
    assert actual != requested
    assert generated["primary"]["counts"] == {"generated": 1, "invalid": 0}
    assert generated["items"][0]["name"] == "batch-001.pddl"
    assert Path(generated["items"][0]["task_path"]).is_file()
    assert Path(generated["artifacts"]["result_json"]).parent == actual

    identity_state: dict[str, Any] = {}
    task_path = Path(generated["items"][0]["task_path"])
    equivalent_task = tmp_path / "equivalent.pddl"
    equivalent_task.write_text(
        "; formatting-only copy\n" + task_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    first_identity = runir_api.task_identity(
        identity_state, generated["primary"]["domain_path"], task_path
    )
    assert runir_api.task_identity(
        identity_state, generated["primary"]["domain_path"], equivalent_task
    ) == first_identity
    assert len(runir_api.validation_state(identity_state).domains) == 1

    plan_dir = tmp_path / "plan"
    plan_dir.mkdir()
    (plan_dir / "summary.md").write_text("old\n", encoding="utf-8")
    plan = find_satisficing_plan_result(
        domain_file=generated["primary"]["domain_path"],
        problem_file=generated["items"][0]["task_path"],
        output_dir=plan_dir,
        max_num_states=10_000,
        max_time_seconds=5.0,
        include_plan_text=True,
    )
    plan_output = Path(plan["output_dir"])
    assert plan["solved"] is True
    assert plan_output != plan_dir
    assert Path(plan["artifacts"]["result_json"]).parent == plan_output
    assert Path(plan["artifacts"]["plan_txt"]).is_file()

    module_program = tmp_path / "module_program.txt"
    write_empty_module_program(
        {},
        generated["primary"]["domain_path"],
        module_program,
        tmp_path / "empty",
    )
    reformat_module_program(
        {},
        generated["primary"]["domain_path"], module_program, tmp_path / "reformat"
    )
    assert "(:entry empty)" in module_program.read_text(encoding="utf-8")

    (actual / "manifest.json").write_text(
        json.dumps(
            {
                "failures": [{"category": "open_state", "task_file": "p.pddl"}],
                "successes": [{"category": "success", "task_file": "p.pddl"}],
            }
        ),
        encoding="utf-8",
    )
    (actual / "run.json").write_text(
        json.dumps(
            {
                "counterexamples": [
                    {"category": "cycle", "subject": "p.pddl", "witness_path": "w.psv"},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert any(
        item.get("category") == "open_state"
        for item in _manifest_failure_items(actual, "p.pddl")
    )
    assert len(_manifest_success_items(actual, "p.pddl")) == 1
    assert _run_failure_item(actual, "p.pddl", "cycle") == {
        "category": "cycle",
        "subject": "p.pddl",
        "witness_path": "w.psv",
    }
    assert is_state_limit("out_of_states") and is_state_limit("OUT_OF_STATES")
    assert is_time_limit("out_of_time") and is_time_limit("OUT_OF_TIME")
    assert is_resource_status("out_of_memory")


def test_solution_payload_preserves_mixed_manifest_evidence(monkeypatch, tmp_path):
    output = tmp_path / "execute"
    output.mkdir()
    (output / "manifest.json").write_text(
        json.dumps({
            "failures": [
                {
                    "id": "open-001",
                    "category": "open_state",
                    "seed": 4,
                    "status": "failure",
                    "task_file": "p.pddl",
                    "witness_path": "failures/open-001/witness.psv",
                },
                {
                    "id": "cycle-002",
                    "category": "cycle",
                    "seed": 5,
                    "status": "failure",
                    "task_file": "p.pddl",
                    "witness_path": "failures/cycle-002/witness.psv",
                },
            ],
            "successes": [
                {
                    "id": "success-003",
                    "seed": 6,
                    "status": "success",
                    "task_file": "p.pddl",
                    "witness_trace_path": "successes/success-003/witness_trace.psv",
                }
            ],
        }),
        encoding="utf-8",
    )
    result = SimpleNamespace(
        status=SimpleNamespace(value="failure"),
        context=SimpleNamespace(problem_file=Path("p.pddl")),
        observation=SimpleNamespace(result_id="result_1", fingerprint=None),
        results=((0, SimpleNamespace(status=SimpleNamespace(name="FAILURE"), is_successful=lambda: False)),),
        universal=False,
    )
    monkeypatch.setattr(runir_api, "_category_from_result", lambda _result: "open_state")

    payload = _solution_payload(
        result,
        output,
        runir_api.RepeatFailureFeedback(False, 0, None),
    )

    assert [item["id"] for item in _manifest_failure_items(output, "p.pddl")] == [
        "open-001",
        "cycle-002",
    ]
    assert [item["id"] for item in payload["items"]] == ["open-001", "cycle-002"]
    assert [(item["seed"], item["status"]) for item in payload["items"]] == [
        (4, "failure"),
        (5, "failure"),
    ]
    assert [item["id"] for item in payload["successes"]] == ["success-003"]
    assert payload["successes"][0]["kind"] == "success"
    assert payload["successes"][0]["seed"] == 6
    assert payload["successes"][0]["status"] == "success"
    assert (
        payload["successes"][0]["witness_trace_path"]
        == "successes/success-003/witness_trace.psv"
    )


def test_solution_payload_emits_task_only_evidence_without_losing_routing_metadata(
    tmp_path,
):
    output = tmp_path / "prove"
    output.mkdir()
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "failures": [
                    {
                        "id": "open_state-001",
                        "category": "open_state",
                        "status": "failure",
                        "task_file": "p.pddl",
                        "witness_path": "failures/open_state-001/witness.psv",
                    }
                ],
                "successes": [
                    {
                        "id": "success-001",
                        "category": "success",
                        "task_file": "p.pddl",
                        "witness_trace_path": "successes/success-001/witness_trace.psv",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    fingerprint = SimpleNamespace(
        kind=SimpleNamespace(value="ps_ext_prove"),
        status=SimpleNamespace(value="failure"),
        problem_file="p.pddl",
        category="open_state",
        witness=("s1",),
    )
    result = SimpleNamespace(
        status=SimpleNamespace(value="failure"),
        context=SimpleNamespace(problem_file=Path("p.pddl")),
        observation=SimpleNamespace(result_id="result_1", fingerprint=fingerprint),
        results=((0, SimpleNamespace(
            status=SimpleNamespace(name="FAILURE"),
            is_successful=lambda: False,
        )),),
        universal=True,
    )

    payload = _solution_payload(
        result,
        output,
        runir_api.RepeatFailureFeedback(False, 0, fingerprint),
        include_evidence=False,
    )

    assert payload["items"] == [{"task": "p.pddl"}]
    assert payload["successes"] == []
    assert payload["primary"]["failure_category"] == "open_state"
    assert payload["observation"]["fingerprint"]["category"] == "open_state"


@pytest.mark.parametrize(
    ("failure_category", "expected_category"),
    [
        ("open_state", "open_state"),
        ("cycle", "cycle"),
        ("deadend", "deadend"),
    ],
)
def test_solution_payload_routes_manifest_outcome(
    tmp_path, failure_category, expected_category
):
    output = tmp_path / "prove"
    output.mkdir()
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "failures": [
                    {
                        "id": "open_state-001",
                        "category": failure_category,
                        "status": "out_of_states",
                        "task_file": "p.pddl",
                        "witness_path": "failures/open_state-001/witness.psv",
                    }
                ],
                "rollouts": [
                    {"status": "out_of_states", "successful": False}
                ],
            }
        ),
        encoding="utf-8",
    )
    result = SimpleNamespace(
        status=SimpleNamespace(value="failure"),
        context=SimpleNamespace(problem_file=Path("p.pddl")),
        observation=SimpleNamespace(result_id="result_1", fingerprint=None),
        results=(
            (
                0,
                SimpleNamespace(
                    status=SimpleNamespace(name="OUT_OF_STATES"),
                    is_successful=lambda: False,
                ),
            ),
        ),
        universal=True,
    )

    payload = _solution_payload(
        result,
        output,
        runir_api.RepeatFailureFeedback(False, 0, None),
    )

    assert payload["primary"]["category"] == expected_category
    assert payload["primary"]["status"] == "out_of_states"
    assert payload["primary"]["task_statuses"] == [("p.pddl", expected_category)]
    assert payload["items"][0]["category"] == failure_category
    assert payload["items"][0]["status"] == "out_of_states"


def test_solution_payload_does_not_fabricate_resource_evidence(tmp_path):
    output = tmp_path / "prove"
    output.mkdir()
    (output / "manifest.json").write_text(
        json.dumps({"failures": [], "successes": []}),
        encoding="utf-8",
    )
    result = SimpleNamespace(
        status=SimpleNamespace(value="failure"),
        context=SimpleNamespace(problem_file=Path("p.pddl")),
        observation=SimpleNamespace(result_id="result_1", fingerprint=None),
        results=((0, SimpleNamespace(
            status=SimpleNamespace(name="OUT_OF_STATES"),
            is_successful=lambda: False,
        )),),
        universal=True,
    )

    payload = _solution_payload(
        result,
        output,
        runir_api.RepeatFailureFeedback(False, 0, None),
    )

    assert payload["primary"]["category"] == "out_of_states"
    assert payload["primary"]["status"] == "out_of_states"
    assert payload["items"] == []


def test_termination_payload_forwards_incomplete_status(tmp_path):
    module = SimpleNamespace(
        get_memory_states=lambda: [object(), object(), object()],
        get_boolean_features=lambda: [object(), object()],
        get_numerical_features=lambda: [object()],
        get_concept_features=lambda: [object()] * 10,
        get_role_features=lambda: [object()] * 10,
    )
    result = SimpleNamespace(
        status=SimpleNamespace(value="success"),
        candidate=SimpleNamespace(
            value=SimpleNamespace(get_modules=lambda: [module])
        ),
        program_result=SimpleNamespace(
            status=SimpleNamespace(name="TERMINATING"),
            module_results=[SimpleNamespace(scc_results=None)],
        ),
        incomplete_termination_status=IncompleteTerminationStatus.PROVED,
        nonterminating_modules=(),
        observation=SimpleNamespace(result_id="result_1", fingerprint=None),
    )

    payload = runir_api._termination_payload(
        result,
        tmp_path,
        runir_api.RepeatFailureFeedback(False, 0, None),
    )

    assert (
        payload[RunirKeys.PRIMARY][RunirKeys.INCOMPLETE_TERMINATION_STATUS]
        == IncompleteTerminationStatus.PROVED.value
    )
    primary = payload[RunirKeys.PRIMARY]
    assert primary[Keys.STRUCTURAL_TERMINATION_NUM_SCCS] == 3
    assert primary[Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES] == 0
    assert primary[Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES] == 0
    assert primary[Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES] == 0


def test_structural_termination_counts_first_largest_scc() -> None:
    first = SimpleNamespace(booleans=[1, 2], numericals=[1])
    tied = SimpleNamespace(booleans=[1], numericals=[1, 2])
    smaller = SimpleNamespace(booleans=[1], numericals=[])
    result = SimpleNamespace(
        candidate=SimpleNamespace(
            value=SimpleNamespace(get_modules=lambda: [object()])
        ),
        program_result=SimpleNamespace(
            module_results=[
                SimpleNamespace(scc_results=[first, tied, smaller])
            ]
        ),
    )

    assert runir_api.structural_termination_scc_counts(result) == (3, 3, 2, 1)


def test_structural_termination_counts_empty_complete_scc_result() -> None:
    result = SimpleNamespace(
        candidate=SimpleNamespace(
            value=SimpleNamespace(get_modules=lambda: [object()])
        ),
        program_result=SimpleNamespace(
            module_results=[SimpleNamespace(scc_results=[])]
        ),
    )

    assert runir_api.structural_termination_scc_counts(result) == (0, 0, 0, 0)


def test_find_solution_adapter_uses_current_signature_and_dump_dir(monkeypatch, tmp_path):
    actual = tmp_path / "requested" / "run-002"
    captured = {}
    dump_options = {}

    class State:
        history_dir = None

        def task(self, _domain_file, _problem_file):
            return object()

        def module_program(self, _domain_file, _module_program_file):
            return object()

        def classifier(self, _domain_file, _classifier_file):
            return "classifier"

        def fold(self, _observation):
            return runir_api.RepeatFailureFeedback(False, 0, None)

        def dump_history(self, output_dir):
            self.history_dir = Path(output_dir)
            return self.history_dir / "history.json"

    state = State()
    result = SimpleNamespace(
        status=SimpleNamespace(value="success"),
        context=SimpleNamespace(problem_file=Path("p.pddl")),
        observation=SimpleNamespace(result_id="result_1", fingerprint=None),
        results=((0, SimpleNamespace(status=SimpleNamespace(name="SUCCESS"), is_successful=lambda: True)),),
        universal=True,
    )

    def fake_find_solution(_task, _program, **kwargs):
        captured.update(kwargs)
        return result

    def fake_dump(_result, _output_dir, **kwargs):
        dump_options.update(kwargs)
        actual.mkdir(parents=True)
        (actual / "result.json").write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(output_dir=actual, files=())

    monkeypatch.setattr(runir_api, "validation_state", lambda _shared: state)
    monkeypatch.setattr(runir_api, "find_solution", fake_find_solution)
    monkeypatch.setattr(runir_api, "dump_result", fake_dump)

    payload, _ = runir_api.run_find_solution(
        {"config": SimpleNamespace(output_format="psv")},
        domain_file="domain.pddl",
        problem_file="p.pddl",
        module_program_file="program.txt",
        classifier_file=None,
        output_dir=tmp_path / "requested",
        universal=True,
        num_rollouts=3,
        random_seed_start=7,
        max_num_states=10,
        max_time_seconds=1.0,
        include_witness=False,
        include_witness_trace=False,
        include_plan_trace=False,
        include_successors=False,
    )

    assert captured["classifier"] == "classifier"
    assert captured["universal"] is True
    assert captured["num_rollouts"] == 3
    assert captured["random_seed"] == 7
    assert captured["random_seed_start"] == 7
    assert captured["shuffle_choice_points"] is True
    assert "witness_trace" not in captured
    assert dump_options["include_witness"] is False
    assert dump_options["include_witness_trace"] is False
    assert dump_options["include_plan_trace"] is False
    assert dump_options["include_successors"] is False
    assert payload["output_dir"] == actual.as_posix()
    assert state.history_dir == actual / "history"


def test_hard_timeouts_bound_whole_runir_calls(monkeypatch):
    calls: list[dict[str, Any]] = []

    def fake_invoke_mcp(**kwargs):
        calls.append(kwargs)
        return {"primary": {"successful": True}}

    monkeypatch.setattr(runir_api, "invoke_mcp", fake_invoke_mcp)
    shared: dict[str, Any] = {"config": RunConfig("gripper")}
    runir_api.run_find_solution(
        shared,
        domain_file="domain.pddl",
        problem_file="problem.pddl",
        module_program_file="program.txt",
        classifier_file=None,
        output_dir="execute",
        universal=False,
        num_rollouts=5,
        random_seed_start=0,
        max_num_states=1_000_000,
        max_time_seconds=60.0,
        include_witness=False,
        include_witness_trace=False,
        include_plan_trace=True,
        include_successors=False,
        hard_timeout_seconds=60.0,
    )
    runir_api.run_find_solution(
        shared,
        domain_file="domain.pddl",
        problem_file="problem.pddl",
        module_program_file="program.txt",
        classifier_file=None,
        output_dir="prove",
        universal=True,
        num_rollouts=5,
        random_seed_start=0,
        max_num_states=1_000_000,
        max_time_seconds=60.0,
        hard_timeout_seconds=60.0,
    )
    runir_api.run_prove_termination(
        shared,
        domain_file="domain.pddl",
        module_program_file="program.txt",
        output_dir="terminate",
        include_witness=False,
        hard_timeout_seconds=300.0,
    )

    assert [call["tool"] for call in calls] == [
        "find-solution",
        "find-solution",
        "prove-termination",
    ]
    assert [call["timeout"] for call in calls] == [60.0, 60.0, 300.0]
    assert all(call["module"] == "lmp.runtime.runir_cli" for call in calls)
    assert all(call["args"]["max_num_states"] == 1_000_000 for call in calls[:2])
    assert all(call["args"]["max_time_seconds"] == 60.0 for call in calls[:2])
    assert [call["args"][RunirKeys.UNIVERSAL] for call in calls[:2]] == [False, True]
    assert calls[0]["args"][RunirKeys.SOLUTION_WITNESS] is False
    assert calls[0]["args"][RunirKeys.WITNESS_TRACE] is False
    assert calls[0]["args"][RunirKeys.PLAN_TRACE] is True
    assert calls[0]["args"][RunirKeys.SUCCESSORS] is False
    assert all(call["args"][RunirKeys.WITNESS_TRACE] is True for call in calls[1:2])
    assert all(
        call["args"][RunirKeys.SOLUTION_WITNESS] is True
        for call in calls[1:2]
    )
    assert all(call["args"][RunirKeys.PLAN_TRACE] is True for call in calls[1:2])
    assert all(call["args"][RunirKeys.SUCCESSORS] is True for call in calls[1:2])
    assert (
        calls[2]["args"][RunirKeys.MAX_FEATURES]
        == STRUCTURAL_TERMINATION_MAX_FEATURES
    )
    assert (
        calls[2]["args"][RunirKeys.USE_INCOMPLETE_PREPROCESSING]
        is STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING
    )
    assert calls[2]["args"][RunirKeys.TERMINATION_WITNESS] is False


def test_runir_cli_forwards_structural_termination_options(monkeypatch):
    seen: dict[str, Any] = {}

    def fake_run_prove_termination(_shared, **kwargs):
        seen.update(kwargs)
        return {"primary": {"successful": True}}, None

    monkeypatch.setattr(runir_cli, "run_prove_termination", fake_run_prove_termination)

    result = runir_cli._prove_termination(
        {
            "domain_file": "domain.pddl",
            "module_program_file": "program.txt",
            RunirKeys.OUTPUT_DIR: "termination",
            RunirKeys.MAX_FEATURES: 8,
            RunirKeys.USE_INCOMPLETE_PREPROCESSING: False,
            RunirKeys.TERMINATION_WITNESS: False,
        }
    )

    assert result["primary"]["successful"] is True
    assert seen["max_features"] == 8
    assert seen["use_incomplete_preprocessing"] is False
    assert seen["include_witness"] is False


def test_termination_adapter_controls_witness_dump(monkeypatch, tmp_path):
    dump_options: dict[str, Any] = {}
    result = SimpleNamespace(observation=object())

    class State:
        def domain(self, _domain_file):
            return object()

        def module_program(self, _domain_file, _module_program_file):
            return object()

        def fold(self, _observation):
            return runir_api.RepeatFailureFeedback(False, 0, None)

        def dump_history(self, _output_dir):
            return tmp_path / "history.json"

    monkeypatch.setattr(runir_api, "validation_state", lambda _shared: State())
    monkeypatch.setattr(runir_api, "prove_termination", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(
        runir_api,
        "dump_result",
        lambda _result, output, **kwargs: (
            dump_options.update(kwargs)
            or SimpleNamespace(output_dir=Path(output), files=())
        ),
    )
    monkeypatch.setattr(
        runir_api,
        "_termination_payload",
        lambda *_args: {"primary": {"successful": False}},
    )

    runir_api.run_prove_termination(
        {"config": SimpleNamespace(output_format="psv")},
        domain_file="domain.pddl",
        module_program_file="program.txt",
        output_dir=tmp_path / "terminate",
        include_witness=False,
    )

    assert dump_options["include_witness"] is False


def test_empty_module_program_delegates_to_runir_mcp(monkeypatch, tmp_path):
    domain = object()
    calls = []

    def fake_create_domain(domain_file):
        calls.append(("domain", domain_file))
        return domain

    def fake_create_program(domain_context, source_file):
        calls.append(("program", domain_context, source_file))
        return SimpleNamespace(value="runir-owned-empty")

    monkeypatch.setattr(runir_api, "create_domain_context", fake_create_domain)
    monkeypatch.setattr(runir_api, "create_module_program", fake_create_program)
    target = tmp_path / "empty.txt"

    result = write_empty_module_program(
        {},
        "domain.pddl",
        target,
        tmp_path / "artifacts",
    )

    assert calls == [
        ("domain", Path("domain.pddl").resolve()),
        ("program", domain, None),
    ]
    assert target.read_text(encoding="utf-8") == "runir-owned-empty\n"
    assert result["primary"]["successful"] is True
