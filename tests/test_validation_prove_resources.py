from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from lmp.flow import validation


class FakePaths:
    def __init__(self, root: Path):
        self.root = root
        self.domain_pddl = root / "domain.pddl"
        self.domain_pddl.write_text("(define (domain d))", encoding="utf-8")

    def side_dir(self, side: str) -> Path:
        path = self.root / side
        path.mkdir(parents=True, exist_ok=True)
        return path


def test_prove_counterexample_retains_timeout_tasks(monkeypatch, tmp_path):
    problem_dir = tmp_path / "batch"
    problem_dir.mkdir()
    for name in ("fail.pddl", "slow.pddl"):
        (problem_dir / name).write_text(f"(define (problem {name[:-5]}))", encoding="utf-8")
    module_program = tmp_path / "module_program.txt"
    module_program.write_text("(:module-program)", encoding="utf-8")
    shared = {
        "config": SimpleNamespace(
            prove_max_time_s=5.0,
            validation_max_num_states=10,
            prove_max_time=1.0,
            validation_num_rollouts=1,
            unsolvability_classifier_file=None,
            output_format="markdown",
            solution_witness=False,
            witness_trace=True,
            successors=True,
            plan_trace=True,
            termination_witness=False,
        ),
        "paths": FakePaths(tmp_path),
        "current_batch": {
            "name": "batch_001",
            "dir": str(problem_dir),
            "solvable": ["fail.pddl", "slow.pddl"],
            "domain_pddl": str(tmp_path / "domain.pddl"),
        },
        "current_module_program_path": str(module_program),
        "module_program_index": 1,
        "current_node_output_dir": str(tmp_path / "prove"),
        "deadline": None,
        "proved_frontier": {},
        "executed_frontier": {},
        "validation_context": {},
    }

    def fake_invoke_mcp(**kwargs):
        assert kwargs["args"]["include_witness"] is False
        problem = Path(kwargs["args"]["problem_file"]).name
        if problem == "fail.pddl":
            return {
                "primary": {"successful": False, "category": "open_state", "failure_category": "open_state"},
                "items": [{"task": problem}],
            }
        return {"primary": {"successful": False, "category": "timeout"}, "items": []}

    monkeypatch.setattr(validation, "invoke_mcp", fake_invoke_mcp)

    verdict = validation.run_prove_stage(shared, side="generator", phase_label="generator:prove")

    assert verdict.counterexample is True
    assert "slow.pddl" in shared["current_batch"]["solvable"]
    assert (problem_dir / "slow.pddl").exists()
