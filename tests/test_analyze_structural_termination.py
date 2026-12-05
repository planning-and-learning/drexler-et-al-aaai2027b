from pathlib import Path

import pytest

from lmp import analyze_structural_termination


def test_structural_termination_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs_dir = tmp_path / "runs"
    cycle_dir = runs_dir / "gripper" / "run" / "generator" / "cycle_001"
    for index in (1, 2):
        refinement_dir = cycle_dir / f"refinement_{index:03d}"
        raw_program = refinement_dir / "propose" / "module_program.end.txt"
        executed_program = (
            refinement_dir
            / "execute"
            / "trials"
            / "trial_001"
            / "module_program.txt"
        )
        raw_program.parent.mkdir(parents=True)
        executed_program.parent.mkdir(parents=True)
        raw_program.touch()
        executed_program.touch()

    def evaluate(
        domain_file: Path,
        program_file: Path,
        *,
        use_incomplete_preprocessing: bool,
        use_memory_scc_scope: bool,
    ) -> tuple[bool, bool, float] | str | None:
        assert domain_file == cycle_dir / "enter" / "problem_pool" / "domain.pddl"
        refinement = program_file.parents[3].name
        if (
            use_incomplete_preprocessing
            and not use_memory_scc_scope
            and refinement == "refinement_002"
        ):
            return "timeout"
        terminating = not (
            use_memory_scc_scope and refinement == "refinement_002"
        )
        seconds = 1.25 if refinement == "refinement_001" else 0.75
        return terminating, use_incomplete_preprocessing and terminating, seconds

    monkeypatch.setattr(analyze_structural_termination, "_evaluate", evaluate)

    assert analyze_structural_termination.main([str(runs_dir)]) == 0
    assert capsys.readouterr().out == (
        "Proposed module programs: 2\n"
        "\n"
        "| use_incomplete_preprocessing | use_memory_scc_scope | Computed | Timeouts "
        "| True | Incomplete proved | Total computed prove_termination time (s) |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| false | false | 2 | 0 | 2 | 0 | 2.000000 |\n"
        "| false | true | 2 | 0 | 1 | 0 | 2.000000 |\n"
        "| true | false | 1 | 1 | 1 | 1 | 1.250000 |\n"
        "| true | true | 2 | 0 | 1 | 1 | 2.000000 |\n"
    )
