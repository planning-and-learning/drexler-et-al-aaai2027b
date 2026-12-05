from __future__ import annotations

from lmp.runtime.shared import copy_problem_preserving_conflicts


def test_workspace_problem_copy_is_idempotent_for_same_content(tmp_path):
    src = tmp_path / "src" / "p.pddl"
    src.parent.mkdir()
    src.write_text("same", encoding="utf-8")
    dst = tmp_path / "dst"
    dst.mkdir()

    first = copy_problem_preserving_conflicts(src, dst)
    second = copy_problem_preserving_conflicts(src, dst)

    assert first == second == dst / "p.pddl"
    assert sorted(p.name for p in dst.glob("*.pddl")) == ["p.pddl"]


def test_workspace_problem_copy_suffixes_conflicting_filename(tmp_path):
    src = tmp_path / "src" / "p.pddl"
    src.parent.mkdir()
    src.write_text("new", encoding="utf-8")
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "p.pddl").write_text("old", encoding="utf-8")

    copied = copy_problem_preserving_conflicts(src, dst)

    assert copied == dst / "p__002.pddl"
    assert (dst / "p.pddl").read_text(encoding="utf-8") == "old"
    assert copied.read_text(encoding="utf-8") == "new"


def test_counterexample_problem_copy_suffixes_conflicting_filename(tmp_path):
    src = tmp_path / "src" / "ce.pddl"
    src.parent.mkdir()
    src.write_text("counterexample two", encoding="utf-8")
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "ce.pddl").write_text("counterexample one", encoding="utf-8")

    copied = copy_problem_preserving_conflicts(src, dst)

    assert copied == dst / "ce__002.pddl"
    assert sorted(p.name for p in dst.glob("*.pddl")) == ["ce.pddl", "ce__002.pddl"]

def test_solvable_problem_dir_reuses_identical_filtered_file(tmp_path):
    from lmp.runtime.common import solvable_problem_dir

    batch = tmp_path / "batch"
    batch.mkdir()
    (batch / "p.pddl").write_text("same", encoding="utf-8")
    filtered = tmp_path / "batch__solvable"
    filtered.mkdir()
    (filtered / "p.pddl").write_text("same", encoding="utf-8")

    result = solvable_problem_dir({"dir": str(batch), "solvable": ["p.pddl"], "unsolvable": ["u.pddl"]})

    assert result == filtered
    assert (filtered / "p.pddl").read_text(encoding="utf-8") == "same"


def test_solvable_problem_dir_rejects_conflicting_filtered_file(tmp_path):
    import pytest

    from lmp.runtime.common import solvable_problem_dir

    batch = tmp_path / "batch"
    batch.mkdir()
    (batch / "p.pddl").write_text("source", encoding="utf-8")
    filtered = tmp_path / "batch__solvable"
    filtered.mkdir()
    (filtered / "p.pddl").write_text("stale", encoding="utf-8")

    with pytest.raises(FileExistsError):
        solvable_problem_dir({"dir": str(batch), "solvable": ["p.pddl"], "unsolvable": ["u.pddl"]})

    assert (filtered / "p.pddl").read_text(encoding="utf-8") == "stale"
