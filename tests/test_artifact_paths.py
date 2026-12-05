from __future__ import annotations

from pathlib import Path

from lmp.runtime.artifact_paths import (
    dictionary_files,
    relative_artifact,
    run_dir_for,
    safe_artifact_path,
    with_format,
)


def test_artifact_path_helpers(tmp_path: Path):
    root = tmp_path.resolve()
    run_dir = root / "task"
    witness = run_dir / "failures" / "open-001" / "witness.psv"
    dicts = run_dir / "dicts"
    dicts.mkdir(parents=True)
    (dicts / "features.md").touch()
    (dicts / "actions.md").touch()

    assert safe_artifact_path("../outside.psv", root.as_posix()) is None
    assert safe_artifact_path(witness.as_posix()) == witness.as_posix()
    assert (
        safe_artifact_path("task/failure.psv", root.as_posix())
        == (root / "task" / "failure.psv").as_posix()
    )
    assert (
        with_format(witness.as_posix(), "md") == witness.with_suffix(".md").as_posix()
    )
    assert with_format("notes.txt", "md") == "notes.txt"
    assert run_dir_for(witness.as_posix()) == run_dir.as_posix()
    assert dictionary_files(run_dir.as_posix(), "md") == [
        "dicts/features.md",
        "dicts/actions.md",
    ]
    assert (
        relative_artifact(witness.as_posix(), run_dir.as_posix(), None, "json")
        == "failures/open-001/witness.json"
    )
