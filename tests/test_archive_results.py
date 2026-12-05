"""Preflight test for the results archive helper."""

from __future__ import annotations

import subprocess
from pathlib import Path


def test_archive_results_rejects_missing_inputs(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "experiments/scripts/archive-results.sh"
    )
    result = subprocess.run(
        [script, "pack", "sample"],
        cwd=tmp_path,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 1
    assert "no runs or heldout directory found" in result.stderr
    assert not list(tmp_path.glob("*.zip"))

