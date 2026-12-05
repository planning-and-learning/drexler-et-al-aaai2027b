from __future__ import annotations

import tomllib
from pathlib import Path


def _pyproject() -> dict:
    return tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())


def test_project_name_matches_repo() -> None:
    assert _pyproject()["project"]["name"] == "learning-module-programs"


def test_console_scripts_are_declared() -> None:
    scripts = _pyproject()["project"]["scripts"]
    assert scripts == {
        "learn-module-programs": "lmp.runtime.main:main",
        "learning-module-programs": "lmp.runtime.main:main",
        "learning-module-programs-test-data": "lmp.runtime.test_data:main",
        "learn-module-programs-stability": "lmp.runtime.stability:main",
    }


def test_wheel_includes_runtime_package() -> None:
    assert _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/lmp"
    ]
