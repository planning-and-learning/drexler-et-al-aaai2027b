"""Shared fixtures for the flow tests.

Tests are hermetic: no real LLM call and no real tool subprocess. The package is
imported straight from ``src`` (see ``[tool.pytest.ini_options]`` pythonpath).
"""

from __future__ import annotations

import pytest

from lmp.runtime.config import RunConfig
from lmp.runtime.shared import init_shared


@pytest.fixture
def run_config(tmp_path) -> RunConfig:
    """A minimal RunConfig with run artifacts isolated under tmp_path.

    Constructed directly (``validate()`` is not called) so it needs neither a
    backend executable nor the on-disk domain files. Budgets are kept tiny so a
    runaway loop in an FSM test fails fast instead of spinning.
    """
    return RunConfig(
        domain_name="gripper",
        backend="claude",
        run_root=str(tmp_path / "runs"),
        run_id="t",
        run_max_node_steps=200,
        run_watchdog_s=0.0,  # unlimited wall-clock; node-step cap is the guard
        adversary_batch_size=1,
        generator_max_repeat_failures=3,
        agent_timeout_s=30.0,
    )


@pytest.fixture
def shared(run_config) -> dict:
    """An initialized shared store (creates the run dirs / logs under tmp_path)."""
    return init_shared(run_config)
