"""Send ONE focused phase message to a given side's resumed workspace session.

Phase-agent runner keyed
on ``side`` ("generator" | "adversary"), it threads THAT agent's persistent
``session_id`` so the two agents keep two INDEPENDENT continuous contexts across
the whole adversarial run while PocketFlow drives the transitions.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .common import record_agent
from .config import RunConfig
from .harness.agent import AgentResult, run_workspace_agent
from .harness.prompts import read_doc
from .timing import agent_timer
from .types import Side


def _workspace_input_paths_note(workspace: str | Path) -> str:
    ws = Path(workspace)
    problem_paths = sorted((ws / "problems").glob("*.pddl")) if (ws / "problems").is_dir() else []
    lines = [
        "## Input file paths",
        read_doc("INPUT_FILES.md"),
        "",
        f"- domain_pddl: `{(ws / 'domain.pddl').as_posix()}`",
    ]
    if problem_paths:
        lines.append("- problems:")
        lines.extend(f"  - `{p.as_posix()}`" for p in problem_paths)
    else:
        lines.append("- problems: (none yet)")
    return "\n".join(lines)


def workspace_timeout(cfg: RunConfig, deadline: float | None) -> float | None:
    """Wall budget for one agentic phase call (None = unbounded; a run deadline caps it)."""
    base_value = float(cfg.agent_workspace_timeout_s)
    base = None if base_value <= 0 else base_value
    if deadline is None:
        return base
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        from .shared import WatchdogStop

        raise WatchdogStop(f"run_watchdog_s={cfg.run_watchdog_s} exceeded before agent call")
    return remaining if base is None else min(base, remaining)


def run_phase_agent(
    shared: dict[str, Any],
    side: Side,
    phase: str,
    body: str,
    *,
    persist_session: bool = True,
) -> AgentResult:
    """Resume ``shared[side]``'s workspace session and run one phase message.

    On the first call of a session it prepends the seeding preamble; any pending
    one-shot note (e.g. a fresh counterexample) is prepended once. Returns the
    ``AgentResult`` and threads the new ``session_id`` back into ``shared[side]``
    so the next phase continues it. Backend failures propagate to the run failure
    path; they must not be converted into empty agent output."""
    a = shared[side]
    cfg = shared["config"]
    persist_session = persist_session and cfg.agent_session
    parts: list[str] = []
    if not a.get("seeded") or not persist_session:
        parts.append(a.get("preamble", ""))
        if persist_session:
            a["seeded"] = True
    for key in ("counterexample_note", "policy_note", "redesign_note"):
        if a.get(key):
            parts.append(a.pop(key))
    if side == "generator":
        parts.append(_workspace_input_paths_note(a["ws"]))
    parts.append(body)
    message = "\n\n".join(p for p in parts if p)
    with agent_timer(shared, side):
        result = run_workspace_agent(
            a["ws"], message, cfg,
            timeout=workspace_timeout(cfg, shared.get("deadline")),
            session_id=a.get("session_id") if persist_session else None,
        )
    if persist_session:
        a["session_id"] = result.session_id or a.get("session_id")
    a["last_result"] = result
    record_agent(shared, f"{side}:{phase}", result, agentic=True, workspace=str(a["ws"]))
    return result
