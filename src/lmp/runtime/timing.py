"""Wall-clock attribution for generator, adversary, and shared orchestration."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator, Literal, TypeAlias

from lmp.keys import Keys

Owner = Literal["generator", "adversary", "shared"]
TimingValue: TypeAlias = float | int
TimingBucket: TypeAlias = dict[str, TimingValue]
Timings: TypeAlias = dict[str, TimingBucket]


@dataclass
class TimingState:
    phase_started_at: float
    phase_total_s: dict[str, float]
    agentic_s: dict[str, float]
    n_agent_calls: dict[str, int]
    structural_termination_s: dict[str, float] = field(
        default_factory=lambda: {Keys.GENERATOR: 0.0, Keys.ADVERSARY: 0.0}
    )


@dataclass
class WallTimeSample:
    elapsed_s: float = 0.0


def init_timing(started_at: float) -> TimingState:
    return TimingState(
        phase_started_at=started_at,
        phase_total_s={Keys.GENERATOR: 0.0, Keys.ADVERSARY: 0.0, Keys.SHARED: 0.0},
        agentic_s={Keys.GENERATOR: 0.0, Keys.ADVERSARY: 0.0},
        n_agent_calls={Keys.GENERATOR: 0, Keys.ADVERSARY: 0},
    )


def _state(shared: dict[str, Any]) -> TimingState:
    state = shared.get(Keys.TIMING_STATE)
    if not isinstance(state, TimingState):
        raise RuntimeError("timing state is not initialized")
    return state


def phase_owner(phase: object) -> Owner:
    value = str(phase or "")
    if value.startswith("generator:"):
        return "generator"
    if value.startswith("adversary:"):
        return "adversary"
    return "shared"


def transition_phase(shared: dict[str, Any]) -> None:
    """Close the current phase immediately before ``current_phase`` changes."""
    state = _state(shared)
    now = time.monotonic()
    owner = phase_owner(shared.get("current_phase"))
    state.phase_total_s[owner] = state.phase_total_s.get(owner, 0.0) + max(
        0.0,
        now - state.phase_started_at,
    )
    state.phase_started_at = now


@contextmanager
def agent_timer(shared: dict[str, Any], side: str) -> Generator[None, None, None]:
    """Count one agent call and its wall time, including failures and timeouts."""
    if side not in (Keys.GENERATOR, Keys.ADVERSARY):
        raise ValueError(f"unknown agent side: {side}")
    state = _state(shared)
    started_at = time.monotonic()
    try:
        yield
    finally:
        elapsed = max(0.0, time.monotonic() - started_at)
        state.agentic_s[side] = state.agentic_s.get(side, 0.0) + elapsed
        state.n_agent_calls[side] = state.n_agent_calls.get(side, 0) + 1


@contextmanager
def structural_termination_timer(
    shared: dict[str, Any],
    side: str,
) -> Generator[WallTimeSample, None, None]:
    """Accumulate structural-termination wall time, including failed calls."""
    if side not in (Keys.GENERATOR, Keys.ADVERSARY):
        raise ValueError(f"unknown structural-termination side: {side}")
    state = _state(shared)
    sample = WallTimeSample()
    started_at = time.monotonic()
    try:
        yield sample
    finally:
        sample.elapsed_s = max(0.0, time.monotonic() - started_at)
        state.structural_termination_s[side] = (
            state.structural_termination_s.get(side, 0.0) + sample.elapsed_s
        )


def snapshot_timing(shared: dict[str, Any]) -> Timings:
    """Return one terminal snapshot whose aggregate total equals run elapsed time."""
    state = _state(shared)
    now = time.monotonic()
    elapsed = max(0.0, now - float(shared.get("started_at", now)))
    totals = dict(state.phase_total_s)
    owner = phase_owner(shared.get("current_phase"))
    totals[owner] = totals.get(owner, 0.0) + max(0.0, now - state.phase_started_at)

    raw_generator_total = max(0.0, totals.get(Keys.GENERATOR, 0.0))
    raw_adversary_total = max(0.0, totals.get(Keys.ADVERSARY, 0.0))

    def seconds(value: float) -> float:
        return round(max(0.0, value), 2)

    aggregate_total = seconds(elapsed)
    generator_total = min(aggregate_total, seconds(raw_generator_total))
    adversary_total = min(
        seconds(aggregate_total - generator_total),
        seconds(raw_adversary_total),
    )
    shared_total = seconds(aggregate_total - generator_total - adversary_total)
    generator_agentic = min(
        generator_total,
        seconds(state.agentic_s.get(Keys.GENERATOR, 0.0)),
    )
    adversary_agentic = min(
        adversary_total,
        seconds(state.agentic_s.get(Keys.ADVERSARY, 0.0)),
    )
    generator_non_agentic = seconds(generator_total - generator_agentic)
    adversary_non_agentic = seconds(adversary_total - adversary_agentic)
    aggregate_agentic = seconds(generator_agentic + adversary_agentic)
    aggregate_non_agentic = seconds(aggregate_total - aggregate_agentic)
    raw_generator_termination = state.structural_termination_s.get(
        Keys.GENERATOR,
        0.0,
    )
    raw_adversary_termination = state.structural_termination_s.get(
        Keys.ADVERSARY,
        0.0,
    )
    generator_termination = seconds(raw_generator_termination)
    adversary_termination = seconds(raw_adversary_termination)

    return {
        Keys.GENERATOR: {
            Keys.AGENTIC_S: generator_agentic,
            Keys.NON_AGENTIC_S: generator_non_agentic,
            Keys.STRUCTURAL_TERMINATION_S: generator_termination,
            Keys.TOTAL_S: generator_total,
            Keys.N_AGENT_CALLS: state.n_agent_calls.get(Keys.GENERATOR, 0),
        },
        Keys.ADVERSARY: {
            Keys.AGENTIC_S: adversary_agentic,
            Keys.NON_AGENTIC_S: adversary_non_agentic,
            Keys.STRUCTURAL_TERMINATION_S: adversary_termination,
            Keys.TOTAL_S: adversary_total,
            Keys.N_AGENT_CALLS: state.n_agent_calls.get(Keys.ADVERSARY, 0),
        },
        Keys.SHARED: {
            Keys.NON_AGENTIC_S: shared_total,
            Keys.TOTAL_S: shared_total,
        },
        Keys.AGGREGATE: {
            Keys.AGENTIC_S: aggregate_agentic,
            Keys.NON_AGENTIC_S: aggregate_non_agentic,
            Keys.STRUCTURAL_TERMINATION_S: seconds(
                raw_generator_termination + raw_adversary_termination
            ),
            Keys.TOTAL_S: aggregate_total,
            Keys.N_AGENT_CALLS: (
                state.n_agent_calls.get(Keys.GENERATOR, 0)
                + state.n_agent_calls.get(Keys.ADVERSARY, 0)
            ),
        },
    }
