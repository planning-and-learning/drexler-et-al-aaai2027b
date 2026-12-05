"""Classify a run's outcome as a clean termination or a pipeline failure.

The target is liveness: the pipeline must always make clean progress to a terminal
state. A run is a FAILURE only if it got stuck, crashed, hung, or ended in an
inconsistent way. Legitimate successful learning outcomes are clean; generator
safety-net stops are reported as stuck because no adversary-ready module program was produced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from lmp.enums import DoneReason, RunCategory
from lmp.keys import Keys


DONE_REASON_CATEGORIES: dict[DoneReason, RunCategory] = {
    DoneReason.SUCCESS: RunCategory.CLEAN,
    DoneReason.GAN_CAP: RunCategory.CLEAN,
    DoneReason.INCONCLUSIVE: RunCategory.CLEAN,
    DoneReason.NO_MODULE_PROGRAM: RunCategory.CLEAN,
    DoneReason.WATCHDOG: RunCategory.STUCK,
    DoneReason.DEAD_END: RunCategory.STUCK,
    DoneReason.GENERATOR_CAP: RunCategory.STUCK,
    DoneReason.NO_PROGRESS: RunCategory.STUCK,
    DoneReason.BENCHMARK_CAP: RunCategory.STUCK,
}

# Compatibility exports retained for existing callers.
CLEAN_DONE_REASONS = frozenset(
    reason
    for reason, category in DONE_REASON_CATEGORIES.items()
    if category is RunCategory.CLEAN
)
STUCK_DONE_REASONS = frozenset(
    reason
    for reason, category in DONE_REASON_CATEGORIES.items()
    if category is RunCategory.STUCK
)


def parse_done_reason(value: object) -> DoneReason | str | None:
    if value is None or isinstance(value, DoneReason):
        return value
    if isinstance(value, str):
        try:
            return DoneReason(value)
        except ValueError:
            return value
    return str(value)


def category_for_done_reason(value: object) -> RunCategory | None:
    reason = parse_done_reason(value)
    return (
        DONE_REASON_CATEGORIES.get(reason) if isinstance(reason, DoneReason) else None
    )


def is_stuck_done_reason(value: object) -> bool:
    return category_for_done_reason(value) is RunCategory.STUCK


@dataclass
class RunResult:
    ok: bool
    done_reason: DoneReason | str | None
    failure: dict[str, Any] | None
    category: RunCategory
    phase_at_end: str | None
    elapsed_s: float | None
    metrics: dict[str, Any]

    @property
    def is_failure(self) -> bool:
        return not self.ok


def classify(result: dict[str, Any]) -> RunResult:
    """Classify a ``result.json`` dict (see shared.write_result)."""
    failure_value = result.get(Keys.FAILURE)
    failure = (
        cast("dict[str, Any]", failure_value)
        if isinstance(failure_value, dict)
        else None
    )
    metrics_value = result.get(Keys.METRICS)
    metrics = (
        cast("dict[str, Any]", metrics_value) if isinstance(metrics_value, dict) else {}
    )
    done_reason = parse_done_reason(
        metrics.get(Keys.DONE_REASON) if metrics else result.get(Keys.DONE_REASON)
    )
    phase_value = result.get(Keys.PHASE_AT_END)
    phase = phase_value if isinstance(phase_value, str) else None
    elapsed_value = result.get(Keys.ELAPSED_S)
    elapsed = float(elapsed_value) if isinstance(elapsed_value, int | float) else None

    category = (
        RunCategory.ERROR
        if failure_value is not None
        else category_for_done_reason(done_reason) or RunCategory.UNKNOWN
    )
    return RunResult(
        ok=category is RunCategory.CLEAN,
        done_reason=done_reason,
        failure=failure,
        category=category,
        phase_at_end=phase,
        elapsed_s=elapsed,
        metrics=metrics,
    )
