from __future__ import annotations

from typing import Any

from lmp.runtime.run_result import (
    DONE_REASON_CATEGORIES,
    DoneReason,
    RunCategory,
    category_for_done_reason,
    classify,
    parse_done_reason,
)


def _result(done_reason: str) -> dict[str, Any]:
    return {"metrics": {"done_reason": done_reason}, "phase_at_end": "finalize"}


def test_clean_done_reasons_are_classified_clean() -> None:
    for done_reason in [
        DoneReason.SUCCESS,
        DoneReason.GAN_CAP,
        DoneReason.NO_MODULE_PROGRAM,
    ]:
        rr = classify(_result(done_reason))
        assert rr.ok, done_reason
        assert rr.category == RunCategory.CLEAN
        assert rr.done_reason is done_reason


def test_stale_done_reasons_are_not_classified_clean() -> None:
    for done_reason in [
        "patch_cap",
        "grow_cap",
        "unsolvable_regime",
        "solvability_boundary",
        "expand_cap",
        "draft_failed",
        "patch_invalid",
    ]:
        rr = classify(_result(done_reason))
        assert not rr.ok, done_reason
        assert rr.category == RunCategory.UNKNOWN


def test_stuck_done_reasons_are_classified_stuck() -> None:
    for done_reason in [
        DoneReason.WATCHDOG,
        DoneReason.DEAD_END,
        DoneReason.GENERATOR_CAP,
        DoneReason.NO_PROGRESS,
        DoneReason.BENCHMARK_CAP,
    ]:
        rr = classify(_result(done_reason))
        assert not rr.ok, done_reason
        assert rr.category == RunCategory.STUCK
        assert rr.done_reason is done_reason


def test_done_reason_categories_are_typed_enums() -> None:
    assert DONE_REASON_CATEGORIES[DoneReason.SUCCESS] is RunCategory.CLEAN
    assert DONE_REASON_CATEGORIES[DoneReason.GAN_CAP] is RunCategory.CLEAN
    assert DONE_REASON_CATEGORIES[DoneReason.NO_MODULE_PROGRAM] is RunCategory.CLEAN
    assert DONE_REASON_CATEGORIES[DoneReason.WATCHDOG] is RunCategory.STUCK
    assert DONE_REASON_CATEGORIES[DoneReason.DEAD_END] is RunCategory.STUCK
    assert DONE_REASON_CATEGORIES[DoneReason.GENERATOR_CAP] is RunCategory.STUCK
    assert DONE_REASON_CATEGORIES[DoneReason.NO_PROGRESS] is RunCategory.STUCK
    assert DONE_REASON_CATEGORIES[DoneReason.BENCHMARK_CAP] is RunCategory.STUCK
    assert set(DONE_REASON_CATEGORIES) == set(DoneReason) - {DoneReason.HARNESS_TIMEOUT}
    assert category_for_done_reason("success") is RunCategory.CLEAN
    assert parse_done_reason("success") is DoneReason.SUCCESS
    assert parse_done_reason("unknown_done_reason") == "unknown_done_reason"


def test_done_reason_wire_round_trip() -> None:
    for reason in DoneReason:
        assert parse_done_reason(reason.value) is reason
    assert category_for_done_reason(DoneReason.HARNESS_TIMEOUT) is None


def test_non_dict_failure_payload_is_still_an_error() -> None:
    rr = classify(
        {"failure": "malformed", "metrics": {"done_reason": DoneReason.SUCCESS}}
    )

    assert not rr.ok
    assert rr.category is RunCategory.ERROR
    assert rr.failure is None
