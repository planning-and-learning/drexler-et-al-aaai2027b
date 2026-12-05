from __future__ import annotations

import json
from enum import StrEnum

from pyrunir_mcp.enums import RunStatus as RunirRunStatus
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lmp.enums import (
    BatchStatus,
    BenchmarkVerdictStatus,
    DoneReason,
    ExitVerdictStatus,
    RunCategory,
    TestDataStatus as HeldOutStatus,
    ToolCategory,
)
from lmp.flow.validation import Verdict as LegacyVerdict
from lmp.flow.validation_types import (
    ToolPrimary,
    ToolResult,
    ValidationContext,
    Verdict,
)
from lmp.keys import Keys
from lmp.runtime.run_result import CLEAN_DONE_REASONS, STUCK_DONE_REASONS
from lmp.runtime.types import (
    DoneReason as LegacyDoneReason,
    RunCategory as LegacyRunCategory,
)


def test_local_schema_types_use_stdlib_strenum():
    for enum_type in (
        Keys,
        BatchStatus,
        DoneReason,
        RunCategory,
        ToolCategory,
        BenchmarkVerdictStatus,
        ExitVerdictStatus,
        HeldOutStatus,
    ):
        assert issubclass(enum_type, StrEnum)


def test_local_enum_members_are_exactly_the_existing_wire_values():
    assert [member.value for member in RunCategory] == [
        "clean",
        "stuck",
        "error",
        "unknown",
    ]
    assert [member.value for member in DoneReason] == [
        "success",
        "gan_cap",
        "no_module_program",
        "watchdog",
        "dead_end",
        "generator_cap",
        "no_progress",
        "benchmark_cap",
        "inconclusive",
        "harness_timeout",
    ]
    assert [member.value for member in ToolCategory] == [
        "resource_limit",
        "timeout",
        "tool_error",
        "exec_failed",
        "proof_failed",
        "termination_timeout",
        "termination_feature_limit",
        "non_termination",
    ]
    assert [member.value for member in BatchStatus] == [
        "pending",
        "staged",
        "solvable",
        "discarded",
        "rejected",
    ]
    assert [member.value for member in BenchmarkVerdictStatus] == [
        "PROBE",
        "LIKELY",
    ]
    assert [member.value for member in ExitVerdictStatus] == [
        "generalize",
        "inconclusive",
        "counterexample",
    ]
    assert [member.value for member in HeldOutStatus] == [
        "complete",
        "incomplete",
        "error",
    ]


def test_held_out_schema_keys_are_aligned():
    assert Keys.LAST_TASK_OUTCOME.value == "last_task_outcome"
    assert [
        member.value
        for member in (
            Keys.TEST_DATA,
            Keys.TARGET_COUNT,
            Keys.ACCEPTED_COUNT,
            Keys.TEST_DATA_BATCH_SIZE,
            Keys.MAX_TEST_DATA_ITERS,
            Keys.DIFFICULTY_RANK,
            Keys.PROPOSAL_ROUND,
            Keys.CONFIG_FINGERPRINT,
            Keys.PDDL_FINGERPRINT,
        )
    ] == [
        "test_data", "target_count", "accepted_count", "test_data_batch_size",
        "max_test_data_iters", "difficulty_rank", "proposal_round",
        "config_fingerprint", "pddl_fingerprint",
    ]


def test_runtime_type_imports_remain_compatible():
    assert LegacyDoneReason is DoneReason
    assert LegacyRunCategory is RunCategory
    assert "success" in CLEAN_DONE_REASONS
    assert "watchdog" in STUCK_DONE_REASONS


def test_validation_types_keep_the_existing_envelope_and_import():
    primary = ToolPrimary(successful=True, task_statuses=[])
    result = ToolResult(primary=primary, items=[])
    context = ValidationContext(index=1)

    assert LegacyVerdict is Verdict
    assert Verdict(True, False, "prove", result=result).result == result
    assert context == {"index": 1}


def test_provider_and_local_constants_preserve_json_wire_strings():
    payload = {
        RunirKeys.PRIMARY: {
            RunirKeys.STATUS: RunirRunStatus.SUCCESS,
            TyrKeys.SOLVED: True,
            Keys.FAILURE_CATEGORY: ToolCategory.NON_TERMINATION,
        },
        Keys.VERDICT: BenchmarkVerdictStatus.PROBE,
        Keys.DONE_REASON: DoneReason.SUCCESS,
    }

    assert json.loads(json.dumps(payload)) == {
        "primary": {
            "status": "success",
            "solved": True,
            "failure_category": "non_termination",
        },
        "verdict": "PROBE",
        "done_reason": "success",
    }


def test_provider_owned_leaf_fields_are_not_duplicated_locally():
    local_wires = {member.value for member in Keys}
    runir_wires = {member.value for member in RunirKeys}
    tyr_wires = {member.value for member in TyrKeys}

    assert local_wires & runir_wires == {
        Keys.MODULE.value,
        Keys.OUTPUT_DIR.value,
        Keys.REASON.value,
        Keys.STATUS.value,
    }
    assert Keys.MODULE.value == RunirKeys.MODULE.value == "module"
    assert Keys.OUTPUT_DIR.value == RunirKeys.OUTPUT_DIR.value == "output_dir"
    assert Keys.REASON.value == RunirKeys.REASON.value == "reason"
    assert Keys.STATUS.value == RunirKeys.STATUS.value == "status"
    assert local_wires & tyr_wires == {Keys.STATUS.value}
    assert Keys.STATUS.value == TyrKeys.STATUS.value == "status"
    assert Keys.RETURN_CODE == "returncode"


def test_agent_transcript_keys_have_shared_order():
    members = list(Keys)
    start = members.index(Keys.TS)

    assert members[start : start + 9] == [
        Keys.TS,
        Keys.WORKSPACE,
        Keys.MODEL,
        Keys.DURATION_S,
        Keys.PROMPT,
        Keys.ANSWER,
        Keys.REASONING,
        Keys.RAW,
        Keys.STDERR,
    ]
