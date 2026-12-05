"""LMP-owned serialized enum values."""

from __future__ import annotations

from enum import StrEnum


class RunCategory(StrEnum):
    CLEAN = "clean"
    STUCK = "stuck"
    ERROR = "error"
    UNKNOWN = "unknown"


class DoneReason(StrEnum):
    SUCCESS = "success"
    GAN_CAP = "gan_cap"
    NO_MODULE_PROGRAM = "no_module_program"
    WATCHDOG = "watchdog"
    DEAD_END = "dead_end"
    GENERATOR_CAP = "generator_cap"
    NO_PROGRESS = "no_progress"
    BENCHMARK_CAP = "benchmark_cap"
    INCONCLUSIVE = "inconclusive"
    HARNESS_TIMEOUT = "harness_timeout"


class ToolCategory(StrEnum):
    """Compatibility categories with no equivalent provider enum."""

    RESOURCE_LIMIT = "resource_limit"
    TIMEOUT = "timeout"
    TOOL_ERROR = "tool_error"
    EXEC_FAILED = "exec_failed"
    PROOF_FAILED = "proof_failed"
    TERMINATION_TIMEOUT = "termination_timeout"
    TERMINATION_FEATURE_LIMIT = "termination_feature_limit"
    NON_TERMINATION = "non_termination"


class BatchStatus(StrEnum):
    PENDING = "pending"
    STAGED = "staged"
    SOLVABLE = "solvable"
    DISCARDED = "discarded"
    REJECTED = "rejected"


class BenchmarkVerdictStatus(StrEnum):
    PROBE = "PROBE"
    LIKELY = "LIKELY"


class ExitVerdictStatus(StrEnum):
    GENERALIZE = "generalize"
    INCONCLUSIVE = "inconclusive"
    COUNTEREXAMPLE = "counterexample"


class TestDataStatus(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    ERROR = "error"
