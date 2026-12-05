"""Run configuration for the module-program learning flow."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pyrunir_mcp.defaults import (
    STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
)
from pyrunir_mcp.enums import DumpFormat

from lmp.model_profiles import (
    CODEX_REASONING_EFFORTS,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_CODEX_REASONING_EFFORT,
)


@dataclass
class RunConfig:
    """Everything a run needs that is not derived from the codebase itself."""

    domain_name: str
    backend: str = "codex"  # "claude" | "codex"
    model: str | None = None
    reasoning_effort: str | None = None

    # Interpreter used for subprocess-based agent/tool helpers.
    python: str = field(default_factory=lambda: sys.executable)

    # Optional unsolvability classifier passed into execute/prove. When set, runir-mcp
    # marks classifier-positive states as dead ends in counterexample artifacts.
    unsolvability_classifier_file: str | None = None

    # Validation and search budgets.
    validation_max_num_states: int = 1_000_000
    # Existential rollout count and universal failure/success evidence capacity.
    validation_num_rollouts: int = 1
    execute_max_time_s: float = 60.0
    prove_max_time_s: float = 60.0
    solvability_max_num_states: int = 1_000_000
    solvability_max_time_s: float = 60.0

    # Ablation.
    solution_witness: bool = False
    witness_trace: bool = False
    plan_trace: bool = False
    successors: bool = False
    termination_witness: bool = False

    # Structural termination is an LMP-only validation stage.
    termination_timeout_s: float = 300.0
    termination_max_features: int = 10
    termination_use_incomplete_preprocessing: bool = (
        STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING
    )

    # Generator phase: total logical proposals over the complete learning run.
    generator_max_iters: int = 10
    generator_max_repeat_failures: int = 3
    generator_max_redesign_escalations: int = 2

    # Adversary/verifier phase. One agent call proposes `adversary_num_configs`
    # seedless hypotheses. Python expands each seeded generator over a fresh,
    # disjoint seed window; seedless generators are called once. Counterexample and
    # unverifiable-task caps apply independently to each proposed configuration.
    adversary_num_configs: int = 3
    adversary_task_seed_start: int = 0
    adversary_max_seed_attempts: int = 30
    adversary_batch_size: int = 1
    adversary_max_unverifiable_tasks: int = adversary_max_seed_attempts
    adversary_max_iters: int = 50
    adversary_max_rounds: int = 3
    adversary_max_unverifiable_rounds: int = 2

    # Standalone held-out test-data generation.
    test_data_target_tasks: int = 100
    test_data_batch_size: int = 10
    test_data_max_iters: int = 20

    # Cross-phase learning-loop and watchdog bounds.
    gan_max_rounds: int = 12
    run_watchdog_s: float = 0.0
    run_max_node_steps: int = 5000

    # Agent invocation and bounded syntax repair.
    agent_workspace_timeout_s: float = 1800.0
    agent_timeout_s: float = 1800.0
    agent_max_retries: int = 4
    agent_retry_wait_s: float = 20.0
    agent_session: bool = True
    syntax_repair_max_attempts: int = 5

    # When set, agent nodes read canned responses instead of calling an LLM.
    agent_dry_run_dir: str | None = None

    # Run isolation: CLI runs default to runs/<domain>/<timestamp-pid>/.
    run_root: str | None = "runs"
    run_id: str | None = None

    # Artifact rendering.
    output_format: str = "psv"

    def resolved_model(self) -> str | None:
        if self.model is not None:
            return self.model
        if self.backend == "claude":
            return DEFAULT_CLAUDE_MODEL
        return DEFAULT_CODEX_MODEL

    def resolved_reasoning_effort(self) -> str | None:
        if self.backend != "codex":
            return None
        if self.reasoning_effort is not None:
            return self.reasoning_effort
        return DEFAULT_CODEX_REASONING_EFFORT if self.model is None else None

    def validate(self) -> None:
        """Fail fast on a bad setup, with a clear message, before the flow runs."""
        from .paths import make_paths

        if self.backend not in ("claude", "codex"):
            raise ValueError(f"unknown backend {self.backend!r}; use claude or codex")
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in CODEX_REASONING_EFFORTS
        ):
            raise ValueError(
                f"unknown Codex reasoning effort {self.reasoning_effort!r}; "
                f"use one of {', '.join(CODEX_REASONING_EFFORTS)}"
            )
        if self.reasoning_effort is not None and self.backend != "codex":
            raise ValueError("reasoning_effort is only supported by the codex backend")
        if self.agent_dry_run_dir is None and shutil.which(self.backend) is None:
            raise FileNotFoundError(
                f"backend executable {self.backend!r} not found on PATH; "
                "install it or use --agent-dry-run-dir"
            )
        if self.agent_dry_run_dir is not None and not Path(self.agent_dry_run_dir).is_dir():
            raise FileNotFoundError(f"dry-run agent dir does not exist: {self.agent_dry_run_dir}")
        if self.adversary_num_configs < 1 or self.adversary_num_configs > 50:
            raise ValueError("adversary_num_configs must be in 1..50")
        if self.adversary_task_seed_start < 0:
            raise ValueError("adversary_task_seed_start must be nonnegative")
        if self.adversary_max_seed_attempts < 1:
            raise ValueError("adversary_max_seed_attempts must be positive")
        if self.adversary_batch_size < 1 or self.adversary_batch_size > 50:
            raise ValueError("adversary_batch_size must be in 1..50")
        if self.adversary_max_unverifiable_tasks < 1:
            raise ValueError("adversary_max_unverifiable_tasks must be >= 1")
        if self.test_data_batch_size < 1 or self.test_data_batch_size > 50:
            raise ValueError("test_data_batch_size must be in 1..50")
        if self.test_data_target_tasks < 1 or self.test_data_max_iters < 1:
            raise ValueError("held-out target and iteration limit must be positive")
        if self.validation_max_num_states < 1 or self.validation_num_rollouts < 1:
            raise ValueError(
                "validation_max_num_states/validation_num_rollouts must be positive"
            )
        if (
            self.execute_max_time_s <= 0
            or self.prove_max_time_s <= 0
            or self.termination_timeout_s <= 0
        ):
            raise ValueError("execute/prove/termination time limits must be positive")
        if self.termination_max_features < 1:
            raise ValueError("termination_max_features must be positive")
        if self.solvability_max_num_states < 1 or self.solvability_max_time_s <= 0:
            raise ValueError("solvability budgets must be positive")
        if (
            self.generator_max_iters < 1
            or self.adversary_max_iters < 1
            or self.adversary_max_rounds < 1
            or self.adversary_max_unverifiable_rounds < 1
            or self.gan_max_rounds < 1
        ):
            raise ValueError("learning loop caps must be >= 1")
        if self.generator_max_repeat_failures < 1 or self.generator_max_redesign_escalations < 0:
            raise ValueError("generator_max_repeat_failures >= 1 and generator_max_redesign_escalations >= 0")
        if self.run_max_node_steps < 1:
            raise ValueError("run_max_node_steps must be >= 1")
        if self.run_watchdog_s < 0:
            raise ValueError("run_watchdog_s must be >= 0")
        if self.agent_workspace_timeout_s < 0:
            raise ValueError("agent_workspace_timeout_s must be >= 0")
        if self.agent_timeout_s <= 0 or self.agent_max_retries < 1 or self.agent_retry_wait_s < 0:
            raise ValueError("agent timeout/retry limits are invalid")
        if self.syntax_repair_max_attempts < 0:
            raise ValueError("syntax_repair_max_attempts must be >= 0")
        try:
            DumpFormat(self.output_format)
        except ValueError as exc:
            choices = ", ".join(item.value for item in DumpFormat)
            raise ValueError(f"output_format must be one of {choices}") from exc

        paths = make_paths(
            self.domain_name,
            run_root=Path(self.run_root) if self.run_root else None,
            run_id=self.run_id,
        )
        if not paths.domain_pddl.is_file():
            raise FileNotFoundError(
                f"domain not found for {self.domain_name!r}: {paths.domain_pddl}"
            )
        if not paths.generator_py.is_file():
            raise FileNotFoundError(
                f"generator not found for {self.domain_name!r}: {paths.generator_py}"
            )
