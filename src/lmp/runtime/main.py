"""Entrypoint: run the module-program learning flow for a domain.

    learn-module-programs --domain_name barman \
        --backend codex --model gpt-5.6-sol --reasoning-effort max

Use ``--agent-dry-run-dir <dir>`` to exercise the whole orchestration with canned
agent responses and zero LLM calls. The canned file per agent phase is
``<dir>/<phase>.txt``: one file per agent phase, such as ``propose.txt`` or
``benchmark_propose.txt`` (a ``(:program ...)`` block or benchmark JSON).

The flow is wrapped so it always ends in a clean, recorded terminal state: any
error/hang is caught, attributed to the current phase, and written to
``result.json``; the watchdog and FSM dead-end guard turn would-be hangs/loops
into recorded reasons. Exit code 0 = clean termination, 2 = pipeline failure.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

from pyrunir_mcp.enums import DumpFormat


from lmp.enums import DoneReason
from lmp.keys import Keys
from lmp.model_profiles import CODEX_REASONING_EFFORTS

from .config import RunConfig
from .types import JsonObject
from lmp.flow.flow import DeadEndError, build_flow
from .run_result import classify
from .shared import WatchdogStop, init_shared, write_result
from .mcp import ToolError


def parse_args(argv: list[str] | None = None) -> RunConfig:
    p = argparse.ArgumentParser(
        description="Run the module-program learning flow.",
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )

    # Run identity and backend.
    p.add_argument("--domain_name", required=True)
    p.add_argument("--backend", choices=("claude", "codex"))
    p.add_argument("--model")
    p.add_argument(
        "--reasoning_effort",
        "--reasoning-effort",
        choices=CODEX_REASONING_EFFORTS,
        help="Codex reasoning effort (default: max for the default Sol model).",
    )
    p.add_argument("--python")

    # Validation and search budgets.
    p.add_argument(
        "--validation_max_num_states", "--validation-max-num-states", type=int
    )
    p.add_argument(
        "--validation_num_rollouts", "--validation-num-rollouts", type=int
    )
    p.add_argument("--execute_max_time_s", "--execute-max-time-s", type=float)
    p.add_argument("--prove_max_time_s", "--prove-max-time-s", type=float)
    p.add_argument("--solvability_max_num_states", type=int)
    p.add_argument(
        "--solvability_max_time_s", "--solvability-max-time-s", type=float
    )
    p.add_argument("--unsolvability_classifier_file")
    p.add_argument(
        "--termination_timeout_s", "--termination-timeout-s", type=float
    )
    p.add_argument("--termination_max_features", "--termination-max-features", type=int)
    p.add_argument(
        "--termination_use_incomplete_preprocessing",
        "--termination-use-incomplete-preprocessing",
        action=argparse.BooleanOptionalAction,
    )

    ablation = p.add_argument_group("Ablation")
    ablation.add_argument(
        "--solution_witness",
        "--solution-witness",
        action=argparse.BooleanOptionalAction,
    )
    ablation.add_argument(
        "--witness_trace",
        "--witness-trace",
        action=argparse.BooleanOptionalAction,
    )
    ablation.add_argument(
        "--plan_trace",
        "--plan-trace",
        action=argparse.BooleanOptionalAction,
    )
    ablation.add_argument(
        "--successors",
        action=argparse.BooleanOptionalAction,
    )
    ablation.add_argument(
        "--termination_witness",
        "--termination-witness",
        action=argparse.BooleanOptionalAction,
    )

    # Generator phase.
    p.add_argument("--generator_max_iters", "--generator-max-iters", type=int)
    p.add_argument(
        "--generator_max_repeat_failures",
        "--generator-max-repeat-failures",
        type=int,
    )
    p.add_argument(
        "--generator_max_redesign_escalations",
        "--generator-max-redesign-escalations",
        type=int,
    )

    # Adversary/verifier phase.
    p.add_argument(
        "--adversary_num_configs",
        "--adversary-num-configs",
        type=int,
        help="Complete seedless configuration hypotheses per adversary proposal.",
    )
    p.add_argument(
        "--adversary_task_seed_start",
        "--adversary-task-seed-start",
        type=int,
        help="First orchestrator-owned task seed in the run-wide seed stream.",
    )
    p.add_argument(
        "--adversary_max_seed_attempts",
        "--adversary-max-seed-attempts",
        type=int,
        help="Consecutive task seeds tried per seeded configuration.",
    )
    p.add_argument(
        "--adversary_batch_size",
        "--adversary-batch-size",
        type=int,
        help="Distinct counterexample-task cap per proposed configuration.",
    )
    p.add_argument(
        "--adversary_max_unverifiable_tasks",
        "--adversary-max-unverifiable-tasks",
        type=int,
        help="Maximum resource-limited tasks inspected per proposed configuration.",
    )
    p.add_argument(
        "--adversary_max_iters",
        "--adversary-max-iters",
        type=int,
        help="Whole-run guard on adversary proposal attempts and retries.",
    )
    p.add_argument(
        "--adversary_max_rounds",
        "--adversary-max-rounds",
        type=int,
        help="Conclusive passing hypotheses allowed per unchanged policy.",
    )
    p.add_argument(
        "--adversary_max_unverifiable_rounds",
        "--adversary-max-unverifiable-rounds",
        type=int,
        help="Consecutive unresolved probes before explicit inconclusive finalization.",
    )

    # Cross-phase learning-loop and watchdog bounds.
    p.add_argument("--gan_max_rounds", "--gan-max-rounds", type=int)
    p.add_argument("--run_watchdog_s", "--run-watchdog-s", type=float)
    p.add_argument("--run_max_node_steps", "--run-max-node-steps", type=int)

    # Agent invocation and repair.
    p.add_argument(
        "--agent_workspace_timeout_s", "--agent-workspace-timeout-s", type=float
    )
    p.add_argument("--agent_timeout_s", type=float)
    p.add_argument("--agent_max_retries", "--agent-max-retries", type=int)
    p.add_argument("--agent_retry_wait_s", type=float)
    p.add_argument(
        "--agent_session",
        "--agent-session",
        action=argparse.BooleanOptionalAction,
        help="Use side-local resumed sessions instead of stateless prompts.",
    )
    p.add_argument(
        "--syntax_repair_max_attempts", "--syntax-repair-max-attempts", type=int
    )

    # Run isolation and dry-run input.
    p.add_argument("--run_root")
    p.add_argument("--run_id")
    p.add_argument("--agent_dry_run_dir", "--agent-dry-run-dir")
    p.add_argument("--output_format", choices=tuple(item.value for item in DumpFormat))

    config = RunConfig(**vars(p.parse_args(argv)))
    if config.run_id is None:
        config.run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    return config


def run_flow(config: RunConfig) -> JsonObject:
    """Run one flow to completion and return the result.json dict.

    Never raises for in-flow problems: errors, hangs (watchdog), and dead-ends
    are caught and recorded. Setup validation errors are raised by the caller
    before this point (fail-fast).
    """
    shared = init_shared(config)
    failure: JsonObject | None = None
    try:
        build_flow(config).run(shared)
    except WatchdogStop as exc:
        shared["done_reason"] = DoneReason.WATCHDOG
        shared.setdefault("boundary_reason", str(exc))
    except DeadEndError as exc:
        shared["done_reason"] = DoneReason.DEAD_END
        failure = {
            Keys.PHASE: shared.get("current_phase"),
            Keys.TYPE: "DeadEndError",
            Keys.MESSAGE: str(exc),
            Keys.TRACEBACK: traceback.format_exc(),
        }
    except ToolError as exc:
        failure = {
            Keys.PHASE: shared.get("current_phase"),
            Keys.TYPE: "ToolError",
            Keys.MESSAGE: str(exc),
            Keys.ARTIFACT_DIR: str(exc.artifact_dir) if exc.artifact_dir else None,
            Keys.TRACEBACK: traceback.format_exc(),
        }
    except Exception as exc:  # noqa: BLE001 - we must never crash the pipeline
        failure = {
            Keys.PHASE: shared.get("current_phase"),
            Keys.TYPE: type(exc).__name__,
            Keys.MESSAGE: str(exc),
            Keys.TRACEBACK: traceback.format_exc(),
        }
    return write_result(shared, failure)


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    config.validate()  # fail-fast on bad setup, before any run dirs/flow
    result = run_flow(config)
    rr = classify(result)
    print(f"done_reason={rr.done_reason} category={rr.category} phase={rr.phase_at_end}")
    if result.get(Keys.OUTPUT_DIR):
        print(f"output_dir={result[Keys.OUTPUT_DIR]}")
    if rr.failure:
        print(f"failure: {rr.failure[Keys.TYPE]}: {rr.failure[Keys.MESSAGE]}")
    if rr.ok and result.get(Keys.OUTPUT_DIR):
        print(f"summary={result[Keys.OUTPUT_DIR]}/finalize/summary.md")
    return 0 if rr.ok else 2


if __name__ == "__main__":
    sys.exit(main())
