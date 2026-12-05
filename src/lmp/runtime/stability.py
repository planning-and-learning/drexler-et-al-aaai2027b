"""Stability harness: run the flow K times in isolation and report failures.

Each run is launched as a **subprocess** under a hard wall-clock timeout, so a
truly stuck run (one the in-flow watchdog somehow misses) cannot freeze the
harness — it is killed and recorded as a failure. We then read each run's
``result.json`` and classify it (clean vs stuck/error) to measure whether the
pipeline ever gets stuck or breaks.

    learn-module-programs-stability \
        --domain_name barman --backend codex --model gpt-5.6-sol --reasoning-effort max --runs 10

Use ``--agent-dry-run-dir <dir>`` to exercise the plumbing on real domain data with
canned agent responses (no LLM cost).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.keys import Keys
from lmp.model_profiles import CODEX_REASONING_EFFORTS
from lmp.enums import DoneReason


from .config import RunConfig
from .paths import make_paths, repo_root
from .run_result import classify


def _runtime_command() -> list[str]:
    script = Path(sys.executable).with_name("learn-module-programs")
    if script.exists():
        return [str(script)]
    return ["learn-module-programs"]


def _candidate_result_paths(run_dir: Path) -> list[Path]:
    return [run_dir / "finalize" / "result.json", run_dir / "failure" / "result.json"]


def _result_path(args, run_id: str) -> Path:
    preferred = make_paths(args.domain_name, run_root=Path(args.run_root), run_id=run_id).result_json
    run_dir = preferred.parent.parent
    for path in _candidate_result_paths(run_dir):
        if path.exists():
            return path
    siblings = sorted(run_dir.parent.glob(f"{run_dir.name}-*"))
    for sibling in reversed(siblings):
        for path in _candidate_result_paths(sibling):
            if path.exists():
                return path
    return preferred


def _default_report_path(args, batch_id: str) -> Path:
    parent = Path(args.run_root) / args.domain_name
    base = parent / f"stability_{batch_id}"
    for index in range(1, 10000):
        candidate = base if index == 1 else parent / f"stability_{batch_id}-{index:03d}"
        try:
            candidate.mkdir(parents=True)
        except FileExistsError:
            continue
        return candidate / "report.json"
    raise RuntimeError(f"could not allocate stability report directory under {parent}")


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=2) + "\n")


def _run_once(args, run_id: str) -> dict:
    cmd = [
        *_runtime_command(),
        "--domain_name", args.domain_name,
        "--backend", args.backend,
        "--run_root", args.run_root,
        "--run_id", run_id,
        "--run_watchdog_s", str(args.run_watchdog_s),
        "--run_max_node_steps", str(args.run_max_node_steps),
    ]
    if args.model:
        cmd += ["--model", args.model]
    if args.reasoning_effort:
        cmd += ["--reasoning_effort", args.reasoning_effort]
    if args.agent_dry_run_dir:
        cmd += ["--agent_dry_run_dir", args.agent_dry_run_dir]
    for name in (
        "generator_max_iters",
        "adversary_num_configs",
        "adversary_task_seed_start",
        "adversary_max_seed_attempts",
        "adversary_batch_size",
        "adversary_max_unverifiable_tasks",
        "adversary_max_iters",
        "adversary_max_rounds",
        "adversary_max_unverifiable_rounds",
        "gan_max_rounds",
        "generator_max_repeat_failures",
        "generator_max_redesign_escalations",
        "syntax_repair_max_attempts",
        "agent_max_retries",
    ):
        if hasattr(args, name):
            cmd += [f"--{name}", str(getattr(args, name))]

    started = time.monotonic()
    killed = False
    rc = None
    try:
        cp = subprocess.run(
            cmd, cwd=repo_root(), capture_output=True, text=True,
            timeout=args.harness_timeout_s,
        )
        rc = cp.returncode
        stderr_tail = cp.stderr[-2000:]
    except subprocess.TimeoutExpired:
        killed = True
        stderr_tail = f"harness killed run after {args.harness_timeout_s}s"
    elapsed = round(time.monotonic() - started, 1)

    result_path = _result_path(args, run_id)
    effective_run_id = result_path.parent.parent.name if result_path.exists() else run_id
    if killed:
        # The watchdog should normally prevent this; a kill is itself a failure.
        return {
            Keys.RUN_ID: effective_run_id,
            Keys.REQUESTED_RUN_ID: run_id,
            Keys.ELAPSED_S: elapsed,
            Keys.EXIT_CODE: None,
            Keys.RESULT: {
                Keys.FAILURE: {
                    Keys.PHASE: "?",
                    Keys.TYPE: "HarnessTimeout",
                    Keys.MESSAGE: stderr_tail,
                    Keys.TRACEBACK: "",
                },
                Keys.METRICS: {Keys.DONE_REASON: DoneReason.HARNESS_TIMEOUT},
                Keys.PHASE_AT_END: "?",
            },
        }
    if not result_path.exists():
        # main() crashed before writing result.json (e.g. bad setup / import error).
        return {
            Keys.RUN_ID: effective_run_id,
            Keys.REQUESTED_RUN_ID: run_id,
            Keys.ELAPSED_S: elapsed,
            Keys.EXIT_CODE: rc,
            Keys.RESULT: {
                Keys.FAILURE: {
                    Keys.PHASE: "startup",
                    Keys.TYPE: "NoResultJson",
                    Keys.MESSAGE: stderr_tail,
                    Keys.TRACEBACK: "",
                },
                Keys.METRICS: {Keys.DONE_REASON: None},
                Keys.PHASE_AT_END: "startup",
            },
        }
    return {
        Keys.RUN_ID: effective_run_id,
        Keys.REQUESTED_RUN_ID: run_id,
        Keys.ELAPSED_S: elapsed,
        Keys.EXIT_CODE: rc,
        Keys.RESULT: json.loads(result_path.read_text(encoding="utf-8")),
    }


def main(argv: list[str] | None = None) -> int:
    defaults = RunConfig(domain_name="stability")
    p = argparse.ArgumentParser(
        description="Flow stability harness.",
        allow_abbrev=False,
    )
    p.add_argument("--domain_name", required=True)
    p.add_argument("--backend", choices=("claude", "codex"), default=defaults.backend)
    p.add_argument("--model", default=defaults.model)
    p.add_argument(
        "--reasoning_effort", "--reasoning-effort",
        choices=CODEX_REASONING_EFFORTS,
        default=defaults.reasoning_effort,
    )
    p.add_argument("--runs", type=int, default=1,
                   help="Number of independent full learning runs. Default 1 — real LLM "
                        "runs are costly, so opt into a batch explicitly with a larger value.")
    p.add_argument("--run_root", default=defaults.run_root)
    p.add_argument(
        "--harness_timeout_s", "--harness-timeout-s", type=float, default=None,
                   help="Hard harness kill timeout. Default: run_watchdog_s + 600 so the "
                        "in-flow watchdog always self-terminates (clean result.json) first.")
    p.add_argument("--run_watchdog_s", "--run-watchdog-s", type=float, default=3000.0)
    p.add_argument(
        "--run_max_node_steps",
        "--run-max-node-steps",
        type=int,
        default=defaults.run_max_node_steps,
    )
    p.add_argument(
        "--generator_max_iters",
        "--generator-max-iters",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_num_configs",
        "--adversary-num-configs",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_task_seed_start",
        "--adversary-task-seed-start",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_max_seed_attempts",
        "--adversary-max-seed-attempts",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_batch_size",
        "--adversary-batch-size",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_max_unverifiable_tasks",
        "--adversary-max-unverifiable-tasks",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_max_iters",
        "--adversary-max-iters",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_max_rounds",
        "--adversary-max-rounds",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--adversary_max_unverifiable_rounds",
        "--adversary-max-unverifiable-rounds",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument("--gan_max_rounds", "--gan-max-rounds", type=int, default=argparse.SUPPRESS)
    p.add_argument(
        "--generator_max_repeat_failures",
        "--generator-max-repeat-failures",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--generator_max_redesign_escalations",
        "--generator-max-redesign-escalations",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--syntax_repair_max_attempts",
        "--syntax-repair-max-attempts",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--agent_max_retries",
        "--agent-max-retries",
        type=int,
        default=argparse.SUPPRESS,
    )
    p.add_argument("--agent_dry_run_dir", "--agent-dry-run-dir", default=None)
    p.add_argument("--report", default=None, help="Path to dump the aggregate JSON report.")
    args = p.parse_args(argv)
    if args.harness_timeout_s is None:
        # Guarantee the in-flow watchdog (run_watchdog_s) fires before the hard
        # kill, so every run self-terminates cleanly with a result.json.
        args.harness_timeout_s = args.run_watchdog_s + 600.0

    batch_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    runs = []
    for i in range(args.runs):
        run_id = f"{batch_id}_{i:02d}"
        print(f"[{i + 1}/{args.runs}] running {run_id} ...", flush=True)
        rec = _run_once(args, run_id)
        rr = classify(rec[Keys.RESULT])
        rec[RunirKeys.CATEGORY] = rr.category
        rec[Keys.DONE_REASON] = rr.done_reason
        rec[Keys.OK] = rr.ok
        runs.append(rec)
        tag = "OK " if rr.ok else "FAIL"
        extra = f" {rr.failure[Keys.TYPE]}@{rr.failure[Keys.PHASE]}" if rr.failure else ""
        print(f"    -> {tag} category={rr.category} done_reason={rr.done_reason}"
              f" ({rec[Keys.ELAPSED_S]}s){extra}", flush=True)

    failures = [run for run in runs if not run[Keys.OK]]
    report = {
        Keys.DOMAIN: args.domain_name,
        Keys.BACKEND: args.backend,
        Keys.DRY_RUN: bool(args.agent_dry_run_dir),
        Keys.RUNS: len(runs),
        RunirKeys.FAILURES: len(failures),
        Keys.CLEAN: len(runs) - len(failures),
        Keys.CATEGORY_HIST: dict(Counter(run[RunirKeys.CATEGORY] for run in runs)),
        Keys.DONE_REASON_HIST: dict(Counter(run[Keys.DONE_REASON] for run in runs)),
        Keys.FAILURE_HIST: dict(
            Counter(
                f"{run[Keys.RESULT].get(Keys.FAILURE, {}).get(Keys.PHASE)}:"
                f"{run[Keys.RESULT].get(Keys.FAILURE, {}).get(Keys.TYPE)}"
                for run in failures
            )
        ),
        Keys.ELAPSED_S: {
            Keys.MIN: min((run[Keys.ELAPSED_S] for run in runs), default=0),
            Keys.MAX: max((run[Keys.ELAPSED_S] for run in runs), default=0),
        },
        Keys.FAILURE_SAMPLES: [
            {
                Keys.RUN_ID: run[Keys.RUN_ID],
                Keys.PHASE: run[Keys.RESULT].get(Keys.FAILURE, {}).get(Keys.PHASE),
                Keys.TYPE: run[Keys.RESULT].get(Keys.FAILURE, {}).get(Keys.TYPE),
                Keys.MESSAGE: (run[Keys.RESULT].get(Keys.FAILURE) or {}).get(
                    Keys.MESSAGE, ""
                )[:500],
            }
            for run in failures[:10]
        ],
        Keys.RUN_ROOT: str(Path(args.run_root) / args.domain_name),
    }

    out = Path(args.report) if args.report else _default_report_path(args, batch_id)
    report[Keys.REPORT_DIR] = out.parent.as_posix()
    report[Keys.REPORT_PATH] = out.as_posix()

    print("\n=== stability report ===")
    print(json.dumps(report, indent=2))
    _write_report(out, report)
    print(f"\nreport: {out}")
    # exit 0 only if zero failures (the stability target)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
