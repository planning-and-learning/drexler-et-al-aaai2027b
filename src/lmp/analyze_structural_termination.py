"""Compare structural-termination settings over all proposed module programs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from typing import Literal, cast

MAX_FEATURES = 10
TIMEOUT_SECONDS = 60


def _proposals(runs_dir: Path) -> list[tuple[Path, Path]]:
    proposals: list[tuple[Path, Path]] = []
    pattern = "generator/cycle_*/refinement_*/propose/module_program.end.txt"
    for raw_program in sorted(runs_dir.rglob(pattern)):
        refinement_dir = raw_program.parents[1]
        executed = sorted(
            refinement_dir.glob("execute/trials/trial_*/module_program.txt")
        )
        domain_file = refinement_dir.parent / "enter" / "problem_pool" / "domain.pddl"
        proposals.append((domain_file, executed[0] if executed else raw_program))
    return proposals


def _evaluate(
    domain_file: Path,
    program_file: Path,
    *,
    use_incomplete_preprocessing: bool,
    use_memory_scc_scope: bool,
) -> tuple[bool, bool, float] | Literal["timeout"] | None:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        str(domain_file),
        str(program_file),
    ]
    if use_incomplete_preprocessing:
        command.append("--use-incomplete-preprocessing")
    if use_memory_scc_scope:
        command.append("--use-memory-scc-scope")
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print(f"{program_file}: timed out after {TIMEOUT_SECONDS} seconds", file=sys.stderr)
        return "timeout"
    if completed.returncode:
        detail = completed.stderr.strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        print(f"{program_file}: structural termination failed{suffix}", file=sys.stderr)
        return None
    try:
        raw_payload: object = json.loads(completed.stdout)
    except json.JSONDecodeError:
        print(f"{program_file}: structural termination returned invalid output", file=sys.stderr)
        return None
    if not isinstance(raw_payload, dict):
        print(f"{program_file}: structural termination returned invalid output", file=sys.stderr)
        return None
    payload = cast(dict[str, object], raw_payload)
    terminating = payload.get("terminating")
    incomplete_proved = payload.get("incomplete_proved")
    seconds = payload.get("seconds")
    if (
        not isinstance(terminating, bool)
        or not isinstance(incomplete_proved, bool)
        or not isinstance(seconds, int | float)
        or isinstance(seconds, bool)
    ):
        print(f"{program_file}: structural termination returned invalid output", file=sys.stderr)
        return None
    return terminating, incomplete_proved, float(seconds)


def _worker_main(argv: list[str]) -> int:
    from pyrunir_mcp import (
        IncompleteTerminationStatus,
        create_domain_context,
        create_module_program,
        prove_termination,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("domain_file", type=Path)
    parser.add_argument("program_file", type=Path)
    parser.add_argument("--use-incomplete-preprocessing", action="store_true")
    parser.add_argument("--use-memory-scc-scope", action="store_true")
    args = parser.parse_args(argv)

    domain = create_domain_context(args.domain_file)
    program = create_module_program(domain, args.program_file)
    started = time.perf_counter()
    result = prove_termination(
        domain,
        program,
        max_features=MAX_FEATURES,
        use_incomplete_preprocessing=args.use_incomplete_preprocessing,
        use_memory_scc_scope=args.use_memory_scc_scope,
    )
    seconds = time.perf_counter() - started
    print(
        json.dumps(
            {
                "terminating": bool(result.program_result.is_terminating()),
                "incomplete_proved": (
                    result.incomplete_termination_status
                    == IncompleteTerminationStatus.PROVED
                ),
                "seconds": seconds,
            }
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["--worker"]:
        return _worker_main(arguments[1:])

    parser = argparse.ArgumentParser()
    parser.add_argument("runs_dir", type=Path)
    args = parser.parse_args(arguments)
    if not args.runs_dir.is_dir():
        parser.error(f"runs directory does not exist: {args.runs_dir}")

    proposals = _proposals(args.runs_dir)
    combinations = list(product((False, True), repeat=2))
    rows: list[tuple[bool, bool, int, int, int, int, float]] = []
    call = 0
    total_calls = len(proposals) * len(combinations)
    for use_incomplete_preprocessing, use_memory_scc_scope in combinations:
        computed = timeouts = terminating = incomplete_proved = 0
        computed_seconds = 0.0
        for domain_file, program_file in proposals:
            call += 1
            print(
                f"[{call}/{total_calls}] "
                f"incomplete={str(use_incomplete_preprocessing).lower()} "
                f"memory_scc={str(use_memory_scc_scope).lower()} "
                f"{program_file.relative_to(args.runs_dir)}",
                file=sys.stderr,
                flush=True,
            )
            evaluation = _evaluate(
                domain_file,
                program_file,
                use_incomplete_preprocessing=use_incomplete_preprocessing,
                use_memory_scc_scope=use_memory_scc_scope,
            )
            if evaluation == "timeout":
                timeouts += 1
            elif evaluation is not None:
                verdict, proved_incomplete, seconds = evaluation
                computed += 1
                terminating += int(verdict)
                incomplete_proved += int(proved_incomplete)
                computed_seconds += seconds
        rows.append(
            (
                use_incomplete_preprocessing,
                use_memory_scc_scope,
                computed,
                timeouts,
                terminating,
                incomplete_proved,
                computed_seconds,
            )
        )

    print(f"Proposed module programs: {len(proposals)}\n")
    print(
        "| use_incomplete_preprocessing | use_memory_scc_scope | Computed | Timeouts "
        "| True | Incomplete proved | Total computed prove_termination time (s) |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for (
        use_incomplete_preprocessing,
        use_memory_scc_scope,
        computed,
        timeouts,
        terminating,
        incomplete_proved,
        computed_seconds,
    ) in rows:
        print(
            f"| {str(use_incomplete_preprocessing).lower()} "
            f"| {str(use_memory_scc_scope).lower()} | {computed} | {timeouts} "
            f"| {terminating} | {incomplete_proved} | {computed_seconds:.6f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
