"""Diagnostic CLI for workspace scripts using the typed Runir API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from pyrunir_mcp.enums import DumpFormat
from pyrunir_mcp.defaults import (
    STRUCTURAL_TERMINATION_MAX_FEATURES,
    STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
)
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.keys import Keys
from lmp.runtime.runir_api import (
    reformat_module_program,
    run_find_solution,
    run_prove_termination,
)


def _read_args(path_or_json: str) -> dict[str, Any]:
    path = Path(path_or_json)
    text = path.read_text(encoding="utf-8") if path.exists() else path_or_json
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("args JSON must be an object")
    return cast(dict[str, Any], data)


def _write_result(path: str | Path, data: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _shared(args: dict[str, Any]) -> dict[str, Any]:
    return {"config": SimpleNamespace(output_format=args.get(Keys.OUTPUT_FORMAT, DumpFormat.PSV))}


def _optional_boolean(args: dict[str, Any], key: RunirKeys) -> bool:
    value = args.get(key, True)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _reformat_module_program(args: dict[str, Any]) -> dict[str, Any]:
    return reformat_module_program(
        _shared(args),
        args[Keys.DOMAIN_FILE],
        args[Keys.MODULE_PROGRAM_FILE],
        args[RunirKeys.OUTPUT_DIR],
    )


def _find_solution(args: dict[str, Any]) -> dict[str, Any]:
    universal = args[RunirKeys.UNIVERSAL]
    if not isinstance(universal, bool):
        raise ValueError("universal must be a boolean")
    payload, _feedback = run_find_solution(
        _shared(args),
        domain_file=args[Keys.DOMAIN_FILE],
        problem_file=args[Keys.PROBLEM_FILE],
        module_program_file=args[Keys.MODULE_PROGRAM_FILE],
        classifier_file=args.get(Keys.CLASSIFIER_FILE),
        output_dir=args[RunirKeys.OUTPUT_DIR],
        universal=universal,
        num_rollouts=int(args.get(Keys.NUM_ROLLOUTS, 1)),
        random_seed_start=int(args.get(Keys.RANDOM_SEED_START, 0)),
        max_num_states=args.get(Keys.MAX_NUM_STATES),
        max_time_seconds=args.get(RunirKeys.MAX_TIME_SECONDS),
        include_witness=_optional_boolean(
            args, RunirKeys.SOLUTION_WITNESS
        ),
        include_witness_trace=_optional_boolean(
            args, RunirKeys.WITNESS_TRACE
        ),
        include_plan_trace=_optional_boolean(
            args, RunirKeys.PLAN_TRACE
        ),
        include_successors=_optional_boolean(
            args, RunirKeys.SUCCESSORS
        ),
    )
    return payload


def _prove_termination(args: dict[str, Any]) -> dict[str, Any]:
    max_features = args.get(
        RunirKeys.MAX_FEATURES, STRUCTURAL_TERMINATION_MAX_FEATURES
    )
    use_incomplete_preprocessing = args.get(
        RunirKeys.USE_INCOMPLETE_PREPROCESSING,
        STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
    )
    if isinstance(max_features, bool) or not isinstance(max_features, int):
        raise ValueError("max_features must be an integer")
    if not isinstance(use_incomplete_preprocessing, bool):
        raise ValueError("use_incomplete_preprocessing must be a boolean")
    payload, _feedback = run_prove_termination(
        _shared(args),
        domain_file=args[Keys.DOMAIN_FILE],
        module_program_file=args[Keys.MODULE_PROGRAM_FILE],
        output_dir=args[RunirKeys.OUTPUT_DIR],
        max_features=max_features,
        use_incomplete_preprocessing=use_incomplete_preprocessing,
        include_witness=_optional_boolean(
            args, RunirKeys.TERMINATION_WITNESS
        ),
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("reformat-module-program", "find-solution", "prove-termination"),
    )
    parser.add_argument("--args-json", required=True)
    parser.add_argument("--result-json", required=True)
    ns = parser.parse_args()
    args = _read_args(ns.args_json)
    if ns.command == "reformat-module-program":
        result = _reformat_module_program(args)
    elif ns.command == "find-solution":
        result = _find_solution(args)
    else:
        result = _prove_termination(args)
    _write_result(ns.result_json, result)
    print(json.dumps(result, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
