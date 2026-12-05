"""Runtime behavior for reformat nodes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.flow.contracts import AdversaryNodeShared, GeneratorNodeShared
from lmp.flow.reformat.repair import commit_repaired_module_program, run_syntax_repair
from lmp.flow.reformat.types import ReformatResult, ReformatRoute
from lmp.keys import Keys
from lmp.runtime.mcp import ToolError
from lmp.runtime.runir_api import reformat_module_program
from lmp.runtime.shared import _write_once, append_event, node_output_dir


ReformatShared = GeneratorNodeShared | AdversaryNodeShared


def _write_error_files(check_dir: Path, *, tool: str, category: str, message: str, exc: ToolError) -> None:
    check_dir.mkdir(parents=True, exist_ok=True)
    text = message if message.endswith("\n") else message + "\n"
    (check_dir / "error.md").write_text(text, encoding="utf-8")
    (check_dir / "error.json").write_text(
        json.dumps(
            {
                RunirKeys.TOOL: tool,
                RunirKeys.CATEGORY: category,
                Keys.MESSAGE: message,
                Keys.RETURN_CODE: getattr(exc, "returncode", None),
                Keys.ARTIFACT_DIR: str(exc.artifact_dir) if getattr(exc, "artifact_dir", None) else None,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _side(shared: ReformatShared) -> str:
    phase = str(shared.get("current_phase") or "")
    side, _, _node = phase.partition(":")
    return side if side in {"generator", "adversary"} else "generator"


def _check_dir(shared: ReformatShared) -> Path:
    return node_output_dir(shared, "checks", "check_001")


def _refresh_formatted_module_program(shared: ReformatShared, module_program: Path) -> None:
    try:
        text = module_program.read_text(encoding="utf-8")
    except OSError:
        return
    shared["current_module_program_text"] = text
    side = _side(shared)
    ws = shared.get(side, {}).get("ws")
    if ws is not None:
        Path(ws, "module_program.txt").write_text(text, encoding="utf-8")


def _run_reformat_tool(
    shared: ReformatShared,
    check_dir: Path | None = None,
    *,
    module_program_path: Path | None = None,
    refresh_shared: bool = True,
) -> ReformatResult:
    module_program = module_program_path or shared.get("current_module_program_path")
    if not module_program:
        return {"ok": True, "error": ""}
    module_program_path = Path(module_program)
    check_dir = check_dir or _check_dir(shared)
    input_path = check_dir / "module_program.input.txt"
    if not input_path.exists():
        _write_once(input_path, module_program_path.read_text(encoding="utf-8"))
    try:
        reformat_module_program(
            shared,
            shared["paths"].domain_pddl,
            module_program_path,
            check_dir,
        )
        if refresh_shared:
            _refresh_formatted_module_program(shared, module_program_path)
        return {"ok": True, "error": ""}
    except ToolError as exc:
        detail = (exc.stderr or str(exc)).strip()
        if getattr(exc, "artifact_dir", None) is not None:
            detail += f"\nartifact_dir={exc.artifact_dir}"
        category = "tool_failure" if getattr(exc, "returncode", None) != 1 else "parser_error"
        _write_error_files(check_dir, tool="runir.ps.ext.reformat_module_program", category=category, message=detail, exc=exc)
        return {"ok": False, "error": detail, "tool_error": getattr(exc, "returncode", None) != 1}


def _adopt_initial_check_for_repair(shared: ReformatShared, check_dir: Path, attempt: int) -> Path:
    attempt_dir = node_output_dir(shared, f"repair_attempt_{attempt:03d}")
    if check_dir.exists():
        for child in check_dir.iterdir():
            target = attempt_dir / child.name
            if target.exists():
                continue
            shutil.move(str(child), str(target))
        try:
            check_dir.rmdir()
            check_dir.parent.rmdir()
        except OSError:
            pass
    return attempt_dir


def exec_reformat(shared: ReformatShared) -> ReformatResult:
    check_dir = _check_dir(shared)
    result = _run_reformat_tool(shared, check_dir)
    if result["ok"] or result.get("tool_error"):
        return result

    side = _side(shared)
    cap = int(getattr(shared["config"], "syntax_repair_max_attempts", 0))
    if cap <= 0:
        return result

    parser_error = result["error"]
    _adopt_initial_check_for_repair(shared, check_dir, 1)
    append_event(
        shared, f"{side} reformat", "Retrying",
        (
            f"Attempt: 1 of {cap}.\n"
            f"Outcome: The module program did not parse: {parser_error[-1200:] or 'parse failed'}\n"
            "Next: Ask the agent for a syntax-only repair."
        ),
    )
    last_error = parser_error
    repair_candidate = Path(shared["current_module_program_path"])
    for attempt in range(1, cap + 1):
        repair = run_syntax_repair(shared, last_error, attempt, candidate_path=repair_candidate)
        if not repair["ok"]:
            terminal = attempt == cap
            next_step = (
                "Return the final syntax failure to reformat routing."
                if terminal else "Try the next bounded repair."
            )
            append_event(
                shared, f"{side} reformat", "Rejected" if terminal else "Retrying",
                f"Attempt: {attempt} of {cap}.\nOutcome: {repair['error']}\nNext: {next_step}",
            )
            continue
        scratch_path = Path(repair["scratch_path"])
        repair_check_dir = node_output_dir(shared, f"repair_attempt_{attempt:03d}", "check")
        retry = _run_reformat_tool(
            shared,
            repair_check_dir,
            module_program_path=scratch_path,
            refresh_shared=False,
        )
        if retry["ok"]:
            validated_path = repair_check_dir / "module_program.repaired.txt"
            validated_path.write_text(scratch_path.read_text(encoding="utf-8"), encoding="utf-8")
            repaired_path = commit_repaired_module_program(shared, repair, validated_path)
            append_event(
                shared, f"{side} reformat", "Passed",
                f"Attempt: {attempt} of {cap}.\nOutcome: The repaired module program parsed successfully.\nNext: Commit the repair.",
            )
            return {"ok": True, "error": "", "repaired": True, "repair_attempts": attempt, "repaired_path": repaired_path}
        repair_candidate = scratch_path
        last_error = retry["error"]
        terminal = attempt == cap
        next_step = (
            "Return the final syntax failure to reformat routing."
            if terminal else "Try the next bounded repair."
        )
        append_event(
            shared, f"{side} reformat", "Rejected" if terminal else "Retrying",
            (
                f"Attempt: {attempt} of {cap}.\n"
                f"Outcome: The repair is still invalid: {last_error[-1200:] or 'parse failed'}\n"
                f"Next: {next_step}"
            ),
        )

    return {"ok": False, "error": last_error, "repaired": False, "repair_attempts": cap}


def post_generator_reformat(shared: GeneratorNodeShared, result: ReformatResult) -> ReformatRoute:
    if result["ok"]:
        shared["syntax_error"] = None
        detail = "candidate module program parsed successfully."
        if result.get("repaired"):
            detail = f"candidate module program parsed successfully after {result.get('repair_attempts')} syntax repair attempt(s)."
        append_event(
            shared, "Generator Reformat", "Complete",
            f"Outcome: {detail}\nNext: Execute the module program.",
        )
        return "ok"
    if result.get("tool_error"):
        shared["boundary_reason"] = result["error"]
        append_event(
            shared, "Generator Reformat", "Tool Error",
            f"Outcome: {result['error'][-1200:] or 'Reformat tool failed.'}\nNext: Stop and report the integration error.",
        )
        return "failed"
    shared["syntax_error"] = result["error"]
    generator = shared["generator"]
    generator["last_ce_traces"] = result["error"]
    generator["last_ce_result"] = None
    generator["last_ce_stage"] = "reformat"
    generator["last_ce_detail"] = result["error"]
    append_event(
        shared, "Generator Reformat", "Rejected",
        f"Outcome: {result['error'][-1200:] or 'Parse failed.'}\nNext: Ask the generator for another module program.",
    )
    return "parse_error"


def post_adversary_reformat(shared: AdversaryNodeShared, result: ReformatResult) -> ReformatRoute:
    if result["ok"]:
        shared["syntax_error"] = None
        detail = "committed module program parsed successfully."
        if result.get("repaired"):
            detail = f"committed module program parsed successfully after {result.get('repair_attempts')} syntax repair attempt(s)."
        candidate = shared["committed_module_program_index"]
        pool = shared.get("adversary_replay_pool")
        if (
            pool is not None
            and pool.get(Keys.SOLVABLE.value)
            and candidate not in shared["adversary_replayed_module_program_indices"]
        ):
            shared["adversary_replayed_module_program_indices"].add(candidate)
            shared["adversary_replay_active"] = True
            shared["current_batch"] = pool
            append_event(
                shared,
                "Adversary Reformat",
                "Complete",
                (
                    f"Outcome: {detail}\n"
                    f"Next: Replay all {len(pool[Keys.SOLVABLE.value])} unique historical probe tasks."
                ),
            )
            return "replay"
        append_event(
            shared, "Adversary Reformat", "Complete",
            f"Outcome: {detail}\nNext: Execute the committed module program.",
        )
        return "ok"
    if result.get("tool_error"):
        shared["boundary_reason"] = result["error"]
        append_event(
            shared, "Adversary Reformat", "Tool Error",
            f"Outcome: {result['error'][-1200:] or 'Reformat tool failed.'}\nNext: Stop and report the integration error.",
        )
        return "failed"
    shared["syntax_error"] = result["error"]
    shared["last_counterexample"] = {
        "traces": result["error"],
        "result": None,
        "detail": "syntax validation failed",
        "category": "parse_error",
    }
    append_event(
        shared, "Adversary Reformat", "Rejected",
        f"Outcome: {result['error'][-1200:] or 'Parse failed.'}\nNext: Return the syntax counterexample to the generator.",
    )
    return "parse_error"
