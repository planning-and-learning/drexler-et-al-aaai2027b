"""Syntax-only repair support for the reformat phase."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.flow.contracts import AdversaryNodeShared, GeneratorNodeShared
from lmp.keys import Keys
from lmp.flow.reformat.types import SyntaxRepairResult
from lmp.runtime.common import SYNTAX_TEX, record_agent
from lmp.runtime.harness.agent import AgentResult, run_workspace_agent
from lmp.runtime.phase_agent import workspace_timeout
from lmp.runtime.timing import agent_timer
from lmp.runtime.shared import append_event, node_output_dir

_TEMPLATES = Path(__file__).resolve().parent / "prompts"
_JINJA = Environment(
    loader=FileSystemLoader(str(_TEMPLATES)),
    autoescape=False,
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)
_LOCATION_RE = re.compile(r":(\d+):(\d+)")


RepairShared = GeneratorNodeShared | AdversaryNodeShared


def _side(shared: RepairShared) -> str:
    phase = str(shared.get("current_phase") or "")
    side, _, _node = phase.partition(":")
    return side if side in {"generator", "adversary"} else "generator"


def _candidate_path(shared: RepairShared, candidate_path: Path | None = None) -> str:
    if candidate_path is not None:
        return str(candidate_path)
    current = shared.get("current_module_program_path")
    return str(current) if current else "(empty module program)"


def _candidate_text(shared: RepairShared, candidate_path: Path | None = None) -> str:
    if candidate_path is not None and candidate_path.exists():
        return candidate_path.read_text(encoding="utf-8")
    current = shared.get("current_module_program_path")
    if current and Path(current).exists():
        return Path(current).read_text(encoding="utf-8")
    return str(shared.get("current_module_program_text") or shared.get("empty_module_program_text") or "")


def _repair_attempt_dir(shared: RepairShared, attempt: int) -> Path:
    return node_output_dir(shared, f"repair_attempt_{attempt:03d}")


def _error_excerpt(candidate: str, parser_error: str, radius: int = 3) -> str:
    matches = list(_LOCATION_RE.finditer(parser_error or ""))
    if not matches:
        return "(no explicit line/column location found in parser error)"
    line_no = int(matches[-1].group(1))
    col_no = int(matches[-1].group(2))
    lines = candidate.splitlines()
    if not (1 <= line_no <= len(lines)):
        return "(parser location is outside the candidate text)"
    start = max(1, line_no - radius)
    end = min(len(lines), line_no + radius)
    width = len(str(end))
    rendered: list[str] = []
    for number in range(start, end + 1):
        prefix = ">" if number == line_no else " "
        rendered.append(f"{prefix} {number:>{width}} | {lines[number - 1]}")
        if number == line_no:
            rendered.append(f"  {' ' * width} | {' ' * max(0, col_no - 1)}^")
    return "\n".join(rendered)


def _paren_diagnostics(candidate: str, max_items: int = 12) -> str:
    """Return a compact parenthesis-balance report for syntax repair prompts."""
    stack: list[tuple[int, int, str]] = []
    extras: list[tuple[int, int]] = []
    in_string = False
    escaped = False
    lines = candidate.splitlines()
    for line_no, line in enumerate(lines, start=1):
        col = 0
        while col < len(line):
            ch = line[col]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                col += 1
                continue
            if ch == '"':
                in_string = True
            elif ch == ";":
                break
            elif ch == "(":
                stack.append((line_no, col + 1, line.strip()))
            elif ch == ")":
                if stack:
                    stack.pop()
                else:
                    extras.append((line_no, col + 1))
            col += 1

    balance = len(stack) - len(extras)
    out = [
        f"open_parens_minus_close_parens: {balance}",
        f"unmatched_open_parens: {len(stack)}",
        f"extra_close_parens: {len(extras)}",
    ]
    if stack:
        out.append("last_unmatched_open_parens:")
        for line_no, col_no, line in stack[-max_items:]:
            out.append(f"- line {line_no}, column {col_no}: {line}")
    if extras:
        out.append("first_extra_close_parens:")
        for line_no, col_no in extras[:max_items]:
            out.append(f"- line {line_no}, column {col_no}")
    if in_string:
        out.append("warning: candidate ends inside a quoted string")
    return "\n".join(out)


def _write_error_context(attempt_dir: Path, parser_error: str) -> None:
    text = parser_error if parser_error.endswith("\n") else parser_error + "\n"
    (attempt_dir / "error.md").write_text(text, encoding="utf-8")
    (attempt_dir / "error.json").write_text(
        json.dumps({RunirKeys.CATEGORY: "parser_error", Keys.MESSAGE: parser_error}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_diff(input_path: Path, scratch_path: Path, diff_path: Path) -> None:
    original = input_path.read_text(encoding="utf-8").splitlines(keepends=True)
    repaired = scratch_path.read_text(encoding="utf-8").splitlines(keepends=True)
    diff = difflib.unified_diff(
        original,
        repaired,
        fromfile=input_path.name,
        tofile=scratch_path.name,
        lineterm="",
    )
    diff_path.write_text("\n".join(diff), encoding="utf-8")


def _run_repair_agent(shared: RepairShared, side: str, attempt_dir: Path, prompt: str) -> AgentResult:
    agent = shared[side]
    config = shared["config"]
    message = "\n\n".join(("# Module Program Syntax", SYNTAX_TEX, prompt))
    with agent_timer(shared, side):
        result = run_workspace_agent(
            attempt_dir,
            message,
            config,
            timeout=workspace_timeout(config, shared.get("deadline")),
            session_id=agent.get("session_id") if config.agent_session else None,
        )
    agent["last_result"] = result
    if config.agent_session:
        agent["session_id"] = result.session_id or agent.get("session_id")
    record_agent(shared, f"{side}:reformat_syntax_repair", result, agentic=True, workspace=str(attempt_dir))
    return result


def build_syntax_repair_prompt(
    shared: RepairShared,
    parser_error: str,
    *,
    candidate_path: Path | None = None,
    input_path: Path | None = None,
    scratch_path: Path | None = None,
) -> str:
    candidate = _candidate_text(shared, candidate_path)
    return _JINJA.get_template("SYNTAX_REPAIR.md").render(
        candidate_path=_candidate_path(shared, candidate_path),
        input_path=str(input_path) if input_path is not None else "(not written)",
        scratch_path=str(scratch_path) if scratch_path is not None else "(not written)",
        parser_error=parser_error or "parse failed",
        error_excerpt=_error_excerpt(candidate, parser_error),
        paren_diagnostics=_paren_diagnostics(candidate),
    )


def run_syntax_repair(
    shared: RepairShared,
    parser_error: str,
    attempt: int,
    *,
    candidate_path: Path | None = None,
) -> SyntaxRepairResult:
    side = _side(shared)
    attempt_dir = _repair_attempt_dir(shared, attempt)
    input_path = attempt_dir / "module_program.input.txt"
    scratch_path = attempt_dir / "policy.scratch.txt"
    candidate = _candidate_text(shared, candidate_path)
    input_path.write_text(candidate, encoding="utf-8")
    scratch_path.write_text(candidate, encoding="utf-8")
    _write_error_context(attempt_dir, parser_error or "parse failed")
    prompt = build_syntax_repair_prompt(
        shared,
        parser_error,
        candidate_path=candidate_path,
        input_path=input_path,
        scratch_path=scratch_path,
    )
    (attempt_dir / "repair.prompt.md").write_text(prompt, encoding="utf-8")
    append_event(
        shared, f"{side} reformat", "Started",
        f"Attempt: {attempt}.\nOutcome: Requesting a syntax-only repair for {scratch_path}.\nNext: Validate the edited module program.",
    )
    result = _run_repair_agent(shared, side, attempt_dir, prompt)
    response = result.text if result is not None else ""
    (attempt_dir / "repair.response.txt").write_text(response, encoding="utf-8")

    scratch = scratch_path.read_text(encoding="utf-8") if scratch_path.exists() else ""
    _write_diff(input_path, scratch_path, attempt_dir / "policy.diff")
    if not scratch.strip():
        return {
            "ok": False,
            "text": None,
            "error": "syntax repair left policy.scratch.txt empty",
            "attempt": attempt,
            "attempt_dir": attempt_dir,
            "scratch_path": scratch_path,
        }
    return {
        "ok": True,
        "text": scratch,
        "error": "",
        "attempt": attempt,
        "attempt_dir": attempt_dir,
        "scratch_path": scratch_path,
    }


def commit_repaired_module_program(
    shared: RepairShared, repair: SyntaxRepairResult, validated_path: Path
) -> Path:
    side = _side(shared)
    attempt = int(repair["attempt"])
    repaired = validated_path.read_text(encoding="utf-8")
    ws = shared.get(side, {}).get("ws")
    shared["current_module_program_text"] = repaired
    shared["current_module_program_path"] = validated_path
    if ws is not None:
        Path(ws).mkdir(parents=True, exist_ok=True)
        (Path(ws) / "module_program.txt").write_text(repaired, encoding="utf-8")
    append_event(
        shared, f"{side} reformat", "Passed",
        f"Attempt: {attempt}.\nOutcome: Accepted the validated repair at {validated_path}.\nNext: Continue reformat routing.",
    )
    return validated_path
