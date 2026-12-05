"""Shared rule snippets + agent-response extraction helpers for the adversarial flow.

The adversarial flow drives each agent via a resumed workspace session (``run_workspace_agent``):
the per-side preamble (``flow/<side>/prompts.py``) injects the Hard Rules (``RULES.md``),
the scope guardrail (``SCOPE.md``), and the module-program syntax once, then each phase
sends a focused message. Shared prompt docs live under ``flow/docs`` and flow
prompt templates under ``flow/templates``; this module provides generic readers,
renderers, and response parsers only.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

DOCS_DIR = Path(__file__).resolve().parents[2] / "flow" / "docs"
_TEMPLATES = Path(__file__).resolve().parents[2] / "flow" / "templates"
_JINJA = Environment(
    loader=FileSystemLoader(str(_TEMPLATES)),
    autoescape=False,
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_template(name: str, **ctx: Any) -> str:
    return _JINJA.get_template(name).render(**ctx)


def read_doc(name: str) -> str:
    return (DOCS_DIR / name).read_text(encoding="utf-8")


def _rules() -> str:
    return (DOCS_DIR / "RULES.md").read_text(encoding="utf-8")


def agentic_rules() -> str:
    """Scope guardrail injected into the agentic prompt (training-tasks only)."""
    return (DOCS_DIR / "SCOPE.md").read_text(encoding="utf-8")


def hard_rules() -> str:
    """The shared Hard Rules (RULES.md), for self-contained prompts (e.g. the codex workspace task)."""
    return _rules()


_PROGRAM_FENCE = re.compile(r"```(?:lisp|scheme|program)?\s*(\(:program.*?)\s*```", re.DOTALL)


def extract_module_program(text: str) -> str | None:
    """Pull a ``(:program ...)`` body from an agent response.

    Uses the LAST match, not the first: some backends (e.g. ``codex exec``) echo
    the full prompt — which contains syntax examples — before the model's answer,
    so the real answer is always last. Tries fenced blocks first, then balanced
    top-level S-expressions.
    """
    matches = _PROGRAM_FENCE.findall(text)
    if matches:
        return matches[-1].strip()
    best = None
    idx = text.rfind("(:program")
    while idx != -1:
        depth = 0
        for i in range(idx, len(text)):
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[idx : i + 1].strip()
        # unbalanced from this idx; try an earlier one
        idx = text.rfind("(:program", 0, idx)
    return best


def extract_action(text: str) -> str:
    """Return the agentic action ``TRY`` or ``COMMIT`` from a reply.

    Uses the LAST ``ACTION:`` line (codex echoes the prompt, so the model's own
    answer is last). Defaults to ``COMMIT`` when absent, so a reply that just emits
    a module program terminates the loop safely.
    """
    matches = re.findall(r"(?im)^\s*ACTION:\s*(TRY|COMMIT)\b", text)
    return matches[-1].upper() if matches else "COMMIT"


_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str) -> str | None:
    matches = _JSON_FENCE.findall(text)
    if matches:
        return matches[-1].strip()
    # Fallback: first balanced top-level object.
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1].strip()
    return None
