"""Build a stable, training-only workspace for one agent (generator OR adversary).
Each agent gets ONE stable dir reused across the whole run (``output/<side>/workspace/``)
so its ``session.jsonl`` and live files accumulate. The generator workspace
holds the policy it authors (``module_program.txt``); the adversary workspace holds the
policy-under-test (``module_program.txt``, refreshed each round) plus its OWN problems.

The LLM-facing contract is text-only: agents return module programs or
benchmark configuration JSON. The orchestrator owns every runtime adapter call
and commits all generated tasks. Workspace scripts remain as local diagnostic helpers, but
prompts do not ask agents to execute them.

The workspace scripts (``*.sh``) are rendered from Jinja templates in ``templates/``
(one ``<name>.sh.j2`` each) so the shell lives in real, shellcheck-able files instead
of hard-coded Python strings.
"""

from __future__ import annotations

import stat
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from pyrunir_mcp.defaults import (
    STRUCTURAL_TERMINATION_MAX_FEATURES,
    STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
)
from pyrunir_mcp.keys import Keys as RunirKeys

from .shared import copy_problem_preserving_conflicts

# Workspace scripts live as Jinja templates in ``templates/`` (real, shellcheck-able
# .sh.j2 files) instead of hard-coded Python strings. ``{{ }}`` (vars) and ``{% %}``
# (blocks) don't collide with bash's ``${...}``/``$(...)``. The one collision is bash's
# ``${#var}`` (string length) vs Jinja's default ``{#`` COMMENT delimiter, so we move the
# comment delimiter out of the way (we don't use Jinja comments). ``keep_trailing_newline``
# preserves the final newline so rendered scripts match byte-for-byte.
_TEMPLATES = Path(__file__).resolve().parent / "templates"
_JINJA = Environment(
    loader=FileSystemLoader(str(_TEMPLATES)),
    keep_trailing_newline=True,
    autoescape=False,
    comment_start_string="{#@",
    comment_end_string="@#}",
)


def _render(name: str, ctx: dict) -> str:
    return _JINJA.get_template(name).render(**ctx)


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

def _sync_problems(ws: Path, problem_dir: Path | None, problem_names: list[str]) -> None:
    probs = ws / "problems"
    probs.mkdir(parents=True, exist_ok=True)
    if problem_dir is None:
        return
    for name in problem_names:
        src = Path(problem_dir) / name
        copy_problem_preserving_conflicts(src, probs, name)


def refresh_workspace(
    ws: Path, *, current_module_program: str, problem_dir: Path | None, problem_names: list[str],
) -> None:
    """Resumed turn: rewrite ``module_program.txt`` and ADD committed problems.

    The pool is append-only so prior adversary attacks remain available for
    inspection across the resumed session.
    """
    text = current_module_program if current_module_program.endswith("\n") else current_module_program + "\n"
    (ws / "module_program.txt").write_text(text, encoding="utf-8")
    _sync_problems(ws, problem_dir, problem_names)


def build_workspace(
    *,
    side: str,
    output_dir: Path,
    python: str,
    domain_pddl: Path,
    problem_dir: Path | None,
    problem_names: list[str],
    current_module_program: str,
    domain_name: str,
    trial_state_budget: int,
    validation_num_rollouts: int = 1,
    solution_witness: bool = False,
    witness_trace: bool = False,
    plan_trace: bool = False,
    successors: bool = False,
    termination_witness: bool = False,
    execute_max_time_s: float = 60.0,
    prove_max_time_s: float = 60.0,
    plan_state_budget: int = 1_000_000,
    plan_max_time: float = 60.0,
    termination_max_features: int = STRUCTURAL_TERMINATION_MAX_FEATURES,
    termination_use_incomplete_preprocessing: bool = (
        STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING
    ),
    unsolvability_classifier_file: str | None = None,
) -> Path:
    """Create (or refresh) ``output_dir/<side>/workspace/`` and return it.

    ``side`` is ``"generator"`` or ``"adversary"``. Both get diagnostic ``check.sh``,
    ``plan.sh``, ``execute.sh``, ``prove.sh``, and ``terminate.sh`` helpers mirroring
    the orchestrator gates. The adversary also gets ``benchmark.sh`` for manual
    debugging, not as an LLM prompt obligation. On a resumed turn, live artifacts
    are refreshed and scripts are regenerated."""
    is_gen = side == "generator"
    ws = (output_dir / side / "workspace").resolve()
    (ws / "problems").mkdir(parents=True, exist_ok=True)

    text = current_module_program if current_module_program.endswith("\n") else current_module_program + "\n"
    (ws / "module_program.txt").write_text(text, encoding="utf-8")
    (ws / "domain.pddl").write_text(Path(domain_pddl).read_text(encoding="utf-8"), encoding="utf-8")
    _sync_problems(ws, problem_dir, problem_names)

    ctx = {
        "python": python,
        "domain_name": domain_name,
        "trial_state_budget": trial_state_budget,
        "validation_num_rollouts": validation_num_rollouts,
        "solution_witness_key": RunirKeys.SOLUTION_WITNESS.value,
        "solution_witness": repr(solution_witness),
        "witness_trace_key": RunirKeys.WITNESS_TRACE.value,
        "witness_trace": repr(witness_trace),
        "plan_trace_key": RunirKeys.PLAN_TRACE.value,
        "plan_trace": repr(plan_trace),
        "successors_key": RunirKeys.SUCCESSORS.value,
        "successors": repr(successors),
        "termination_witness_key": RunirKeys.TERMINATION_WITNESS.value,
        "termination_witness": repr(termination_witness),
        "execute_max_time_s": f"{execute_max_time_s:.0f}",
        "prove_max_time_s": f"{prove_max_time_s:.0f}",
        "plan_state_budget": plan_state_budget,
        "plan_max_time": f"{plan_max_time:.0f}",
        "termination_max_features_key": RunirKeys.MAX_FEATURES.value,
        "termination_max_features": termination_max_features,
        "termination_use_incomplete_preprocessing_key": (
            RunirKeys.USE_INCOMPLETE_PREPROCESSING.value
        ),
        "termination_use_incomplete_preprocessing": repr(
            termination_use_incomplete_preprocessing
        ),
        "unsolvability_classifier_file": unsolvability_classifier_file,
        "is_gen": is_gen,
    }
    # Diagnostic helper scripts only; orchestration calls runtime adapters directly.
    _write_exec(ws / "check.sh", _render("check.sh.j2", ctx))
    _write_exec(ws / "prove.sh", _render("prove.sh.j2", ctx))
    _write_exec(ws / "execute.sh", _render("execute.sh.j2", ctx))
    _write_exec(ws / "terminate.sh", _render("terminate.sh.j2", ctx))
    _write_exec(ws / "plan.sh", _render("plan.sh.j2", ctx))
    if not is_gen:
        _write_exec(ws / "benchmark.sh", _render("benchmark.sh.j2", ctx))
    return ws
