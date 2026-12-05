"""Helpers shared across the generator/adversary flow.

The LLM proposes policy text or benchmark configuration data. Python owns
counterexample trace formatting, syntax context loading, and transcript
persistence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from pyrunir_mcp.enums import CounterexampleKind, DumpFormat, RunCategory, RunItemCategory
from pyrunir_mcp.keys import Keys as RunirKeys

from pytyr_mcp.keys import Keys as TyrKeys
from lmp.keys import Keys


from lmp.runtime.types import AgentRecord, BatchRec
from .artifact_paths import (
    dictionary_files as _dictionary_files,
    relative_artifact as _rel_artifact,
    run_dir_for as _run_dir_for,
    safe_artifact_path as _safe_artifact_path,
    with_format as _with_format,
)

from .harness.agent import AgentResult
from .shared import write_transcript

_DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"
FEATURE_SYNTAX_SEMANTICS_TEX = (
    _DOCS_DIR / "feature-syntax-semantics.tex"
).read_text(encoding="utf-8")
MODULE_SYNTAX_SEMANTICS_TEX = (
    _DOCS_DIR / "module-syntax-semantics.tex"
).read_text(encoding="utf-8")
SYNTAX_TEX = f"{FEATURE_SYNTAX_SEMANTICS_TEX}\n\n{MODULE_SYNTAX_SEMANTICS_TEX}"


# --------------------------------------------------------------------------- #
# small file/text helpers
# --------------------------------------------------------------------------- #
def read_text(path: Path, limit: int | None = None) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return f"<missing: {path}>"
    if limit is not None and len(text) > limit:
        return text[:limit] + "\n... <truncated>"
    return text


def solvable_problem_dir(rec: BatchRec) -> Path:
    """Directory of problems to prove/execute for a batch, filtering unsolvable tasks."""
    batch_dir_value = rec.get(Keys.DIR.value)
    if batch_dir_value is None:
        raise KeyError(Keys.DIR)
    batch_dir = Path(batch_dir_value)
    if not rec.get(Keys.UNSOLVABLE.value):
        return batch_dir
    filtered = batch_dir.parent / f"{batch_dir.name}__solvable"
    filtered.mkdir(exist_ok=True)
    for name in rec.get(Keys.SOLVABLE.value) or []:
        source_text = (batch_dir / name).read_text(encoding="utf-8")
        target = filtered / name
        try:
            with target.open("x", encoding="utf-8") as fh:
                fh.write(source_text)
        except FileExistsError:
            if target.read_text(encoding="utf-8") != source_text:
                raise
    return filtered


_CATEGORY_HINT: dict[str, str] = {
    CounterexampleKind.OPEN_STATE: "reachable state where the policy specifies no progress",
    CounterexampleKind.DEADEND: "reachable state classified as a dead-end",
    CounterexampleKind.CYCLE: "policy permits a cycle (no well-founded progress)",
}

_ARTIFACT_PATH_KEYS = (
    Keys.PATH,
    RunirKeys.WITNESS_PATH,
    RunirKeys.WITNESS_TRACE_PATH,
    RunirKeys.SUCCESSORS_PATH,
    RunirKeys.PLAN_TRACE_PATH,
    Keys.FACTS_PATH,
)
_DEFAULT_PROMPT_EVIDENCE_PER_TASK = 1


def _dict_items(value: object) -> list[dict[str, Any]]:
    """Narrow a dynamic MCP JSON array to object items."""
    if not isinstance(value, list):
        return []
    items = cast(list[object], value)
    return [cast(dict[str, Any], item) for item in items if isinstance(item, dict)]


def _include_artifact_path(
    key: str,
    *,
    include_witness: bool,
    include_witness_trace: bool,
    include_successors: bool,
    include_plan_trace: bool,
) -> bool:
    if key in (Keys.PATH, RunirKeys.WITNESS_PATH, Keys.FACTS_PATH):
        return include_witness
    if key == RunirKeys.WITNESS_TRACE_PATH:
        return include_witness_trace
    if key == RunirKeys.SUCCESSORS_PATH:
        return include_successors
    if key == RunirKeys.PLAN_TRACE_PATH:
        return include_plan_trace
    return False


def _trace_head(trace: dict[str, Any]) -> str:
    category_value = trace.get(Keys.FAILURE_CATEGORY) or trace.get(
        RunirKeys.CATEGORY
    )
    category = str(category_value) if category_value is not None else ""
    is_success = (
        trace.get(RunirKeys.KIND) == RunItemCategory.SUCCESS
        or category_value == RunItemCategory.SUCCESS
    )
    hint = (
        "successful reference; preserve this working behavior"
        if is_success
        else _CATEGORY_HINT.get(category, "")
    )
    head = f"- {trace.get(RunirKeys.ID, RunCategory.COUNTEREXAMPLE)}"
    if category:
        head += f" category={category}"
    status = trace.get(RunirKeys.STATUS)
    if status:
        head += f" status={status}"
    if hint:
        head += f" ({hint})"
    task = trace.get(TyrKeys.TASK) or trace.get(Keys.PROBLEM_FILE)
    if task:
        head += f" task={task}"
    return head



def format_prove_traces(
    result: Any,
    max_evidence_per_task: int | None = _DEFAULT_PROMPT_EVIDENCE_PER_TASK,
    include_cycle: bool = True,
    output_format: str = DumpFormat.PSV,
    include_witness: bool = True,
    include_witness_trace: bool = True,
    include_successors: bool = True,
    include_plan_trace: bool = True,
) -> str:
    """Compact text of MCP-owned counterexample artifacts for an agent.

    Items are grouped by their per-task run directory; each group lists that directory's
    run-global dictionary files once, then each enabled counterexample/witness-trace/successor/plan-trace file
    as paths relative to the directory (pointing at the ``output_format`` rendering — ``psv`` by
    default; ``md``/``json`` are also on disk). The ``fK``/``rK``/``aK``/``pK`` aliases inside the
    witness files resolve against the listed dictionaries. ``max_evidence_per_task`` caps
    non-cycle evidence for each task; the optional cycle is extra. Counterexamples take priority,
    and actual successful rollout witness traces fill the remaining slots. Pass
    ``max_evidence_per_task=None`` to disable the cap.
    The ``include_*`` flags filter the agent-facing path list defensively; the same flags are
    passed to Runir-MCP so disabled optional artifacts are not generated.
    """
    if result is None or not isinstance(result, dict):
        return "(no counterexample traces)"
    payload = cast(dict[str, Any], result)
    all_traces = _dict_items(payload.get(Keys.ITEMS, []))
    success_traces = _dict_items(payload.get(RunirKeys.SUCCESSES, []))
    if not include_witness_trace:
        success_traces = []
    if not all_traces and not success_traces:
        return "(no counterexample traces)"
    counterexamples = [
        trace
        for trace in all_traces
        if include_cycle
        or (trace.get(Keys.FAILURE_CATEGORY) or trace.get(RunirKeys.CATEGORY))
        != CounterexampleKind.CYCLE
    ]
    traces: list[dict[str, Any]]
    if max_evidence_per_task is None:
        traces = counterexamples + success_traces
    else:
        traces = []
        counts: dict[str, int] = {}
        for trace in counterexamples + success_traces:
            category = trace.get(Keys.FAILURE_CATEGORY) or trace.get(
                RunirKeys.CATEGORY
            )
            if category == CounterexampleKind.CYCLE:
                traces.append(trace)
                continue
            task = str(
                trace.get(TyrKeys.TASK)
                or trace.get(Keys.PROBLEM_FILE)
                or "<unknown>"
            )
            if counts.get(task, 0) >= max_evidence_per_task:
                continue
            traces.append(trace)
            counts[task] = counts.get(task, 0) + 1

    artifacts_value: object = payload.get(RunirKeys.ARTIFACTS)
    artifacts = (
        cast(dict[str, Any], artifacts_value)
        if isinstance(artifacts_value, dict)
        else {}
    )
    artifact_root_value: object = payload.get(
        RunirKeys.OUTPUT_DIR
    ) or artifacts.get(RunirKeys.OUTPUT_DIR)
    artifact_root = (
        Path(str(artifact_root_value)).resolve().as_posix()
        if artifact_root_value
        else None
    )

    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    metadata_only: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for trace in traces:
        path_source = next(
            (
                trace.get(key)
                for key in _ARTIFACT_PATH_KEYS
                if _include_artifact_path(
                    key,
                    include_witness=include_witness,
                    include_witness_trace=include_witness_trace,
                    include_successors=include_successors,
                    include_plan_trace=include_plan_trace,
                )
                and trace.get(key)
            ),
            None,
        )
        if path_source is None:
            metadata_only.append(trace)
            continue
        path = _with_format(_safe_artifact_path(path_source, artifact_root), output_format)
        run_dir = _run_dir_for(path)
        if run_dir is None:
            unresolved.append(trace)
            continue
        if run_dir not in groups:
            groups[run_dir] = []
            order.append(run_dir)
        groups[run_dir].append(trace)

    chunks: list[str] = []
    if groups and artifact_root:
        chunks.append(f"artifact_root={artifact_root}")
        artifact_locations = "Enabled evidence lives in per-task run directories."
        if include_witness_trace:
            artifact_locations += (
                " Successful reference witness traces live under `successes/<id>/`."
            )
        chunks.append(
            artifact_locations
            + f" The run-global dictionary files are under `dicts/` (features/rules/actions/atoms) and "
            f"the fK/rK/aK/pK aliases in the .{output_format} files resolve against them. Paths "
            "below are relative to each `dir=`."
        )
        if include_witness:
            chunks[-1] += (
                " Static atoms are listed in `dicts/atoms.*`; per-state `[facts]` "
                "rows list only fluent/derived pK aliases."
            )
    for run_dir in order:
        chunks.append(f"## dir={run_dir}")
        dictionaries = _dictionary_files(run_dir, output_format)
        if dictionaries:
            chunks.append("dictionaries: " + " ".join(dictionaries))
        if include_witness and (Path(run_dir) / f"summary.{output_format}").is_file():
            chunks.append(f"summary: summary.{output_format}")
        for trace in groups[run_dir]:
            chunks.append(_trace_head(trace))
            rels: list[str] = []
            seen_rels: set[str] = set()
            for key in _ARTIFACT_PATH_KEYS:
                if not _include_artifact_path(
                    key,
                    include_witness=include_witness,
                    include_witness_trace=include_witness_trace,
                    include_successors=include_successors,
                    include_plan_trace=include_plan_trace,
                ):
                    continue
                rel = _rel_artifact(trace.get(key), run_dir, artifact_root, output_format)
                if rel and rel not in seen_rels:
                    rels.append(rel)
                    seen_rels.add(rel)
            dirs = {rel.rsplit("/", 1)[0] for rel in rels if "/" in rel}
            if rels and len(dirs) == 1 and all("/" in rel for rel in rels):
                # A failure's artifacts share one `failures/<id>/` dir — name it once, then the files
                # (`witness`/`witness_trace`/`successors`/`plan_trace` are self-labeling filenames).
                chunks.append(f"    {dirs.pop()}/: " + " ".join(rel.rsplit("/", 1)[1] for rel in rels))
            else:
                for rel in rels:
                    chunks.append(f"    {rel}")
    chunks.extend(_trace_head(trace) for trace in metadata_only)
    chunks.extend(f"{_trace_head(trace)} path=<omitted>" for trace in unresolved)
    return "\n".join(chunks) if chunks else "(no usable counterexample traces)"


def format_termination_traces(
    result: Any,
    output_format: str = DumpFormat.PSV,
    include_witness: bool = True,
) -> str:
    """Render MCP-owned structural termination counterexample artifact references.

    Termination witnesses live under `failures/<id>/` like the other tools; the path is
    repointed at the requested ``output_format`` rendering (``.psv``/``.md``/``.json`` all on disk).
    """
    chunks: list[str] = []
    payload = cast(dict[str, Any], result) if isinstance(result, dict) else {}
    primary_value: object = payload.get(RunirKeys.PRIMARY)
    primary = (
        cast(dict[str, Any], primary_value)
        if isinstance(primary_value, dict)
        else {}
    )
    status = primary.get(RunirKeys.PROGRAM_STATUS)
    if status:
        chunks.append(f"program termination status: {status}")
    modules: object = primary.get(RunirKeys.NONTERMINATING_MODULES, [])
    if isinstance(modules, list) and modules:
        module_names = (str(module) for module in cast(list[object], modules))
        chunks.append(f"non-terminating module(s): {', '.join(module_names)}")
    artifacts_value: object = payload.get(RunirKeys.ARTIFACTS)
    artifacts = (
        cast(dict[str, Any], artifacts_value)
        if isinstance(artifacts_value, dict)
        else {}
    )
    artifact_root_value: object = payload.get(
        RunirKeys.OUTPUT_DIR
    ) or artifacts.get(RunirKeys.OUTPUT_DIR)
    artifact_root = (
        Path(str(artifact_root_value)).resolve().as_posix()
        if artifact_root_value
        else None
    )
    for trace in _dict_items(payload.get(Keys.ITEMS, [])):
        module = trace.get(TyrKeys.TASK) or trace.get(RunirKeys.MODULE) or "unknown"
        category = trace.get(
            RunirKeys.CATEGORY, RunItemCategory.STRUCTURAL_TERMINATION
        )
        line = f"- module {module}: category={category}"
        if include_witness:
            path = _with_format(
                _safe_artifact_path(
                    trace.get(Keys.PATH) or trace.get(RunirKeys.WITNESS_PATH),
                    artifact_root,
                ),
                output_format,
            )
            if path:
                line += f" path={path}"
        chunks.append(line)
    text = "\n".join(chunks).strip()
    if not text:
        return "(module program does not terminate; no structural details available)"
    return text


def format_counterexample_result(
    result: Any,
    *,
    stage: str,
    detail: str,
    max_evidence_per_task: int | None = _DEFAULT_PROMPT_EVIDENCE_PER_TASK,
    output_format: str = DumpFormat.PSV,
    include_witness: bool = True,
    include_witness_trace: bool = True,
    include_successors: bool = True,
    include_plan_trace: bool = True,
    include_termination_witness: bool = True,
) -> str:
    """Render a validation result at the final agent-facing boundary."""
    if stage != "terminate":
        return format_prove_traces(
            result,
            max_evidence_per_task=max_evidence_per_task,
            output_format=output_format,
            include_witness=include_witness,
            include_witness_trace=include_witness_trace,
            include_successors=include_successors,
            include_plan_trace=include_plan_trace,
        )
    payload = cast(dict[str, Any], result) if isinstance(result, dict) else {}
    primary_value: object = payload.get(RunirKeys.PRIMARY)
    primary = (
        cast(dict[str, Any], primary_value)
        if isinstance(primary_value, dict)
        else {}
    )
    if payload and (
        payload.get(RunirKeys.TOOL) == "runir.ps.ext.prove_termination"
        or primary.get(RunirKeys.PROGRAM_STATUS)
    ):
        text = format_termination_traces(
            payload,
            output_format=output_format,
            include_witness=include_termination_witness,
        )
    else:
        text = detail.strip() or "Structural termination failed."
    successes = _dict_items(payload.get(RunirKeys.SUCCESSES, []))
    if include_witness_trace and successes:
        successful = format_prove_traces(
            {RunirKeys.SUCCESSES: successes},
            max_evidence_per_task=max_evidence_per_task,
            output_format=output_format,
            include_witness=include_witness,
            include_witness_trace=include_witness_trace,
            include_successors=include_successors,
            include_plan_trace=include_plan_trace,
        )
        if not successful.startswith("(no "):
            text += "\n\nPer-task successful execution evidence:\n" + successful
    return text


def record_agent(shared: dict[str, Any], phase: str, result: AgentResult,
                 agentic: bool = False, workspace: str | None = None) -> None:
    entry: AgentRecord = {
        Keys.PHASE.value: phase,
        RunirKeys.KIND.value: "agent" if agentic else "lm",
        Keys.WORKSPACE.value: workspace,
        Keys.BACKEND.value: result.backend,
        Keys.MODEL.value: result.model,
        Keys.RETURN_CODE.value: result.returncode,
        Keys.DURATION_S.value: round(result.duration_s, 2),
        Keys.PROMPT.value: result.prompt,
        Keys.ANSWER.value: result.text,
        Keys.RAW.value: result.raw,
        Keys.STDERR.value: result.stderr,
    }
    write_transcript(shared, entry)
