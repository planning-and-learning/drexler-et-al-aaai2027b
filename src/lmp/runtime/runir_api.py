"""Direct runir-mcp Python API calls for LMP.

This module is the only LMP runtime boundary to pyrunir_mcp validation. Flow
nodes call these functions directly and receive the same path-based payload shape
that prompts consume.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from pypddl.formalism import ParserOptions
from pyrunir.kr.ps.ext import (
    ConceptLoadRule,
    DoRule,
    RoleLoadRule,
    SketchRule,
)
from pyrunir_mcp import (
    Classifier,
    DomainContext,
    FailureFingerprint,
    FindModuleProgramSolutionResult,
    ModuleProgram,
    ProveTerminationResult,
    SearchBudget,
    TaskContext,
    ValidationHistory,
    ValidationObservation,
    create_classifier,
    create_domain_context,
    create_module_program,
    create_task_context,
    dump_result,
    dump_validation_history,
    find_solution,
    prove_termination,
)
from pyrunir_mcp.enums import (
    DumpFormat,
    IncompleteTerminationStatus,
    RunItemCategory,
    RunStatus,
)
from pyrunir_mcp.defaults import (
    STRUCTURAL_TERMINATION_MAX_FEATURES,
    STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING,
)
from pyrunir_mcp.json_types import JsonObject as RunirJsonObject
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lmp.enums import ToolCategory
from lmp.keys import Keys


from lmp.runtime.config import RunConfig
from lmp.runtime.mcp import ToolError, invoke_mcp
from lmp.runtime.paths import repo_root


@dataclass(frozen=True)
class RepeatFailureFeedback:
    repeated: bool
    previous_occurrences: int
    fingerprint: FailureFingerprint | None

    def prompt_text(self) -> str:
        if not self.repeated or self.fingerprint is None:
            return ""
        return "\n".join([
            "## Repeat Failure",
            "The current validation reached a module-program failure fingerprint seen before.",
            f"- kind: {self.fingerprint.kind.value}",
            f"- status: {self.fingerprint.status.value}",
            f"- problem: {self.fingerprint.problem_file}",
            f"- category: {self.fingerprint.category}",
            f"- witness: {', '.join(self.fingerprint.witness) if self.fingerprint.witness else '(none)'}",
            f"- previous occurrences: {self.previous_occurrences}",
            "Do not repeat the same module-program repair path.",
        ])


@dataclass(frozen=True)
class StructuralTerminationMetrics:
    wall_time_s: float
    num_sccs: int
    max_scc_features: int
    max_scc_boolean_features: int
    max_scc_numerical_features: int
    incomplete_status: IncompleteTerminationStatus


@dataclass
class RunirValidationState:
    domains: dict[Path, DomainContext] = field(default_factory=dict)
    tasks: dict[tuple[Path, Path], TaskContext] = field(default_factory=dict)
    module_programs: dict[tuple[Path, str | None], ModuleProgram] = field(default_factory=dict)
    classifiers: dict[tuple[Path, str | None], Classifier | None] = field(default_factory=dict)
    current_candidate: ModuleProgram | None = None
    committed_candidate: ModuleProgram | None = None
    structural_termination_metrics: dict[str, StructuralTerminationMetrics] = field(
        default_factory=dict
    )
    history: ValidationHistory = field(default_factory=ValidationHistory)

    def domain(self, domain_file: str | Path) -> DomainContext:
        path = Path(domain_file).resolve()
        context = self.domains.get(path)
        if context is None:
            context = create_domain_context(path)
            self.domains[path] = context
        return context

    def task(self, domain_file: str | Path, problem_file: str | Path) -> TaskContext:
        domain_path = Path(domain_file).resolve()
        problem_path = Path(problem_file).resolve()
        key = (domain_path, problem_path)
        context = self.tasks.get(key)
        if context is None:
            context = create_task_context(self.domain(domain_path), problem_path)
            self.tasks[key] = context
        return context

    def module_program(self, domain_file: str | Path, module_program_file: str | Path | None) -> ModuleProgram:
        domain_path = Path(domain_file).resolve()
        program_key = None if module_program_file is None else str(Path(module_program_file).resolve())
        key = (domain_path, program_key)
        program = self.module_programs.get(key)
        if program is None:
            program = create_module_program(self.domain(domain_path), program_key)
            self.module_programs[key] = program
        return program

    def classifier(self, domain_file: str | Path, classifier_file: str | Path | None) -> Classifier | None:
        if classifier_file is None:
            return None
        domain_path = Path(domain_file).resolve()
        classifier_key = str(Path(classifier_file).resolve())
        key = (domain_path, classifier_key)
        classifier = self.classifiers.get(key)
        if classifier is None:
            classifier = create_classifier(self.domain(domain_path), classifier_key)
            self.classifiers[key] = classifier
        return classifier

    def fold(self, observation: ValidationObservation) -> RepeatFailureFeedback:
        feedback = self.history.fold(observation)
        return RepeatFailureFeedback(
            repeated=feedback.repeated,
            previous_occurrences=feedback.previous_occurrences,
            fingerprint=observation.fingerprint,
        )

    def dump_history(self, output_dir: str | Path) -> Path:
        dumped = dump_validation_history(self.history, output_dir, formats=(DumpFormat.JSON,))
        return dumped.files[0]


def validation_state(shared: dict[str, Any]) -> RunirValidationState:
    state = shared.get("runir_validation_state")
    if not isinstance(state, RunirValidationState):
        state = RunirValidationState()
        shared["runir_validation_state"] = state
    return state


def task_identity(
    shared: dict[str, Any],
    domain_file: str | Path,
    problem_file: str | Path,
) -> str:
    """Return the canonical parsed task representation used for run-local deduplication."""
    domain = validation_state(shared).domain(domain_file)
    task = domain.parser.parse_task(Path(problem_file), ParserOptions())
    return str(task.get_task())


def winner_candidate(shared: dict[str, Any], *, committed: bool) -> ModuleProgram:
    state = validation_state(shared)
    candidate = state.committed_candidate if committed else state.current_candidate
    if candidate is None:
        raise RuntimeError("finalize requires the in-memory winning module program")
    return candidate


def winner_structural_termination_metrics(
    shared: dict[str, Any],
    module_program_file: str | Path,
    *,
    required: bool = True,
) -> StructuralTerminationMetrics | None:
    state = validation_state(shared)
    source = Path(module_program_file).read_text(encoding="utf-8")
    metrics = state.structural_termination_metrics.get(source)
    if metrics is None and required:
        raise RuntimeError(
            "finalize requires structural-termination metrics for the winning module program"
        )
    return metrics


def module_program_counts(candidate: ModuleProgram) -> tuple[int, int, int]:
    modules = candidate.value.get_modules()
    return (
        sum(len(module.get_memory_states()) for module in modules),
        sum(len(module.get_concept_registers()) for module in modules),
        sum(len(module.get_role_registers()) for module in modules),
    )


def feature_category_counts(candidate: ModuleProgram) -> tuple[int, int, int, int]:
    modules = candidate.value.get_modules()
    return (
        sum(len(module.get_concept_features()) for module in modules),
        sum(len(module.get_role_features()) for module in modules),
        sum(len(module.get_boolean_features()) for module in modules),
        sum(len(module.get_numerical_features()) for module in modules),
    )


def rule_count(candidate: ModuleProgram) -> int:
    return sum(
        len(transition)
        for module in candidate.value.get_modules()
        for transition in module.get_memory_transitions()
    )


def rule_body_counts(candidate: ModuleProgram) -> tuple[int, int, int]:
    n_do = n_sketch = n_load = 0
    for module in candidate.value.get_modules():
        for transition in module.get_memory_transitions():
            for rule in transition:
                concrete = rule.get_variant()
                if isinstance(concrete, DoRule):
                    n_do += 1
                elif isinstance(concrete, SketchRule):
                    n_sketch += 1
                elif isinstance(concrete, ConceptLoadRule | RoleLoadRule):
                    n_load += 1
    return n_do, n_sketch, n_load


def feature_metrics(candidate: ModuleProgram) -> tuple[int, int, int]:
    modules = candidate.value.get_modules()
    complexities = [
        feature.get_expression().syntactic_complexity()
        for module in modules
        for features in (
            module.get_concept_features(),
            module.get_role_features(),
            module.get_boolean_features(),
            module.get_numerical_features(),
        )
        for feature in features
    ]
    return len(complexities), max(complexities, default=0), sum(complexities)


def structural_termination_scc_counts(
    result: ProveTerminationResult,
) -> tuple[int, int, int, int]:
    modules = result.candidate.value.get_modules()
    module_results = result.program_result.module_results
    if len(modules) != len(module_results):
        raise ValueError("termination result/module count mismatch")

    counts: list[tuple[int, int]] = []
    num_sccs = 0
    for module, module_result in zip(modules, module_results, strict=True):
        if module_result.scc_results is None:
            num_sccs += len(module.get_memory_states())
            continue
        num_sccs += len(module_result.scc_results)
        counts.extend(
            (len(scc.booleans), len(scc.numericals))
            for scc in module_result.scc_results
        )

    boolean, numerical = max(
        counts,
        key=lambda count: count[0] + count[1],
        default=(0, 0),
    )
    return num_sccs, boolean + numerical, boolean, numerical


def _dump_formats(shared: dict[str, Any]) -> tuple[DumpFormat, ...]:
    configured = str(getattr(shared["config"], "output_format", DumpFormat.PSV)).lower()
    if configured == DumpFormat.MD:
        return (DumpFormat.MD,)
    if configured == DumpFormat.JSON:
        return (DumpFormat.JSON,)
    return (DumpFormat.PSV,)


def _write_json(path: Path, data: RunirJsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _read_json_object(path: Path) -> RunirJsonObject | None:
    if not path.is_file():
        return None
    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return cast(RunirJsonObject, loaded) if isinstance(loaded, dict) else None


def _manifest(output_dir: Path) -> RunirJsonObject | None:
    return _read_json_object(output_dir / "manifest.json")


def _run_envelope(output_dir: Path) -> RunirJsonObject | None:
    return _read_json_object(output_dir / "run.json")


def _manifest_failure_items(output_dir: Path, problem_file: str) -> list[RunirJsonObject]:
    manifest = _manifest(output_dir)
    failures = manifest.get(RunirKeys.FAILURES) if manifest is not None else None
    if not isinstance(failures, list):
        return []
    matched: list[RunirJsonObject] = []
    for value in cast(list[object], failures):
        if not isinstance(value, dict):
            continue
        item = cast(RunirJsonObject, value)
        if item.get(RunirKeys.TASK_FILE) == problem_file:
            matched.append(item)
    return matched


def _manifest_success_items(output_dir: Path, problem_file: str) -> list[RunirJsonObject]:
    manifest = _manifest(output_dir)
    successes = manifest.get(RunirKeys.SUCCESSES) if manifest is not None else None
    if not isinstance(successes, list):
        return []
    matched: list[RunirJsonObject] = []
    for value in cast(list[object], successes):
        if not isinstance(value, dict):
            continue
        item = cast(RunirJsonObject, value)
        if item.get(RunirKeys.TASK_FILE) == problem_file:
            matched.append(item)
    return matched


def _manifest_category(output_dir: Path, problem_file: str) -> str | None:
    for item in _manifest_failure_items(output_dir, problem_file):
        category_value = item.get(RunirKeys.CATEGORY)
        if category_value is not None:
            return str(category_value)
    return None


def _run_failure_item(
    output_dir: Path, task: str | None, category: str
) -> RunirJsonObject | None:
    envelope = _run_envelope(output_dir)
    items = envelope.get(RunirKeys.COUNTEREXAMPLES) if envelope is not None else None
    if not isinstance(items, list):
        return None
    fallback: RunirJsonObject | None = None
    for value in cast(list[object], items):
        if not isinstance(value, dict):
            continue
        item = cast(RunirJsonObject, value)
        if item.get(RunirKeys.CATEGORY) != category:
            continue
        if task is not None and item.get(RunirKeys.SUBJECT) == task:
            return item
        if fallback is None:
            fallback = item
    return fallback


def _fingerprint_dict(fingerprint: FailureFingerprint | None) -> dict[str, Any] | None:
    if fingerprint is None:
        return None
    return {
        RunirKeys.KIND: fingerprint.kind.value,
        RunirKeys.STATUS: fingerprint.status.value,
        Keys.PROBLEM_FILE: fingerprint.problem_file,
        RunirKeys.CATEGORY: fingerprint.category,
        RunirKeys.WITNESS: list(fingerprint.witness),
    }


def _feedback_dict(feedback: RepeatFailureFeedback) -> dict[str, Any]:
    return {
        Keys.REPEATED: feedback.repeated,
        Keys.PREVIOUS_OCCURRENCES: feedback.previous_occurrences,
        Keys.PROMPT_TEXT: feedback.prompt_text(),
        Keys.FINGERPRINT: _fingerprint_dict(feedback.fingerprint),
    }


def _result_artifacts(output_dir: Path) -> dict[str, Any]:
    artifacts: dict[str, Any] = {
        RunirKeys.OUTPUT_DIR: output_dir.resolve().as_posix(),
        Keys.RESULT_JSON: (output_dir / "result.json").resolve().as_posix(),
        Keys.HISTORY_JSON: (output_dir / "history" / "history.json").resolve().as_posix(),
    }
    for name, key in (("manifest", Keys.MANIFEST_JSON), ("run", Keys.RUN_JSON)):
        path = output_dir / f"{name}.json"
        if path.is_file():
            artifacts[key] = path.resolve().as_posix()
    summary = output_dir / "summary.psv"
    if summary.is_file():
        artifacts[RunirKeys.SUMMARY] = summary.resolve().as_posix()
    return artifacts


def _status_name(value: object) -> str | None:
    name = getattr(value, "name", None)
    return str(name) if name is not None else (None if value is None else str(value))


def _native_status(result: FindModuleProgramSolutionResult) -> str:
    for _seed, proof in result.results:
        if not proof.is_successful():
            return (_status_name(proof.status) or RunStatus.FAILURE).lower()
    return RunStatus.SUCCESS


def _category_from_result(result: FindModuleProgramSolutionResult) -> str:
    if result.observation.fingerprint is not None:
        return result.observation.fingerprint.category
    return _native_status(result)


def _failure_items(
    *,
    result: FindModuleProgramSolutionResult,
    output_dir: Path,
    problem_file: str,
    category: str,
    include_evidence: bool,
) -> list[dict[str, Any]]:
    if not include_evidence:
        return [{TyrKeys.TASK: problem_file}]
    artifact_items: list[RunirJsonObject] = list(
        _manifest_failure_items(output_dir, problem_file)
    )

    items: list[dict[str, Any]] = []
    for index, artifact_item in enumerate(artifact_items, start=1):
        item: dict[str, Any] = {
            RunirKeys.ID: f"{category}-{index:03d}",
            RunirKeys.CATEGORY: category,
            RunirKeys.STATUS: _native_status(result),
            RunirKeys.SEED: None,
            Keys.FAILURE_CATEGORY: category,
            TyrKeys.TASK: problem_file,
            Keys.PROBLEM_FILE: problem_file,
            Keys.PATH: (output_dir / "result.json").resolve().as_posix(),
            Keys.FINGERPRINT: _fingerprint_dict(result.observation.fingerprint),
        }
        if artifact_item is not None:
            item.update(
                {
                    RunirKeys.ID: artifact_item.get(RunirKeys.ID) or item[RunirKeys.ID],
                    RunirKeys.CATEGORY: artifact_item.get(RunirKeys.CATEGORY)
                    or item[RunirKeys.CATEGORY],
                    RunirKeys.STATUS: artifact_item.get(RunirKeys.STATUS),
                    RunirKeys.SEED: artifact_item.get(RunirKeys.SEED),
                    Keys.FAILURE_CATEGORY: artifact_item.get(Keys.FAILURE_CATEGORY)
                    or artifact_item.get(RunirKeys.CATEGORY)
                    or item[Keys.FAILURE_CATEGORY],
                    Keys.PATH: artifact_item.get(RunirKeys.WITNESS_PATH)
                    or artifact_item.get(Keys.PATH)
                    or item[Keys.PATH],
                    RunirKeys.WITNESS_PATH: artifact_item.get(RunirKeys.WITNESS_PATH)
                    or artifact_item.get(Keys.PATH),
                    RunirKeys.WITNESS_TRACE_PATH: artifact_item.get(
                        RunirKeys.WITNESS_TRACE_PATH
                    ),
                    RunirKeys.SUCCESSORS_PATH: artifact_item.get(RunirKeys.SUCCESSORS_PATH),
                    RunirKeys.PLAN_TRACE_PATH: artifact_item.get(RunirKeys.PLAN_TRACE_PATH),
                    Keys.META_PATH: artifact_item.get(Keys.META_PATH),
                }
            )
        items.append(item)
    return items


def _solution_payload(
    result: FindModuleProgramSolutionResult,
    output_dir: Path,
    feedback: RepeatFailureFeedback,
    *,
    include_evidence: bool = True,
) -> dict[str, Any]:
    problem_file = result.context.problem_file.name
    successful = result.status.value == RunStatus.SUCCESS
    native_status = _native_status(result)
    category = (
        RunItemCategory.SUCCESS
        if successful
        else (
            (_manifest_category(output_dir, problem_file) if include_evidence else None)
            or _category_from_result(result)
        )
    )
    return {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: successful,
            RunirKeys.CATEGORY: category,
            RunirKeys.STATUS: native_status,
            Keys.FAILURE_CATEGORY: None if successful else category,
            Keys.FAILING_TASK: None if successful else problem_file,
            Keys.TASK_STATUSES: [(problem_file, category)],
        },
        Keys.ITEMS: []
        if successful
        else _failure_items(
            result=result,
            output_dir=output_dir,
            problem_file=problem_file,
            category=str(category),
            include_evidence=include_evidence,
        ),
        RunirKeys.SUCCESSES: [
            {
                RunirKeys.KIND: RunItemCategory.SUCCESS,
                RunirKeys.ID: item.get(RunirKeys.ID) or "success-001",
                RunirKeys.CATEGORY: RunItemCategory.SUCCESS,
                RunirKeys.STATUS: item.get(RunirKeys.STATUS),
                RunirKeys.SEED: item.get(RunirKeys.SEED),
                TyrKeys.TASK: problem_file,
                Keys.PROBLEM_FILE: problem_file,
                RunirKeys.WITNESS_TRACE_PATH: item.get(
                    RunirKeys.WITNESS_TRACE_PATH
                ),
                Keys.META_PATH: item.get(Keys.META_PATH),
            }
            for item in _manifest_success_items(output_dir, problem_file)
        ]
        if include_evidence
        else [],
        RunirKeys.TOOL: "runir.ps.find_solution",
        RunirKeys.ARTIFACTS: _result_artifacts(output_dir),
        RunirKeys.OUTPUT_DIR: output_dir.resolve().as_posix(),
        RunirKeys.OBSERVATION: {
            RunirKeys.RESULT_ID: result.observation.result_id,
            Keys.FINGERPRINT: _fingerprint_dict(result.observation.fingerprint),
        },
        Keys.REPEAT_FAILURE: _feedback_dict(feedback),
    }


def _termination_payload(result: ProveTerminationResult, output_dir: Path, feedback: RepeatFailureFeedback) -> dict[str, Any]:
    (
        num_sccs,
        max_scc_features,
        max_scc_boolean_features,
        max_scc_numerical_features,
    ) = structural_termination_scc_counts(result)
    successful = result.status.value == RunStatus.SUCCESS
    run_item = (
        None
        if successful
        else _run_failure_item(output_dir, None, RunItemCategory.STRUCTURAL_TERMINATION)
    )
    items: list[dict[str, Any]] = []
    if not successful:
        artifact_item = run_item or {}
        items.append(
            {
                RunirKeys.ID: artifact_item.get(RunirKeys.ID)
                or "structural_termination-001",
                RunirKeys.CATEGORY: artifact_item.get(RunirKeys.CATEGORY)
                or RunItemCategory.STRUCTURAL_TERMINATION,
                Keys.FAILURE_CATEGORY: RunItemCategory.STRUCTURAL_TERMINATION,
                TyrKeys.TASK: artifact_item.get(RunirKeys.SUBJECT)
                or artifact_item.get(RunirKeys.MODULE)
                or next(iter(result.nonterminating_modules), None),
                Keys.PATH: artifact_item.get(RunirKeys.WITNESS_PATH)
                or artifact_item.get(Keys.PATH)
                or (output_dir / "result.json").resolve().as_posix(),
                RunirKeys.WITNESS_PATH: artifact_item.get(RunirKeys.WITNESS_PATH)
                or artifact_item.get(Keys.PATH),
                Keys.META_PATH: artifact_item.get(Keys.META_PATH),
                Keys.FINGERPRINT: _fingerprint_dict(result.observation.fingerprint),
            }
        )
    return {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: successful,
            RunirKeys.CATEGORY: RunItemCategory.SUCCESS
            if successful
            else ToolCategory.NON_TERMINATION,
            RunirKeys.STATUS: result.program_result.status.name,
            Keys.FAILURE_CATEGORY: None
            if successful
            else RunItemCategory.STRUCTURAL_TERMINATION,
            Keys.FAILING_TASK: None,
            Keys.TASK_STATUSES: [],
            RunirKeys.PROGRAM_STATUS: result.program_result.status.name,
            RunirKeys.INCOMPLETE_TERMINATION_STATUS: (
                result.incomplete_termination_status.value
            ),
            Keys.STRUCTURAL_TERMINATION_NUM_SCCS: num_sccs,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_FEATURES: max_scc_features,
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_BOOLEAN_FEATURES: (
                max_scc_boolean_features
            ),
            Keys.STRUCTURAL_TERMINATION_MAX_SCC_NUMERICAL_FEATURES: (
                max_scc_numerical_features
            ),
            RunirKeys.NONTERMINATING_MODULES: list(result.nonterminating_modules),
        },
        Keys.ITEMS: items,
        RunirKeys.TOOL: "runir.ps.ext.prove_termination",
        RunirKeys.ARTIFACTS: _result_artifacts(output_dir),
        RunirKeys.OUTPUT_DIR: output_dir.resolve().as_posix(),
        RunirKeys.OBSERVATION: {
            RunirKeys.RESULT_ID: result.observation.result_id,
            Keys.FINGERPRINT: _fingerprint_dict(result.observation.fingerprint),
        },
        Keys.REPEAT_FAILURE: _feedback_dict(feedback),
    }


def write_empty_module_program(
    shared: dict[str, Any],
    domain_file: str | Path,
    module_program_file: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output = Path(output_dir)
    try:
        state = validation_state(shared)
        program = state.module_program(domain_file, None)
        state.current_candidate = program
        target = Path(module_program_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(program.value).rstrip() + "\n", encoding="utf-8")
    except Exception as exc:
        raise ToolError(["runir.ps.ext.create_empty_module_program"], 1, str(exc), output) from exc
    payload: RunirJsonObject = {
        RunirKeys.PRIMARY: {RunirKeys.SUCCESSFUL: True},
        Keys.MODULE_PROGRAM_FILE: str(Path(module_program_file)),
        RunirKeys.OUTPUT_DIR: str(output),
    }
    _write_json(output / "result.json", payload)
    return payload


def reformat_module_program(
    shared: dict[str, Any],
    domain_file: str | Path,
    module_program_file: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output = Path(output_dir)
    try:
        state = validation_state(shared)
        program = state.current_candidate
        if not isinstance(program, ModuleProgram):
            program = state.module_program(
                domain_file, module_program_file
            )
            state.current_candidate = program
        Path(module_program_file).write_text(str(program.value).rstrip() + "\n", encoding="utf-8")
    except Exception as exc:
        raise ToolError(["runir.ps.ext.reformat_module_program"], 1, str(exc), output) from exc
    payload: RunirJsonObject = {
        RunirKeys.PRIMARY: {RunirKeys.SUCCESSFUL: True},
        Keys.MODULE_PROGRAM_FILE: str(Path(module_program_file)),
        RunirKeys.OUTPUT_DIR: str(output),
    }
    _write_json(output / "result.json", payload)
    return payload


def _run_bounded(
    shared: dict[str, Any], command: str, args: dict[str, Any], timeout: float | None
) -> tuple[dict[str, Any], RepeatFailureFeedback]:
    config = shared.get("config")
    if not isinstance(config, RunConfig):
        raise TypeError("bounded Runir calls require RunConfig in shared state")
    payload = invoke_mcp(
        repo_name=repo_root().name,
        module="lmp.runtime.runir_cli",
        tool=command,
        args={**args, Keys.OUTPUT_FORMAT: config.output_format},
        config=config,
        timeout=timeout,
    )
    return payload, RepeatFailureFeedback(False, 0, None)


def run_find_solution(
    shared: dict[str, Any],
    *,
    domain_file: str | Path,
    problem_file: str | Path,
    module_program_file: str | Path,
    classifier_file: str | Path | None,
    output_dir: str | Path,
    universal: bool,
    num_rollouts: int,
    random_seed_start: int,
    max_num_states: int | None,
    max_time_seconds: float | None,
    include_witness: bool = True,
    include_witness_trace: bool = True,
    include_plan_trace: bool = True,
    include_successors: bool = True,
    hard_timeout_seconds: float | None = None,
) -> tuple[dict[str, Any], RepeatFailureFeedback]:
    if hard_timeout_seconds is not None:
        return _run_bounded(
            shared,
            "find-solution",
            {
                Keys.DOMAIN_FILE: str(domain_file),
                Keys.PROBLEM_FILE: str(problem_file),
                Keys.MODULE_PROGRAM_FILE: str(module_program_file),
                Keys.CLASSIFIER_FILE: None if classifier_file is None else str(classifier_file),
                RunirKeys.OUTPUT_DIR: str(output_dir),
                RunirKeys.UNIVERSAL: universal,
                Keys.NUM_ROLLOUTS: num_rollouts,
                Keys.RANDOM_SEED_START: random_seed_start,
                Keys.MAX_NUM_STATES: max_num_states,
                RunirKeys.MAX_TIME_SECONDS: max_time_seconds,
                RunirKeys.SOLUTION_WITNESS: include_witness,
                RunirKeys.WITNESS_TRACE: include_witness_trace,
                RunirKeys.PLAN_TRACE: include_plan_trace,
                RunirKeys.SUCCESSORS: include_successors,
            },
            hard_timeout_seconds,
        )
    output = Path(output_dir)
    try:
        state = validation_state(shared)
        result = find_solution(
            state.task(domain_file, problem_file),
            state.module_program(domain_file, module_program_file),
            classifier=state.classifier(domain_file, classifier_file),
            universal=universal,
            num_rollouts=num_rollouts,
            random_seed=random_seed_start,
            random_seed_start=random_seed_start,
            shuffle_choice_points=True,
            search_budget=SearchBudget(max_num_states=max_num_states, max_time_seconds=max_time_seconds),
        )
        dumped = dump_result(
            result,
            output,
            formats=_dump_formats(shared),
            include_witness=include_witness,
            include_witness_trace=include_witness_trace,
            include_plan_trace=include_plan_trace,
            include_successors=include_successors,
        )
        output = dumped.output_dir
        feedback = state.fold(result.observation)
        state.dump_history(output / "history")
    except Exception as exc:
        raise ToolError(["runir.ps.find_solution"], 1, str(exc), output) from exc
    return _solution_payload(
        result,
        output,
        feedback,
        include_evidence=any(
            (
                include_witness,
                include_witness_trace,
                include_plan_trace,
                include_successors,
            )
        ),
    ), feedback


def run_prove_termination(
    shared: dict[str, Any],
    *,
    domain_file: str | Path,
    module_program_file: str | Path,
    output_dir: str | Path,
    max_features: int = STRUCTURAL_TERMINATION_MAX_FEATURES,
    use_incomplete_preprocessing: bool = (
        STRUCTURAL_TERMINATION_USE_INCOMPLETE_PREPROCESSING
    ),
    include_witness: bool = True,
    hard_timeout_seconds: float | None = None,
) -> tuple[dict[str, Any], RepeatFailureFeedback]:
    if hard_timeout_seconds is not None:
        return _run_bounded(
            shared,
            "prove-termination",
            {
                Keys.DOMAIN_FILE: str(domain_file),
                Keys.MODULE_PROGRAM_FILE: str(module_program_file),
                RunirKeys.OUTPUT_DIR: str(output_dir),
                RunirKeys.MAX_FEATURES: max_features,
                RunirKeys.USE_INCOMPLETE_PREPROCESSING: use_incomplete_preprocessing,
                RunirKeys.TERMINATION_WITNESS: include_witness,
            },
            hard_timeout_seconds,
        )
    output = Path(output_dir)
    try:
        state = validation_state(shared)
        candidate = state.module_program(domain_file, module_program_file)
        state.current_candidate = candidate
        result = prove_termination(
            state.domain(domain_file),
            candidate,
            max_features=max_features,
            use_incomplete_preprocessing=use_incomplete_preprocessing,
        )
        dumped = dump_result(
            result,
            output,
            formats=_dump_formats(shared),
            include_witness=include_witness,
        )
        output = dumped.output_dir
        feedback = state.fold(result.observation)
        state.dump_history(output / "history")
    except Exception as exc:
        raise ToolError(["runir.ps.ext.prove_termination"], 1, str(exc), output) from exc
    return _termination_payload(result, output, feedback), feedback
