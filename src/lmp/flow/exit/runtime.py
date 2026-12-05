"""Runtime logic for generator and adversary exit phases."""

from __future__ import annotations

from pathlib import Path
from pytyr_mcp.keys import Keys as TyrKeys

from lmp.enums import DoneReason, ExitVerdictStatus
from lmp.keys import Keys


from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.exit.types import GeneratorExitRoute, AdversaryExitRoute
from lmp.flow.validation import sync_probe_outcome_metrics
from lmp.runtime.runir_api import validation_state, winner_candidate
from lmp.runtime.shared import _write_json_once, _write_once, append_event, node_output_dir


def post_generator_exit(shared: GeneratorNodeShared) -> GeneratorExitRoute:
    path = shared.get("current_module_program_path")
    shared["committed_policy_text"] = shared.get("current_module_program_text")
    rec = shared.get("current_batch")
    if rec and rec.get(Keys.SOLVABLE.value) and shared.get("prove_result") is not None:
        n = len(rec[Keys.SOLVABLE.value])
        shared["proved_frontier"] = {
            "batches": [rec[TyrKeys.NAME.value]],
            "denominator": n,
            "proved": n,
            "resource": 0,
        }
    shared["gan_round"] += 1
    shared["adversary_round"] = 0
    shared["adversary_inconclusive_streak"] = 0
    node_dir = node_output_dir(shared)
    _write_json_once(node_dir / "meta.json", {
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.MODULE_PROGRAM_INDEX: shared.get("module_program_index"),
    })
    state = validation_state(shared)
    state.committed_candidate = (
        winner_candidate(shared, committed=False) if path else None
    )
    candidate = shared["module_program_index"]
    shared["committed_module_program_index"] = candidate
    shared["adversary_task_outcomes"][candidate] = {}
    sync_probe_outcome_metrics(shared, candidate)
    if path and Path(path).exists():
        committed = _write_once(node_dir / "committed_module_program.txt", Path(path).read_text(encoding="utf-8"))
        path = str(committed)
        shared["current_module_program_path"] = path
    shared["committed_policy_path"] = str(path) if path else None
    append_event(
        shared,
        "Generator Exit",
        "Complete",
        (
            f"Outcome: Module program {shared.get(Keys.MODULE_PROGRAM_INDEX)} was committed for "
            f"adversarial round {shared.get(Keys.GAN_ROUND)}.\n"
            "Next: Hand the module program to the adversary."
        ),
    )
    return "policy"


def post_adversary_exit(shared: AdversaryNodeShared) -> AdversaryExitRoute:
    cfg = shared["config"]
    node_dir = node_output_dir(shared)
    _write_json_once(node_dir / "meta.json", {
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.MODULE_PROGRAM_INDEX: shared.get("module_program_index"),
    })
    if shared.get("last_counterexample"):
        counterexample = shared.get("last_counterexample")
        if shared.get("gan_round", 0) >= cfg.gan_max_rounds:
            shared["done_reason"] = shared.get("done_reason") or DoneReason.GAN_CAP
            shared["last_counterexample"] = None
            _write_json_once(node_dir / "verdict.json", {
                Keys.STATUS: ExitVerdictStatus.GENERALIZE,
                Keys.REASON: DoneReason.GAN_CAP,
                Keys.DISCARDED_COUNTEREXAMPLE: counterexample,
            })
            append_event(
                shared, "Adversary Exit", "Stopped",
                f"Limits: {cfg.gan_max_rounds} adversarial rounds.\nOutcome: The round limit was reached.\nNext: Finalize the best module program.",
            )
            return "generalize"
        _write_json_once(node_dir / "verdict.json", {
            Keys.STATUS: ExitVerdictStatus.COUNTEREXAMPLE,
            Keys.COUNTEREXAMPLE: counterexample,
        })
        append_event(
            shared, "Adversary Exit", "Routing",
            "Outcome: A counterexample is available.\nNext: Return it to the generator.",
        )
        return "counterexample"
    if shared.get("done_reason") == DoneReason.INCONCLUSIVE:
        _write_json_once(
            node_dir / "verdict.json",
            {
                Keys.STATUS: ExitVerdictStatus.INCONCLUSIVE,
                Keys.REASON: DoneReason.INCONCLUSIVE,
                Keys.DETAIL: shared.get("boundary_reason"),
            },
        )
        append_event(
            shared,
            "Adversary Exit",
            "Inconclusive",
            "Outcome: Validation remained resource-limited.\nNext: Finalize with an inconclusive result.",
        )
        return "inconclusive"

    _write_json_once(node_dir / "verdict.json", {
        Keys.STATUS: ExitVerdictStatus.GENERALIZE,
        Keys.REASON: shared.get("done_reason") or DoneReason.SUCCESS,
    })
    append_event(
        shared, "Adversary Exit", "Routing",
        "Outcome: The module program is judged to generalize.\nNext: Finalize.",
    )
    return "generalize"
