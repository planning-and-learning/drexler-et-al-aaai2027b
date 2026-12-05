"""Initialize: seed the empty policy and initialize both agent scratches.

No benchmark batch is created up front. The adversary agent later proposes
benchmark configs, and Python turns successful proposals into committed tasks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pocketflow import Node
from pyrunir_mcp.keys import Keys as RunirKeys

from lmp.flow.contracts import BaseFlowShared
from lmp.keys import Keys
from lmp.runtime.planning_api import describe_problem_generator
from lmp.runtime.runir_api import write_empty_module_program
from lmp.runtime.shared import _write_json_once, _write_once, append_event, enter_phase, node_output_dir


def _read_generator_source(path: Path, *, max_chars: int = 20000) -> str | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n# ... truncated ...\n"


InitializeRoute = Literal["default"]


class InitializeNode(Node):
    def prep(self, shared: BaseFlowShared) -> BaseFlowShared:
        enter_phase(shared, "initialize")
        return shared

    def exec(self, shared: BaseFlowShared) -> tuple[Path, str]:
        cfg = shared["config"]
        node_dir = node_output_dir(shared)
        _write_json_once(node_dir / "meta.json", {Keys.MODULE_PROGRAM_INDEX.value: 0})
        input_path = node_dir / "empty_module_program.input.txt"
        formatted_path = node_dir / "empty_module_program.formatted.txt"
        generator_path = shared["paths"].generator_py
        generator_source = _read_generator_source(generator_path)
        shared["generator_source_path"] = str(generator_path)
        shared["generator_source"] = generator_source
        if generator_source is not None:
            _write_once(node_dir / "generator.py", generator_source)
        else:
            _write_json_once(node_dir / "generator_source_error.json", {Keys.PATH.value: str(generator_path), RunirKeys.ERROR.value: "not readable"})
        _write_once(input_path, "")
        _write_once(formatted_path, "")
        write_empty_module_program(
            shared,
            shared["paths"].domain_pddl,
            formatted_path,
            node_dir / "create_empty",
        )
        try:
            data = describe_problem_generator(cfg.domain_name)
            shared["generator_signature"] = f"make_problem{data['primary']['signature']}"
            shared[Keys.GENERATOR_ACCEPTS_SEED] = bool(
                data[RunirKeys.PRIMARY].get(Keys.GENERATOR_ACCEPTS_SEED, False)
            )
            _write_json_once(node_dir / "generator_description.json", data)
        except Exception as exc:
            shared["generator_signature"] = "make_problem(<generator config JSON>)"
            _write_json_once(node_dir / "generator_description_error.json", {RunirKeys.ERROR.value: str(exc)})
            shared[Keys.GENERATOR_ACCEPTS_SEED] = False
        return formatted_path, formatted_path.read_text(encoding="utf-8").strip()

    def post(self, shared: BaseFlowShared, prep_res: BaseFlowShared, empty_module_program: tuple[Path, str]) -> InitializeRoute:
        empty_module_program_path, empty_module_program_text = empty_module_program
        shared["empty_module_program_path"] = empty_module_program_path
        shared["empty_module_program_text"] = empty_module_program_text
        # Empty (factory) policy: current_module_program_path = None means use empty_module_program_path.
        shared["module_program_index"] = 0
        shared["current_module_program_text"] = None
        shared["current_module_program_path"] = None
        shared["patched"] = True
        # Both INDEPENDENT agent scratches (sessions resumed across the whole run).
        shared["generator"] = {"session_id": None, "seeded": False}
        shared["adversary"] = {"session_id": None, "seeded": False}
        # No learning pool yet: the adversary proposes the first task configs.
        append_event(
            shared,
            "Initialize",
            "Complete",
            (
                "Outcome: Empty module program initialized; no seed batch was created.\n"
                "Next: Ask the adversary to propose task configurations."
            ),
        )
        return "default"  # -> adversary sub-flow
