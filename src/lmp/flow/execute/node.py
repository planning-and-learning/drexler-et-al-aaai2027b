"""Execute nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.execute.runtime import (
    exec_generator_execute,
    exec_adversary_execute,
    post_generator_execute,
    post_adversary_execute,
    route_generator_terminal_verdict,
)
from lmp.flow.validation import Verdict
from lmp.runtime.shared import enter_phase


class GeneratorExecuteNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> GeneratorNodeShared:
        enter_phase(shared, "generator:execute")
        return shared

    def exec(self, shared: GeneratorNodeShared) -> Verdict | None:
        return exec_generator_execute(shared)

    def post(self, shared: GeneratorNodeShared, prep_res: GeneratorNodeShared, verdict: Verdict | None) -> str:
        return post_generator_execute(shared, verdict)


_route_terminal_generator_verdict = route_generator_terminal_verdict


class AdversaryExecuteNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        enter_phase(shared, "adversary:execute")
        return shared

    def exec(self, shared: AdversaryNodeShared) -> Verdict | None:
        return exec_adversary_execute(shared)

    def post(self, shared: AdversaryNodeShared, prep_res: AdversaryNodeShared, verdict: Verdict | None) -> str:
        return post_adversary_execute(shared, verdict)
