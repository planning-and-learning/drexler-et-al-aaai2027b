"""Exit nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.exit.runtime import post_generator_exit, post_adversary_exit
from lmp.flow.exit.types import GeneratorExitRoute, AdversaryExitRoute
from lmp.runtime.shared import enter_phase


class GeneratorExitNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> GeneratorNodeShared:
        enter_phase(shared, "generator:exit")
        return shared

    def exec(self, shared: GeneratorNodeShared) -> None:
        return None

    def post(self, shared: GeneratorNodeShared, shared_: GeneratorNodeShared, exec_res: None) -> GeneratorExitRoute:
        return post_generator_exit(shared)


class AdversaryExitNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        enter_phase(shared, "adversary:exit")
        return shared

    def exec(self, shared: AdversaryNodeShared) -> None:
        return None

    def post(self, shared: AdversaryNodeShared, shared_: AdversaryNodeShared, exec_res: None) -> AdversaryExitRoute:
        return post_adversary_exit(shared)
