"""Enter nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.enter.runtime import (
    exec_generator_enter,
    exec_adversary_enter,
    post_generator_enter,
    post_adversary_enter,
)
from lmp.flow.enter.types import EnterResult, EnterRoute
from lmp.runtime.shared import enter_phase


class GeneratorEnterNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> GeneratorNodeShared:
        enter_phase(shared, "generator:enter")
        return shared

    def exec(self, shared: GeneratorNodeShared) -> EnterResult:
        return exec_generator_enter(shared)

    def post(self, shared: GeneratorNodeShared, prep_res: GeneratorNodeShared, ws: EnterResult) -> EnterRoute:
        return post_generator_enter(shared, ws)


class AdversaryEnterNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        enter_phase(shared, "adversary:enter")
        return shared

    def exec(self, shared: AdversaryNodeShared) -> EnterResult:
        return exec_adversary_enter(shared)

    def post(self, shared: AdversaryNodeShared, prep_res: AdversaryNodeShared, ws: EnterResult) -> EnterRoute:
        return post_adversary_enter(shared, ws)
