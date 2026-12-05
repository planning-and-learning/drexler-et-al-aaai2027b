"""Reformat nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.reformat.runtime import exec_reformat, post_generator_reformat, post_adversary_reformat
from lmp.flow.reformat.types import ReformatResult, ReformatRoute
from lmp.runtime.shared import enter_phase


class GeneratorReformatNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> GeneratorNodeShared:
        enter_phase(shared, "generator:reformat")
        return shared

    def exec(self, shared: GeneratorNodeShared) -> ReformatResult:
        return exec_reformat(shared)

    def post(self, shared: GeneratorNodeShared, prep_res: GeneratorNodeShared, res: ReformatResult) -> ReformatRoute:
        return post_generator_reformat(shared, res)


class AdversaryReformatNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        enter_phase(shared, "adversary:reformat")
        return shared

    def exec(self, shared: AdversaryNodeShared) -> ReformatResult:
        return exec_reformat(shared)

    def post(self, shared: AdversaryNodeShared, prep_res: AdversaryNodeShared, res: ReformatResult) -> ReformatRoute:
        return post_adversary_reformat(shared, res)
