"""Prove nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.prove.runtime import (
    exec_generator_prove,
    exec_adversary_prove,
    post_generator_prove,
    post_adversary_prove,
)
from lmp.flow.validation import Verdict
from lmp.runtime.shared import enter_phase


class GeneratorProveNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> GeneratorNodeShared:
        enter_phase(shared, "generator:prove")
        return shared

    def exec(self, shared: GeneratorNodeShared) -> Verdict:
        return exec_generator_prove(shared)

    def post(self, shared: GeneratorNodeShared, shared_: GeneratorNodeShared, verdict: Verdict) -> str:
        return post_generator_prove(shared, verdict)


class AdversaryProveNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        enter_phase(shared, "adversary:prove")
        return shared

    def exec(self, shared: AdversaryNodeShared) -> Verdict:
        return exec_adversary_prove(shared)

    def post(self, shared: AdversaryNodeShared, shared_: AdversaryNodeShared, verdict: Verdict) -> str:
        return post_adversary_prove(shared, verdict)
