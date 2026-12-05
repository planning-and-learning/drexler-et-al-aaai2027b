"""Termination nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lmp.flow.contracts import GeneratorNodeShared, AdversaryNodeShared
from lmp.flow.terminate.runtime import (
    exec_generator_terminate,
    exec_adversary_terminate,
    post_generator_terminate,
    post_adversary_terminate,
)
from lmp.flow.validation import Verdict
from lmp.runtime.shared import enter_phase


class GeneratorTerminateNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> GeneratorNodeShared:
        enter_phase(shared, "generator:terminate")
        return shared

    def exec(self, shared: GeneratorNodeShared) -> Verdict:
        return exec_generator_terminate(shared)

    def post(self, shared: GeneratorNodeShared, prep_res: GeneratorNodeShared, verdict: Verdict) -> str:
        return post_generator_terminate(shared, verdict)


class AdversaryTerminateNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        enter_phase(shared, "adversary:terminate")
        return shared

    def exec(self, shared: AdversaryNodeShared) -> Verdict:
        return exec_adversary_terminate(shared)

    def post(self, shared: AdversaryNodeShared, prep_res: AdversaryNodeShared, verdict: Verdict) -> str:
        return post_adversary_terminate(shared, verdict)
