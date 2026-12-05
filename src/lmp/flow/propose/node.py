"""Propose (generator): ask the agent for a complete candidate module program.

The proposal prompt receives the current failure context directly. The agent
must translate that context and any redesign note straight into the next artifact.
"""

from __future__ import annotations

from pocketflow import Node

from lmp.flow.contracts import GeneratorNodeShared
from lmp.flow.propose.runtime import exec_propose, post_propose, prepare_propose
from lmp.flow.propose.types import ProposePrep, ProposeResult, ProposeRoute
from lmp.runtime.shared import enter_phase


class GeneratorProposeNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> ProposePrep | None:
        enter_phase(shared, "generator:propose")
        return prepare_propose(shared)

    def exec(self, prep: ProposePrep | None) -> ProposeResult | None:
        return exec_propose(prep) if prep is not None else None

    def post(
        self,
        shared: GeneratorNodeShared,
        prep_res: ProposePrep | None,
        exec_res: ProposeResult | None,
    ) -> ProposeRoute:
        return post_propose(shared, prep_res, exec_res)
