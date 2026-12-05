"""Adversary benchmark proposal and creation nodes."""

from __future__ import annotations

from pocketflow import Node

from lmp.enums import DoneReason
from lmp.flow.contracts import AdversaryNodeShared
from lmp.flow.benchmark_refinement.runtime import (
    exec_benchmark_propose,
    post_benchmark_create,
    post_benchmark_propose,
)
from lmp.flow.benchmark_refinement.types import BenchmarkCreateRoute, BenchmarkProposeRoute
from lmp.runtime.shared import append_event, enter_phase


class AdversaryBenchmarkProposeNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared | None:
        enter_phase(shared, "adversary:benchmark_propose")
        cfg = shared["config"]
        if shared["adversary_iters"] >= cfg.adversary_max_iters:
            shared["done_reason"] = shared.get("done_reason") or DoneReason.BENCHMARK_CAP
            append_event(
                shared,
                "Adversary Benchmark",
                "Stopped",
                f"Limits: {cfg.adversary_max_iters} proposals.\n"
                "Outcome: The adversary proposal limit was reached.\n"
                "Next: Finalize without another agent call.",
            )
            return None
        shared["adversary_iters"] += 1
        return shared

    def exec(self, shared: AdversaryNodeShared | None) -> None:
        if shared is not None:
            exec_benchmark_propose(shared)

    def post(
        self,
        shared: AdversaryNodeShared,
        prep_res: AdversaryNodeShared | None,
        exec_res: None,
    ) -> BenchmarkProposeRoute:
        return "failed" if prep_res is None else post_benchmark_propose(shared)


class AdversaryBenchmarkCreateNode(Node):
    def prep(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        enter_phase(shared, "adversary:benchmark_create")
        return shared

    def exec(self, shared: AdversaryNodeShared) -> AdversaryNodeShared:
        return shared

    def post(self, shared: AdversaryNodeShared, prep_res: AdversaryNodeShared, exec_res: AdversaryNodeShared) -> BenchmarkCreateRoute:
        return post_benchmark_create(shared)
