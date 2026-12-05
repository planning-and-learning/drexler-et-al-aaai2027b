"""The two adversarial sub-flows are plain pocketflow.Flow instances whose terminal nodes
return the actions the top-level GuardedFlow routes on (so unrouted terminals
propagate to the parent rather than dead-ending)."""

from __future__ import annotations

from pocketflow import Flow

from lmp.flow.graph import build_generator_subflow, build_adversary_subflow
from lmp.flow.flow import build_flow
from lmp.runtime.config import RunConfig


def test_generator_subflow_shape():
    g = build_generator_subflow()
    assert isinstance(g, Flow)
    assert type(g.start_node).__name__ == "GeneratorEnterNode"


def test_top_level_routes_adversary_and_generator_failed_to_finalize():
    flow = build_flow(RunConfig(domain_name="hiking_binary"))
    adversary = flow.start_node.successors["default"]
    generator = adversary.successors["counterexample"]
    assert type(adversary.successors["failed"]).__name__ == "FinalizeNode"
    assert type(generator.successors["failed"]).__name__ == "FinalizeNode"


def test_adversary_subflow_shape():
    d = build_adversary_subflow()
    assert isinstance(d, Flow)
    assert type(d.start_node).__name__ == "AdversaryEnterNode"


def test_generator_gate_routes_to_propose_and_exit():
    g = build_generator_subflow()
    enter = g.start_node
    propose = enter.successors["default"]
    assert type(propose).__name__ == "GeneratorProposeNode"
    reformat = propose.successors["default"]
    assert type(reformat).__name__ == "GeneratorReformatNode"
    execute = reformat.successors["ok"]
    assert type(execute).__name__ == "GeneratorExecuteNode"
    prove = execute.successors["ok"]
    assert type(prove).__name__ == "GeneratorProveNode"
    terminate = prove.successors["solved"]
    assert type(terminate).__name__ == "GeneratorTerminateNode"
    assert reformat.successors["parse_error"] is propose
    assert prove.successors["unsolved"] is propose
    assert terminate.successors["unsolved"] is propose
    assert type(execute.successors["failed"]).__name__ == "TerminalNode"
    assert type(prove.successors["failed"]).__name__ == "TerminalNode"
    assert type(terminate.successors["solved"]).__name__ == "GeneratorExitNode"
    assert type(terminate.successors["failed"]).__name__ == "TerminalNode"


def test_adversary_gate_loops_and_exits():
    d = build_adversary_subflow()
    enter = d.start_node
    reformat = enter.successors["default"]
    assert type(reformat).__name__ == "AdversaryReformatNode"
    bench_propose = reformat.successors["ok"]
    assert type(bench_propose).__name__ == "AdversaryBenchmarkProposeNode"
    assert type(reformat.successors["replay"]).__name__ == "AdversaryExecuteNode"
    bench_create = bench_propose.successors["ok"]
    assert type(bench_create).__name__ == "AdversaryBenchmarkCreateNode"
    execute = bench_create.successors["ok"]
    assert type(execute).__name__ == "AdversaryExecuteNode"
    prove = execute.successors["ok"]
    assert type(prove).__name__ == "AdversaryProveNode"
    terminate = prove.successors["solved"]
    assert type(terminate).__name__ == "AdversaryTerminateNode"
    assert type(reformat.successors["parse_error"]).__name__ == "TerminalNode"
    assert type(prove.successors["unsolved"]).__name__ == "AdversaryExitNode"
    assert type(execute.successors["inconclusive"]).__name__ == "AdversaryExitNode"
    assert type(prove.successors["inconclusive"]).__name__ == "AdversaryExitNode"
    assert type(bench_propose.successors["failed"]).__name__ == "TerminalNode"
    assert type(bench_create.successors["failed"]).__name__ == "TerminalNode"
    assert terminate.successors["unlikely"] is bench_propose
    assert type(terminate.successors["likely"]).__name__ == "AdversaryExitNode"
    assert type(terminate.successors["inconclusive"]).__name__ == "AdversaryExitNode"
