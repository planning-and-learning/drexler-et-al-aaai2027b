"""Assemble generator and adversary graph-role subflows from flat phase packages."""

from __future__ import annotations

from pocketflow import Flow

from lmp.runtime.terminal import TerminalNode

from .benchmark_refinement import AdversaryBenchmarkCreateNode, AdversaryBenchmarkProposeNode
from .execute import GeneratorExecuteNode, AdversaryExecuteNode
from .enter import GeneratorEnterNode, AdversaryEnterNode
from .exit import GeneratorExitNode, AdversaryExitNode
from .propose import GeneratorProposeNode
from .prove import GeneratorProveNode, AdversaryProveNode
from .reformat import GeneratorReformatNode, AdversaryReformatNode
from .terminate import GeneratorTerminateNode, AdversaryTerminateNode


def build_generator_subflow(retries: int = 1, wait: float = 0.0) -> Flow:
    enter = GeneratorEnterNode()
    propose = GeneratorProposeNode(max_retries=retries, wait=wait)
    reformat = GeneratorReformatNode()
    execute = GeneratorExecuteNode()
    prove = GeneratorProveNode()
    terminate = GeneratorTerminateNode()
    exit_node = GeneratorExitNode()
    failed_node = TerminalNode("failed")

    propose - "failed" >> failed_node
    enter >> propose
    propose >> reformat
    reformat - "ok" >> execute
    reformat - "parse_error" >> propose
    reformat - "failed" >> failed_node
    execute - "ok" >> prove
    execute - "unsolved" >> propose
    execute - "failed" >> failed_node
    prove - "unsolved" >> propose
    prove - "solved" >> terminate
    prove - "failed" >> failed_node
    terminate - "unsolved" >> propose
    terminate - "solved" >> exit_node
    terminate - "failed" >> failed_node

    return Flow(start=enter)


def build_adversary_subflow(retries: int = 1, wait: float = 0.0) -> Flow:
    enter = AdversaryEnterNode()
    bench_propose = AdversaryBenchmarkProposeNode(max_retries=retries, wait=wait)
    bench_create = AdversaryBenchmarkCreateNode()
    reformat = AdversaryReformatNode()
    execute = AdversaryExecuteNode()
    prove = AdversaryProveNode()
    terminate = AdversaryTerminateNode()
    exit_node = AdversaryExitNode()
    failed_node = TerminalNode("failed")

    enter >> reformat
    reformat - "ok" >> bench_propose
    reformat - "replay" >> execute
    reformat - "parse_error" >> failed_node
    reformat - "failed" >> failed_node
    bench_propose - "ok" >> bench_create
    bench_propose - "retry" >> bench_propose
    bench_propose - "failed" >> failed_node
    bench_create - "ok" >> execute
    bench_create - "retry" >> bench_propose
    bench_create - "failed" >> failed_node
    execute - "ok" >> prove
    execute - "unlikely" >> bench_propose
    execute - "inconclusive" >> exit_node
    execute - "unsolved" >> exit_node
    execute - "failed" >> failed_node
    prove - "unlikely" >> bench_propose
    prove - "inconclusive" >> exit_node
    prove - "unsolved" >> exit_node
    prove - "solved" >> terminate
    prove - "failed" >> failed_node
    terminate - "unlikely" >> bench_propose
    terminate - "inconclusive" >> exit_node
    terminate - "unsolved" >> exit_node
    terminate - "likely" >> exit_node
    terminate - "failed" >> failed_node

    return Flow(start=enter)
