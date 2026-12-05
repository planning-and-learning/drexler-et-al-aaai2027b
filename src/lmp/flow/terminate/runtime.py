"""Runtime behavior for termination nodes."""

from __future__ import annotations

from lmp.flow.execute.runtime import route_generator_terminal_verdict, route_adversary_terminal_verdict
from lmp.flow.validation import run_terminate_stage


def exec_generator_terminate(shared):
    return run_terminate_stage(shared, side="generator", phase_label="generator:terminate")


def exec_adversary_terminate(shared):
    return run_terminate_stage(shared, side="adversary", phase_label="adversary:terminate")


def post_generator_terminate(shared, verdict):
    return route_generator_terminal_verdict(shared, verdict)


def post_adversary_terminate(shared, verdict):
    return route_adversary_terminal_verdict(shared, verdict)
