"""PocketFlow-based orchestration of the module-program learning loop.

This package is an explicit finite state machine: an adversarial loop
between two INDEPENDENT agents (a ``generator`` sub-flow that authors the policy
and an ``adversary`` sub-flow that attacks it), with ``initialize`` /
``finalize`` bookends (see ``docs/state_machine.tex``). All supporting
infrastructure lives in the sibling ``lmp.runtime`` package. Each
agent drives one persistent workspace session; every deterministic tool call and
all loop control live in Python so runs are auditable and re-runnable.

Reusable proof/execution semantics live behind runtime adapters. This package
owns only the orchestration policy: when to call tools, which budgets to pass,
how to bump resources, and which artifact paths to surface to agents.
"""
