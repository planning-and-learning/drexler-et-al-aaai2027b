# Runtime

`runtime/` owns reusable infrastructure used by the flow. It must stay free of
node-specific orchestration and generator/adversary phase semantics.

## What belongs here

- Run configuration, CLI entry plumbing, run-result classification, and console
  output.
- Path and shared-state helpers.
- MCP invocation and backend agent harness code.
- Generic prompt reading/rendering and response parsing helpers.
- Workspace setup and reusable shell templates under `runtime/templates/`.

## What does not belong here

- PocketFlow node classes.
- Execute/prove/terminate validation policy.
- Generator/adversary routing decisions.
- LLM-facing prompt documents or flow prompt templates. Those belong in
  `flow/docs`, `flow/templates`, or phase-local flow modules.

Runtime helpers may be called by `flow/`, but if a function has to understand a
phase route, benchmark acceptance, validation verdict, or generator/adversary
semantics, move it into `flow/`.
