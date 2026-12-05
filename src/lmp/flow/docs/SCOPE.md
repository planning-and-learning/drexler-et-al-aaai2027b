These hard rules apply to every agentic workspace prompt.

- Use only the current conversation and files or artifact roots explicitly named
  by the prompt. Do not inspect parent directories, sibling repositories,
  virtualenvs, run histories,
  benchmark corpora, held-out/test problems, or unrelated output directories.
- If a prompt names domain or problem paths, you must read them before proposing
  a candidate artifact; the predicates, actions, arities, objects, initial facts,
  and goal literals determine valid features and the candidate artifact. If a prompt names
  counterexample or artifact paths, read only those named files or named artifact
  roots to understand the reported failure pattern.
- Read-only/declarative contract: do not execute commands except the read-only
  file inspection commands allowed below; do not call tools, invoke MCP,
  run helper scripts, run validation/checking commands, or edit workspace files.
  You may use read-only file inspection commands such as `cat`/`sed` to read only
  the domain, problem, counterexample, and artifact files explicitly named by the
  prompt. Return the requested value: a complete candidate artifact or structured benchmark configs.
- The orchestrator writes files, runs every MCP tool, records invocation artifacts,
  validates syntax, runs the applicable checks,
  and controls routing.
- Declarative outputs only. Do not describe commands to run unless the phase
  explicitly asks for tool-call configuration; benchmark phases ask only for the
  JSON configuration values that the orchestrator should validate.
