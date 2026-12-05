# MCP Tooling

- Use declarative MCP tool intent instead of asking agents to execute MCP tools directly.
  The LLM should return structured flow information, proposed tool inputs, or decisions as return values.
  State-machine node orchestration owns MCP/tool execution, validation, retries, and artifact persistence.

# Prompts

- Use Jinja only for data injection, not prompt logic.
  Good: insert `{{ current_classifier }}`, `{{ rejection }}`, `{{ batch_size }}`.
  Avoid: large `{% if %}` / `{% for %}` structures that effectively implement orchestration in the prompt.
  A small uniform artifact-rendering loop in a shared prompt skeleton is acceptable.

- Keep prompts readable as Markdown before rendering.
  A human should be able to open the `.md.j2` file and understand the agent role, inputs, constraints, and output contract.

- Prefer fenced blocks for injected structured data:

  ````md
  ## Previous Proposals

  ```json
  {{ previous_benchmark_proposals }}
  ```
  ````

- Keep output contracts in separate templates when reused.
  Example: `benchmark_refinement.md.j2` for task instructions, `output_contract_benchmark_refinement.md.j2` for the exact JSON schema.

- Do not hide important behavior in template conditionals.
  If a rejection exists, pass it as `"(none)"` or a structured field from Python rather than making the prompt branch heavily.

- Render JSON/YAML in Python first, then inject it.
  Jinja should not build JSON by hand. Python should provide a valid formatted string.

- Avoid prompt text in Python except small phase labels, template selection, or fallback errors.
  Python should assemble context and call `render_template(...)`; Markdown files should carry the instructions.

- Treat templates as part of the public agent contract.
  Version/review them like code, and add tests for required phrases or injected context keys when behavior depends on them.
