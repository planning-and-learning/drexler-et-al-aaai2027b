# Syntax Repair

Repair only the syntax of the candidate module program so it parses as a Runir
module program.

You are not redesigning the policy. Preserve the intended features, memory
states, modules, rules, comments, and semantics unless the parser error
proves a spelling or nesting is invalid. Do not add new algorithmic ideas. Do not
weaken or strengthen the policy for semantic reasons.

Edit the scratch file in place. It already contains the full candidate module program from the ongoing proposer session:

`{{ scratch_path }}`

The failed input file is immutable context only:

`{{ input_path }}`

Do not edit any other file. Do not run shell commands, helper scripts, MCP tools,
parser checks, or validation commands. Do not create your own retry loop. Make one
syntax-only edit pass to `policy.scratch.txt`, then stop; the orchestrator is the
only component that validates the scratch file and decides whether to start the
next repair attempt.

The parser error points at the first known syntax problem. Use the syntax and
feature semantics included in this prompt to fix that problem and any immediately
related syntax damage. Check parenthesis balance mentally before finishing;
if `open_parens_minus_close_parens` is positive, close the listed unmatched forms
in the correct nesting order instead of appending arbitrary parentheses.

After editing the scratch file once, respond with a brief summary.

## Candidate Path

`{{ candidate_path }}`

## Parser Error

```text
{{ parser_error }}
```

## Error Excerpt

```lisp
{{ error_excerpt }}
```

## Parenthesis Diagnostics

```text
{{ paren_diagnostics }}
```
