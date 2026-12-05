# Output Directory Structure

This document is the intended on-disk structure for one `learn-module-programs`
run. Output artifacts should be append-only and nested under the node or loop
iteration that produced them. If the implementation writes an artifact outside
this structure, treat that as a bug.

## Loop Model

There are two loop levels, and both enumerate directories.

1. The outer adversarial loop alternates between generator and adversary. Each visit
   to a side produces a numbered side-cycle directory.
2. Each side has internal loops. Generator and adversary refinements run their
   respective proposal, reformat, benchmark, and validation stages inside
   numbered refinement directories.

Singleton bookends do not enumerate:

```text
initialize/
finalize/
failure/
```

Repeated loop nodes do enumerate:

```text
generator/cycle_001/
generator/cycle_002/
adversary/cycle_001/
adversary/cycle_002/

generator/cycle_001/refinement_001/
generator/cycle_001/refinement_002/
adversary/cycle_001/refinement_001/
adversary/cycle_001/refinement_002/
```

Use zero-padded numbers so lexical order is chronological.

## Top Level

```text
runs/<domain>/<run_id>/
  run.log
  initialize/
  generator/
  adversary/
  finalize/               # present on completed runs
  failure/                # present on failed runs that did not complete finalize
```

The top level is a run container, not an artifact dump. Do not write
`result.json`, `agent_transcripts.jsonl`, `module_program_<i>.txt`, or
`module_program.txt` at the run root. Candidate and winner module programs belong
to the node/cycle that produced them.

`run.log` is the only intended top-level file. It is a live chronological index
for humans.

## No-Overwrite Invariant

No output artifact should be overwritten. Writers should either:

- allocate a new numbered directory, such as `trial_001`, `trial_002`, or
  `check_001`, `check_002`; or
- write a singleton file only once in a singleton node directory, such as
  `initialize/meta.json` or `finalize/result.json`.

Operational live workspace state is the only exception:

```text
generator/workspace/
  .current_cycle
  .current_refinement
  .current_node
  module_program.txt
  domain.pddl
  problems/
  *.sh

adversary/workspace/
  .current_cycle
  .current_refinement
  .current_node
  module_program.txt
  domain.pddl
  problems/
  *.sh
```

`workspace/` is scratch/state for agent ergonomics and script execution. It may
be refreshed or overwritten. It is excluded from the output-artifact invariant.
The corresponding output must be captured as a node-local snapshot before and
after a node uses it. A top-level convenience copy is not allowed; use manifests
and relative paths instead.

Workspace helper scripts may create transient operational files needed to run
inside the workspace, but durable artifacts must be routed to the active node
under the side tree. These are invalid as durable output locations:

```text
generator/workspace/refinement_001/
generator/workspace/checks/
generator/workspace/exec_checks/
generator/workspace/plan_checks/
generator/workspace/prove_checks/
generator/workspace/termination_checks/
adversary/workspace/refinement_001/
adversary/workspace/checks/
adversary/workspace/benchmark_runs/
adversary/workspace/exec_checks/
adversary/workspace/plan_checks/
adversary/workspace/prove_checks/
adversary/workspace/termination_checks/
```

## Singleton Nodes

### Initialize

```text
initialize/
  meta.json
  empty_module_program.input.txt
  empty_module_program.formatted.txt
  create_empty/
    _mcp_invocations/
      <timestamp-or-seq>-runir.ps.ext.create_empty_module_program/
        cmd.json
        args.json
        result.json
        stdout.txt
        stderr.txt
```

`initialize/` is singleton and should not contain `initialize_1/`. Numbered MCP
invocation directories inside initialize are invocation records, not numbered
initialize nodes.

### Finalize

```text
finalize/
  result.json
  summary.md
  winner_module_program.txt
  test_data/                  # written by learning-module-programs-test-data
    domain.pddl
    winner_module_program.txt
    problems/task_NNN.pddl
    proposals/round_NNN/
    training_index.json
    result.json
    summary.md
```

`finalize/` is singleton and should not contain `finalize_1/`. The completed
run's machine-readable result lives at `finalize/result.json`, not at the run
root. `result.json` is the only machine-readable aggregate for completed runs and
should point to `winner_module_program.txt` with a relative path. Do not also
write `finalize/meta.json` or `finalize/summary.json`.

`summary.md` is written only for successful runs. It contains exactly five
`Metric | Value` tables headed `Generator`, `Adversary`, `Aggregate`,
`Ablation`, and `Winner`. The Ablation table records whether solution witnesses,
witness traces, plan traces, successor tables, and termination witnesses were
enabled. The generator table reports the
winner artifact, iterations, agent calls, and wall time. The adversary table reports proof and execution frontiers
plus its iterations, calls, and wall time. Generator, adversary, and aggregate
each report accumulated structural-termination wall time. The winner table
reports total and category-specific feature counts, feature complexity, declared
rule counts, Do/Sketch/Load rule-body counts, memory states, registers, and the
retained termination proof's wall time, SCC count, incomplete-preprocessing
status, and the total, Boolean, and numerical feature counts of its largest SCC.
When incomplete preprocessing proves termination before SCC analysis, the
winner is treated as one SCC whose counts use all Boolean and numerical
features in the winner.

`result.json` stores the same timing data once under `metrics.timings` and the
five booleans under `metrics.ablation` as `solution_witness`, `witness_trace`,
`plan_trace`, `successors`, and `termination_witness`.
Generator and adversary totals are split into agentic wall time (inside external
agent calls, including failed or timed-out calls) and non-agentic wall time
(Python orchestration and external validation tools). Shared time covers
initialize/finalize and other non-side orchestration. The top-level `elapsed_s`
equals `metrics.timings.aggregate.total_s`. Search limits and subprocess
timeouts are configured budgets, not observed wall-time measurements.
The generator, adversary, and aggregate `structural_termination_s` fields are
the observed wall time around all learning-phase structural-termination calls,
including failed and timed-out calls; they are already part of non-agentic and
total wall time. Winner-only structural data is retained from its successful
proof, so finalization does not rerun or double-count termination.
The six winner structural-termination values are also stored under
`metrics.final_metrics` as `structural_termination_s`,
`structural_termination_num_sccs`, `structural_termination_max_scc_features`,
`structural_termination_max_scc_boolean_features`,
`structural_termination_max_scc_numerical_features`, and
`structural_termination_incomplete_status`.

The `x/y` proof and execution values count only non-resource checked tasks;
resource-limited tasks are excluded from `y` and reported separately. Therefore,
if no counterexample was found, each fraction is `x/x` even when some tasks were
excluded for resource limits.

`learning-module-programs-test-data --run-dir <run>` generates held-out tasks
after a clean run or a terminal `generator_cap` run. It prefers the sealed
winner and otherwise freezes the last syntactically valid module program that
reached execution. By default it targets 100 moderately scaling tasks in
batches of 10, with an independent 20-iteration cap. Seedless configuration identity excludes
training scales, while full configuration and normalized-PDDL fingerprints
exclude duplicate held-out tasks. An exhausted cap records `INCOMPLETE` plus
accepted/target counts without changing learning success. A later invocation
archives incomplete or failed output as `test_data.previous_NNN`; it refuses to
overwrite a complete held-out set.

The held-out phase does not run solvability, execute, prove, or termination
checks. Its batch size, iteration limit, agentic, non-agentic, and total wall
times live only in `test_data/result.json` and its Markdown summary; they are
excluded from all learning metrics and tables.

The five evidence classes are generated and exposed to the LLM only when their
respective ablation flag is enabled. Solution and termination `witness.psv`
files, `witness_trace.psv`, `plan_trace.psv`, and `successors.psv` may
therefore be absent independently. Internal result dictionaries retain their
stable shape for routing and statistics; prompt rendering ignores every disabled
field even if it contains a stale artifact path.

### Failure

Failed runs that do not reach finalize write a singleton failure directory:

```text
failure/
  result.json
  error.md
```

`failure/result.json` has the same top-level result shape as
`finalize/result.json`, but includes the failure record. `error.md` is the human
readable failure summary. Do not duplicate the same fields into an additional
`error.json`; put structured failure data in `failure/result.json`.

## Side Structure

Each side has numbered outer-cycle directories. Do not write node artifacts
directly under `generator/` or `adversary/`.

```text
generator/
  workspace/               # live operational files, not output artifacts
  cycle_001/
  cycle_002/

adversary/
  workspace/               # live operational files, not output artifacts
  cycle_001/
  cycle_002/
```

The live workspace contains files the agent or scripts need to run:

```text
workspace/
  .current_cycle
  .current_refinement
  .current_node
  domain.pddl
  problems/
  module_program.txt
  check.sh
  execute.sh
  plan.sh
  prove.sh
  terminate.sh
  benchmark.sh             # adversary only
  session.jsonl
```

These files are general to the side session, not specific to one refinement.
They may be refreshed, but they are not authoritative output. Node-local
snapshots are authoritative.

`agent_calls/` and backend scratch directories are not part of the output
structure. Backend scratch for agent invocation belongs outside the run output
tree. Node-local `*.prompt.md` and `*.response.txt` files are the authoritative
agent-call record.

## Generator Cycle

```text
generator/cycle_001/
  enter/
    meta.json
    module_program.txt
    problem_pool/
      domain.pddl
      problems/
      solvable/
      batches.json
  refinement_001/
  refinement_002/
  exit/
    meta.json
    committed_module_program.txt
```

A generator cycle enter snapshots only the current module program and current
problem pool. The first proposal may have no counterexample artifacts; later
generator visits learn from the updated task pool plus normal proposal and
validation artifacts.

A generator cycle exit owns the committed candidate for that outer-loop visit.
Use `committed_module_program.txt`; do not also write `exit/module_program.txt`.
There should be no corresponding top-level `module_program_<i>.txt` copy.

A generator refinement owns one internal self-improvement attempt:

```text
generator/cycle_001/refinement_001/
  propose/
    propose.prompt.md
    propose.response.txt
    module_program.start.txt
    module_program.end.txt
  reformat/
    repair_attempt_001/              # One outer syntax-repair attempt
      repair.prompt.md
      repair.response.txt
      module_program.input.txt       # Immutable copy of the failed candidate
      policy.scratch.txt             # Agent may edit only this scratch copy in place
      policy.diff                    # Diff from module_program.input.txt to policy.scratch.txt
      error.json                     # Parser/tool error that motivated this repair
      error.md                       # Human-readable parser/tool error
      _mcp_invocations/              # Initial parser call that produced error.*
        <timestamp-or-seq>-runir.ps.ext.reformat_module_program/
          cmd.json
          args.json
          result.json
          stdout.txt
          stderr.txt
      check/
        module_program.input.txt     # policy.scratch.txt checked by the parser
        module_program.repaired.txt  # Accepted formatted program; current_module_program_path points here
        _mcp_invocations/
          <timestamp-or-seq>-runir.ps.ext.reformat_module_program/
            cmd.json
            args.json
            result.json
            stdout.txt
            stderr.txt
  execute/
    trials/
      trial_001/
        meta.json
        module_program.txt
        execute/
          <problem-stem>/
            _mcp_invocations/
            .pyrunir-mcp-output
            manifest.json
            summary.psv
            failures.psv
            successes.psv
            dicts/                   # features rules actions atoms modules memory
            failures/
              <id>/                  # <id> encodes the category, e.g. open_state-001 / cycle-001
                witness.psv          # when solution witnesses are enabled
                witness_trace.psv    # when present
                successors.psv       # when present
                plan_trace.psv       # when present for an open state
            successes/
              <id>/
                witness_trace.psv
        outcome.json
  prove/
    trials/
      trial_001/
        meta.json
        module_program.txt
        prove/
          <problem-stem>/
            _mcp_invocations/
            .pyrunir-mcp-output
            manifest.json
            summary.psv
            failures.psv
            successes.psv
            dicts/                   # features rules actions atoms modules memory
            failures/
              <id>/                  # <id> encodes the category, e.g. open_state-001 / cycle-001
                witness.psv          # when solution witnesses are enabled
                witness_trace.psv    # when present
                successors.psv       # when present
                plan_trace.psv       # when present for an open state
            successes/
              <id>/
                witness_trace.psv
        outcome.json
  terminate/
    trials/
      trial_001/
        meta.json
        module_program.txt
        terminate/
          _mcp_invocations/
          .pyrunir-mcp-output
          summary.psv
          dicts/                   # ranking variables used by the termination analysis
          failures/
            <id>/                  # structural_termination-<NNN> when a module does not terminate
              meta.json
              witness.psv            # when termination witnesses are enabled
        outcome.json
```

`generator/cycle_N/refinement_N/propose/module_program.end.txt` is the proposed
candidate snapshot for that refinement.

`execute/trials/trial_N/module_program.txt`, `prove/trials/trial_N/module_program.txt`,
and `terminate/trials/trial_N/module_program.txt` are validation input snapshots,
not the canonical candidate. The canonical proposed candidate for the refinement
is `propose/module_program.end.txt`; the canonical committed candidate for the
outer-cycle visit is `exit/committed_module_program.txt`.

`trials/` is for orchestrator-invoked authoritative checks. Workspace
diagnostic checks are transient and should not be documented as canonical output.

## Adversary Cycle

```text
adversary/cycle_001/
  enter/
    meta.json
    module_program.txt
    problem_pool/
      domain.pddl
      problems/
      solvable/
      batches.json
  refinement_001/
  refinement_002/
  exit/
    meta.json
    verdict.json
```

An adversary cycle exit owns the adversarial verdict for that outer-loop visit.
It should not rewrite the candidate module program as a side-root artifact. If
it finds a counterexample, the exit node records that decision in `verdict.json`;
if it accepts the policy as likely general, it records that decision there too.

An adversary refinement owns one reformat/benchmark/validation attempt:

```text
adversary/cycle_001/refinement_001/
  reformat/
    repair_attempt_001/              # One outer syntax-repair attempt
      repair.prompt.md
      repair.response.txt
      module_program.input.txt       # Immutable copy of the failed candidate
      policy.scratch.txt             # Agent may edit only this scratch copy in place
      policy.diff                    # Diff from module_program.input.txt to policy.scratch.txt
      error.json                     # Parser/tool error that motivated this repair
      error.md                       # Human-readable parser/tool error
      _mcp_invocations/              # Initial parser call that produced error.*
        <timestamp-or-seq>-runir.ps.ext.reformat_module_program/
          cmd.json
          args.json
          result.json
          stdout.txt
          stderr.txt
      check/
        module_program.input.txt     # policy.scratch.txt checked by the parser
        module_program.repaired.txt  # Accepted formatted program; current_module_program_path points here
        _mcp_invocations/
          <timestamp-or-seq>-runir.ps.ext.reformat_module_program/
            cmd.json
            args.json
            result.json
            stdout.txt
            stderr.txt
  benchmark_propose/
    meta.json
    benchmark_propose.prompt.md
    benchmark_propose.response.txt
    benchmark_proposal.json
  benchmark_create/
    attempts/
      attempt_001/
        meta.json
        benchmark_proposal.json        # input config proposal for this attempt
        sample/                         # one batched generator call over all assigned seeds
          summary.json
          summary.md
        solvability/
          <problem-stem>/
            summary.json
            summary.md
        generated_batch/
          domain.pddl
          problems/
            *.pddl
          solvable/
            *.pddl
          batches.json
        outcome.json                   # staged/unresolved/tool-error outcome
    probe_batch/                       # durable temporary validation batch
      domain.pddl
      problems/
        *.pddl
      solvable/
        *.pddl
      batches.json
    meta.json
  execute/
    trials/
      trial_001/
        meta.json
        module_program.txt
        execute/
          <problem-stem>/
            _mcp_invocations/
            .pyrunir-mcp-output
            manifest.json
            summary.psv
            failures.psv
            successes.psv
            dicts/                   # features rules actions atoms modules memory
            failures/
              <id>/                  # <id> encodes the category, e.g. open_state-001 / cycle-001
                witness.psv          # when solution witnesses are enabled
                witness_trace.psv    # when present
                successors.psv       # when present
                plan_trace.psv       # when present for an open state
            successes/
              <id>/
                witness_trace.psv
        outcome.json
    promoted_batch/                    # execute/prove failures only
      problems/
        *.pddl
      solvable/
        *.pddl
  prove/
    trials/
      trial_001/
        meta.json
        module_program.txt
        prove/
          <problem-stem>/
            _mcp_invocations/
            .pyrunir-mcp-output
            manifest.json
            summary.psv
            failures.psv
            successes.psv
            dicts/                   # features rules actions atoms modules memory
            failures/
              <id>/                  # <id> encodes the category, e.g. open_state-001 / cycle-001
                witness.psv          # when solution witnesses are enabled
                witness_trace.psv    # when present
                successors.psv       # when present
                plan_trace.psv       # when present for an open state
            successes/
              <id>/
                witness_trace.psv
        outcome.json
  terminate/
    trials/
      trial_001/
        meta.json
        module_program.txt
        terminate/
          _mcp_invocations/
          .pyrunir-mcp-output
          summary.psv
          dicts/                   # ranking variables used by the termination analysis
          failures/
            <id>/                  # structural_termination-<NNN> when a module does not terminate
              meta.json
              witness.psv            # when termination witnesses are enabled
        outcome.json
```

`adversary/benchmark_runs/` is invalid. Benchmark runs belong to the active
adversary refinement node.

As on the generator side, `trials/` is for orchestrator-invoked authoritative
checks. Workspace diagnostic checks are transient and should not be documented as
canonical output.

## Problem Pool Artifacts

Problem pools are output artifacts whenever a side promotes or tests a batch.
They should be copied into the node that made the decision instead of relying on
mutable workspace paths. Raw sample artifacts preserve every generated task for
reproducibility; temporary adversary probe pools stage each distinct solvable PDDL
task once. Generator pools contain only promoted execute/prove failures; immutable
atomic promotion batches are their provenance.

```text
problem_pool/
  domain.pddl
  problems/
    *.pddl
  solvable/
    *.pddl
  batches.json
```

## Counterexample Pools

Adversary counterexamples are solvable tasks plus execution/proof artifacts showing
where the current module program fails. They are copied into the next generator
cycle's problem pool; if filenames collide with different content, writers must
allocate a non-conflicting suffix.

## MCP Invocation Artifacts

Every MCP call should have a durable invocation record under the node that made
the call:

```text
<node-output>/_mcp_invocations/<timestamp-or-seq>-<tool>/
  cmd.json
  args.json
  result.json
  stdout.txt
  stderr.txt
```

Pass a node-local `output_dir` to MCP tools so summaries, traces, and
counterexamples stay near the node that requested them. Top-level
`_mcp_invocations/` is invalid.

## Parser And Reformat Errors

Parser/reformat errors are node output. For example, if a proposal check fails:

```text
RuntimeError: Rule entry section :memories is not valid. at offset 246.
module_program.txt:12:33
            (:rule (:symbol r1) (:memories zzz))
                                ^
```

then, if syntax repair is enabled and a repair attempt is started, the reformat
node records only the repair-attempt layout for that parser failure. The outer
orchestrator owns the retry loop: each `repair_attempt_NNN/` contains exactly one
agent edit pass and exactly one parser check of that attempt's
`policy.scratch.txt`; the repair agent must not run its own checks or retry loop.

```text
generator/cycle_001/refinement_001/reformat/repair_attempt_001/
  repair.prompt.md
  repair.response.txt
  module_program.input.txt
  policy.scratch.txt
  policy.diff
  error.json
  error.md
  _mcp_invocations/
    <timestamp-or-seq>-runir.ps.ext.reformat_module_program/
      cmd.json
      args.json
      result.json
      stdout.txt
      stderr.txt
  check/
    module_program.input.txt
    module_program.repaired.txt
    _mcp_invocations/
      <timestamp-or-seq>-runir.ps.ext.reformat_module_program/
        cmd.json
        args.json
        result.json
        stdout.txt
        stderr.txt
```

`module_program.input.txt` is immutable repair input. `policy.scratch.txt` is the
only file the repair agent may edit. On successful parser check,
`repair_attempt_NNN/check/module_program.repaired.txt` is the accepted formatted
program and `current_module_program_path` points there directly. No duplicate
outer promoted copy is written. Failed repair attempts remain diagnostic artifacts
and must not mutate the proposal, workspace, or committed module program.

If syntax repair is disabled or no repair attempt is started, the parser error may
remain as a terminal node-local diagnostic. Repair-enabled runs should record the
parser failure in the corresponding `repair_attempt_NNN/` directory.

## Excluded Shapes

These shapes must not be produced:

- top-level `result.json`
- top-level `agent_transcripts.jsonl`
- top-level `module_program_<i>.txt` and `module_program.txt`
- side-root checks, trials, benchmark runs, generated batches, plan checks,
  prove checks, execute checks, or termination checks
- side-root or top-level `agent_calls/`
- backend scratch directories under `generator/workspace/`, `adversary/workspace/`,
  or either side root
- numbered singleton bookends such as `initialize/initialize_1/` or
  `finalize/finalize_1/`
- duplicated finalize machine-readable aggregates such as `finalize/meta.json` or
  `finalize/summary.json` when `finalize/result.json` already contains the data
- duplicate generator exit snapshots such as both `exit/module_program.txt` and
  `exit/committed_module_program.txt`
- top-level `_mcp_invocations/`
- overwritten output files that should instead live under a fresh numbered
  directory
