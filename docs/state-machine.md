# State Machine

This document is the natural-language control-flow contract for one run. See `docs/output.md` for the matching artifact layout.

## Learning Objective

Learn a memory-extended module program that solves a parameterized planning domain. The adversary grows an adversarial curriculum of solvable tasks until it can no longer find a useful counterexample or a run cap forces finalization.

## Learned Artifact

The learned artifact is a full Runir `(:program ...)` module program with modules, memory states, registers, features, and `sketch`/`load`/`do`/`call` rules. Generator proposal prompts receive the file-grounded diagnosis inline and translate it directly into the next candidate module program.

## Agent Contract

Agents are text-return components. They do not call runtime tools, run workspace scripts, edit files, or create tasks directly.

- Generator proposal phases return one complete module-program block.
- Adversary benchmark proposal phases return one JSON object with `verdict`, `intent`, optional `notes`, and a `configs` array containing exactly `adversary_num_configs` complete, seedless configurations (five by default).
- Adversary benchmark creation phases run deterministic sampling and solvability tools; no agent authors files there.

The state machine writes returned artifacts, calls runtime adapters, stores summaries and full counterexample files, and routes based on node return values.

## Top-Level Flow

```text
policy = initialize_empty_policy()

while true:
    adversary_result = adversary_subflow(policy)
    if adversary_result == generalize:
        finalize(policy)
        stop
    policy = generator_subflow(policy, accumulated_counterexamples)
```

Current implementation wiring:

```text
Initialize -> Adversary
Adversary --counterexample--> Generator
Adversary --generalize-----> Finalize
Adversary --inconclusive---> Finalize
Generator --policy--------> Adversary
Finalize --done-----------> stop
```

## Adversary Subflow

The adversary tries to break the current module program by proposing complete configuration hypotheses. Python validates the JSON, assigns fresh deterministic task seeds when the generator supports them, solvability-checks every generated task, and stages the solvable subset as a temporary probe batch. Passing and resource-limited probes remain archived but do not enter learning; only tasks that explicitly fail execution or proof are promoted into immutable atomic attack batches and materialized as the generator's cumulative learning pool.

```text
AdversaryEnter -> Reformat -> BenchmarkPropose -> BenchmarkCreate -> Execute -> Prove -> Terminate
BenchmarkPropose --retry--> BenchmarkPropose
BenchmarkCreate --retry----> BenchmarkPropose
Execute/Prove/Terminate --unlikely--> BenchmarkPropose
Execute/Prove/Terminate --unsolved--> AdversaryExit(counterexample)
Execute/Prove/Terminate --likely----> AdversaryExit(generalize)
```

`BenchmarkPropose --retry` is used for invalid JSON or a missing config. A generation or solvability integration failure is a tool error. An accepted configuration that yields no solvable task is an unresolved probe, not a rejected proposal or a successful adversary round.

## Generator Subflow

The generator hardens the module program against accumulated adversary counterexamples.

```text
GeneratorEnter -> Propose -> Reformat -> Execute -> Prove -> Terminate
Reformat --parse_error--> Propose
Execute/Prove/Terminate --unsolved--> Propose
Terminate --solved------------------> GeneratorExit(policy)
```

## Proposal Limits

`generator_max_iters` counts logical `Propose` calls and
`adversary_max_iters` counts logical `BenchmarkPropose` calls across the
complete learning run. The first proposal is iteration 1, counters never reset
on subflow re-entry, and malformed or rejected proposals consume an iteration.
Backend retries remain one logical iteration. A limit of N starts no proposal
N+1.

## Phase Responsibilities

`Initialize` creates the empty baseline module program and starts the adversary.
`AdversaryEnter` snapshots the current policy into the adversary workspace.
`BenchmarkPropose` asks the adversary agent for exactly `adversary_num_configs` complete seedless hypotheses using the current module program, domain, task pool, generator signature, generator source, rejection history, the snapshotted prior adversary outcome, and frontier context inline.
`BenchmarkCreate` expands each seeded generator over a fresh window of `adversary_max_seed_attempts` seeds (or invokes a seedless generator once), preserves every raw generated result, and stages each distinct solvable PDDL task once without adding it to the learning pool.
`Adversary Execute/Prove/Terminate` validates the current policy on the temporary probe batch. Execution collects up to `adversary_batch_size` distinct failures per configuration and skips proof if any failure exists; otherwise proof uses the same per-configuration cap. Each configuration also has its own `adversary_max_unverifiable_tasks` cap.
`AdversaryExit` either hands counterexamples to the generator or routes to finalization.
`GeneratorEnter` copies the current policy and accumulated counterexamples into the generator workspace.
`Propose` receives the current module program, domain, tasks, counterexample artifacts, parser diagnostics, and redesign notes inline, then writes the returned candidate module program.
`Generator Execute/Prove/Terminate` checks the candidate on accumulated training tasks.
`GeneratorExit` commits the solved candidate for the next adversary cycle.
`Finalize` writes the final result and winner module program.

## Validation Semantics

Validation runs parser/format checks, cheap execution rollouts, state-bounded proof, and structural termination. Execution failures, proof counterexamples, proven termination failures, and termination timeouts are genuine repair signals. Termination tool errors stop validation as integration failures. Resource limits are tracked separately from counterexamples.

Execute and prove each invoke their tool once per input task. Defaults are
1,000,000 states and a 60-second search/subprocess wall per task, with one
execute rollout by default; a stage with N tasks can therefore take roughly N × 60 seconds.
Structural termination is invoked once per validation with a 300-second subprocess
wall by default.

## Generalization Test

Adversary success routes to finalization only after a conclusive passing probe and either a `LIKELY` verdict or the `adversary_max_rounds` conclusive-probe cap. Resource-limited or empty probes do not advance that counter. Validation stops a proposal after `adversary_max_unverifiable_tasks` resource-limited tasks instead of spending the per-task budget on every remaining seed; without a counterexample, the stopped proposal is inconclusive. Reaching `adversary_max_unverifiable_rounds` finalizes with an explicit clean `inconclusive` outcome rather than claiming that the policy held. `adversary_max_iters` remains the whole-run proposal-attempt guard.

## Counterexamples

When validation finds task counterexamples, only explicitly named failing staged tasks are promoted; passing and inconclusive tasks remain durable probe artifacts and are never silently removed or added to learning. Duplicate task content is stored once. Structural non-termination and termination timeout remain task-independent repair signals and promote no task. Per-task prompt evidence retains up to `validation_num_rollouts` regular failure/success slots, prioritizing failed rollout/proof witnesses before successful witness traces when those evidence classes are enabled, plus one optional extra cycle. Disabled rich evidence is filtered at the final prompt boundary.

## Routing Invariants

- Adversary counterexamples flow to the generator.
- Generator committed policies flow back to the adversary.
- Generator failures loop to `Propose`.
- Invalid adversary proposals loop to `BenchmarkPropose` without incrementing the successful adversary round count.
- Probe batches are temporary; only immutable, atomic failure batches accumulate in the generator learning pool.
- Adversary `unlikely` results loop to `BenchmarkPropose`.
- Adversary `likely` results route to `Finalize`.
- Durable artifacts are node-owned; `workspace/` is scratch state only.

Held-out generation is not part of this state machine. After a clean run or a
terminal `generator_cap` run,
`learning-module-programs-test-data --run-dir <run>` invokes a fresh adversary
that sees compact seedless training scales and held-out outcomes. It proposes up
to `test_data_batch_size` moderately scaling configurations per iteration (10 by
default, reduced for the final remainder) and targets
`test_data_target_tasks=100` within `test_data_max_iters=20`. Python rejects a
training-equivalent non-seed configuration and duplicate full configurations or
normalized PDDL. Cap exhaustion records an incomplete held-out result; no
learned representation or validation tool runs on these tasks.
