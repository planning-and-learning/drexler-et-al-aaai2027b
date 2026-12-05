# Learning Module Programs

## Overview

Learn generalized Runir module programs: full `(:program ...)` artifacts with explicit memory states, registers, calls, concrete `do` rules, abstract `sketch` rules, and structural termination checks.

## Setup

This project is usually developed inside a shared `planning-and-learning` workspace with sibling checkouts:

```text
planning-and-learning/
  learning-module-programs/
  runir/
  tyr/
  loki/
  yggdrasil/
```

Install the package:

```console
python -m pip install -e .
```

Problem generators and their domains come from the pinned `pypddl-datasets` package. Run outputs are controlled by `--run_root` and `--run_id`.

## Apptainer Images

The learner and the SIWM planners used for testing are packaged as Apptainer
images that are built entirely from source archives; neither pip nor CMake
downloads anything during the build. Only the Debian base image and its apt
packages (compiler, CMake, Ninja, Python 3.13) come from the network.

| Image | Content |
| --- | --- |
| `learning-module-programs.sif` | the learning loop |
| `siwm-ground.sif` | ground SIWM module-program search |
| `siwm-lifted.sif` | lifted SIWM module-program search |
| `base.sif` | pyyggdrasil, pypddl, pytyr and pyrunir; the other images build on it |

```text
vendor/
  sdist/    Python sdists: pyyggdrasil, pypddl, pytyr, pyrunir, pyrunir-mcp,
            pytyr-mcp, pypddl-datasets, their Python dependencies and every
            build backend
  native/   source archives of pyyggdrasil's native dependencies (Boost,
            oneTBB, nanobind, fmt, ...)
  data/     the benchmark data release pinned by pypddl-datasets
  SHA256SUMS
```

Two archives exceed GitHub's 100 MB file limit and are not in the git
repository: `vendor/native/boost_1_84_0.tar.gz` and
`vendor/data/planning-benchmarks-data-v0.0.3.tar.gz`. The Zenodo archive
contains them. In a git checkout, `apptainer/fetch-large-archives.sh` downloads
them from their upstream locations.

The data archives (`runs-*.zip`, `heldout-*.zip` and
`experiments/data-*.zip`) are not tracked in git either. They are attached
to the GitHub release, packed in the `data-learn` and `data-test` archives, and
are part of the Zenodo record. In a git checkout,
`apptainer/fetch-data-archives.sh` downloads them from the release, verifies
their checksums and puts them in the repository root and in `experiments/`,
where the experiment scripts and `apptainer/make-zenodo-dir.sh` expect them.

Build all images in the repository root:

```console
apptainer/build.sh
```

The build script verifies every archive against `vendor/SHA256SUMS` and packs
`src/lmp` into `vendor/sdist/`, so the learner image contains the working
tree's version of the loop. Package versions are the ones pinned in `uv.lock`.
`lab` is not part of the images because only `experiments/` uses it. The native
libraries compile with four parallel jobs by default; set `LMP_BUILD_JOBS` to
change that (each job can need several GB of memory).

The learner image contains no LLM CLI. `apptainer/run.sh` binds the host's
`codex` and `claude` executables into the container and forwards its arguments
to `learn-module-programs`:

```console
apptainer/run.sh --domain_name barman --backend codex --model gpt-5.6-sol --reasoning-effort max
apptainer/run.sh --exec learning-module-programs-test-data --run-dir runs/barman/<run_id>
```

The SIWM images take a domain, a task, the plan file to write and a module
program:

```console
apptainer run siwm-ground.sif domain.pddl task.pddl plan.out module_program.txt --max-time 1800
```

The experiments in `experiments/` look for planner images in
`LMP_PLANNERS_DIR`; set it to the repository root to use the images built here.

`apptainer/make-zenodo-dir.sh` assembles the Zenodo upload in `zenodo/`: one
zip each for the code and data of learning and testing (the code with the
images), the paper's supplement with `--pdf`, a README, the licence and a
checksum file. The same files, without the supplement, are attached to the
GitHub release.

## Learning Objective

The objective is to learn a memory-extended module program that solves training tasks, proves on the feasible proof frontier, executes on the bounded execution frontier, and admits an efficient structural termination proof. Memory states should expose phase structure: transitions should be acyclic between phases or confined to small memory SCCs with local feature slices and simple ranking arguments.

## Runner

The learning loop is the module-program adversarial state machine described in `docs/state-machine.md` and `docs/state_machine.tex`: a generator authors module programs and an adversary searches for solvable tasks that break them.

```console
learn-module-programs --domain_name barman --backend codex --model gpt-5.6-sol --reasoning-effort max
```

`domain_name` must name a classical generator provided by `pypddl-datasets`. By default, runs write to `runs/<domain>/<run_id>/`; pass `--run_root` and `--run_id` to choose a location. To validate orchestration without spending tokens:

Generate held-out tasks separately after learning finishes, including a
`generator_cap` run by using its last syntactically valid module program:

```console
learning-module-programs-test-data --run-dir runs/barman/<run_id> --backend codex --model gpt-5.6-sol --reasoning-effort max
```

An incomplete or failed `finalize/test_data` is archived before a fresh attempt;
a complete held-out set is never overwritten.

Solution witnesses, witness traces, plan traces, successor tables, and structural
termination witnesses are disabled by default. Enable them independently with
`--solution-witness`, `--witness-trace`, `--plan-trace`, `--successors`, and
`--termination-witness`; the corresponding `--no-*` forms disable them again.
Disabled evidence remains absent from LLM calls even when result dictionaries
retain stable keys or stale paths.

```console
learn-module-programs --domain_name barman --backend codex --model gpt-5.6-sol --reasoning-effort max --agent-dry-run-dir /path/to/canned-agent
```

## Output And Code Design

Run output is node-local and append-only, as specified in `docs/output.md`. The run root contains `run.log`, singleton `initialize/`, terminal `finalize/` or `failure/`, and numbered `generator/cycle_N/` and `adversary/cycle_N/` directories. Successful runs write `finalize/summary.md` with Generator, Adversary, Aggregate, Ablation, and Winner metric tables; machine-readable timing and ablation provenance live under `finalize/result.json` → `metrics`. Live `generator/workspace/` and `adversary/workspace/` directories are scratch/editing state only.

Both generator and adversary workspaces contain `.current_cycle`, `.current_refinement`, `.current_node`, `domain.pddl`, `problems/`, `module_program.txt`, `check.sh`, `execute.sh`, `plan.sh`, `prove.sh`, and `terminate.sh`. The adversary additionally has `benchmark.sh`. Durable tool artifacts must live under the node-local `output_dir` that requested them; top-level `_mcp_invocations/` is invalid for legacy subprocess calls. Proposal and benchmark prompts include the target-language grounding inline.

## Candidate Syntax

Candidates are extended Runir module programs. The syntax and semantics live in [`docs/module-syntax-semantics.tex`](docs/module-syntax-semantics.tex), with feature expressions in [`docs/feature-syntax-semantics.tex`](docs/feature-syntax-semantics.tex). Prefer concrete `do` rules when a transition corresponds to a PDDL action and reserve `sketch` rules for genuinely abstract immediate transitions.

Initialize the empty baseline through `runir.ps.ext.create_empty_module_program`. Validate or format later candidates through `runir.ps.ext.reformat_module_program` with a node-local `output_dir` when called through the orchestrator.

## Generator Sampling

Inspect a domain generator before choosing problem sizes:

```json
{"domain_name": "barman"}
```

Each learning adversary proposal contains exactly `adversary_num_configs` complete, seedless generator configurations (five by default). For seeded generators, the orchestrator expands each configuration over the next `adversary_max_seed_attempts` deterministic seeds; seedless generators run once. Solvable tasks are staged as temporary probes, and only explicit execute/prove failures are promoted to the cumulative learning pool. `adversary_batch_size` is the distinct-counterexample-task cap per configuration. After `adversary_max_unverifiable_tasks` resource-limited tasks from one configuration, that configuration stops while the others continue; without a counterexample, the proposal is inconclusive. The standalone held-out command targets 100 tasks in batches of 10 by default.

## Worked Example

For Barman, use generated batches from the `pypddl-datasets` Barman generator. A typical module-program check sequence is:

1. `runir.ps.ext.reformat_module_program` to parse/canonicalize `module_program.txt`.
2. `runir.ps.find_solution` with `universal=false` once per task for cheap rollout validation.
3. `runir.ps.find_solution` with `universal=true` once per task for the state-bounded proof frontier, retaining up to `validation_num_rollouts` regular failure/success evidence slots plus one optional extra cycle.
4. `runir.ps.ext.prove_termination` for structural termination.

The runtime adapters write summaries, traces, counterexamples, and invocation records under their node-local `output_dir`; orchestration should use returned artifact paths instead of parsing logs.

## License

The code in this repository is released under the GNU General Public License,
version 3 (see `LICENSE`). The data archives are released under the Creative
Commons Attribution 4.0 International license (CC BY 4.0). Third-party sources
in `vendor/` and `planners/`, and the software inside the Apptainer images,
remain under their own licenses.
