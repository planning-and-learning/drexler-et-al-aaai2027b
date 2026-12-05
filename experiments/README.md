# Planner Experiments

The four Lab launchers evaluate held-out tasks from the submission archive:

```bash
python -m experiments.bfws
python -m experiments.lama
python -m experiments.siwm_ground
python -m experiments.siwm_lifted
```

Combine their fetched properties and create a shared report with:

```bash
python -m experiments.combine --all
```

This reads the four planner evaluation directories below
`heldout-aaai2027submission` and writes the combined properties and report to
`heldout-aaai2027submission/combined-eval`.

To re-parse finished runs with the current parser without running any planner,
for example the raw results in the `data-*` archives, run before combining:

```bash
python -m experiments.reparse heldout-aaai2027submission
```

The paper's runtimes include preprocessing: Fast Downward's planner time for
LAMA, the translator steps plus all search phases for dual-BFWS, and the full
`main()` for SIWM. Render the paper's held-out tables with:

```bash
python experiments/scripts/render-testing-table.py heldout-aaai2027submission
python experiments/scripts/render-testing-table.py --plan-quality heldout-aaai2027submission
```

Select another held-out directory with a repository-relative or absolute path:

```bash
python -m experiments.combine \
  --heldout-dir heldout-aaai2027submission-witness-trace-successors --all
```

The archive must contain exactly one completed run per domain:

```text
runs-aaai2027submission/
  <domain>/
    <run_id>/
      finalize/test_data/
        result.json
        domain.pddl
        winner_module_program.txt
        problems/*.pddl
```

The default archive is `runs-aaai2027submission`. All four launchers accept
`--runs-dir` to select another archive; relative paths are resolved from the
repository root:

```bash
python -m experiments.siwm_ground \
  --runs-dir runs-aaai2027submission-obfuscated build
```

`result.json` defines the task list and difficulty ranks. Local runs use only
the unique `difficulty_rank = 1` task from each domain as a smoke suite.
Tetralith runs use every archived task in difficulty order. Tetralith may run
up to 100 BFWS/LAMA tasks or 50 SIWM tasks concurrently. SIWM receives the
colocated `winner_module_program.txt`; BFWS and LAMA evaluate the same tasks without it.

- `LMP_PLANNERS_DIR`: Apptainer image root, defaulting to the sibling
  `planner-images` directory.
- `LMP_LAB_PROCESSES`: local Lab parallelism, defaulting to `4`.

The launchers use `dual-bfws.sif`, `lama-first.sif`, `siwm-ground.sif`, and
`siwm-lifted.sif`. Their runner scripts write `plan.out` and validate it with
`Validate` or `validate` from `PATH`. Local planner runs have a 10 second wall
limit; Tetralith runs have a 30 minute wall limit. Every run has an 8 GB memory
limit.
