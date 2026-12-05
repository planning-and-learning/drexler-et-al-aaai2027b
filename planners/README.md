# Baseline planners

Sources and Apptainer definitions of the two classical planners that the
held-out experiments in `experiments/` compare against:

| Directory | Image | Planner |
| --- | --- | --- |
| `lama/` | `lama-first.sif` | Fast Downward 22.12+ with the `lama-first` alias |
| `bfws/` | `dual-bfws.sif` | DUAL-BFWS from LAPKT with the Fast Downward translator |

The directory is a copy of `lama/`, `bfws/` and `report-resources.py` from
https://github.com/planning-and-learning/planner-images at commit d00fadf.
`report-resources.py` wraps each planner and prints its peak memory.

Unlike the other images, these two are not built from vendored archives only:
their definitions install compilers and libraries from the Ubuntu package
archive. Build each image from its directory, writing it next to the SIWM
images:

```console
(cd planners/lama && apptainer build ../../lama-first.sif lama-first.def)
(cd planners/bfws && apptainer build ../../dual-bfws.sif dual-bfws.def)
```

Fast Downward and LAPKT are distributed under their own licenses; see
`lama/fast-downward/LICENSE.md` and `bfws/LAPKT-public/LICENSE.txt`.
