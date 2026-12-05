#!/usr/bin/env python3
"""Re-run Lab's parse and fetch steps on finished planner evaluations.

Usage: python -m experiments.reparse HELDOUT_DIR

Parses every run below HELDOUT_DIR/{lama,bfws,siwm_ground,siwm_lifted} again
with the current parser and rewrites the matching *-eval directories. No planner
is run. Afterwards, combine with
`python -m experiments.combine --heldout-dir HELDOUT_DIR --all`.
"""

import argparse
import sys
from pathlib import Path

from lab.experiment import Experiment
from lab.fetcher import Fetcher

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.combine import EVALUATIONS  # noqa: E402
from experiments.parser import PlannerParser  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("heldout_dir", type=Path)
    heldout_dir = parser.parse_args().heldout_dir.resolve()
    for evaluation in EVALUATIONS:
        exp_dir = heldout_dir / evaluation
        exp = Experiment(path=str(exp_dir))
        exp.add_parser(PlannerParser())
        exp.parse()
        Fetcher()(exp_dir, eval_dir=heldout_dir / f"{evaluation}-eval", merge=False)


if __name__ == "__main__":
    main()
