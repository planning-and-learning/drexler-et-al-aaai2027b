#!/usr/bin/env python3

import sys
from pathlib import Path
from typing import cast

from lab.experiment import ARGPARSER, Experiment


DIR = Path(__file__).resolve().parent
REPO = DIR.parent

sys.path.insert(0, str(REPO))

from experiments.common import BaseReport, get_attributes  # noqa: E402


DEFAULT_HELDOUT_DIR = REPO / "heldout-aaai2027submission"
EVALUATIONS = ("lama", "bfws", "siwm_ground", "siwm_lifted")
ALGORITHMS = ["lama-first", "dual-bfws", "siwm-ground", "siwm-lifted"]

ARGPARSER.add_argument(
    "--heldout-dir",
    type=Path,
    default=DEFAULT_HELDOUT_DIR,
    help="Root containing planner evaluation directories.",
)


def get_heldout_dir() -> Path:
    heldout_dir = cast(Path, ARGPARSER.parse_known_args()[0].heldout_dir).expanduser()
    if not heldout_dir.is_absolute():
        heldout_dir = REPO / heldout_dir
    return heldout_dir.resolve()


def main() -> None:
    heldout_dir = get_heldout_dir()
    exp = Experiment(heldout_dir / "combined")
    for index, evaluation in enumerate(EVALUATIONS):
        exp.add_fetcher(
            str(heldout_dir / f"{evaluation}-eval"),
            merge=index > 0,
        )

    report = BaseReport(attributes=get_attributes(), filter_algorithm=ALGORITHMS)
    exp.add_report(report, outfile="report.html")
    exp.run_steps()


if __name__ == "__main__":
    main()
