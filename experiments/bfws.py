#!/usr/bin/env python3

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import make_experiment


exp = make_experiment("bfws")
exp.run_steps()
