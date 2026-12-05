#!/usr/bin/env python3
"""Render the paper's learning table from finalized run artifacts."""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

DOMAINS = (
    ("barman", "Barman"), ("blocks_3", "Blocks-3"), ("blocks_4", "Blocks-4"),
    ("childsnack", "Childsnack"), ("delivery", "Delivery"),
    ("driverlog", "Driverlog"), ("ferry", "Ferry"), ("floortile", "Floortile"),
    ("goldminer", "Goldminer"), ("grid", "Grid"), ("gripper", "Gripper"),
    ("hiking_binary", "Hiking-Bin."), ("logistics", "Logistics"),
    ("miconic", "Miconic"), ("satellite", "Satellite"),
)

HEADER = r"""\small
\begin{tabular}{@{}l*{2}{W{r}{.7em}}*{2}{W{r}{2.1em}}@{\hspace{4pt}}*{5}{W{r}{1.2em}}*{2}{W{r}{2.1em}}*{3}{W{r}{1.2em}}*{4}{W{r}{1.2em}}@{\hspace{4pt}}*{2}{r}@{\hspace{4pt}}*{2}{W{c}{3.3em}}@{}}
    \toprule
    & \multicolumn{4}{c}{Learning}
    & \multicolumn{14}{c}{Indexical Policy (IP)}
    & \multicolumn{2}{c}{Termination}
    & \multicolumn{2}{c}{Validation} \\
    \cmidrule(l{2pt}r{2pt}){2-5}\cmidrule(l{2pt}r{2pt}){6-19}\cmidrule(l{2pt}r{2pt}){20-21}\cmidrule(l{2pt}){22-23}
    \colDomain
    & \multicolumn{1}{c}{\colG} & \multicolumn{1}{c}{\colA} & \multicolumn{1}{c}{\colTag} & \multicolumn{1}{c}{\colTnon}
    & \multicolumn{1}{c}{\colF} & \multicolumn{1}{c}{\colFC} & \multicolumn{1}{c}{\colFR} & \multicolumn{1}{c}{\colFB} & \multicolumn{1}{c}{\colFN}
    & \multicolumn{1}{c}{\colCmax} & \multicolumn{1}{c}{\colCsum}
    & \multicolumn{1}{c}{\colQ} & \multicolumn{1}{c}{\colZC} & \multicolumn{1}{c}{\colZR} & \multicolumn{1}{c}{\colR} & \multicolumn{1}{c}{\colRD} & \multicolumn{1}{c}{\colRP} & \multicolumn{1}{c}{\colRL}
    & \multicolumn{1}{c}{\colMethod} & \multicolumn{1}{c}{\colTST}
    & \colPv & \colEx \\
    \midrule"""
FOOTER = "    \\bottomrule\n\\end{tabular}\n"


def load_run(root: Path, domain: str, override: Path | None = None) -> dict:
    if override is None:
        runs = [path for path in (root / domain).iterdir() if path.is_dir()]
        if len(runs) != 1:
            raise ValueError(f"{root / domain}: expected exactly one run, found {len(runs)}")
        override = runs[0]
    path = override / "finalize/result.json"
    data = json.loads(path.read_text())
    if data.get("domain") != domain:
        raise ValueError(f"{path}: domain mismatch")
    return data["metrics"]


def integer(value: object) -> str:
    result = int(value)
    if result < 0:
        raise ValueError(f"negative count: {value}")
    return str(result)


def seconds(value: object) -> str:
    return str(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def outcome(frontier: dict, key: str) -> str:
    success, resource, total = map(int, (frontier[key], frontier["resource"], frontier["denominator"]))
    if success != total:
        raise ValueError(f"invalid frontier: {frontier}")
    return f"${success}^{{+{resource}}}$" if resource else f"${success}$"


def render(root: Path, overrides: dict[str, Path] | None = None) -> str:
    overrides = overrides or {}
    if {p.name for p in root.iterdir() if p.is_dir()} != {d for d, _ in DOMAINS}:
        raise ValueError(f"{root}: domain directories do not match the paper table")
    rows = [HEADER]
    for domain, label in DOMAINS:
        metrics = load_run(root, domain, overrides.get(domain))
        final, timing = metrics["final_metrics"], metrics["timings"]["aggregate"]
        cells = [
            integer(metrics["generator_iters"]), integer(metrics["gan_round"]),
            seconds(timing["agentic_s"]), seconds(timing["non_agentic_s"]),
            *[integer(final[key]) for key in (
                "n_features", "n_concept_features", "n_role_features",
                "n_boolean_features", "n_numerical_features",
                "feature_complexity_max", "feature_complexity_sum",
                "n_memory_states", "n_concept_registers", "n_role_registers",
                "n_rules", "n_do_rule_bodies", "n_sketch_rule_bodies",
                "n_load_rule_bodies",
            )],
            "Comp." if final["structural_termination_incomplete_status"] == "insufficient" else "Inc.",
            f'{float(final["structural_termination_s"]):.2f}',
            outcome(metrics["proved_frontier"], "proved"),
            outcome(metrics["executed_frontier"], "validated"),
        ]
        rows.append(f"    {label:<12} & {' & '.join(cells)} \\\\")
    return "\n".join(rows) + "\n" + FOOTER


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="DOMAIN=RUN_DIR",
        help="override one domain's run directory",
    )
    args = parser.parse_args()
    try:
        overrides = {}
        for item in args.run:
            domain, separator, path = item.partition("=")
            if not separator or domain not in {name for name, _ in DOMAINS}:
                raise ValueError(f"invalid --run override: {item!r}")
            overrides[domain] = Path(path)
        print(render(args.runs_dir, overrides), end="")
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
