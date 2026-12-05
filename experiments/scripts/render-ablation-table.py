#!/usr/bin/env python3
"""Render the appendix ablation table from finalized run artifacts.

Each configuration is a runs directory with one run per domain, as extracted
from a runs-*.zip archive. Configurations appear in the table in the order
they are given. For the table in the extended version:

    experiments/scripts/render-ablation-table.py \\
        "Indexical=runs-aaai2027submission-witness-trace-successors-termination" \\
        "Sketch rules=runs-rebuttal-ablation-sketch-only" \\
        "Standard=runs-rebuttal-ablation-standard"

A domain whose run did not finish with a policy is rendered as a row of dashes
for that configuration. The final row sums each numeric column over the domains
with a policy and counts the policies that required complete Sieve.
"""

import argparse
import json
from pathlib import Path

DOMAINS = (
    ("barman", "Barman"), ("blocks_3", "Blocks-3"), ("blocks_4", "Blocks-4"),
    ("childsnack", "Childsnack"), ("delivery", "Delivery"),
    ("driverlog", "Driverlog"), ("ferry", "Ferry"), ("floortile", "Floortile"),
    ("goldminer", "Goldminer"), ("grid", "Grid"), ("gripper", "Gripper"),
    ("hiking_binary", "Hiking-Bin."), ("logistics", "Logistics"),
    ("miconic", "Miconic"), ("satellite", "Satellite"),
)

# One entry per column of a configuration: the header macro from the paper's
# commands.tex and the key in final_metrics (None: computed in cells()).
COLUMNS = (
    (r"\colG", None),
    (r"\colQ", "n_memory_states"),
    (r"\colF", "n_features"),
    (r"\colCmax", "feature_complexity_max"),
    (r"\colCsum", "feature_complexity_sum"),
    (r"\colMethod", None),
)
MISSING = "--"


def load_run(root: Path, domain: str) -> dict | None:
    """Return the metrics of the domain's run, or None if it produced no policy."""
    runs = [path for path in (root / domain).iterdir() if path.is_dir()]
    if len(runs) != 1:
        raise ValueError(f"{root / domain}: expected exactly one run, found {len(runs)}")
    path = runs[0] / "finalize/result.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if data.get("domain") != domain:
        raise ValueError(f"{path}: domain mismatch")
    if data.get("failure") is not None or data["metrics"].get("final_metrics") is None:
        return None
    return data["metrics"]


def integer(value: object) -> str:
    result = int(value)
    if result < 0:
        raise ValueError(f"negative count: {value}")
    return str(result)


def cells(metrics: dict | None) -> list[str]:
    if metrics is None:
        return [MISSING] * len(COLUMNS)
    final = metrics["final_metrics"]
    computed = {
        r"\colG": integer(metrics["generator_iters"]),
        r"\colMethod": (
            "Comp."
            if final["structural_termination_incomplete_status"] == "insufficient"
            else "Inc."
        ),
    }
    return [
        computed[header] if key is None else integer(final[key])
        for header, key in COLUMNS
    ]


def total(groups: list[list[str]]) -> list[str]:
    """Sum the numeric columns of one configuration and count the Comp. entries."""
    result = []
    for column in zip(*groups):
        values = [value for value in column if value != MISSING]
        if all(value.isdigit() for value in values):
            result.append(str(sum(map(int, values))))
        else:
            result.append(str(values.count("Comp.")))
    return result


def header(labels: list[str]) -> str:
    width = len(COLUMNS)
    column_spec = "@{\\hspace{6pt}}".join(
        ["*{%d}{r}c" % (width - 1)] * len(labels)
    )
    groups, rules, names = [], [], []
    for index, label in enumerate(labels):
        first = 2 + index * width
        last = first + width - 1
        trim = "l{2pt}" if index == len(labels) - 1 else "l{2pt}r{2pt}"
        groups.append(f"\\multicolumn{{{width}}}{{c}}{{{label}}}")
        rules.append(f"\\cmidrule({trim}){{{first}-{last}}}")
        names.append(
            " & ".join(f"\\multicolumn{{1}}{{c}}{{{name}}}" for name, _ in COLUMNS)
        )
    return "\n".join([
        r"\small",
        f"\\begin{{tabular}}{{@{{}}l{column_spec}@{{}}}}",
        r"    \toprule",
        "    & " + "\n    & ".join(groups) + r" \\",
        "    " + "".join(rules),
        "    \\colDomain\n    & " + "\n    & ".join(names) + r" \\",
        r"    \midrule",
    ])


def render(configs: list[tuple[str, Path]]) -> str:
    expected = {domain for domain, _ in DOMAINS}
    for _, root in configs:
        found = {path.name for path in root.iterdir() if path.is_dir()}
        if found != expected:
            raise ValueError(f"{root}: domain directories do not match the paper table")
    rows = [header([label for label, _ in configs])]
    table = [
        [cells(load_run(root, domain)) for _, root in configs] for domain, _ in DOMAINS
    ]
    for (_, label), groups in zip(DOMAINS, table):
        row = [cell for group in groups for cell in group]
        rows.append(f"    {label:<12} & {' & '.join(row)} \\\\")
    rows.append("    \\midrule")
    totals = [cell for index in range(len(configs)) for cell in total(
        [groups[index] for groups in table]
    )]
    rows.append(f"    {'Sum':<12} & {' & '.join(totals)} \\\\")
    return "\n".join(rows) + "\n    \\bottomrule\n\\end{tabular}\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "configs",
        nargs="+",
        metavar="LABEL=RUNS_DIR",
        help="column-group label and the runs directory of one configuration",
    )
    args = parser.parse_args()
    try:
        configs = []
        for item in args.configs:
            label, separator, path = item.partition("=")
            if not separator or not label or not path:
                raise ValueError(f"invalid configuration: {item!r}")
            configs.append((label, Path(path)))
        print(render(configs), end="")
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
