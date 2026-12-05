#!/usr/bin/env python3
"""Render the paper's held-out table from Lab's combined properties."""

import argparse
import json
import math
import statistics
from pathlib import Path

DOMAINS = (
    ("barman", "Barman"), ("blocks_3", "Blocks-3"), ("blocks_4", "Blocks-4"),
    ("childsnack", "Childsnack"), ("delivery", "Delivery"),
    ("driverlog", "Driverlog"), ("ferry", "Ferry"), ("floortile", "Floortile"),
    ("goldminer", "Goldminer"), ("grid", "Grid"), ("gripper", "Gripper"),
    ("hiking_binary", "Hiking-Bin."), ("logistics", "Logistics"),
    ("miconic", "Miconic"), ("satellite", "Satellite"),
)
ALGORITHMS = ("lama-first", "dual-bfws", "siwm-lifted")
HEADER = r"""\small
\begin{tabular}{@{}l*{6}{r}@{}}
\toprule
\multirow{2}{*}{\colDomain}
    & \multicolumn{2}{c}{\lama}
    & \multicolumn{2}{c}{\bfws}
    & \multicolumn{2}{c}{\ip} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
    & \colS & \colT & \colS & \colT & \colS & \colT \\
    \midrule"""
# Plan quality: IP plan cost divided by the cheaper of the LAMA (first plan) and BFWS plans,
# over the tasks solved by all three planners.
PLAN_QUALITY_HEADER = r"""\small
\begin{tabular}{@{}l*{9}{r}@{}}
\toprule
\multirow{2}{*}{\colDomain}
    & \multicolumn{2}{c}{\lama}
    & \multicolumn{2}{c}{\bfws}
    & \multicolumn{2}{c}{\ip}
    & \multicolumn{3}{c}{\ip cost ratio} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-10}
    & \colS & \colT & \colS & \colT & \colS & \colT & $n$ & Med. & Max \\
    \midrule"""


def geometric_mean(values: list[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise ValueError("runtime samples must be nonempty and positive")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def cost_ratio(by_task: dict, task: str) -> float:
    baseline = min(float(by_task[algorithm, task]["cost"]) for algorithm in ALGORITHMS[:2])
    return float(by_task[ALGORITHMS[2], task]["cost"]) / baseline


def render(properties_file: Path, plan_quality: bool = False) -> str:
    if properties_file.is_dir():
        properties_file = properties_file / "combined-eval/properties"
    data = json.loads(properties_file.read_text())
    runs = list(data.values())
    if not all(isinstance(run, dict) for run in runs):
        raise ValueError(f"{properties_file}: expected a JSON object of runs")
    if {run["domain"] for run in runs} != {domain for domain, _ in DOMAINS}:
        raise ValueError(f"{properties_file}: domains do not match the paper table")

    rows = [PLAN_QUALITY_HEADER if plan_quality else HEADER]
    all_ratios = []
    domain_times = {algorithm: [] for algorithm in ALGORITHMS}
    totals = {algorithm: 0 for algorithm in ALGORITHMS}
    task_count = None
    for domain, label in DOMAINS:
        selected = [run for run in runs if run["domain"] == domain and run["algorithm"] in ALGORITHMS]
        by_task = {(run["algorithm"], run["problem"]): run for run in selected}
        tasks = {run["problem"] for run in selected}
        if len(by_task) != len(tasks) * len(ALGORITHMS):
            raise ValueError(f"{domain}: incomplete or duplicate algorithm/task results")
        if task_count is None:
            task_count = len(tasks)
        elif len(tasks) != task_count:
            raise ValueError("domains have different task counts")
        common = [task for task in tasks if all(by_task[algorithm, task].get("coverage") == 1 for algorithm in ALGORITHMS)]
        coverages = [sum(by_task[algorithm, task].get("coverage") == 1 for task in tasks) for algorithm in ALGORITHMS]
        best = max(coverages)
        cells = []
        for algorithm, coverage in zip(ALGORITHMS, coverages):
            runtime = geometric_mean([float(by_task[algorithm, task]["total_time"]) for task in common])
            totals[algorithm] += coverage
            domain_times[algorithm].append(runtime)
            cells.extend((f"\\textbf{{{coverage}}}" if coverage == best else str(coverage), f"{runtime:.2f}"))
        if plan_quality:
            ratios = [cost_ratio(by_task, task) for task in common]
            all_ratios.extend(ratios)
            cells.extend((str(len(ratios)), f"{statistics.median(ratios):.2f}", f"{max(ratios):.2f}"))
        rows.append(f"    {label:<12}\\numtasks{{{len(tasks)}}} & {' & '.join(cells)} \\\\")

    total_best = max(totals.values())
    total_cells = []
    for algorithm in ALGORITHMS:
        coverage = totals[algorithm]
        total_cells.extend((f"\\textbf{{{coverage}}}" if coverage == total_best else str(coverage), f"{geometric_mean(domain_times[algorithm]):.2f}"))
    if plan_quality:
        total_cells.extend((str(len(all_ratios)), f"{statistics.median(all_ratios):.2f}", f"{max(all_ratios):.2f}"))
    rows.extend(("\\midrule", f"    {'Total':<12}\\numtasks{{{len(DOMAINS) * task_count}}} & {' & '.join(total_cells)} \\\\", "\\bottomrule", "\\end{tabular}"))
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "properties",
        type=Path,
        help="held-out directory or combined-eval/properties file",
    )
    parser.add_argument(
        "--plan-quality",
        action="store_true",
        help="append the IP plan-cost ratio to the better of LAMA and BFWS (appendix table)",
    )
    args = parser.parse_args()
    try:
        print(render(args.properties, args.plan_quality), end="")
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
