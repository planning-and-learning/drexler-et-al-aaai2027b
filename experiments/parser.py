from __future__ import annotations

import re

from lab.parser import Parser


def _last_int(pattern: str, content: str):
    matches = re.findall(pattern, content)
    return int(matches[-1]) if matches else None


def _first_float(pattern: str, content: str):
    match = re.search(pattern, content)
    return float(match.group(1)) if match else None


# Top-level steps of the Fast Downward translator inside BFWS; the remaining
# timed steps in its log are nested in "Computing fact groups".
TRANSLATOR_STEPS = (
    "Parsing",
    "Generating Datalog program",
    "Normalizing Datalog program",
    "Preparing model",
    "Computing model",
    "Completing instantiation",
    "Computing fact groups",
)


def _translator_wall_time(content: str) -> float:
    total = 0.0
    for step in TRANSLATOR_STEPS:
        match = re.search(
            rf"(?m)^{step}(?::|\.\.\.) \[[0-9.]+s CPU, ([0-9.]+)s wall-clock\]",
            content,
        )
        if match:
            total += float(match.group(1))
    return total


def add_coverage(content, props):
    props["coverage"] = int(
        bool(props.get("valid"))
        or bool(props.get("plan_too_long_for_val"))
        or "Solution found." in content
    )


def remove_unsolved_times(content, props):
    if not props.get("coverage"):
        props.pop("search_time", None)
        props.pop("total_time", None)


def add_invalid(content, props):
    bad_plan = "Bad plan" in content
    # VAL 4 exhausts its default parser stack near 10,000 plan steps and reports
    # the valid plan as "Bad plan"; use 9,000 steps to leave implementation slack.
    props["plan_too_long_for_val"] = int(props.get("length", 0) >= 9_000)
    props["invalid"] = int(
        "Plan invalid" in content
        or (bad_plan and not props["plan_too_long_for_val"])
    )


def add_out_of_memory(content, props):
    props["out_of_memory"] = int("std::bad_alloc" in content)


def add_out_of_time(content, props):
    props["out_of_time"] = int(
        bool(props.get("out_of_time"))
        or bool(
            re.search(
                r"(?:status:\s*OUT_OF_TIME|exceeded (?:CPU|wall-clock) time limit:)",
                content,
            )
        )
    )


def add_failure(content, props):
    props["failure"] = int("status: FAILURE" in content)


def add_planner_metrics(content, props):
    if "length" not in props:
        value = _last_int(r"Plan size: (\d+)", content)
        if value is not None:
            props["length"] = value

    event_expanded = _last_int(r"\[Search\] Number of expanded states: (\d+)", content)
    if event_expanded is not None:
        props["num_expanded"] = event_expanded
    elif "num_expanded" not in props:
        value = _last_int(r"(?:Expanded|Nodes expanded during search:) (\d+)", content)
        if value is not None:
            props["num_expanded"] = value

    event_generated = _last_int(
        r"\[Search\] Number of generated states: (\d+)", content
    )
    if event_generated is not None:
        props["num_generated"] = event_generated
    elif "num_generated" not in props:
        value = _last_int(
            r"(?:Generated|Nodes generated during search:) (\d+)", content
        )
        if value is not None:
            props["num_generated"] = value

    if "search_time" not in props:
        event_times = re.findall(r"\[Search\] Search time: ([0-9]+) ms", content)
        if event_times:
            props["search_time"] = int(event_times[-1]) / 1000.0
        else:
            value = _first_float(r"Search time: ([0-9.eE+-]+)s", content)
            if value is None:
                value = _first_float(
                    r"Fast-BFS search completed in ([0-9.eE+-]+) secs", content
                )
            if value is not None:
                props["search_time"] = value

    # total_time must include preprocessing for every planner. Preference order:
    # the wrapper's wall time; Fast Downward's driver time (translator + search);
    # for BFWS, the translator steps plus all search phases (dual-BFWS runs 1-BFWS
    # first and falls back to a second search, each printing its own "Total time").
    planner_wall_time = _first_float(
        r"(?m)^planner_wall_time:\s*([0-9.eE+-]+)$", content
    )
    fd_planner_time = _first_float(r"Planner time: ([0-9.eE+-]+)s", content)
    bfws_phase_times = [
        float(value)
        for value in re.findall(r"(?m)^Total time: ([0-9.eE+-]+)$", content)
    ]
    if planner_wall_time is not None:
        props["total_time"] = planner_wall_time
    elif fd_planner_time is not None:
        props["total_time"] = fd_planner_time
    elif bfws_phase_times:
        props["total_time"] = _translator_wall_time(content) + sum(bfws_phase_times)
    elif "total_time" not in props:
        value = _first_float(r"Total time: ([0-9.eE+-]+)s", content)
        if value is None:
            value = _first_float(r"Total time: ([0-9.eE+-]+)", content)
        if value is not None:
            props["total_time"] = value


class PlannerParser(Parser):
    def __init__(self):
        super().__init__()
        self.add_pattern(
            "cost",
            r"(?:plan_cost|Plan cost|Plan found with cost):\s*([0-9]+(?:\.[0-9]+)?)",
            type=float,
        )
        self.add_pattern("length", r"(?:plan_length|Plan length):\s*(\d+)", type=int)
        self.add_pattern(
            "search_time", r"search_time:\s*([0-9]+(?:\.[0-9]+)?)", type=float
        )
        self.add_pattern(
            "total_time", r"total_time:\s*([0-9]+(?:\.[0-9]+)?)", type=float
        )
        self.add_pattern("num_expanded", r"num_expanded:\s*(\d+)", type=int)
        self.add_pattern("num_generated", r"num_generated:\s*(\d+)", type=int)
        self.add_pattern(
            "maximum_effective_width", r"maximum_effective_width:\s*(\d+)", type=int
        )
        self.add_pattern(
            "average_effective_width",
            r"average_effective_width:\s*([0-9]+(?:\.[0-9]+)?)",
            type=float,
        )
        self.add_pattern(
            "num_solved_subsearches", r"num_solved_subsearches:\s*(\d+)", type=int
        )
        self.add_pattern("valid", r"(Plan valid|Successful plans:)", type=str)
        self.add_function(add_planner_metrics)
        self.add_function(add_invalid)
        self.add_function(add_coverage)
        self.add_function(remove_unsolved_times)
        self.add_function(add_out_of_memory, "run.err")
        self.add_function(add_out_of_time)
        self.add_function(add_out_of_time, "driver.log")
        self.add_function(add_failure)
