#!/usr/bin/env bash

set -euo pipefail

find_validator() {
  if command -v Validate >/dev/null 2>&1; then
    echo "Validate"
  elif command -v validate >/dev/null 2>&1; then
    echo "validate"
  else
    echo "Error: neither Validate nor validate is on PATH." >&2
    return 1
  fi
}

validate_plan() {
  local domain_file=$1
  local problem_file=$2
  local plan_file=$3

  if [ ! -s "$plan_file" ]; then
    echo "No plan file found."
    return 99
  fi

  local validator
  validator=$(find_validator)
  echo
  echo "Run VAL"
  "$validator" -v "$domain_file" "$problem_file" "$plan_file"
}

planner_image=$1
domain_file=$2
problem_file=$3
plan_file=$4
module_program_file=$5

rm -f "$plan_file"
export LANG=C

start_ns=$(date +%s%N)
planner_status=0
apptainer run "$planner_image" "$domain_file" "$problem_file" "$plan_file" "$module_program_file" --max-time 1800 --verbosity 1 || planner_status=$?
elapsed_ns=$(($(date +%s%N) - start_ns))
printf 'planner_wall_time: %d.%09d\n' \
  "$((elapsed_ns / 1000000000))" "$((elapsed_ns % 1000000000))"
if ((planner_status != 0)); then
  exit "$planner_status"
fi
validate_plan "$domain_file" "$problem_file" "$plan_file"
