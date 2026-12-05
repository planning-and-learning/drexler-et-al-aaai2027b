#! /bin/bash

# Run the learner image with the host's LLM CLI bound into it.
#
#   apptainer/run.sh <learn-module-programs arguments>
#   apptainer/run.sh --exec <command> [arguments]
#
# The image contains no LLM CLI. `codex` and `claude` are taken from the host's
# PATH and bound read-only; their credentials come with the home directory,
# which Apptainer binds by default.

set -euo pipefail

image="${LMP_IMAGE:-$(dirname "$0")/../learning-module-programs.sif}"
binds=()

if codex="$(command -v codex)"; then
    codex="$(readlink -f "$codex")"
    if [ "$(head -c 4 "$codex" | tail -c 3)" = "ELF" ]; then
        # A standalone binary.
        binds+=(--bind "$(dirname "$codex"):/opt/host/codex/bin:ro")
    else
        # The npm package: a Node launcher around a static binary that lives in
        # <package>/node_modules/@openai/codex-<platform>/vendor/<triple>/bin.
        package="$(dirname "$(dirname "$codex")")"
        native="$(find "$package" -path '*/vendor/*/bin/codex' -type f | head -n 1)"
        if [ -n "$native" ]; then
            binds+=(--bind "$(dirname "$(dirname "$native")"):/opt/host/codex:ro")
        else
            echo "warning: no native codex binary found below $package" >&2
        fi
    fi
fi

if claude="$(command -v claude)"; then
    binds+=(--bind "$(readlink -f "$claude"):/opt/host/claude/claude:ro")
fi

if [ "${1:-}" = "--exec" ]; then
    shift
    exec apptainer exec "${binds[@]}" "$image" "$@"
fi

exec apptainer run "${binds[@]}" "$image" "$@"
