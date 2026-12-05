#! /bin/bash

# Build the planner images used for testing from the source archives in vendor/:
#
#   base.sif         planning libraries the planners build on
#   siwm-ground.sif  ground SIWM planner
#   siwm-lifted.sif  lifted SIWM planner
#   lama-first.sif   LAMA baseline (Fast Downward), from planners/lama
#   dual-bfws.sif    DUAL-BFWS baseline (LAPKT), from planners/bfws
#
# The two baselines are not built from vendor/: their definitions install
# packages from the Ubuntu archive (see planners/README.md).
#
# This is the planners' half of apptainer/build.sh; it is the build script of
# test/ in the code-test archive of the Zenodo upload (see apptainer/make-zenodo-dir.sh).
#
# LMP_BUILD_JOBS sets the parallel compile jobs for the native libraries
# (default 4; each job can need several GB of memory).

set -euo pipefail

cd "$(dirname "$0")/.."

missing=0
while read -r _ path; do
    if [ ! -f "vendor/$path" ]; then
        echo "missing vendor/$path" >&2
        missing=1
    fi
done < vendor/SHA256SUMS
if [ "$missing" -ne 0 ]; then
    echo "Copy the missing files from the Zenodo archive." >&2
    exit 1
fi

(cd vendor && sha256sum --check --quiet SHA256SUMS)

apptainer build --force --build-arg "JOBS=${LMP_BUILD_JOBS:-4}" base.sif apptainer/base.def
apptainer build --force siwm-ground.sif apptainer/siwm-ground.def
apptainer build --force siwm-lifted.sif apptainer/siwm-lifted.def
(cd planners/lama && apptainer build --force ../../lama-first.sif lama-first.def)
(cd planners/bfws && apptainer build --force ../../dual-bfws.sif dual-bfws.def)
