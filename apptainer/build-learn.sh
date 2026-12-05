#! /bin/bash

# Build the learner image from the source archives in vendor/:
#
#   base.sif                      planning libraries the learner builds on
#   learning-module-programs.sif  the learning loop
#
# This is the learner's half of apptainer/build.sh; it is the build script of
# learn/ in the code-learn archive of the Zenodo upload (see apptainer/make-zenodo-dir.sh).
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
    echo "Run apptainer/fetch-large-archives.sh or copy the files from the Zenodo archive." >&2
    exit 1
fi

(cd vendor && sha256sum --check --quiet SHA256SUMS)

# Pack the loop's own source so the image matches the working tree.
python3 apptainer/pack-source.py

apptainer build --force --build-arg "JOBS=${LMP_BUILD_JOBS:-4}" base.sif apptainer/base.def
apptainer build --force learning-module-programs.sif apptainer/learner.def
