#! /bin/bash

# Download the two vendored archives that exceed GitHub's file size limit from
# their upstream locations. Not needed with the Zenodo archive, which already
# contains them. apptainer/build.sh verifies them against vendor/SHA256SUMS.

set -euo pipefail

cd "$(dirname "$0")/../vendor"

fetch() {
    local path=$1 url=$2
    if [ ! -f "$path" ]; then
        mkdir -p "$(dirname "$path")"
        curl --fail --location --output "$path.part" "$url"
        mv "$path.part" "$path"
    fi
}

fetch native/boost_1_84_0.tar.gz \
    https://archives.boost.io/release/1.84.0/source/boost_1_84_0.tar.gz
fetch data/planning-benchmarks-data-v0.0.3.tar.gz \
    https://github.com/planning-and-learning/planning-benchmarks/releases/download/data-v0.0.3/data.tar.gz

sha256sum --check --quiet SHA256SUMS
