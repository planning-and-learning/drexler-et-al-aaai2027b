#! /bin/bash

# Download the data archives of the paper from the GitHub release and put them
# where the experiment scripts and apptainer/make-zenodo-dir.sh expect them:
# runs-*.zip and heldout-*.zip in the repository root, data-*.zip in
# experiments/. Not needed with the Zenodo record, which contains the same
# archives in data/learn and data/test.
#
# Usage: apptainer/fetch-data-archives.sh [TAG]    (default: v1.0.0)
#
# Uses the GitHub CLI if it is installed (required while the repository is
# private) and curl otherwise.

set -euo pipefail

repo=planning-and-learning/drexler-et-al-aaai2027b
name=drexler-et-al-aaai2027b
tag=${1:-v1.0.0}
assets=("$name-data-learn.zip" "$name-data-test.zip" SHA256SUMS)

cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if command -v gh > /dev/null; then
    patterns=()
    for asset in "${assets[@]}"; do patterns+=(--pattern "$asset"); done
    gh release download "$tag" --repo "$repo" --dir "$tmp" "${patterns[@]}"
else
    for asset in "${assets[@]}"; do
        curl --fail --location --output "$tmp/$asset" \
            "https://github.com/$repo/releases/download/$tag/$asset"
    done
fi

(cd "$tmp" && sha256sum --check --quiet --ignore-missing SHA256SUMS)

for half in learn test; do
    unzip -q "$tmp/$name-data-$half.zip" -d "$tmp"
done
mkdir -p experiments
mv "$tmp"/learn/runs-*.zip "$tmp"/test/heldout-*.zip .
mv "$tmp"/test/data-*.zip experiments/
