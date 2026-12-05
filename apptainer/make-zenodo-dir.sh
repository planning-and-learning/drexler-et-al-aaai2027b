#! /bin/bash

# Assemble the Zenodo upload in zenodo/ (or the directory given as first
# argument). Zenodo stores a flat list of files, so each half is one zip:
#
#   <repo>-code-learn.zip   learn/: the learning loop: sources, vendored
#                           archives, definitions and the built
#                           learning-module-programs.sif
#   <repo>-code-test.zip    test/: the SIWM planners, the baseline planners
#                           LAMA and BFWS and the held-out experiments: sources,
#                           vendored archives, definitions and the built
#                           siwm-*.sif, lama-first.sif and dual-bfws.sif
#   <repo>-data-learn.zip   learn/: archived learning runs (submission and
#                           rebuttal ablations)
#   <repo>-data-test.zip    test/: held-out tasks and planner results
#   supplement.pdf          with --pdf
#   README.md, LICENSE      layout of the upload, licence of the code
#   SHA256SUMS              checksums of all files above
#
# The same files, without the PDF, are the assets of the GitHub release.
#
# Each half of code/ has its own apptainer/ and vendor/ and builds without the
# other (apptainer/build-learn.sh, apptainer/build-test.sh). No image is built
# here: the script copies the images that apptainer/build.sh produced.
#
# Files are taken from the working tree: tracked files, untracked files that
# git does not ignore, and the vendored archives that are too large for git.
# Commit first for a reproducible upload; --allow-dirty assembles a preview
# from an uncommitted tree. --pdf adds the supplementary material of the paper.
#
#   apptainer/make-zenodo-dir.sh [--allow-dirty] [--pdf supplement.pdf] [OUT]

set -euo pipefail

cd "$(dirname "$0")/.."

allow_dirty=0
pdf=
out=zenodo
while [ $# -gt 0 ]; do
    case "$1" in
        --allow-dirty) allow_dirty=1 ;;
        --pdf) pdf=$(readlink -f "$2"); shift ;;
        -*) echo "unknown option: $1" >&2; exit 1 ;;
        *) out=$1 ;;
    esac
    shift
done

learn_images=(learning-module-programs.sif)
test_images=(siwm-ground.sif siwm-lifted.sif)
# Built from planners/ (see planners/README.md), not by apptainer/build.sh.
baseline_images=(lama-first.sif dual-bfws.sif)

if [ -n "$(git status --porcelain)" ]; then
    if [ "$allow_dirty" -eq 0 ]; then
        echo "The working tree has uncommitted changes; commit or pass --allow-dirty." >&2
        exit 1
    fi
    echo "warning: assembling from a working tree with uncommitted changes" >&2
fi
for image in "${learn_images[@]}" "${test_images[@]}"; do
    if [ ! -f "$image" ]; then
        echo "missing $image; run apptainer/build.sh first." >&2
        exit 1
    fi
done
for image in "${baseline_images[@]}"; do
    if [ ! -f "$image" ]; then
        if [ "$allow_dirty" -eq 0 ]; then
            echo "missing $image; build it as described in planners/README.md." >&2
            exit 1
        fi
        echo "warning: missing $image; the preview is assembled without it" >&2
    fi
done
if [ -n "$pdf" ] && [ ! -f "$pdf" ]; then
    echo "missing $pdf" >&2
    exit 1
fi
(cd vendor && sha256sum --check --quiet SHA256SUMS)

name=drexler-et-al-aaai2027b
tree=$out/tree
rm -rf "$out"
mkdir -p "$tree"/code/learn "$tree"/code/test "$tree"/data/learn "$tree"/data/test

# put <path> <destination directory>...: copy a file, keeping its relative path.
put() {
    local path=$1 dest
    shift
    for dest in "$@"; do
        mkdir -p "$dest/$(dirname "$path")"
        cp --preserve=mode,timestamps "$path" "$dest/$path"
    done
}

learn=$tree/code/learn
test=$tree/code/test

{
    git ls-files --cached --others --exclude-standard
    # The vendored archives that git ignores because of their size.
    git ls-files --others --ignored --exclude-standard -- vendor
    # The data archives, which are release assets and not tracked in git.
    ls runs-*.zip heldout-*.zip experiments/data-*.zip 2>/dev/null
} | sort -u | while read -r path; do
    [ -f "$path" ] || continue  # deleted in the working tree
    case "$path" in
        # Data archives.
        runs-*.zip) cp --preserve=mode,timestamps "$path" "$tree/data/learn/" ;;
        heldout-*.zip) cp --preserve=mode,timestamps "$path" "$tree/data/test/" ;;
        experiments/data-*.zip)
            cp --preserve=mode,timestamps "$path" "$tree/data/test/" ;;

        # Not part of the upload: repository housekeeping, partial downloads,
        # the repacked learner source (apptainer/build-learn.sh recreates it)
        # and the scripts that only make sense in the undivided repository.
        .*|*.part|vendor/sdist/learning_module_programs-*.tar.gz) ;;
        apptainer/build.sh|apptainer/make-zenodo-*.sh) ;;

        # Shared by both halves.
        apptainer/base.def|apptainer/use-vendored-native-sources.py) put "$path" "$learn" "$test" ;;
        vendor/sdist/*|vendor/native/*) put "$path" "$learn" "$test" ;;
        LICENSE) put "$path" "$learn" "$test" ;;
        vendor/SHA256SUMS) ;;  # written per half below

        # Planners and held-out experiments.
        experiments/*|planners/*) put "$path" "$test" ;;
        apptainer/siwm-*.def|apptainer/*-siwm.py|apptainer/build-test.sh) put "$path" "$test" ;;

        # Everything else belongs to the learner.
        *) put "$path" "$learn" ;;
    esac
done

# Each half verifies exactly the archives it contains.
cp vendor/SHA256SUMS "$learn/vendor/SHA256SUMS"
grep -v ' data/' vendor/SHA256SUMS > "$test/vendor/SHA256SUMS"
(cd "$learn/vendor" && sha256sum --check --quiet SHA256SUMS)
(cd "$test/vendor" && sha256sum --check --quiet SHA256SUMS)

# The images go where the definitions and run scripts expect them: the root of
# their half.
cp --preserve=mode,timestamps "${learn_images[@]}" "$learn/"
cp --preserve=mode,timestamps "${test_images[@]}" "$test/"
for image in "${baseline_images[@]}"; do
    if [ -f "$image" ]; then
        cp --preserve=mode,timestamps "$image" "$test/"
    fi
done

# Pack each half; the data archives are zips already, so their halves are only
# stored. The archives are reproducible: every entry gets the commit time, the
# entries are sorted, and -X leaves out other file attributes.
find "$tree" -exec touch -h -d "@$(git log -1 --format=%ct)" {} +
# pack <directory> <zip options>...: pack directory/ into ../../$name-<kind>-<directory>.zip.
pack() {
    local dir=$1 kind
    kind=$(basename "$(pwd)")
    shift
    find "$dir" | LC_ALL=C sort | zip -q -X -y "$@" "../../$name-$kind-$dir.zip" -@
}
(cd "$tree/code" && pack learn && pack test)
(cd "$tree/data" && pack learn -0 && pack test -0)
rm -rf "$tree"

cp LICENSE "$out/"
if [ -n "$pdf" ]; then
    cp "$pdf" "$out/supplement.pdf"
fi

cat > "$out/README.md" <<'README'
# Code, Data, and Supplementary Material

Supplementary material for the AAAI 2027 paper "Learning Structurally
Terminating Indexical Policies with LLMs".

```text
supplement.pdf
          the supplementary material of the paper (proofs, algorithms,
          experimental details with the run configuration, the language
          specifications, the prompts, and the learned policies)
drexler-et-al-aaai2027b-code-learn.zip
          learn/: the learning loop, with its Apptainer image
          learning-module-programs.sif; see learn/README.md
drexler-et-al-aaai2027b-code-test.zip
          test/: the SIWM planners siwm-ground.sif and siwm-lifted.sif, the
          baseline planners lama-first.sif and dual-bfws.sif with their
          sources in test/planners, and the held-out experiments in
          test/experiments
drexler-et-al-aaai2027b-data-learn.zip
          learn/: learning runs of the paper (runs-aaai2027submission-*,
          runs-finalize-aaai2027submission-*) and of the language ablations
          (runs-rebuttal-ablation-*)
drexler-et-al-aaai2027b-data-test.zip
          test/: held-out tasks with the combined evaluation (heldout-*) and
          the raw results of each planner (data-*)
```

The two code archives are independent. Each contains the source archives of
everything its images are built from in `vendor/`, so the images can be
rebuilt without network access beyond the Debian base image. The two baseline
planners are the exception: their definitions in `test/planners` install
packages from the Ubuntu archive (see `test/planners/README.md`).

```console
unzip drexler-et-al-aaai2027b-code-learn.zip && (cd learn && apptainer/build-learn.sh)
unzip drexler-et-al-aaai2027b-code-test.zip && (cd test && apptainer/build-test.sh)
```

The code is released under the GNU General Public License, version 3
(`LICENSE`), and the data under CC BY 4.0. Third-party sources in
`vendor/` and `planners/`, and the software inside the images, remain under
their own licenses.

`SHA256SUMS` lists the checksums of all files.
README

(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z \
    | xargs -0 sha256sum > SHA256SUMS)

ls -lh "$out"
