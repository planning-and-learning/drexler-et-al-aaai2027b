#!/usr/bin/env python3
"""Point pyyggdrasil's native dependency build at vendored source archives.

The pyyggdrasil sdist builds its native dependencies (Boost, oneTBB, nanobind,
...) through CMake ExternalProject, which fetches them from the web. This
rewrites every `GIT_REPOSITORY`/`URL` in `src/<dep>/CMakeLists.txt` of an
unpacked pyyggdrasil sdist to a local archive, so the build needs no network.

Usage:
    use-vendored-native-sources.py <pyyggdrasil-src> <archive-dir> <nanobind-dir>

`<nanobind-dir>` is an unpacked nanobind tree that already contains
`ext/robin_map` (a git submodule that release archives do not include).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# CMake subdirectory -> archive file name prefix.
ARCHIVE_PREFIX = {
    "argparse": "argparse-",
    "benchmark": "benchmark-",
    "boost": "boost_",
    "cista": "cista-",
    "fmt": "fmt-",
    "googletest": "googletest-",
    "gtl": "gtl-",
    "nauty": "nauty-",
    "oneTBB": "oneTBB-",
    "valla": "tree-compression-",
}

PINNED = re.compile(r"set\(YGGDRASIL_\w+_(?:GIT_TAG|VERSION)\s+(\S+)\s+CACHE")
REMOTE_SOURCE = re.compile(r"^(\s*)(?:GIT_REPOSITORY|URL)\s+\S+\s*$", re.MULTILINE)
GIT_TAG = re.compile(r"^\s*GIT_TAG\s+\S+\s*\n", re.MULTILINE)


def _pinned_version(text: str, cmake_file: Path) -> str:
    match = PINNED.search(text)
    if match is None:
        sys.exit(f"{cmake_file}: no pinned git tag or version found")
    return match.group(1)


def _archive(archive_dir: Path, name: str, version: str) -> Path:
    candidates = sorted(archive_dir.glob(f"{ARCHIVE_PREFIX[name]}*.tar.gz"))
    if len(candidates) != 1:
        sys.exit(f"expected exactly one vendored archive for {name}, found {candidates}")
    archive = candidates[0]
    # The archive must be the version the sdist pins ("v1.8.3" -> "1.8.3",
    # "1.84.0" -> "1_84_0" for Boost).
    wanted = {version, version.removeprefix("v"), version.replace(".", "_")}
    if not any(token in archive.name for token in wanted):
        sys.exit(f"{archive.name} does not match the version pyyggdrasil pins for {name}: {version}")
    return archive


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    source_dir, archive_dir, nanobind_dir = (Path(arg).resolve() for arg in sys.argv[1:])
    if not (nanobind_dir / "ext" / "robin_map" / "include").is_dir():
        sys.exit(f"{nanobind_dir} lacks ext/robin_map")

    for cmake_file in sorted((source_dir / "src").glob("*/CMakeLists.txt")):
        name = cmake_file.parent.name
        text = cmake_file.read_text()
        version = _pinned_version(text, cmake_file)
        if name == "nanobind":
            if version.removeprefix("v") not in (nanobind_dir / "pyproject.toml").read_text():
                sys.exit(f"{nanobind_dir} is not nanobind {version}")
            local = nanobind_dir
        elif name in ARCHIVE_PREFIX:
            local = _archive(archive_dir, name, version)
        else:
            sys.exit(f"no vendored source known for native dependency {name!r}")

        text, replaced = REMOTE_SOURCE.subn(lambda m: f"{m.group(1)}URL {local}", text)
        if replaced != 1:
            sys.exit(f"{cmake_file}: expected one remote source, rewrote {replaced}")
        text = GIT_TAG.sub("", text)
        if "GIT_REPOSITORY" in text or "://" in text:
            sys.exit(f"{cmake_file}: a remote source is left after rewriting")
        cmake_file.write_text(text)
        print(f"{name}: {local}")


if __name__ == "__main__":
    main()
