#!/usr/bin/env python3
"""Pack the loop's own source into vendor/sdist as a pip-installable archive.

Uses only the standard library, so it needs neither a build backend nor the
network. The archive holds what the loop needs at run time: pyproject.toml,
README.md, src/lmp and the syntax references in docs/ that the prompts embed.
"""

from __future__ import annotations

import tarfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDIST_DIR = ROOT / "vendor" / "sdist"
SKIPPED_DIRS = {"__pycache__"}
SKIPPED_SUFFIXES = {".pyc", ".pyo"}


def _normalize(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    path = Path(info.name)
    if SKIPPED_DIRS.intersection(path.parts) or path.suffix in SKIPPED_SUFFIXES:
        return None
    # Reproducible archive: no owner, no timestamps.
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    return info


def main() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    stem = f"{project['name'].replace('-', '_')}-{project['version']}"
    SDIST_DIR.mkdir(parents=True, exist_ok=True)
    for stale in SDIST_DIR.glob(f"{project['name'].replace('-', '_')}-*.tar.gz"):
        stale.unlink()
    archive = SDIST_DIR / f"{stem}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        sources = ["pyproject.toml", "README.md", "src/lmp"]
        sources += sorted(str(path.relative_to(ROOT)) for path in (ROOT / "docs").glob("*.tex"))
        for name in sources:
            tar.add(ROOT / name, arcname=f"{stem}/{name}", filter=_normalize)
    print(archive.relative_to(ROOT))


if __name__ == "__main__":
    main()
