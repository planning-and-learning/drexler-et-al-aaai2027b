"""Live, line-buffered run log written to ``<output_dir>/run.log``.

Each run is a single process, so a module-level logfile path is sufficient and
avoids threading a logger through every call site. Lines are timestamped and
flushed immediately so the file can be ``tail -f``'d while a run is in progress.
"""

from __future__ import annotations

import time
from pathlib import Path

_LOGFILE: Path | None = None
_T0: float = time.monotonic()


def set_console_logfile(path: Path) -> None:
    global _LOGFILE, _T0
    _LOGFILE = Path(path)
    _T0 = time.monotonic()
    try:
        _LOGFILE.parent.mkdir(parents=True, exist_ok=True)
        with _LOGFILE.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        pass
    except OSError:
        pass


def console(msg: str) -> None:
    if _LOGFILE is None:
        return
    elapsed = time.monotonic() - _T0
    line = f"[{time.strftime('%H:%M:%S')} +{elapsed:6.1f}s] {msg}\n"
    try:
        with _LOGFILE.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
    except OSError:
        pass
