from __future__ import annotations

import json

import pytest

from lmp.runtime.stability import _write_report


def test_write_report_rejects_existing_file(tmp_path):
    report = tmp_path / "reports" / "report.json"

    _write_report(report, {"runs": 1})

    with pytest.raises(FileExistsError):
        _write_report(report, {"runs": 2})

    assert json.loads(report.read_text(encoding="utf-8")) == {"runs": 1}
