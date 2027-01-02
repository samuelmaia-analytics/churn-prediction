from __future__ import annotations

import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_opens_without_errors(tmp_path, monkeypatch) -> None:
    shutil.copytree(ROOT / "data" / "raw", tmp_path / "data" / "raw")
    monkeypatch.chdir(tmp_path)

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()

    assert not app.exception
    assert app.dataframe
    assert len(app.tabs) == 3
