"""Smoke test: the Streamlit dashboard boots and renders every tab without errors."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_dashboard_renders(small_artifacts, monkeypatch):
    import src.serve as serve

    monkeypatch.setattr(serve, "ARTIFACTS_DIR", small_artifacts[0])
    monkeypatch.setattr(serve.Pipeline.__init__, "__defaults__",
                        (small_artifacts[0],) + serve.Pipeline.__init__.__defaults__[1:])
    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    # Send one request through the console in-process.
    at.sidebar.segmented_control[0].set_value("In-process").run()
    at.button(key="send_spoofing").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("CYBER ATTACK" in m.value or "FAULT" in m.value or "NORMAL" in m.value for m in at.markdown)
