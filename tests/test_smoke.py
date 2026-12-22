from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_app_smoke() -> None:
    """Verify app.py boots headless without exceptions and shows the banners."""
    at = AppTest.from_file(str(ROOT / "app.py"))
    at.run(timeout=30)
    assert not at.exception
    info_messages = [el.value for el in at.info]
    assert any("Educational prototype, probabilistic results" in msg for msg in info_messages)
    warning_messages = [el.value for el in at.warning]
    assert any("CPU fallback: does not satisfy the CUDA requirement" in msg for msg in warning_messages)
