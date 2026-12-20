from streamlit.testing.v1 import AppTest


def test_app_smoke() -> None:
    """Verify app.py boots headless without exceptions and shows the banner."""
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    assert not at.exception
    info_messages = [el.value for el in at.info]
    assert any("Educational prototype, probabilistic results" in msg for msg in info_messages)
