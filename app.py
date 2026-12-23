"""DeepGuard Home Page: logo, title, one line, 4 glass tiles, and 3-pill status row."""

from __future__ import annotations

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.theme import hero, icon_svg, inject_theme
from deepguard.ui import render_status_strip


def main() -> None:
    st.set_page_config(
        page_title="DeepGuard",
        page_icon="🛡️",
        layout="wide",
    )
    init_db()
    inject_theme("home")

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "DeepGuard",
        "Encrypted vault, parallel search, manipulation check, forensic export.",
        icon_name="shield",
    )

    st.markdown(
        '<div class="dg-home-grid">'
        f'<div class="dg-tile">{icon_svg("lock", 24)}<div class="dg-tile-label">Vault</div></div>'
        f'<div class="dg-tile">{icon_svg("chain", 24)}<div class="dg-tile-label">Audit</div></div>'
        f'<div class="dg-tile">{icon_svg("search", 24)}<div class="dg-tile-label">Scan</div></div>'
        f'<div class="dg-tile">{icon_svg("file", 24)}<div class="dg-tile-label">Results</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    render_status_strip()


if __name__ == "__main__":
    main()
