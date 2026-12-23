"""Decluttered offline theme, inline SVG artwork, and minimalist UI helpers.

Palette (strictly enforced):
- Deep Red   : #6D0808 (primary buttons, accents, error/inaccessible badge fill)
- Dark Maroon: #2D0000 (sidebar background, headings & 16px body text on cream, dark hero)
- Sage       : #757D6F (borders, dividers, SVG strokes ONLY — NEVER used for text)
- Cream      : #EEEAD7 (page background, text on #2D0000/#6D0808 dark panels; #E2DDC6 / #F6F3E6 cards)
"""

from __future__ import annotations

import html

import streamlit as st

PALETTE = {
    "deep_red": "#6D0808",
    "dark_maroon": "#2D0000",
    "sage": "#757D6F",
    "sage_tint": "#CFD6CA",
    "cream": "#EEEAD7",
    "card_tint": "#E2DDC6",
    "card_light": "#F6F3E6",
    "amber_cream": "#F2DFB3",
}


def shield_svg(size: int = 40, cream_stroke: bool = True) -> str:
    """Inline SVG DeepGuard shield emblem using the exact 4-color palette."""
    stroke = "#EEEAD7" if cream_stroke else "#2D0000"
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<path d="M32 5L10 14V30C10 44.8 19.4 56.9 32 60C44.6 56.9 54 44.8 54 30V14L32 5Z" '
        f'fill="#6D0808" stroke="{stroke}" stroke-width="2.6"/>'
        f'<path d="M32 11L15 18.2V30C15 41.9 22.3 51.8 32 54.6C41.7 51.8 49 41.9 49 30V18.2L32 11Z" '
        f'fill="#2D0000" fill-opacity="0.48" stroke="#757D6F" stroke-width="1.4"/>'
        f'<circle cx="32" cy="29" r="7.5" stroke="#EEEAD7" stroke-width="2.2"/>'
        f'<circle cx="32" cy="29" r="2.8" fill="#EEEAD7"/>'
        f'<path d="M23 41.5C25.6 38.8 28.6 37.5 32 37.5C35.4 37.5 38.4 38.8 41 41.5" '
        f'stroke="#EEEAD7" stroke-width="2.2" stroke-linecap="round"/>'
        f"</svg>"
    )


def pipeline_diagram_svg() -> str:
    """Compact inline SVG 4-stage pipeline diagram for collapsed 'How this works'."""
    return """
    <div class="dg-svg-wrap">
      <svg viewBox="0 0 820 110" width="100%" xmlns="http://www.w3.org/2000/svg" role="img"
           aria-label="Vault to Audit to Scan to Results pipeline">
        <defs>
          <marker id="dgArr" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill="#6D0808"/>
          </marker>
        </defs>
        <rect x="10" y="16" width="175" height="78" rx="12" fill="#2D0000" stroke="#6D0808" stroke-width="2"/>
        <text x="97" y="48" text-anchor="middle" fill="#EEEAD7" font-size="15" font-weight="700">1. Vault</text>
        <text x="97" y="72" text-anchor="middle" fill="#EEEAD7" font-size="12">Fernet + SHA-256 + pHash</text>
        <line x1="190" y1="55" x2="214" y2="55" stroke="#6D0808" stroke-width="2.4" marker-end="url(#dgArr)"/>

        <rect x="220" y="16" width="175" height="78" rx="12" fill="#F6F3E6" stroke="#757D6F" stroke-width="2"/>
        <text x="307" y="48" text-anchor="middle" fill="#2D0000" font-size="15" font-weight="700">2. Audit</text>
        <text x="307" y="72" text-anchor="middle" fill="#2D0000" font-size="12">Hash-linked ledger</text>
        <line x1="400" y1="55" x2="424" y2="55" stroke="#6D0808" stroke-width="2.4" marker-end="url(#dgArr)"/>

        <rect x="430" y="16" width="175" height="78" rx="12" fill="#F6F3E6" stroke="#757D6F" stroke-width="2"/>
        <text x="517" y="48" text-anchor="middle" fill="#2D0000" font-size="15" font-weight="700">3. Scan</text>
        <text x="517" y="72" text-anchor="middle" fill="#2D0000" font-size="12">MPI search + ViT score</text>
        <line x1="610" y1="55" x2="634" y2="55" stroke="#6D0808" stroke-width="2.4" marker-end="url(#dgArr)"/>

        <rect x="640" y="16" width="170" height="78" rx="12" fill="#2D0000" stroke="#6D0808" stroke-width="2"/>
        <text x="725" y="48" text-anchor="middle" fill="#EEEAD7" font-size="15" font-weight="700">4. Results</text>
        <text x="725" y="72" text-anchor="middle" fill="#EEEAD7" font-size="12">EXIF + Evidence ZIP</text>
      </svg>
    </div>
    """


_THEME_CSS = """
<style>
:root {
  --dg-red: #6D0808;
  --dg-maroon: #2D0000;
  --dg-sage: #757D6F;
  --dg-sage-fill: #CFD6CA;
  --dg-cream: #EEEAD7;
  --dg-card: #E2DDC6;
  --dg-card-light: #F6F3E6;
  --dg-amber: #F2DFB3;
  --dg-font: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, "Helvetica Neue", Arial, sans-serif;
  --dg-mono: "Cascadia Code", Consolas, "Liberation Mono", Menlo, monospace;
}

/* 16px body text, #2D0000 on cream #EEEAD7 — NEVER #757D6F for text */
html, body, [data-testid="stAppViewContainer"], .stApp {
  background-color: var(--dg-cream) !important;
  color: var(--dg-maroon) !important;
  font-family: var(--dg-font) !important;
  font-size: 16px !important;
}

/* Fully transparent Streamlit top header so it never overlays content */
header[data-testid="stHeader"] {
  background: transparent !important;
  background-color: transparent !important;
  backdrop-filter: none !important;
  box-shadow: none !important;
  border: none !important;
}

.block-container {
  padding-top: 1.5rem !important;
  padding-bottom: 2.4rem !important;
  max-width: 1120px !important;
}

/* Hide Streamlit footer & menu clutter */
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
}

/* Larger clear headings + strict #2D0000 text on cream */
h1 {
  font-size: 2.15rem !important;
  font-weight: 800 !important;
  color: var(--dg-maroon) !important;
  letter-spacing: -0.02em;
  margin-bottom: 0.15rem !important;
}
h2 {
  font-size: 1.55rem !important;
  font-weight: 780 !important;
  color: var(--dg-maroon) !important;
  letter-spacing: -0.015em;
}
h3 {
  font-size: 1.22rem !important;
  font-weight: 750 !important;
  color: var(--dg-maroon) !important;
}

p, li, label, span, div,
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] p,
[data-testid="stWidgetLabel"] p {
  color: var(--dg-maroon);
  font-size: 1rem;
  line-height: 1.52;
}

[data-testid="stCaptionContainer"] p {
  font-size: 0.9rem !important;
  color: var(--dg-maroon) !important;
}

code {
  font-family: var(--dg-mono) !important;
  background: rgba(45, 0, 0, 0.08) !important;
  color: var(--dg-maroon) !important;
  border-radius: 5px;
  padding: 0.1rem 0.35rem;
  font-size: 0.88rem;
}

/* Dark Maroon Sidebar: ONE navigation list (stSidebarNav), logo at top, user at bottom */
[data-testid="stSidebar"] {
  background-color: var(--dg-maroon) !important;
  border-right: 2px solid var(--dg-red) !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
[data-testid="stSidebar"] * {
  color: var(--dg-cream) !important;
}

/* Put logo ABOVE Streamlit's built-in page list, user/sign-out BELOW it */
[data-testid="stSidebarContent"] {
  display: flex !important;
  flex-direction: column !important;
}

[data-testid="stSidebarNav"] {
  padding-top: 0.5rem !important;
}

[data-testid="stSidebarNav"] a {
  border-radius: 9px !important;
  margin: 3px 8px !important;
  padding: 0.48rem 0.75rem !important;
  transition: background-color 0.16s ease;
}

[data-testid="stSidebarNav"] a:hover {
  background-color: rgba(109, 8, 8, 0.55) !important;
}

[data-testid="stSidebarNav"] a[aria-current="page"] {
  background-color: var(--dg-red) !important;
  font-weight: 700 !important;
  box-shadow: inset 3px 0 0 var(--dg-cream);
}

[data-testid="stSidebar"] .stButton > button {
  background-color: var(--dg-red) !important;
  color: var(--dg-cream) !important;
  border: 1px solid rgba(238, 234, 215, 0.4) !important;
  width: 100%;
}

.dg-sb-brand {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.2rem 0.2rem 0.85rem 0.2rem;
  border-bottom: 1px solid rgba(117, 125, 111, 0.5);
  margin-bottom: 0.75rem;
}

.dg-sb-title {
  font-size: 1.25rem;
  font-weight: 800;
  color: var(--dg-cream) !important;
  letter-spacing: -0.02em;
}

/* Strict dark-panel contrast: cream #EEEAD7 on #2D0000 / #6D0808 (title included) */
.dg-dark, .dg-dark *,
.dg-auth-hero, .dg-auth-hero *,
.dg-badge-error, .dg-badge-error *,
.dg-badge-simulated, .dg-badge-simulated *,
.dg-table th, .dg-table th * {
  color: var(--dg-cream) !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
  border-radius: 10px !important;
  font-weight: 650 !important;
  font-size: 0.96rem !important;
  padding: 0.46rem 1.05rem !important;
  border: 1.5px solid var(--dg-red) !important;
  background-color: var(--dg-card-light) !important;
  color: var(--dg-maroon) !important;
  transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button {
  background-color: var(--dg-red) !important;
  color: var(--dg-cream) !important;
  border-color: var(--dg-maroon) !important;
}

.stButton > button[kind="primary"] *,
[data-testid="stFormSubmitButton"] > button * {
  color: var(--dg-cream) !important;
}

.stButton > button:hover:not(:disabled),
.stDownloadButton > button:hover:not(:disabled),
[data-testid="stFormSubmitButton"] > button:hover:not(:disabled) {
  transform: translateY(-1.5px);
  box-shadow: 0 4px 12px rgba(45, 0, 0, 0.16);
}

/* Soft-bordered containers, forms, expanders, metrics */
[data-testid="stForm"],
[data-testid="stExpander"],
[data-testid="stMetric"],
[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: var(--dg-card-light) !important;
  border: 1.5px solid var(--dg-sage) !important;
  border-radius: 13px !important;
}

[data-testid="stMetric"] {
  padding: 0.7rem 0.95rem !important;
}

[data-testid="stMetricValue"] {
  color: var(--dg-maroon) !important;
  font-weight: 800 !important;
}

[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="select"] > div {
  background-color: #FAF8EE !important;
  border-color: var(--dg-sage) !important;
  border-radius: 9px !important;
  color: var(--dg-maroon) !important;
}

/* Animated tab underline */
[data-baseweb="tab-list"] {
  gap: 0.6rem !important;
  border-bottom: 1.5px solid rgba(117, 125, 111, 0.45) !important;
}

[data-baseweb="tab"] {
  font-weight: 700 !important;
  font-size: 0.98rem !important;
  color: var(--dg-maroon) !important;
  padding: 0.5rem 0.95rem !important;
}

[data-baseweb="tab"][aria-selected="true"] {
  color: var(--dg-red) !important;
}

[data-baseweb="tab-highlight"] {
  background-color: var(--dg-red) !important;
  height: 3px !important;
  transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1) !important;
}

/* Page header block: title + 1-line subtitle (<=15 words) */
.dg-page-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.75rem;
  padding-bottom: 0.65rem;
  margin-bottom: 1.05rem;
  border-bottom: 1.5px solid rgba(117, 125, 111, 0.45);
}

.dg-page-sub {
  font-size: 1.02rem;
  color: var(--dg-maroon) !important;
  margin: 0.15rem 0 0 0;
}

/* Home 4-step row (no badges, 1-line label each) */
.dg-home-steps {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.75rem;
  margin: 1.15rem 0;
}

.dg-home-step {
  background: var(--dg-card-light);
  border: 1.5px solid var(--dg-sage);
  border-radius: 13px;
  padding: 0.95rem 1rem;
}

.dg-home-step-title {
  font-size: 1.08rem;
  font-weight: 800;
  color: var(--dg-maroon) !important;
  margin-bottom: 0.2rem;
}

.dg-home-step-desc {
  font-size: 0.94rem;
  color: var(--dg-maroon) !important;
  margin: 0;
}

/* Compact status strip (Home only) */
.dg-status-strip {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.9rem;
  padding: 0.5rem 0.95rem;
  background: var(--dg-card);
  border: 1.5px solid var(--dg-sage);
  border-radius: 11px;
  font-size: 0.92rem;
  color: var(--dg-maroon) !important;
}

/* Badges: strictly SIMULATED / LIVE / GPU-CPU (and table status cells) */
.dg-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.18rem 0.62rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 750;
  line-height: 1.3;
  white-space: nowrap;
}

.dg-badge-ok {
  background-color: var(--dg-sage-fill);
  color: var(--dg-maroon) !important;
  border: 1px solid var(--dg-sage);
}

.dg-badge-warning {
  background-color: var(--dg-amber);
  color: var(--dg-maroon) !important;
  border: 1px solid #B5852A;
}

.dg-badge-error {
  background-color: var(--dg-red);
  color: var(--dg-cream) !important;
  border: 1px solid var(--dg-maroon);
}

.dg-badge-simulated {
  background-color: var(--dg-maroon);
  color: var(--dg-cream) !important;
  border: 1px solid var(--dg-sage);
}

.dg-badge-live {
  background-color: var(--dg-card-light);
  color: var(--dg-red) !important;
  border: 1.5px solid var(--dg-red);
}

/* Minimal cards */
.dg-card {
  background: var(--dg-card-light);
  border: 1.5px solid var(--dg-sage);
  border-radius: 13px;
  padding: 0.95rem 1.15rem;
  margin-bottom: 0.75rem;
}

/* Sign-In Hero: ONLY logo + tagline on left, form card on right */
@keyframes dgGradientDrift {
  0%   { background-position: 0% 50%; }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes dgFadeSlideUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}

@keyframes dgShieldPulse {
  0%, 100% { transform: scale(1); }
  50%      { transform: scale(1.045); }
}

@keyframes dgFloatGlow {
  0%, 100% { transform: translate(-50%, -50%) scale(0.95); opacity: 0.45; }
  50%      { transform: translate(-50%, -54%) scale(1.08); opacity: 0.72; }
}

@keyframes dgCheckDraw {
  to { stroke-dashoffset: 0; }
}

@keyframes dgStepperPulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(109, 8, 8, 0.35); }
  50%      { box-shadow: 0 0 0 6px rgba(109, 8, 8, 0.0); }
}

.dg-auth-hero {
  background: linear-gradient(135deg, #2D0000 0%, #4C0404 50%, #6D0808 100%);
  background-size: 220% 220%;
  animation: dgGradientDrift 14s ease infinite, dgFadeSlideUp 0.4s ease-out both;
  border-radius: 18px;
  padding: 2.6rem 2rem;
  border: 1.5px solid var(--dg-red);
  min-height: 340px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: flex-start;
}

.dg-logo-stage {
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 76px;
  height: 76px;
  margin-bottom: 1rem;
}

.dg-logo-glow {
  position: absolute;
  top: 50%;
  left: 50%;
  width: 88px;
  height: 88px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(238, 234, 215, 0.34) 0%, rgba(109, 8, 8, 0) 70%);
  animation: dgFloatGlow 4.5s ease-in-out infinite;
  pointer-events: none;
}

.dg-logo-pulse {
  position: relative;
  z-index: 1;
  animation: dgShieldPulse 3.6s ease-in-out infinite;
}

.dg-hero-tagline {
  font-size: 2.05rem;
  font-weight: 850;
  line-height: 1.15;
  color: var(--dg-cream) !important;
  letter-spacing: -0.02em;
  margin: 0;
}

/* Password strength meter */
.dg-pw-wrap { margin: 0.3rem 0 0.55rem 0; }
.dg-pw-track {
  width: 100%;
  height: 7px;
  background: rgba(45, 0, 0, 0.14);
  border-radius: 999px;
  overflow: hidden;
}
.dg-pw-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.22s ease, background-color 0.22s ease;
}
.dg-pw-meta {
  display: flex;
  justify-content: space-between;
  font-size: 0.82rem;
  font-weight: 650;
  margin-top: 0.2rem;
  color: var(--dg-maroon) !important;
}

.dg-reg-ok {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  background: var(--dg-sage-fill);
  border: 1.5px solid var(--dg-sage);
  border-radius: 11px;
  padding: 0.65rem 0.9rem;
  margin: 0.5rem 0;
  color: var(--dg-maroon) !important;
  font-weight: 700;
}

.dg-check-path {
  stroke-dasharray: 36;
  stroke-dashoffset: 36;
  animation: dgCheckDraw 0.55s ease-out 0.1s forwards;
}

/* Live Scan Stepper (shown ONLY while scan is running) */
.dg-stepper {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 0.45rem;
  margin: 0.65rem 0;
}

.dg-st-item {
  border-radius: 10px;
  padding: 0.5rem 0.55rem;
  font-size: 0.82rem;
  font-weight: 700;
  border: 1.5px solid var(--dg-sage);
  background: var(--dg-card-light);
  color: var(--dg-maroon) !important;
  display: flex;
  align-items: center;
  gap: 0.35rem;
}

.dg-st-item.done {
  background: var(--dg-sage-fill);
}

.dg-st-item.active {
  background: var(--dg-red);
  color: var(--dg-cream) !important;
  border-color: var(--dg-maroon);
  animation: dgStepperPulse 1.4s ease-in-out infinite;
}

.dg-st-item.active * {
  color: var(--dg-cream) !important;
}

/* HTML Table */
.dg-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  background: var(--dg-card-light);
  border: 1.5px solid var(--dg-sage);
  border-radius: 12px;
  overflow: hidden;
  font-size: 0.92rem;
  margin: 0.4rem 0;
}

.dg-table th {
  background: var(--dg-maroon);
  color: var(--dg-cream) !important;
  text-align: left;
  padding: 0.55rem 0.8rem;
  font-weight: 700;
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.dg-table td {
  padding: 0.5rem 0.8rem;
  border-top: 1px solid rgba(117, 125, 111, 0.32);
  color: var(--dg-maroon) !important;
}

.dg-svg-wrap {
  background: var(--dg-card-light);
  border: 1.5px solid var(--dg-sage);
  border-radius: 12px;
  padding: 0.65rem;
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
  }
  .dg-check-path { stroke-dashoffset: 0 !important; }
}
</style>
"""


def status_badge(label: str, kind: str = "simulated") -> str:
    """Return a pill badge (restricted to SIMULATED, LIVE, GPU/CPU, or table ok/inaccessible)."""
    norm = (kind or "simulated").lower().strip()
    if norm in {"inaccessible", "error", "broken", "mismatch"}:
        css_cls = "dg-badge-error"
    elif norm in {"ok", "gpu", "verified"}:
        css_cls = "dg-badge-ok"
    elif norm in {"warning", "cpu"}:
        css_cls = "dg-badge-warning"
    elif norm == "live":
        css_cls = "dg-badge-live"
    else:
        css_cls = "dg-badge-simulated"
    return f'<span class="dg-badge {css_cls}">{html.escape(str(label))}</span>'


def source_label_badge(source_label: str) -> str:
    """Render a concise SIMULATED or LIVE pill badge."""
    txt = str(source_label or "SIMULATED")
    if txt.upper().startswith("LIVE"):
        return status_badge("LIVE", "live")
    return status_badge("SIMULATED", "simulated")


def inject_theme(current_page: str = "home") -> None:
    """Inject decluttered CSS and render ONLY the DeepGuard logo in the sidebar."""
    _ = current_page
    st.markdown(_THEME_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            f'<div class="dg-sb-brand">'
            f"<div>{shield_svg(34, cream_stroke=True)}</div>"
            f'<div class="dg-sb-title">DeepGuard</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def hero(title: str, subtitle: str = "", badge_html: str = "") -> None:
    """Render a clean page title + single subtitle line (<=15 words) + optional 1 badge."""
    st.markdown(
        f'<div class="dg-page-head">'
        f"<div>"
        f'<h1 style="margin:0;">{html.escape(title)}</h1>'
        + (f'<p class="dg-page-sub">{html.escape(subtitle)}</p>' if subtitle else "")
        + "</div>"
        + (f"<div>{badge_html}</div>" if badge_html else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def auth_hero_panel() -> str:
    """Left dark-maroon animated Sign-In panel: strictly logo + tagline in cream #EEEAD7."""
    return (
        '<div class="dg-auth-hero dg-dark">'
        f'<div class="dg-logo-stage"><div class="dg-logo-glow"></div>'
        f'<div class="dg-logo-pulse">{shield_svg(62, cream_stroke=True)}</div></div>'
        '<div style="font-size:0.82rem;font-weight:800;letter-spacing:0.12em;text-transform:uppercase;'
        'margin-bottom:0.4rem;">DeepGuard</div>'
        '<div class="dg-hero-tagline">Protect your face.<br/>Prove the fake.</div>'
        "</div>"
    )


def step_card(title: str, sentence: str, badge_html: str = "") -> None:
    """Minimal single-sentence card with at most ONE badge."""
    st.markdown(
        f'<div class="dg-card">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;gap:0.6rem;margin-bottom:0.25rem;">'
        f'<strong style="font-size:1.02rem;color:#2D0000;">{html.escape(title)}</strong>'
        + (f"<div>{badge_html}</div>" if badge_html else "")
        + "</div>"
        f'<p style="margin:0;color:#2D0000;">{html.escape(sentence)}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def explainer(text: str, title: str = "How this works") -> None:
    """Collapsed bottom-of-page explanation expander."""
    with st.expander(title, expanded=False):
        st.markdown(text)


def render_scan_stepper_html(active_step: int, completed: bool = False) -> str:
    """Live 5-stage scan progress stepper (rendered ONLY while scan is running)."""
    stages = [
        "1. Fingerprint",
        "2. Split ranks",
        "3. Compare",
        "4. Gather",
        "5. Deepfake check",
    ]
    cells = []
    for idx, label in enumerate(stages, start=1):
        if completed or idx < active_step:
            cls, icon = "done", "✓"
        elif idx == active_step:
            cls, icon = "active", "●"
        else:
            cls, icon = "", "○"
        cells.append(f'<div class="dg-st-item {cls}"><span>{icon}</span><span>{html.escape(label)}</span></div>')
    return f'<div class="dg-stepper">{"".join(cells)}</div>'
