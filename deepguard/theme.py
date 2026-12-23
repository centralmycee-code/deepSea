"""Offline Glass UI theme, simple inline SVG icons, and minimal UI helpers.

All styling lives in a single CSS <style> block (no external fonts, images, CDN links,
scripts, or inline event handlers) so it works offline and on Colab Streamlit versions.

Palette:
- Deep Red   : #6D0808 (primary buttons, gradient, glow accents)
- Dark Maroon: #2D0000 (background, glass backing for >=7:1 contrast, sidebar base)
- Sage       : #757D6F (borders, dividers, drifting subtle blob — NEVER used for text)
- Cream      : #EEEAD7 (body text >=16px, headings, icons, highlights)
"""

from __future__ import annotations

import html

import streamlit as st

PALETTE = {
    "deep_red": "#6D0808",
    "dark_maroon": "#2D0000",
    "sage": "#757D6F",
    "cream": "#EEEAD7",
}

_ICON_PATHS = {
    "shield": (
        '<path d="M12 2L4 5.5V11.5C4 16.8 7.4 21.1 12 22.5C16.6 21.1 20 16.8 20 11.5V5.5L12 2Z" '
        'stroke="#EEEAD7" stroke-width="1.8" fill="rgba(109,8,8,0.55)"/>'
        '<circle cx="12" cy="11" r="2.6" stroke="#EEEAD7" stroke-width="1.6"/>'
    ),
    "lock": (
        '<rect x="5" y="11" width="14" height="9" rx="2" stroke="#EEEAD7" stroke-width="1.8"/>'
        '<path d="M8 11V8C8 5.8 9.8 4 12 4C14.2 4 16 5.8 16 8V11" stroke="#EEEAD7" stroke-width="1.8"/>'
    ),
    "upload": (
        '<path d="M12 16V4M12 4L7.5 8.5M12 4L16.5 8.5" stroke="#EEEAD7" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M4 16V18.5C4 19.3 4.7 20 5.5 20H18.5C19.3 20 20 19.3 20 18.5V16" '
        'stroke="#EEEAD7" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "search": (
        '<circle cx="10.5" cy="10.5" r="6" stroke="#EEEAD7" stroke-width="1.8"/>'
        '<path d="M15.2 15.2L20 20" stroke="#EEEAD7" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "chain": (
        '<path d="M10 13.5L14 9.5" stroke="#EEEAD7" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M8.5 16L6.5 18C5.1 19.4 2.9 17.2 4.3 15.8L7 13.1C8.4 11.7 10.6 13.9 9.2 15.3" '
        'stroke="#EEEAD7" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M15.5 8L17.5 6C18.9 4.6 21.1 6.8 19.7 8.2L17 10.9C15.6 12.3 13.4 10.1 14.8 8.7" '
        'stroke="#EEEAD7" stroke-width="1.8" stroke-linecap="round"/>'
    ),
    "file": (
        '<path d="M6 3H14L19 8V20C19 20.6 18.6 21 18 21H6C5.4 21 5 20.6 5 20V4C5 3.4 5.4 3 6 3Z" '
        'stroke="#EEEAD7" stroke-width="1.8"/>'
        '<path d="M14 3V8H19M8.5 13H15.5M8.5 17H13.5" stroke="#EEEAD7" stroke-width="1.6" stroke-linecap="round"/>'
    ),
    "cpu": (
        '<rect x="7" y="7" width="10" height="10" rx="2" stroke="#EEEAD7" stroke-width="1.8"/>'
        '<path d="M10 3V6M14 3V6M10 18V21M14 18V21M3 10H6M3 14H6M18 10H21M18 14H21" '
        'stroke="#EEEAD7" stroke-width="1.6" stroke-linecap="round"/>'
    ),
}


def icon_svg(name: str, size: int = 22) -> str:
    """Return a minimal inline cream SVG icon (20-24px default)."""
    inner = _ICON_PATHS.get(name, _ICON_PATHS["shield"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg">{inner}</svg>'
    )


def shield_svg(size: int = 38, cream_stroke: bool = True) -> str:
    """Inline SVG DeepGuard shield emblem."""
    stroke = "#EEEAD7" if cream_stroke else "#2D0000"
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<path d="M32 5L10 14V30C10 44.8 19.4 56.9 32 60C44.6 56.9 54 44.8 54 30V14L32 5Z" '
        f'fill="#6D0808" stroke="{stroke}" stroke-width="2.6"/>'
        f'<path d="M32 11L15 18.2V30C15 41.9 22.3 51.8 32 54.6C41.7 51.8 49 41.9 49 30V18.2L32 11Z" '
        f'fill="#2D0000" fill-opacity="0.52" stroke="#757D6F" stroke-width="1.4"/>'
        f'<circle cx="32" cy="29" r="7.5" stroke="#EEEAD7" stroke-width="2.2"/>'
        f'<circle cx="32" cy="29" r="2.8" fill="#EEEAD7"/>'
        f'<path d="M23 41.5C25.6 38.8 28.6 37.5 32 37.5C35.4 37.5 38.4 38.8 41 41.5" '
        f'stroke="#EEEAD7" stroke-width="2.2" stroke-linecap="round"/>'
        f"</svg>"
    )


_GLASS_CSS = """
<style>
:root {
  --dg-red: #6D0808;
  --dg-maroon: #2D0000;
  --dg-sage: #757D6F;
  --dg-cream: #EEEAD7;
  --dg-cream-60: rgba(238, 234, 215, 0.62);
  --dg-cream-border: rgba(238, 234, 215, 0.22);
  --dg-cream-border-hi: rgba(238, 234, 215, 0.42);
  --dg-glass-bg: linear-gradient(135deg, rgba(238, 234, 215, 0.13) 0%, rgba(238, 234, 215, 0.05) 100%), rgba(45, 0, 0, 0.44);
  --dg-glass-input: rgba(238, 234, 215, 0.08);
  --dg-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
  --dg-font: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, "Helvetica Neue", Arial, sans-serif;
  --dg-mono: "Cascadia Code", Consolas, "Liberation Mono", Menlo, monospace;
}

@keyframes dgBlobDriftA {
  0%   { transform: translate3d(0, 0, 0) scale(1); }
  50%  { transform: translate3d(6vw, 5vh, 0) scale(1.12); }
  100% { transform: translate3d(0, 0, 0) scale(1); }
}

@keyframes dgBlobDriftB {
  0%   { transform: translate3d(0, 0, 0) scale(1.06); }
  50%  { transform: translate3d(-5vw, -4vh, 0) scale(0.94); }
  100% { transform: translate3d(0, 0, 0) scale(1.06); }
}

@keyframes dgFadeUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}

@keyframes dgLogoPulse {
  0%, 100% { transform: scale(1); filter: drop-shadow(0 0 8px rgba(238, 234, 215, 0.18)); }
  50%      { transform: scale(1.05); filter: drop-shadow(0 0 18px rgba(238, 234, 215, 0.36)); }
}

@keyframes dgStepPulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(238, 234, 215, 0.30); }
  50%      { box-shadow: 0 0 0 6px rgba(238, 234, 215, 0); }
}

@keyframes dgCheckDraw {
  to { stroke-dashoffset: 0; }
}

/* Deep gradient canvas + subtle blurred drifting blobs on fixed pseudo-layers */
html, body, [data-testid="stAppViewContainer"], .stApp {
  background: linear-gradient(140deg, #2D0000 0%, #460404 52%, #6D0808 100%) fixed !important;
  color: var(--dg-cream) !important;
  font-family: var(--dg-font) !important;
  font-size: 16px !important;
}

.stApp::before,
.stApp::after {
  content: "";
  position: fixed;
  inset: -20%;
  pointer-events: none;
  z-index: 0;
}

.stApp::before {
  background:
    radial-gradient(circle at 18% 22%, rgba(109, 8, 8, 0.55) 0%, transparent 38%),
    radial-gradient(circle at 82% 76%, rgba(117, 125, 111, 0.24) 0%, transparent 36%);
  filter: blur(68px);
  animation: dgBlobDriftA 34s ease-in-out infinite;
}

.stApp::after {
  background:
    radial-gradient(circle at 72% 18%, rgba(238, 234, 215, 0.12) 0%, transparent 32%),
    radial-gradient(circle at 28% 82%, rgba(45, 0, 0, 0.65) 0%, transparent 40%);
  filter: blur(76px);
  animation: dgBlobDriftB 38s ease-in-out infinite;
}

/* Keep interactive content above ambient background blobs */
[data-testid="stAppViewContainer"] > .main,
section.main,
.block-container,
[data-testid="stSidebar"] {
  position: relative;
  z-index: 1;
}

/* Transparent non-overlapping header + hide footer/menu */
header[data-testid="stHeader"] {
  background: transparent !important;
  background-color: transparent !important;
  backdrop-filter: none !important;
  box-shadow: none !important;
  border: none !important;
}

#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
}

.block-container {
  padding-top: 3.4rem !important;
  padding-bottom: 2.4rem !important;
  max-width: 1120px !important;
}

/* Strict cream typography (>=16px, never #757D6F for text) */
h1, h2, h3, h4 {
  color: var(--dg-cream) !important;
  font-weight: 800 !important;
  letter-spacing: -0.02em;
}
h1 { font-size: 2.2rem !important; margin-bottom: 0.15rem !important; }
h2 { font-size: 1.55rem !important; }
h3 { font-size: 1.22rem !important; }

p, li, label, span,
[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"] p,
[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label {
  color: var(--dg-cream) !important;
  font-size: 1rem;
  line-height: 1.5;
}

[data-testid="stCaptionContainer"] p {
  font-size: 0.88rem !important;
  opacity: 0.92;
}

code {
  font-family: var(--dg-mono) !important;
  background: rgba(45, 0, 0, 0.58) !important;
  color: var(--dg-cream) !important;
  border: 1px solid rgba(238, 234, 215, 0.2);
  border-radius: 6px;
  padding: 0.1rem 0.35rem;
  font-size: 0.88rem;
}

/* Glass Sidebar */
[data-testid="stSidebar"] {
  background: rgba(45, 0, 0, 0.58) !important;
  -webkit-backdrop-filter: blur(20px) saturate(140%) !important;
  backdrop-filter: blur(20px) saturate(140%) !important;
  border-right: 1px solid var(--dg-cream-border) !important;
}

[data-testid="stSidebar"] * {
  color: var(--dg-cream) !important;
}

[data-testid="stSidebarNav"] a {
  border-radius: 12px !important;
  margin: 3px 8px !important;
  padding: 0.52rem 0.8rem !important;
  transition: background-color 180ms ease, border-color 180ms ease;
  border: 1px solid transparent;
}

[data-testid="stSidebarNav"] a:hover {
  background: rgba(238, 234, 215, 0.10) !important;
  border-color: var(--dg-cream-border);
}

[data-testid="stSidebarNav"] a[aria-current="page"] {
  background: rgba(109, 8, 8, 0.78) !important;
  border-color: var(--dg-cream-border-hi);
  font-weight: 700 !important;
}

.dg-sb-brand {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.25rem 0.25rem 0.9rem 0.25rem;
  border-bottom: 1px solid rgba(117, 125, 111, 0.45);
  margin-bottom: 0.75rem;
}

.dg-sb-logo {
  animation: dgLogoPulse 4.2s ease-in-out infinite;
}

.dg-sb-title {
  font-size: 1.25rem;
  font-weight: 800;
  color: var(--dg-cream) !important;
  letter-spacing: -0.02em;
}

/* Glass Cards, Forms, Expanders, Metrics, Dataframe wrappers */
.dg-glass,
[data-testid="stForm"],
[data-testid="stExpander"],
[data-testid="stMetric"],
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stDataFrame"] {
  background: var(--dg-glass-bg) !important;
  -webkit-backdrop-filter: blur(18px) saturate(140%) !important;
  backdrop-filter: blur(18px) saturate(140%) !important;
  border: 1px solid var(--dg-cream-border) !important;
  border-radius: 18px !important;
  box-shadow: var(--dg-shadow) !important;
  transition: transform 180ms ease, border-color 180ms ease !important;
  animation: dgFadeUp 0.4s ease-out both;
}

.dg-glass {
  padding: 1rem 1.2rem;
  margin-bottom: 0.85rem;
}

.dg-glass:hover,
[data-testid="stMetric"]:hover {
  transform: translateY(-2px);
  border-color: var(--dg-cream-border-hi) !important;
}

[data-testid="stMetric"] {
  padding: 0.85rem 1rem !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] p {
  color: var(--dg-cream) !important;
}

[data-testid="stDataFrame"] {
  padding: 0.45rem !important;
  overflow: hidden;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
  color: var(--dg-cream) !important;
  font-weight: 650 !important;
}

/* Alerts & Toasts on dark glass */
[data-testid="stAlert"],
[data-testid="stToast"] {
  background: rgba(45, 0, 0, 0.72) !important;
  -webkit-backdrop-filter: blur(16px) !important;
  backdrop-filter: blur(16px) !important;
  border: 1px solid var(--dg-cream-border) !important;
  border-radius: 14px !important;
  color: var(--dg-cream) !important;
}

[data-testid="stAlert"] *,
[data-testid="stToast"] * {
  color: var(--dg-cream) !important;
}

/* Pill Buttons (44px tall) */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
  height: 44px !important;
  min-height: 44px !important;
  border-radius: 999px !important;
  padding: 0 1.35rem !important;
  font-weight: 700 !important;
  font-size: 0.96rem !important;
  color: var(--dg-cream) !important;
  background: rgba(238, 234, 215, 0.10) !important;
  -webkit-backdrop-filter: blur(14px) !important;
  backdrop-filter: blur(14px) !important;
  border: 1px solid rgba(238, 234, 215, 0.48) !important;
  transition: transform 170ms ease, box-shadow 170ms ease, background-color 170ms ease, border-color 170ms ease !important;
}

.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button {
  background: #6D0808 !important;
  border: 1px solid rgba(238, 234, 215, 0.35) !important;
  color: var(--dg-cream) !important;
}

.stButton > button:hover:not(:disabled),
.stDownloadButton > button:hover:not(:disabled),
[data-testid="stFormSubmitButton"] > button:hover:not(:disabled) {
  transform: translateY(-2px);
  border-color: var(--dg-cream) !important;
  box-shadow: 0 0 20px rgba(238, 234, 215, 0.22), 0 8px 20px rgba(0, 0, 0, 0.38) !important;
}

.stButton > button[kind="primary"]:hover:not(:disabled),
[data-testid="stFormSubmitButton"] > button:hover:not(:disabled) {
  box-shadow: 0 0 24px rgba(109, 8, 8, 0.85), 0 0 14px rgba(238, 234, 215, 0.28) !important;
}

.stButton > button:disabled {
  opacity: 0.45 !important;
}

/* Glass Inputs, Selects, Dropdown Menus, File Uploader */
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="select"] > div {
  background-color: var(--dg-glass-input) !important;
  border: 1px solid var(--dg-cream-border) !important;
  border-radius: 12px !important;
  color: var(--dg-cream) !important;
}

[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-baseweb="select"] input,
[data-baseweb="select"] span {
  color: var(--dg-cream) !important;
  font-size: 0.98rem !important;
}

[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
  color: var(--dg-cream-60) !important;
  opacity: 1 !important;
}

[data-baseweb="input"] > div:focus-within,
[data-baseweb="textarea"] > div:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--dg-cream) !important;
  box-shadow: 0 0 0 2px rgba(238, 234, 215, 0.45) !important;
}

/* Dropdown popovers & tooltips (portal-mounted outside main container) */
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[data-baseweb="tooltip"] > div {
  background: rgba(45, 0, 0, 0.96) !important;
  border: 1px solid var(--dg-cream-border-hi) !important;
  border-radius: 12px !important;
  color: var(--dg-cream) !important;
}

[role="option"],
[role="option"] *,
[data-baseweb="menu"] li,
[data-baseweb="menu"] li * {
  background-color: transparent !important;
  color: var(--dg-cream) !important;
}

[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background-color: rgba(109, 8, 8, 0.8) !important;
}

/* Multiselect chips */
[data-baseweb="tag"] {
  background-color: rgba(109, 8, 8, 0.78) !important;
  border: 1px solid var(--dg-cream-border) !important;
  color: var(--dg-cream) !important;
}

/* File uploader */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
  background: rgba(45, 0, 0, 0.42) !important;
  border: 1px dashed rgba(238, 234, 215, 0.42) !important;
  border-radius: 14px !important;
  color: var(--dg-cream) !important;
}

[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploader"] small {
  color: var(--dg-cream) !important;
}

/* Animated Tab Underline */
[data-baseweb="tab-list"] {
  gap: 0.6rem !important;
  border-bottom: 1px solid var(--dg-cream-border) !important;
}

[data-baseweb="tab"] {
  color: rgba(238, 234, 215, 0.78) !important;
  font-weight: 700 !important;
  font-size: 0.98rem !important;
  padding: 0.52rem 0.95rem !important;
}

[data-baseweb="tab"][aria-selected="true"] {
  color: var(--dg-cream) !important;
}

[data-baseweb="tab-highlight"] {
  background-color: var(--dg-cream) !important;
  height: 2.5px !important;
  transition: all 220ms cubic-bezier(0.22, 1, 0.36, 1) !important;
}

/* Page header */
.dg-page-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding-bottom: 0.65rem;
  margin-bottom: 1rem;
  border-bottom: 1px solid rgba(117, 125, 111, 0.45);
}

.dg-page-title-row {
  display: flex;
  align-items: center;
  gap: 0.65rem;
}

.dg-page-sub {
  margin: 0.15rem 0 0 0;
  color: var(--dg-cream) !important;
  opacity: 0.92;
  font-size: 1rem;
}

/* Home 4 large glass tiles (staggered fade-up) */
.dg-home-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1rem;
  margin: 1.25rem 0;
}

.dg-tile {
  background: var(--dg-glass-bg);
  -webkit-backdrop-filter: blur(18px) saturate(140%);
  backdrop-filter: blur(18px) saturate(140%);
  border: 1px solid var(--dg-cream-border);
  border-radius: 18px;
  box-shadow: var(--dg-shadow);
  padding: 1.4rem 1.2rem;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.65rem;
  transition: transform 180ms ease, border-color 180ms ease;
  opacity: 0;
  animation: dgFadeUp 0.45s ease-out forwards;
}

.dg-tile:nth-child(1) { animation-delay: 0.05s; }
.dg-tile:nth-child(2) { animation-delay: 0.12s; }
.dg-tile:nth-child(3) { animation-delay: 0.19s; }
.dg-tile:nth-child(4) { animation-delay: 0.26s; }

.dg-tile:hover {
  transform: translateY(-2px);
  border-color: var(--dg-cream-border-hi);
}

.dg-tile-label {
  font-size: 1.15rem;
  font-weight: 800;
  color: var(--dg-cream) !important;
}

/* Thin Home status row */
.dg-status-row {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.65rem;
  padding: 0.5rem 0.9rem;
  background: var(--dg-glass-bg);
  -webkit-backdrop-filter: blur(16px) saturate(140%);
  backdrop-filter: blur(16px) saturate(140%);
  border: 1px solid var(--dg-cream-border);
  border-radius: 999px;
}

/* Tinted Glass Badges: SIMULATED / LIVE / GPU / CPU / OK / UNREACHABLE */
.dg-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.2rem 0.68rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 750;
  line-height: 1.25;
  white-space: nowrap;
  color: var(--dg-cream) !important;
}

.dg-badge-ok {
  background: rgba(54, 72, 48, 0.78);
  border: 1px solid rgba(190, 206, 180, 0.52);
}

.dg-badge-warning {
  background: rgba(112, 74, 14, 0.80);
  border: 1px solid rgba(242, 208, 128, 0.58);
}

.dg-badge-error {
  background: rgba(109, 8, 8, 0.86);
  border: 1px solid rgba(238, 234, 215, 0.45);
}

.dg-badge-simulated {
  background: rgba(45, 0, 0, 0.82);
  border: 1px solid rgba(238, 234, 215, 0.35);
}

.dg-badge-live {
  background: rgba(109, 8, 8, 0.78);
  border: 1px solid rgba(238, 234, 215, 0.55);
}

/* Centered Glass Sign-In Card header */
.dg-auth-head {
  text-align: center;
  padding: 1.25rem 1rem 0.7rem 1rem;
  margin-bottom: 0.5rem;
}

.dg-auth-logo {
  display: inline-flex;
  animation: dgLogoPulse 4s ease-in-out infinite;
  margin-bottom: 0.45rem;
}

.dg-auth-tagline {
  font-size: 1.55rem;
  font-weight: 800;
  color: var(--dg-cream) !important;
  margin: 0.1rem 0 0 0;
  letter-spacing: -0.02em;
}

/* Password strength bar */
.dg-pw-wrap { margin: 0.35rem 0 0.55rem 0; }
.dg-pw-track {
  width: 100%;
  height: 7px;
  background: rgba(238, 234, 215, 0.18);
  border-radius: 999px;
  overflow: hidden;
}
.dg-pw-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 220ms ease, background-color 220ms ease;
}
.dg-pw-meta {
  display: flex;
  justify-content: space-between;
  font-size: 0.82rem;
  font-weight: 650;
  margin-top: 0.22rem;
  color: var(--dg-cream) !important;
}

.dg-reg-ok {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  background: rgba(54, 72, 48, 0.78);
  border: 1px solid rgba(190, 206, 180, 0.52);
  border-radius: 12px;
  padding: 0.6rem 0.9rem;
  margin-top: 0.5rem;
  color: var(--dg-cream) !important;
  font-weight: 700;
}

.dg-check-path {
  stroke-dasharray: 36;
  stroke-dashoffset: 36;
  animation: dgCheckDraw 0.5s ease-out 0.1s forwards;
}

/* Slim 5-step Scan progress strip (icons + 1 word each) */
.dg-stepper {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 0.5rem;
  margin: 0.7rem 0;
}

.dg-st-item {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.35rem;
  padding: 0.45rem 0.55rem;
  border-radius: 999px;
  font-size: 0.85rem;
  font-weight: 700;
  background: rgba(45, 0, 0, 0.48);
  border: 1px solid var(--dg-cream-border);
  color: var(--dg-cream) !important;
}

.dg-st-item.done {
  background: rgba(54, 72, 48, 0.78);
  border-color: rgba(190, 206, 180, 0.52);
}

.dg-st-item.active {
  background: rgba(109, 8, 8, 0.88);
  border-color: var(--dg-cream);
  animation: dgStepPulse 1.4s ease-in-out infinite;
}

/* Glass HTML Table */
.dg-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  background: var(--dg-glass-bg);
  -webkit-backdrop-filter: blur(18px) saturate(140%);
  backdrop-filter: blur(18px) saturate(140%);
  border: 1px solid var(--dg-cream-border);
  border-radius: 16px;
  overflow: hidden;
  box-shadow: var(--dg-shadow);
  font-size: 0.94rem;
  margin: 0.5rem 0;
}

.dg-table th {
  background: rgba(45, 0, 0, 0.78);
  color: var(--dg-cream) !important;
  text-align: left;
  padding: 0.6rem 0.85rem;
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.dg-table td {
  padding: 0.55rem 0.85rem;
  border-top: 1px solid rgba(238, 234, 215, 0.14);
  color: var(--dg-cream) !important;
}

/* Disable all motion under prefers-reduced-motion */
@media (prefers-reduced-motion: reduce) {
  .stApp::before,
  .stApp::after,
  .dg-glass,
  .dg-tile,
  .dg-sb-logo,
  .dg-auth-logo,
  .dg-st-item.active,
  .dg-check-path {
    animation: none !important;
    transition: none !important;
  }
  .dg-tile { opacity: 1 !important; }
  .dg-check-path { stroke-dashoffset: 0 !important; }
}
</style>
"""


def status_badge(label: str, kind: str = "simulated") -> str:
    """Return a tinted glass pill badge (SIMULATED, LIVE, GPU, CPU, OK, UNREACHABLE)."""
    norm = (kind or "simulated").lower().strip()
    if norm in {"inaccessible", "unreachable", "error", "broken", "mismatch"}:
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
    """Return a concise SIMULATED or LIVE tinted glass pill."""
    txt = str(source_label or "SIMULATED")
    if txt.upper().startswith("LIVE"):
        return status_badge("LIVE", "live")
    return status_badge("SIMULATED", "simulated")


def inject_theme(current_page: str = "home") -> None:
    """Inject Glass UI CSS block and render ONLY the logo in the glass sidebar."""
    _ = current_page
    st.markdown(_GLASS_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            f'<div class="dg-sb-brand">'
            f'<div class="dg-sb-logo">{shield_svg(32, cream_stroke=True)}</div>'
            f'<div class="dg-sb-title">DeepGuard</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def hero(title: str, subtitle: str = "", badge_html: str = "", icon_name: str = "") -> None:
    """Render page title + single <=10-word subtitle line + optional status pill."""
    ico = f"<span>{icon_svg(icon_name, 26)}</span>" if icon_name else ""
    st.markdown(
        f'<div class="dg-page-head">'
        f"<div>"
        f'<div class="dg-page-title-row">{ico}<h1 style="margin:0;">{html.escape(title)}</h1></div>'
        + (f'<p class="dg-page-sub">{html.escape(subtitle)}</p>' if subtitle else "")
        + "</div>"
        + (f"<div>{badge_html}</div>" if badge_html else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def step_card(title: str, sentence: str, badge_html: str = "") -> None:
    """Glass card with one heading, one sentence, and at most one pill badge."""
    st.markdown(
        f'<div class="dg-glass">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;gap:0.6rem;margin-bottom:0.2rem;">'
        f'<strong style="font-size:1.02rem;color:#EEEAD7;">{html.escape(title)}</strong>'
        + (f"<div>{badge_html}</div>" if badge_html else "")
        + "</div>"
        f'<p style="margin:0;color:#EEEAD7;">{html.escape(sentence)}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def explainer(text: str, title: str = "Details") -> None:
    """Single collapsed bottom expander for explanations."""
    with st.expander(title, expanded=False):
        st.markdown(text)


def render_scan_stepper_html(active_step: int, completed: bool = False) -> str:
    """Slim 5-step progress strip: icons + one word each (shown only while running)."""
    stages = [
        ("lock", "Fingerprint"),
        ("cpu", "Split"),
        ("search", "Compare"),
        ("chain", "Gather"),
        ("shield", "Detect"),
    ]
    cells = []
    for idx, (ico, word) in enumerate(stages, start=1):
        if completed or idx < active_step:
            cls = "done"
        elif idx == active_step:
            cls = "active"
        else:
            cls = ""
        cells.append(f'<div class="dg-st-item {cls}">{icon_svg(ico, 16)}<span>{word}</span></div>')
    return f'<div class="dg-stepper">{"".join(cells)}</div>'
