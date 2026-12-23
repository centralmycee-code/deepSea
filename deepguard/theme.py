"""Offline-first visual theme, inline SVG artwork, and plain-language UI helpers.

Palette (strictly enforced):
- Deep Red   : #6D0808 (primary actions, accents, error/inaccessible fills)
- Dark Maroon: #2D0000 (sidebar background, headings, dark hero panels, body contrast)
- Sage       : #757D6F (borders, icons, structural dividers; light sage #CFD6CA fill for ok badges)
- Cream      : #EEEAD7 (page background, light text on dark maroon/red; #E2DDC6 / #F6F3E6 card tints)

Zero external network dependencies: system font stacks and inline CSS/SVG only.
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

PIPELINE_STEPS = [
    ("home", "Overview", "app.py"),
    ("vault", "1 · Vault", "pages/1_Vault.py"),
    ("audit", "2 · Audit", "pages/2_Audit.py"),
    ("scan", "3 · Scan", "pages/3_Scan.py"),
    ("results", "4 · Results", "pages/4_Results_Report.py"),
]


def shield_svg(size: int = 44, cream_stroke: bool = True) -> str:
    """Return an inline SVG DeepGuard shield emblem using the exact brand palette."""
    stroke = "#EEEAD7" if cream_stroke else "#2D0000"
    inner = "#6D0808"
    accent = "#EEEAD7"
    sage = "#757D6F"
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<path d="M32 5L10 14V30C10 44.8 19.4 56.9 32 60C44.6 56.9 54 44.8 54 30V14L32 5Z" '
        f'fill="{inner}" stroke="{stroke}" stroke-width="2.6"/>'
        f'<path d="M32 11L15 18.2V30C15 41.9 22.3 51.8 32 54.6C41.7 51.8 49 41.9 49 30V18.2L32 11Z" '
        f'fill="#2D0000" fill-opacity="0.45" stroke="{sage}" stroke-width="1.4"/>'
        f'<circle cx="32" cy="29" r="7.5" stroke="{accent}" stroke-width="2.2"/>'
        f'<circle cx="32" cy="29" r="2.8" fill="{accent}"/>'
        f'<path d="M23 41.5C25.6 38.8 28.6 37.5 32 37.5C35.4 37.5 38.4 38.8 41 41.5" '
        f'stroke="{accent}" stroke-width="2.2" stroke-linecap="round"/>'
        f"</svg>"
    )


def pipeline_diagram_svg() -> str:
    """Inline SVG 4-stage pipeline diagram for the Home page 'How it works' section."""
    return """
    <div class="dg-svg-wrap">
      <svg viewBox="0 0 880 175" width="100%" xmlns="http://www.w3.org/2000/svg" role="img"
           aria-label="DeepGuard four-stage pipeline: Vault, MPI Search, CUDA Deepfake Check, Evidence Report">
        <defs>
          <marker id="dgArrow" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto">
            <path d="M0,0 L9,4.5 L0,9 Z" fill="#6D0808"/>
          </marker>
        </defs>

        <!-- Stage 1 -->
        <rect x="12" y="20" width="192" height="132" rx="14" fill="#2D0000" stroke="#6D0808" stroke-width="2"/>
        <circle cx="38" cy="46" r="13" fill="#6D0808"/>
        <text x="38" y="51" text-anchor="middle" fill="#EEEAD7" font-size="13" font-weight="700">1</text>
        <text x="60" y="51" fill="#EEEAD7" font-size="15" font-weight="700">Encrypted Vault</text>
        <text x="26" y="80" fill="#EEEAD7" font-size="12">Fernet AES encryption</text>
        <text x="26" y="100" fill="#EEEAD7" font-size="12">SHA-256 exact seal</text>
        <text x="26" y="120" fill="#CFD6CA" font-size="11.5">64-bit pHash look-alike ID</text>

        <line x1="208" y1="86" x2="232" y2="86" stroke="#6D0808" stroke-width="2.5" marker-end="url(#dgArrow)"/>

        <!-- Stage 2 -->
        <rect x="238" y="20" width="192" height="132" rx="14" fill="#F6F3E6" stroke="#757D6F" stroke-width="2"/>
        <circle cx="264" cy="46" r="13" fill="#6D0808"/>
        <text x="264" y="51" text-anchor="middle" fill="#EEEAD7" font-size="13" font-weight="700">2</text>
        <text x="286" y="51" fill="#2D0000" font-size="15" font-weight="700">MPI Search</text>
        <text x="252" y="80" fill="#2D0000" font-size="12">Bcast fingerprint to ranks</text>
        <text x="252" y="100" fill="#2D0000" font-size="12">Scatterv files &amp; live URLs</text>
        <text x="252" y="120" fill="#6D0808" font-size="11.5">Gatherv + dedupe (&gt;=60%)</text>

        <line x1="434" y1="86" x2="458" y2="86" stroke="#6D0808" stroke-width="2.5" marker-end="url(#dgArrow)"/>

        <!-- Stage 3 -->
        <rect x="464" y="20" width="192" height="132" rx="14" fill="#F6F3E6" stroke="#757D6F" stroke-width="2"/>
        <circle cx="490" cy="46" r="13" fill="#6D0808"/>
        <text x="490" y="51" text-anchor="middle" fill="#EEEAD7" font-size="13" font-weight="700">3</text>
        <text x="512" y="51" fill="#2D0000" font-size="15" font-weight="700">Deepfake Check</text>
        <text x="478" y="80" fill="#2D0000" font-size="12">Numba CUDA resize kernel</text>
        <text x="478" y="100" fill="#2D0000" font-size="12">HF ViT GPU classifier</text>
        <text x="478" y="120" fill="#6D0808" font-size="11.5">0–100% model score</text>

        <line x1="660" y1="86" x2="684" y2="86" stroke="#6D0808" stroke-width="2.5" marker-end="url(#dgArrow)"/>

        <!-- Stage 4 -->
        <rect x="690" y="20" width="178" height="132" rx="14" fill="#2D0000" stroke="#6D0808" stroke-width="2"/>
        <circle cx="716" cy="46" r="13" fill="#6D0808"/>
        <text x="716" y="51" text-anchor="middle" fill="#EEEAD7" font-size="13" font-weight="700">4</text>
        <text x="738" y="51" fill="#EEEAD7" font-size="15" font-weight="700">Prove &amp; Report</text>
        <text x="704" y="80" fill="#EEEAD7" font-size="12">EXIF &amp; GPS privacy check</text>
        <text x="704" y="100" fill="#EEEAD7" font-size="12">SHA-256 ZIP manifest</text>
        <text x="704" y="120" fill="#CFD6CA" font-size="11.5">Hash-chained audit log</text>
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

/* Base page canvas & typography */
html, body, [data-testid="stAppViewContainer"], .stApp {
  background-color: var(--dg-cream) !important;
  color: var(--dg-maroon) !important;
  font-family: var(--dg-font) !important;
}

[data-testid="stHeader"] {
  background-color: rgba(238, 234, 215, 0.88) !important;
  backdrop-filter: blur(6px);
}

.block-container {
  padding-top: 1.4rem !important;
  padding-bottom: 2.8rem !important;
  max-width: 1220px !important;
}

/* Hide Streamlit footer & menu clutter */
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
}

/* Headings & prose contrast (never sage body text on cream) */
h1, h2, h3, h4, .dg-heading {
  color: var(--dg-maroon) !important;
  font-weight: 750 !important;
  letter-spacing: -0.015em;
}

p, li, label, [data-testid="stMarkdownContainer"] p, [data-testid="stCaptionContainer"] {
  color: var(--dg-maroon) !important;
}

[data-testid="stCaptionContainer"] p {
  color: #3D1212 !important;
  font-size: 0.88rem !important;
}

code {
  font-family: var(--dg-mono) !important;
  background: rgba(45, 0, 0, 0.08) !important;
  color: var(--dg-maroon) !important;
  border-radius: 5px;
  padding: 0.1rem 0.35rem;
}

/* Dark Maroon Sidebar */
[data-testid="stSidebar"] {
  background-color: var(--dg-maroon) !important;
  border-right: 2px solid var(--dg-red) !important;
}

[data-testid="stSidebar"] *,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  color: var(--dg-cream) !important;
}

[data-testid="stSidebarNav"] a {
  border-radius: 9px !important;
  margin: 2px 6px !important;
  padding: 0.42rem 0.7rem !important;
  transition: background-color 0.18s ease, transform 0.18s ease;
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
  border: 1px solid rgba(238, 234, 215, 0.35) !important;
  width: 100%;
}

/* Sidebar brand & pipeline tracker */
.dg-sb-brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0.35rem 0.25rem 0.85rem 0.25rem;
  border-bottom: 1px solid rgba(117, 125, 111, 0.45);
  margin-bottom: 0.75rem;
}

.dg-sb-title {
  font-size: 1.25rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: var(--dg-cream);
  line-height: 1.1;
}

.dg-sb-sub {
  font-size: 0.75rem;
  color: #D8D3BE !important;
  margin-top: 2px;
}

.dg-sb-pipe-title {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #D8D3BE !important;
  margin: 0.55rem 0 0.4rem 0;
  font-weight: 700;
}

.dg-sb-step {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.36rem 0.6rem;
  border-radius: 8px;
  font-size: 0.84rem;
  margin-bottom: 0.22rem;
  border: 1px solid transparent;
}

.dg-sb-step.active {
  background: var(--dg-red);
  border-color: rgba(238, 234, 215, 0.4);
  font-weight: 700;
}

.dg-sb-step.inactive {
  opacity: 0.82;
}

.dg-sb-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--dg-sage);
  flex-shrink: 0;
}

.dg-sb-step.active .dg-sb-dot {
  background: var(--dg-cream);
  box-shadow: 0 0 8px var(--dg-cream);
}

/* Primary & secondary buttons with hover lift */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
  border-radius: 10px !important;
  font-weight: 650 !important;
  padding: 0.48rem 1.05rem !important;
  border: 1.5px solid var(--dg-red) !important;
  background-color: var(--dg-card-light) !important;
  color: var(--dg-maroon) !important;
  transition: transform 0.16s ease, box-shadow 0.16s ease, background-color 0.16s ease !important;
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
  box-shadow: 0 5px 14px rgba(45, 0, 0, 0.18);
}

/* Inputs, cards, metrics, expanders, tabs */
[data-testid="stForm"],
[data-testid="stExpander"],
[data-testid="stMetric"] {
  background-color: var(--dg-card-light) !important;
  border: 1.5px solid rgba(117, 125, 111, 0.55) !important;
  border-radius: 13px !important;
}

[data-testid="stMetric"] {
  padding: 0.8rem 1rem !important;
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
  gap: 0.5rem !important;
  border-bottom: 1.5px solid rgba(117, 125, 111, 0.4) !important;
}

[data-baseweb="tab"] {
  font-weight: 700 !important;
  color: var(--dg-maroon) !important;
  padding: 0.55rem 1rem !important;
  transition: color 0.2s ease !important;
}

[data-baseweb="tab"][aria-selected="true"] {
  color: var(--dg-red) !important;
}

[data-baseweb="tab-highlight"] {
  background-color: var(--dg-red) !important;
  height: 3px !important;
  transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1) !important;
}

/* Compact alerts so status banners are never bulky walls */
[data-testid="stAlert"] {
  border-radius: 10px !important;
  padding: 0.45rem 0.85rem !important;
  border: 1px solid rgba(117, 125, 111, 0.5) !important;
}

/* Reusable DeepGuard cards & strips */
.dg-status-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.48rem;
  padding: 0.5rem 0.85rem;
  background: var(--dg-card);
  border: 1.5px solid rgba(117, 125, 111, 0.6);
  border-radius: 12px;
  margin-bottom: 0.65rem;
}

.dg-strip-title {
  font-size: 0.78rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--dg-maroon);
  margin-right: 0.25rem;
}

/* Status & Source Pill Badges */
.dg-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.18rem 0.62rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 700;
  line-height: 1.35;
  letter-spacing: 0.015em;
  white-space: nowrap;
}

.dg-badge-ok {
  background-color: var(--dg-sage-fill);
  color: var(--dg-maroon);
  border: 1px solid var(--dg-sage);
}

.dg-badge-warning {
  background-color: var(--dg-amber);
  color: var(--dg-maroon);
  border: 1px solid #B5852A;
}

.dg-badge-error {
  background-color: var(--dg-red);
  color: var(--dg-cream);
  border: 1px solid var(--dg-maroon);
}

.dg-badge-simulated {
  background-color: var(--dg-maroon);
  color: var(--dg-cream);
  border: 1px solid var(--dg-sage);
}

.dg-badge-live {
  background-color: var(--dg-card-light);
  color: var(--dg-red);
  border: 1.5px solid var(--dg-red);
}

.dg-badge-neutral {
  background-color: var(--dg-card-light);
  color: var(--dg-maroon);
  border: 1px solid var(--dg-sage);
}

/* Explainer & Section Cards */
.dg-explainer {
  background: var(--dg-card-light);
  border: 1.5px solid var(--dg-sage);
  border-left: 5px solid var(--dg-red);
  border-radius: 13px;
  padding: 0.95rem 1.15rem;
  margin-bottom: 0.9rem;
  animation: dgFadeSlideUp 0.38s ease-out both;
}

.dg-explainer-kicker {
  font-size: 0.73rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--dg-red);
  margin-bottom: 0.2rem;
}

.dg-explainer-body {
  font-size: 0.96rem;
  line-height: 1.5;
  color: var(--dg-maroon);
  margin: 0;
}

.dg-card {
  background: var(--dg-card-light);
  border: 1.5px solid rgba(117, 125, 111, 0.6);
  border-radius: 14px;
  padding: 1.05rem 1.2rem;
  margin-bottom: 0.85rem;
  animation: dgFadeSlideUp 0.36s ease-out both;
}

.dg-card-dark {
  background: var(--dg-maroon);
  color: var(--dg-cream);
  border: 1.5px solid var(--dg-red);
  border-radius: 14px;
  padding: 1.15rem 1.3rem;
  margin-bottom: 0.85rem;
}

.dg-card-dark h3, .dg-card-dark p, .dg-card-dark span {
  color: var(--dg-cream) !important;
}

.dg-step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: 50%;
  background: var(--dg-red);
  color: var(--dg-cream);
  font-weight: 800;
  font-size: 0.82rem;
  margin-right: 0.5rem;
}

/* Sign-In / Register Two-Column Animated Hero */
@keyframes dgGradientDrift {
  0%   { background-position: 0% 50%; }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes dgFadeSlideUp {
  from { opacity: 0; transform: translateY(12px); }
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
  0%, 100% { box-shadow: 0 0 0 0 rgba(109, 8, 8, 0.38); }
  50%      { box-shadow: 0 0 0 7px rgba(109, 8, 8, 0.0); }
}

.dg-auth-hero {
  background: linear-gradient(135deg, #2D0000 0%, #4C0404 48%, #6D0808 100%);
  background-size: 220% 220%;
  animation: dgGradientDrift 14s ease infinite, dgFadeSlideUp 0.45s ease-out both;
  color: var(--dg-cream);
  border-radius: 18px;
  padding: 2rem 1.85rem;
  border: 1.5px solid var(--dg-red);
  position: relative;
  overflow: hidden;
  min-height: 410px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.dg-logo-stage {
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 74px;
  height: 74px;
  margin-bottom: 0.65rem;
}

.dg-logo-glow {
  position: absolute;
  top: 50%;
  left: 50%;
  width: 82px;
  height: 82px;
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
  font-size: 1.85rem;
  font-weight: 850;
  line-height: 1.15;
  color: var(--dg-cream) !important;
  margin: 0.25rem 0 0.55rem 0;
  letter-spacing: -0.02em;
}

.dg-hero-lead {
  font-size: 0.95rem;
  line-height: 1.5;
  color: #E5E0CC !important;
  margin-bottom: 1.2rem;
}

.dg-mini-pipe {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.45rem;
  margin-top: 0.75rem;
}

.dg-mini-step {
  background: rgba(238, 234, 215, 0.1);
  border: 1px solid rgba(238, 234, 215, 0.26);
  border-radius: 11px;
  padding: 0.55rem 0.5rem;
  text-align: center;
  opacity: 0;
  animation: dgFadeSlideUp 0.45s ease-out forwards;
}

.dg-mini-step:nth-child(1) { animation-delay: 0.08s; }
.dg-mini-step:nth-child(2) { animation-delay: 0.18s; }
.dg-mini-step:nth-child(3) { animation-delay: 0.28s; }
.dg-mini-step:nth-child(4) { animation-delay: 0.38s; }

.dg-mini-num {
  display: inline-block;
  width: 20px;
  height: 20px;
  line-height: 20px;
  border-radius: 50%;
  background: var(--dg-cream);
  color: var(--dg-maroon);
  font-size: 0.72rem;
  font-weight: 800;
  margin-bottom: 0.25rem;
}

.dg-mini-lbl {
  display: block;
  font-size: 0.79rem;
  font-weight: 700;
  color: var(--dg-cream) !important;
}

.dg-auth-card {
  background: var(--dg-card);
  border: 1.5px solid var(--dg-sage);
  border-radius: 18px;
  padding: 1.35rem 1.4rem 0.6rem 1.4rem;
  animation: dgFadeSlideUp 0.48s ease-out both;
}

/* Password strength meter */
.dg-pw-wrap {
  margin: 0.35rem 0 0.65rem 0;
}

.dg-pw-track {
  width: 100%;
  height: 8px;
  background: rgba(45, 0, 0, 0.14);
  border-radius: 999px;
  overflow: hidden;
}

.dg-pw-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.25s ease, background-color 0.25s ease;
}

.dg-pw-meta {
  display: flex;
  justify-content: space-between;
  font-size: 0.78rem;
  font-weight: 650;
  margin-top: 0.22rem;
  color: var(--dg-maroon);
}

/* Animated Registration Success Checkmark */
.dg-reg-ok {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  background: var(--dg-sage-fill);
  border: 1.5px solid var(--dg-sage);
  border-radius: 12px;
  padding: 0.75rem 1rem;
  margin: 0.6rem 0;
  color: var(--dg-maroon);
  font-weight: 700;
}

.dg-check-path {
  stroke-dasharray: 36;
  stroke-dashoffset: 36;
  animation: dgCheckDraw 0.55s ease-out 0.1s forwards;
}

/* Live 5-Step Scan Stepper */
.dg-stepper {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 0.45rem;
  margin: 0.75rem 0 1rem 0;
}

.dg-st-item {
  border-radius: 11px;
  padding: 0.55rem 0.6rem;
  font-size: 0.8rem;
  font-weight: 700;
  border: 1.5px solid rgba(117, 125, 111, 0.5);
  background: var(--dg-card-light);
  color: var(--dg-maroon);
  display: flex;
  align-items: center;
  gap: 0.4rem;
}

.dg-st-item.done {
  background: var(--dg-sage-fill);
  border-color: var(--dg-sage);
}

.dg-st-item.active {
  background: var(--dg-red);
  color: var(--dg-cream);
  border-color: var(--dg-maroon);
  animation: dgStepperPulse 1.5s ease-in-out infinite;
}

.dg-st-item.active span {
  color: var(--dg-cream) !important;
}

/* HTML Table with Colored Status Pills */
.dg-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  background: var(--dg-card-light);
  border: 1.5px solid rgba(117, 125, 111, 0.55);
  border-radius: 12px;
  overflow: hidden;
  font-size: 0.87rem;
  margin: 0.45rem 0 0.9rem 0;
}

.dg-table th {
  background: var(--dg-maroon);
  color: var(--dg-cream);
  text-align: left;
  padding: 0.55rem 0.8rem;
  font-weight: 700;
  font-size: 0.79rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.dg-table td {
  padding: 0.52rem 0.8rem;
  border-top: 1px solid rgba(117, 125, 111, 0.3);
  color: var(--dg-maroon);
}

.dg-svg-wrap {
  background: var(--dg-card-light);
  border: 1.5px solid rgba(117, 125, 111, 0.55);
  border-radius: 14px;
  padding: 0.75rem;
}

/* Respect user reduced-motion accessibility setting */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
  }
  .dg-mini-step { opacity: 1 !important; }
  .dg-check-path { stroke-dashoffset: 0 !important; }
}
</style>
"""


def status_badge(label: str, kind: str = "neutral") -> str:
    """Return an accessible HTML pill badge string.

    ``kind`` in ``{'ok', 'warning', 'error', 'inaccessible', 'simulated', 'live', 'neutral'}``.
    """
    norm = (kind or "neutral").lower().strip()
    if norm in {"inaccessible", "broken", "mismatch"}:
        css_cls = "dg-badge-error"
    elif norm in {"ok", "match", "verified"}:
        css_cls = "dg-badge-ok"
    elif norm in {"warning", "uncertain", "cpu"}:
        css_cls = "dg-badge-warning"
    elif norm == "simulated":
        css_cls = "dg-badge-simulated"
    elif norm == "live":
        css_cls = "dg-badge-live"
    elif norm == "error":
        css_cls = "dg-badge-error"
    else:
        css_cls = "dg-badge-neutral"
    return f'<span class="dg-badge {css_cls}">{html.escape(str(label))}</span>'


def source_label_badge(source_label: str) -> str:
    """Render a SIMULATED or LIVE pill badge based on a source_label string."""
    txt = str(source_label or "SIMULATED")
    kind = "live" if txt.upper().startswith("LIVE") else "simulated"
    return status_badge(txt, kind=kind)


def inject_theme(current_page: str = "home") -> None:
    """Inject offline CSS theme and render the dark-maroon sidebar logo + pipeline tracker."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)

    steps_html = []
    for key, title, _ in PIPELINE_STEPS:
        if key == "home" and current_page != "home":
            continue
        cls = "active" if key == current_page else "inactive"
        steps_html.append(
            f'<div class="dg-sb-step {cls}"><span class="dg-sb-dot"></span>'
            f"<span>{html.escape(title)}</span></div>"
        )

    with st.sidebar:
        st.markdown(
            f'<div class="dg-sb-brand">'
            f"<div>{shield_svg(38, cream_stroke=True)}</div>"
            f'<div><div class="dg-sb-title">DeepGuard</div>'
            f'<div class="dg-sb-sub">Encrypted Image Vault &amp; Forensics</div></div>'
            f"</div>"
            f'<div class="dg-sb-pipe-title">Pipeline Progress</div>'
            f"{''.join(steps_html)}",
            unsafe_allow_html=True,
        )


def hero(title: str, subtitle: str, badge_text: str = "DEEPGUARD PIPELINE") -> None:
    """Render a dark-maroon & deep-red page hero banner."""
    st.markdown(
        f'<div class="dg-card-dark" style="background:linear-gradient(125deg,#2D0000 0%,#6D0808 100%);">'
        f'<div style="display:flex;align-items:center;gap:0.9rem;">'
        f"<div>{shield_svg(46, cream_stroke=True)}</div>"
        f"<div>"
        f'<div style="font-size:0.74rem;font-weight:800;letter-spacing:0.09em;'
        f'text-transform:uppercase;opacity:0.88;">{html.escape(badge_text)}</div>'
        f'<h2 style="color:#EEEAD7 !important;margin:0.1rem 0 0.25rem 0;font-size:1.65rem;">'
        f"{html.escape(title)}</h2>"
        f'<p style="color:#EEEAD7 !important;margin:0;font-size:0.95rem;opacity:0.94;">'
        f"{html.escape(subtitle)}</p>"
        f"</div></div></div>",
        unsafe_allow_html=True,
    )


def auth_hero_panel() -> str:
    """Return HTML for the left dark-maroon animated Sign-In / Register hero panel."""
    return (
        '<div class="dg-auth-hero">'
        "<div>"
        f'<div class="dg-logo-stage"><div class="dg-logo-glow"></div>'
        f'<div class="dg-logo-pulse">{shield_svg(58, cream_stroke=True)}</div></div>'
        '<div style="font-size:0.75rem;font-weight:800;letter-spacing:0.1em;text-transform:uppercase;'
        'color:#CFD6CA;">DeepGuard · Digital Image Protection</div>'
        '<div class="dg-hero-tagline">Protect your face.<br/>Prove the fake.</div>'
        '<p class="dg-hero-lead">'
        "Lock reference photos in an encrypted personal vault, scan simulated and public collections "
        "in parallel, assess manipulation likelihood, and package tamper-evident forensic evidence."
        "</p>"
        "</div>"
        "<div>"
        '<div style="font-size:0.73rem;font-weight:800;letter-spacing:0.08em;text-transform:uppercase;'
        'color:#CFD6CA;margin-bottom:0.3rem;">4-Step Protection Pipeline</div>'
        '<div class="dg-mini-pipe">'
        '<div class="dg-mini-step"><span class="dg-mini-num">1</span><span class="dg-mini-lbl">Register</span></div>'
        '<div class="dg-mini-step"><span class="dg-mini-num">2</span><span class="dg-mini-lbl">Search</span></div>'
        '<div class="dg-mini-step"><span class="dg-mini-num">3</span><span class="dg-mini-lbl">Detect</span></div>'
        '<div class="dg-mini-step"><span class="dg-mini-num">4</span><span class="dg-mini-lbl">Report</span></div>'
        "</div>"
        "</div>"
        "</div>"
    )


def step_card(number: int | str, title: str, body: str, badge_html: str = "") -> None:
    """Render a soft-bordered rounded card with a step badge, heading, and plain-language summary."""
    st.markdown(
        f'<div class="dg-card">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.35rem;">'
        f'<div style="display:flex;align-items:center;">'
        f'<span class="dg-step-num">{html.escape(str(number))}</span>'
        f'<span style="font-size:1.06rem;font-weight:780;color:#2D0000;">{html.escape(title)}</span>'
        f"</div>"
        f"<div>{badge_html}</div>"
        f"</div>"
        f'<p style="margin:0;font-size:0.92rem;line-height:1.48;color:#2D0000;">{html.escape(body)}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def explainer(
    title: str,
    text: str,
    next_page: str | None = None,
    next_label: str | None = None,
) -> None:
    """Render a 2–3 line 'What this page does' explainer card and a 'Next step' link."""
    if next_page and next_label:
        c_exp, c_btn = st.columns([4, 1.35], vertical_alignment="center")
    else:
        c_exp, c_btn = st.container(), None

    with c_exp:
        st.markdown(
            f'<div class="dg-explainer">'
            f'<div class="dg-explainer-kicker">{html.escape(title)}</div>'
            f'<p class="dg-explainer-body">{html.escape(text)}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )
    if c_btn is not None and next_page and next_label:
        with c_btn:
            if st.button(next_label, key=f"dg_next_{next_page}", use_container_width=True):
                st.switch_page(next_page)


def render_scan_stepper_html(active_step: int, completed: bool = False) -> str:
    """Return HTML for the live 5-stage scan progress stepper (1..5)."""
    stages = [
        "1. Fingerprint query",
        "2. Split across MPI ranks",
        "3. Compare candidates",
        "4. Gather & de-duplicate",
        "5. Deepfake check",
    ]
    cells = []
    for idx, label in enumerate(stages, start=1):
        if completed or idx < active_step:
            cls = "done"
            icon = "✓"
        elif idx == active_step:
            cls = "active"
            icon = "●"
        else:
            cls = ""
            icon = "○"
        cells.append(f'<div class="dg-st-item {cls}"><span>{icon}</span><span>{html.escape(label)}</span></div>')
    return f'<div class="dg-stepper">{"".join(cells)}</div>'
