"""
Deduce Your Deductible: decision-first interface for the Swiss health insurance deductible tool.

Run with:   streamlit run src/app2.py      (or, from inside src/:  streamlit run app2.py)
Needs the clean files made by data.py: data/clean/premiums_2027.csv, expenses_2025.csv,
insurers_2026.csv, premium_regions_2026.csv.

Same mathematics as app.py: every number comes from model.py (expected cost, CARA certainty
equivalent, switching points, bracket bounds, budget). 
- three input cards (you, your insurance, your attitude to risk);
- the recommendation, why it is made, and how sure it is;
- the six deductibles side by side, with an optional budget check.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import config as st_config

import model as m
from data import DEDUCTIBLES_ADULT, expense_distribution, premium_schedule

st.set_page_config(page_title="Deduce Your Deductible", layout="wide")

# ---------------------------------------------------------------------------
# Colours (same identity as the slides) and theme
# ---------------------------------------------------------------------------
NAVY, MIDBLUE, LIGHT, PALE = "#13306A", "#3D7DC0", "#C9DAEE", "#EEF3FA"
TEAL_TEXT = "#2A5A9A"                         # mid blue dark enough for small text on the page
AMBER, AMBER_DARK = "#DA6A4B", "#A8452B"     # coral, "risk side": worst year, user's answer
INK, MUTED, GRID, PAGE = "#1A2230", "#5A6474", "#E5E9F0", "#F7F9FC"
RULE = "#D7DEE8"
SHADOW = "0 1px 2px rgba(19,48,106,.06), 0 8px 24px rgba(19,48,106,.07)"   # card elevation                              # hairlines and surface borders
GOOD = "#2E7D4F"
BAND = ["#13306A", "#2A5592", "#3D7DC0", "#76A3D4", "#A9C6E6", "#D6E4F4"]   # CHF 2'500 ... 300

# Type: IBM Plex Sans for text (tabular figures, so CHF amounts line up), Plex Sans Condensed
# for headings and key figures.
BODY_FONT = "'IBM Plex Sans', 'Helvetica Neue', Arial, sans-serif"
COND_FONT = "'IBM Plex Sans Condensed', 'IBM Plex Sans', 'Arial Narrow', sans-serif"
PLEX_SANS_URL = "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap"
PLEX_URL = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400"
            "&family=IBM+Plex+Sans+Condensed:wght@500;600&display=swap")

# This app's own theme, set for this server process only, so app.py and the shared
# .streamlit/config.toml are left untouched. The theme reaches the browser at the start of a run,
# hence one rerun the very first time.
THEME = {"theme.primaryColor": NAVY, "theme.backgroundColor": PAGE,
         "theme.secondaryBackgroundColor": "#EDF0F5", "theme.textColor": INK,
         "theme.font": f"IBM Plex Sans:{PLEX_SANS_URL}", "theme.baseRadius": "6px",
         "theme.borderColor": RULE}
if any(st_config.get_option(k) != v for k, v in THEME.items()):
    for k, v in THEME.items():
        st_config.set_option(k, v)
    st.rerun()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
DATA_DIR = next((d for d in [_HERE / "data" / "clean", _HERE.parent / "data" / "clean"] if d.exists()),
                _HERE.parent / "data" / "clean")
CHILD_AGES = ["00-05", "06-10", "11-15", "16-20"]
ROBUST_MARGIN_CHF = 100     # coin-flip answer closer than this to a switching point = close call

MODEL_SHORT = {"BASE": "Standard", "PRAXIS": "Family doctor", "TEL_DIG": "Telmed", "FLEX": "Flexible"}
HOSP, MEDS = "3+ nights in hospital", "Long-term medication"
PCG_CONDITIONS = [
    "ADHD", "Addiction (excluding nicotine)", "Alzheimer's disease", "Asthma",
    "Autoimmune diseases", "Bipolar disorder", "Cancer", "Cancer, complex",
    "Nervous system diseases (other than MS)", "Chronic pain (without opioids)",
    "COPD / severe asthma", "Crohn's disease / ulcerative colitis", "Cystic fibrosis / pancreatic enzymes",
    "Depression", "Diabetes, type 1", "Diabetes, type 2", "Epilepsy", "Glaucoma", "Growth disorders",
    "Heart disease", "High blood pressure", "High cholesterol", "HIV / AIDS",
    "Hormone-sensitive tumours", "Kidney disease", "Multiple sclerosis", "Neuropathic (nerve) pain",
    "Parkinson's disease", "Psoriasis", "Psychosis", "Pulmonary (arterial) hypertension",
    "Rheumatism", "Thyroid disease", "Transplants",
]
CANTON_NAMES = {
    "AG": "Aargau", "AI": "Appenzell Innerrhoden", "AR": "Appenzell Ausserrhoden", "BE": "Bern",
    "BL": "Basel-Landschaft", "BS": "Basel-Stadt", "FR": "Fribourg", "GE": "Genève", "GL": "Glarus",
    "GR": "Graubünden", "JU": "Jura", "LU": "Luzern", "NE": "Neuchâtel", "NW": "Nidwalden",
    "OW": "Obwalden", "SG": "St. Gallen", "SH": "Schaffhausen", "SO": "Solothurn", "SZ": "Schwyz",
    "TG": "Thurgau", "TI": "Ticino", "UR": "Uri", "VD": "Vaud", "VS": "Valais", "ZG": "Zug",
    "ZH": "Zürich",
}
CAPITALS = {"BE": "Bern", "BL": "Liestal", "FR": "Fribourg", "GR": "Chur", "LU": "Luzern",
            "SG": "St. Gallen", "SH": "Schaffhausen", "TI": "Bellinzona", "VD": "Lausanne",
            "VS": "Sion", "ZH": "Zürich"}


def num(x):
    """Swiss number format: 7'093."""
    return f"{x:,.0f}".replace(",", "'")


def chf(x):
    return f"CHF {num(x)}"      # non-breaking space: never split over two lines


def pct_range(lo, hi):
    """Probability range as text: 5–13%, or one value when both bounds agree."""
    a, b = round(100 * lo), round(100 * hi)
    return f"{a}%" if a == b else f"{a}–{b}%"


# Figures computed from the user's answers are wrapped in live(): kept on one line, no animation.
def live(key, text):
    return f'<span class="live">{text}</span>'


def risk_persona(w):
    """Plain-words description of a coin-flip answer (descriptive only, not used in the maths)."""
    if w < 1050:
        return "Indifferent to risk", MUTED, "The recommendation is based on expected cost only."
    if w < 1350:
        return "Slightly risk-averse", MIDBLUE, "You accept some variation in costs in exchange for savings."
    if w < 1650:
        return "Risk-averse", NAVY, "You give significant weight to high-cost years."
    return "Highly risk-averse", AMBER_DARK, "You strongly prefer predictable costs."


def style(fig, height=360, legend=True):
    """Common chart style: white surface, recessive grid, Swiss thousands separator."""
    fig.update_layout(
        template="plotly_white", height=height, separators=".'",
        font=dict(family="IBM Plex Sans, Helvetica Neue, Arial, sans-serif", size=13, color=INK),
        margin=dict(l=10, r=10, t=40 if legend else 20, b=10),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=INK)),
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#D0D4DA",
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#D0D4DA",
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    return fig


PLOT_CFG = {"displayModeBar": False}

st.markdown(f"""
<style>
@import url('{PLEX_URL}');

/* Page and type */
.stApp {{ font-family: {BODY_FONT}; font-feature-settings: "tnum" 1, "lnum" 1; }}
.stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button {{ font-family: {BODY_FONT}; }}
.block-container {{ padding-top: 5rem; max-width: 1200px; }}   /* room for the top bar */
h1, h2, h3 {{ color: {NAVY}; }}
/* Deep blue bar at the top holding the page buttons (Home, Data & Assumptions) */
header[data-testid="stHeader"] {{ background: {NAVY} !important; }}
[data-testid="stTopNavLink"], [data-testid="stTopNavLink"] * {{ color: #FFFFFF !important; }}
[data-testid="stTopNavLink"] {{ background-color: transparent !important; }}
[data-testid="stTopNavLink"]:hover {{ background-color: rgba(255, 255, 255, 0.15) !important; }}
[data-testid="stTopNavLink"][aria-current="page"] {{ background-color: rgba(255, 255, 255, 0.25) !important; }}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] button * {{ color: #FFFFFF !important; }}

/* Masthead: on the page itself, navy type, closed by a rule */
.banner {{ padding: .2rem 0 1.6rem 0; margin-bottom: .4rem; border-bottom: 1px solid {RULE}; }}
.banner .overline {{ color: #C2552F; font-size: .95rem; font-weight: 600; margin: 0 0 .5rem 0; }}
.banner h1 {{ font-family: {COND_FONT}; color: {NAVY}; font-size: 3.4rem; font-weight: 600;
             letter-spacing: -.025em; line-height: 1; margin: 0 0 .6rem 0; padding: 0; }}
.banner .tagline {{ color: {INK}; font-size: 1.25rem; font-weight: 500; margin: 0 0 .7rem 0; }}
.banner p {{ color: {MUTED}; margin: 0; font-size: 1rem; line-height: 1.6; max-width: 72ch; }}

/* ---- Layout system --------------------------------------------------------------------------
   Every part of the page: a title, one line of explanation, then white card(s) on a pale blue page.
   Every figure carries its label, and where useful the bar showing what it is made of
   (navy = premium, blue = out-of-pocket costs, coral = the risk side). */
.stage {{ margin: 3rem 0 1.3rem 0; }}
.stage.first {{ margin-top: 1.8rem; }}   /* closer to the page title */
.stage .kicker {{ display: block; font-size: .88rem; font-weight: 600; color: {TEAL_TEXT}; margin-bottom: .2rem; }}
.stage .stitle {{ font-family: {COND_FONT}; font-size: 1.8rem; font-weight: 600; color: {NAVY};
                 letter-spacing: -.01em; line-height: 1.15; }}
.stage .ssub, .ssub {{ color: {MUTED}; font-size: 1rem; line-height: 1.55; margin-top: .45rem; max-width: 75ch; }}

/* The three questions: one card, three columns */
.st-key-inputs {{ background: white; border-radius: 14px; box-shadow: {SHADOW}; padding: 2.2rem 2.4rem 2rem 2.4rem; }}
.st-key-inputs [data-testid="stColumn"]:has(.st-key-card_you),
.st-key-inputs [data-testid="stColumn"]:has(.st-key-card_ins),
.st-key-inputs [data-testid="stColumn"]:has(.st-key-card_risk) {{ align-self: stretch; height: auto !important; }}
.st-key-inputs [data-testid="stColumn"]:has(.st-key-card_ins),
.st-key-inputs [data-testid="stColumn"]:has(.st-key-card_risk) {{ border-left: 1px solid {GRID}; padding-left: 2rem; }}
@media (max-width: 640px) {{
  .st-key-inputs [data-testid="stColumn"]:has(.st-key-card_ins),
  .st-key-inputs [data-testid="stColumn"]:has(.st-key-card_risk) {{ border-left: none; padding-left: 0;
    border-top: 1px solid {GRID}; padding-top: 1.6rem; }} }}
.card-title {{ font-family: {COND_FONT}; font-size: 1.3rem; font-weight: 600; color: {NAVY};
              display: flex; align-items: center; }}
.step {{ display: inline-flex; align-items: center; justify-content: center; width: 1.6rem; height: 1.6rem;
        border-radius: 50%; background: {NAVY}; color: white; font-family: {BODY_FONT};
        font-size: .8rem; font-weight: 600; margin-right: .65rem; flex-shrink: 0; }}
.st-key-card_you [data-testid="stExpander"] summary {{ padding-left: .7rem; padding-right: .7rem; }}
.st-key-card_you [data-testid="stExpander"] summary p {{ font-size: .86rem; }}
.card-sub {{ color: {MUTED}; font-size: .9rem; line-height: 1.55; margin: .45rem 0 1.3rem 0; }}
[data-testid="stTooltipContent"]:has(ul) {{ max-height: 80vh !important; min-width: 560px; }}
[data-testid="stTooltipContent"] ul {{ column-count: 2; column-gap: 2rem; margin: 0; padding: 0 0 .8rem 0;
                                     list-style: none; }}
[data-testid="stTooltipContent"] li {{ break-inside: avoid; margin: 0 0 .1rem 0; font-size: .86rem; }}
.pcg-list {{ font-size: .82rem; line-height: 1.35; color: {INK}; }}
.pcg-list p {{ margin: 0 0 .4rem 0; color: {MUTED}; }}
.pcg-list ul {{ columns: 2; column-gap: 1rem; margin: 0; padding-left: 1rem; }}
.pcg-list li {{ break-inside: avoid; margin: 0 0 .15rem 0; }}
.persona {{ background: color-mix(in srgb, var(--pc) 9%, white); color: var(--pc); border-radius: 10px;
            padding: .85rem 1rem; font-weight: 600; font-size: .95rem; }}
.persona span {{ display: block; color: {INK}; font-weight: 400; font-size: .87rem; line-height: 1.5; margin-top: .2rem; }}

/* Selected choices (pills, Woman/Man): filled so the selection is obvious */
button[aria-checked="true"], button[aria-pressed="true"] {{
  background: {NAVY} !important; border-color: {NAVY} !important; color: white !important; }}
button[aria-checked="true"] *, button[aria-pressed="true"] * {{
  color: white !important; }}
button[aria-checked="false"]:hover, button[aria-pressed="false"]:hover {{
  border-color: {MIDBLUE} !important; color: {NAVY} !important; }}

/* Our recommendation: the deductible and its premium on the left, its annual cost broken down on the right */
.hero2 {{ display: grid; grid-template-columns: minmax(340px, 1fr) 1.9fr; background: white; border-radius: 14px;
         box-shadow: {SHADOW}; overflow: hidden; }}
.hero2 .htop {{ background: {NAVY}; color: white; padding: 2.2rem 2.4rem; display: flex; flex-direction: column;
               justify-content: center; }}
.hero2 .eyebrow {{ font-size: .92rem; font-weight: 600; color: {LIGHT}; }}
.hero2 .big {{ font-family: {COND_FONT}; color: white; font-size: 4.3rem; font-weight: 600; letter-spacing: -.03em;
              line-height: .95; margin: .5rem 0 .55rem 0; }}
.hero2 .sub {{ color: #DCE6F3; font-size: 1rem; }}
.hero2 .badges {{ display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1.1rem; }}
.hero2 .badges .badge {{ margin-top: 0; white-space: nowrap; }}
.hero2 .prem-kpi {{ margin-top: 1.5rem; }}
.hero2 .prem-kpi .sl {{ padding-top: 1.3rem; border-top: 1px solid rgba(255,255,255,.2); color: {LIGHT}; }}
.hero2 .prem-kpi .sv {{ color: white; }}
.hero2 .prem-kpi .sn {{ color: #C9DAEE; }}
.hero2 .sl {{ font-size: .88rem; font-weight: 600; color: {MUTED}; }}
.hero2 .sv {{ font-family: {COND_FONT}; font-size: 2rem; font-weight: 600; color: {NAVY}; margin: .25rem 0 .2rem 0;
             white-space: nowrap; }}
.hero2 .sn {{ font-size: .85rem; color: {MUTED}; line-height: 1.45; }}
.hero2 .hr {{ padding: 2.4rem 2.6rem 2.2rem 2.6rem; display: flex; flex-direction: column; justify-content: center; }}
.hero2 .headline {{ font-size: 1.1rem; line-height: 1.6; color: {INK}; max-width: 60ch; }}
.hero2 .headline b {{ color: {NAVY}; font-weight: 600; }}
.breakdown {{ margin-top: 1.8rem; }}
.bk-row {{ margin-bottom: 1.4rem; }}
.bk-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; }}
.bk-lab {{ font-size: .95rem; font-weight: 600; color: {INK}; }}
.bk-val {{ font-family: {COND_FONT}; font-size: 1.75rem; font-weight: 600; color: {NAVY}; white-space: nowrap; }}
.bk-val.wor {{ color: {AMBER_DARK}; }}
.bk-bar {{ display: flex; height: 14px; border-radius: 7px; overflow: hidden; background: {GRID}; margin: .45rem 0 .4rem 0; }}
.bk-seg {{ height: 100%; }}
.bk-seg + .bk-seg {{ border-left: 2px solid white; }}
.bk-seg.prem, .bk-key i.prem {{ background: {NAVY}; }}
.bk-seg.oop, .bk-key i.oop {{ background: {MIDBLUE}; }}
.bk-seg.ded, .bk-key i.ded {{ background: #F0A890; }}
.bk-seg.cap, .bk-key i.cap {{ background: {AMBER_DARK}; }}
.bk-note {{ font-size: .84rem; color: {MUTED}; }}
.bk-key {{ display: flex; flex-wrap: wrap; gap: .4rem 1.3rem; font-size: .84rem; color: {MUTED}; padding-top: .2rem; }}
.bk-key span {{ display: inline-flex; align-items: center; white-space: nowrap; }}
.bk-key i {{ display: inline-block; width: .75rem; height: .75rem; border-radius: 3px; margin-right: .45rem; }}
.hero2 .minor {{ font-size: .88rem; color: {MUTED}; margin-top: 1.3rem; padding-top: 1rem; border-top: 1px solid {GRID}; }}
@media (max-width: 900px) {{
  .hero2 {{ grid-template-columns: 1fr; }}
  .hero2 .htop, .hero2 .hr {{ padding: 1.8rem; }} }}
@media (max-width: 700px) {{ .hero2 .big {{ font-size: 3.8rem; }} }}
.badge {{ display: inline-block; border-radius: 999px; padding: .3rem .8rem; font-size: .84rem; font-weight: 600; }}
.badge.good {{ background: #DDEFE3; color: {GOOD}; }}
.badge.close {{ background: #F8DFD5; color: {AMBER_DARK}; }}
.badge.info {{ background: white; color: {NAVY}; }}
.live {{ white-space: nowrap; }}

/* Why this deductible: one card, one row per point (label | figure | explanation) */
.why2 {{ background: white; border-radius: 14px; box-shadow: {SHADOW}; padding: .4rem 2.4rem; }}
.wrow {{ display: grid; grid-template-columns: 11rem 17rem minmax(0, 1fr); gap: 1.6rem; align-items: baseline;
        padding: 1.4rem 0; }}
.wrow + .wrow {{ border-top: 1px solid {GRID}; }}
.wlab {{ font-size: .95rem; font-weight: 600; color: {INK}; }}
.wfig {{ font-family: {COND_FONT}; font-size: 2rem; font-weight: 600; color: {NAVY}; line-height: 1.1;
        letter-spacing: -.01em; white-space: nowrap; }}
.wfig .pre {{ font-family: {BODY_FONT}; font-size: .95rem; font-weight: 500; letter-spacing: 0; }}
.wrow.risk .wfig {{ color: {AMBER_DARK}; }}
.wrow.att.risk .wfig {{ color: {AMBER_DARK}; }}
.wrow.att.todo .wfig {{ color: {MUTED}; }}
.wtxt {{ font-size: .98rem; color: {INK}; line-height: 1.6; max-width: 68ch; }}
.wtxt b {{ color: {NAVY}; font-weight: 600; }}
@media (max-width: 800px) {{ .wrow {{ grid-template-columns: 1fr; gap: .35rem; }} }}

/* How robust: one card, the answer scale on the left, the verdict on the right */
.st-key-robust_box {{ background: white; border-radius: 14px; box-shadow: {SHADOW}; padding: 2.2rem 2.4rem 2rem 2.4rem; }}
.bv-title {{ font-size: .92rem; font-weight: 600; color: {INK}; }}
.bv-track {{ position: relative; height: 52px; margin-top: 3rem; border-radius: 8px; background: {GRID}; }}
.seg {{ position: absolute; top: 0; bottom: 0; display: flex; align-items: center; justify-content: center;
       font-size: .84rem; font-weight: 600; border-right: 2px solid white; white-space: nowrap; overflow: hidden; }}
.seg:first-child {{ border-radius: 8px 0 0 8px; }}
.seg:nth-last-child(2) {{ border-radius: 0 8px 8px 0; border-right: none; }}
.seg.mine {{ box-shadow: inset 0 0 0 2px {AMBER}; }}
.pin {{ position: absolute; top: -9px; bottom: -9px; width: 3px; margin-left: -1.5px; background: {AMBER};
       border-radius: 2px; box-shadow: 0 0 0 2px white; }}
.pinlab {{ position: absolute; bottom: 100%; margin-bottom: 6px; white-space: nowrap; background: {AMBER_DARK};
          color: white; font-size: .78rem; padding: .22rem .6rem; border-radius: 999px; transform: translateX(-50%);
          left: 50%; }}
.pin.left .pinlab {{ transform: none; left: -3px; }}
.pin.right .pinlab {{ transform: none; left: auto; right: -3px; }}
.bv-ticks {{ position: relative; height: 1.3rem; margin-top: .5rem; font-size: .78rem; color: {MUTED}; }}
.bv-ticks span {{ position: absolute; transform: translateX(-50%); }}
.bv-ticks span:first-child {{ transform: none; }}
.bv-ticks span:last-child {{ transform: translateX(-100%); }}
.bv-axis {{ font-size: .84rem; color: {MUTED}; margin-top: .5rem; }}
.verdict {{ background: {PALE}; border-radius: 12px; padding: 1.4rem 1.6rem; }}
.verdict.close {{ background: #FDF0EB; }}
.verdict .vk {{ font-size: .88rem; font-weight: 600; color: {MUTED}; }}
.verdict .vt {{ font-family: {COND_FONT}; font-size: 1.9rem; font-weight: 600; color: {GOOD}; margin: .3rem 0 .7rem 0; }}
.verdict.close .vt {{ color: {AMBER_DARK}; }}
.verdict .vx {{ font-size: .95rem; color: {INK}; line-height: 1.6; margin-bottom: .6rem; }}
.verdict .vx:last-child {{ margin-bottom: 0; }}
.verdict ul {{ margin: .3rem 0 0 0; padding-left: 1.1rem; font-size: .92rem; line-height: 1.6; }}
.verdict li {{ margin-bottom: .4rem; }}

/* Compare all six: budget card, legend, then the cards three per row */
.st-key-budget_box {{ background: white; border-radius: 14px; box-shadow: {SHADOW}; padding: 1.6rem 2.4rem 1.6rem 2.4rem; }}
.callout {{ color: {INK}; line-height: 1.6; font-size: .98rem; margin: 0; }}
.callout b {{ color: {NAVY}; }}
.callout.good {{ color: {GOOD}; }}
.callout.amber {{ color: {AMBER_DARK}; }}
.dkey {{ display: flex; flex-wrap: wrap; gap: .6rem 2rem; margin: 2.4rem 0 0 0; padding: 0; font-size: .9rem; color: {MUTED}; }}
.dkey .k {{ display: inline-flex; align-items: center; white-space: nowrap; }}
.dkey b {{ color: {INK}; font-weight: 600; }}
.dkey .sw {{ display: inline-block; width: 1.3rem; height: 6px; border-radius: 3px; margin-right: .5rem; }}
.itip {{ position: relative; display: inline-flex; align-items: center; justify-content: center; width: 1rem;
        height: 1rem; margin-left: .35rem; border-radius: 50%; border: 1px solid {MUTED}; color: {MUTED};
        font-size: .65rem; font-weight: 600; font-style: italic; cursor: help; }}
.itip .tip {{ display: none; position: absolute; bottom: 140%; left: 50%; transform: translateX(-50%); width: 280px;
             white-space: normal; background: {INK}; color: white; font-style: normal; font-weight: 400;
             font-size: .8rem; line-height: 1.45; padding: .6rem .75rem; border-radius: 6px; z-index: 10; }}
.itip:hover .tip {{ display: block; }}
.dgrid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.6rem 1.4rem; margin: 1.4rem 0 1.2rem 0; }}
@media (max-width: 900px) {{ .dgrid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 600px) {{ .dgrid {{ grid-template-columns: 1fr; }} }}
.dcard {{ position: relative; display: grid; grid-template-columns: 1fr auto; align-items: start; column-gap: 1rem;
         background: white; border-radius: 14px; box-shadow: {SHADOW}; padding: 1.7rem 1.8rem 1.5rem 1.8rem; }}
.dcard > * {{ grid-column: 1 / -1; }}
.dcard > .dname {{ grid-column: 1; }}
.dcard > .dprem {{ grid-column: 2; text-align: right; }}
.dcard.rec {{ box-shadow: inset 0 0 0 2px {NAVY}, {SHADOW}; }}
.dtag {{ position: absolute; top: -.8rem; left: 1.8rem; font-size: .76rem; font-weight: 600; color: white;
        background: {NAVY}; border-radius: 999px; padding: .15rem .7rem; }}
.dname {{ font-family: {COND_FONT}; font-size: 1.8rem; font-weight: 600; color: {NAVY}; letter-spacing: -.01em;
         line-height: 1.1; }}
.dprem {{ color: {MUTED}; font-size: .84rem; line-height: 1.45; margin-bottom: 1.2rem; }}
.dprem b {{ color: {INK}; font-size: 1rem; font-weight: 600; }}
.dline {{ display: flex; justify-content: space-between; gap: 1rem; font-size: .92rem; color: {INK}; margin-top: .9rem; }}
.dline span {{ color: {MUTED}; white-space: nowrap; }}
.dline b {{ white-space: nowrap; font-weight: 600; }}
.dbar {{ height: 7px; background: {GRID}; border-radius: 4px; margin-top: .4rem; overflow: hidden; }}
.dbar div {{ height: 100%; background: {NAVY}; border-radius: 4px; }}
.dbar.worst div {{ background: {AMBER}; }}
.dbar.ce div {{ background: {MIDBLUE}; }}
.dvs {{ margin-top: 1.3rem; padding-top: 1rem; border-top: 1px solid {GRID}; font-size: .88rem; color: {MUTED};
       line-height: 1.5; }}
.dcard.rec .dvs {{ color: {NAVY}; font-weight: 600; }}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{ background: white; border-radius: 14px; }}
.footer {{ color: {MUTED}; font-size: .84rem; margin-top: 3rem; border-top: 1px solid {RULE}; padding-top: 1.2rem; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    premiums = pd.read_csv(DATA_DIR / "premiums_2027.csv")
    expenses = pd.read_csv(DATA_DIR / "expenses_2025.csv")
    expenses = expenses[~expenses.age.isin(CHILD_AGES)]
    insurers = pd.read_csv(DATA_DIR / "insurers_2026.csv")
    regions = pd.read_csv(DATA_DIR / "premium_regions_2026.csv")
    return premiums, expenses, dict(zip(insurers.insurer_id, insurers.insurer_name)), regions


@st.cache_data
def thresholds_for(premium_items, p_tuple):
    """Switching points depend only on the premiums and the profile, so they are cached."""
    return m.critical_thresholds(dict(premium_items), np.array(p_tuple))


def budget_exceed_bounds(F, premium, p, budget):
    """Bounds on Pr(total cost > budget): C is increasing in M, so a bracket certainly exceeds the
    budget if its lowest expense does, and possibly does if its highest expense does."""
    low = float(np.sum(p[m.cost(F, m.LOWER, premium) > budget]))
    high = float(np.sum(p[m.cost(F, m.UPPER, premium) > budget]))
    return low, high


def share_above(p, x):
    """Exact share of people whose yearly bills exceed x, for x a bracket limit (500, 1'000, ...)."""
    return float(np.sum(p[m.LOWER > x]))


try:
    premiums_all, expenses, insurer_names, region_table = load_data()
except FileNotFoundError:
    st.error("The clean data files are missing. Run `python src/data.py` once to create them.")
    st.stop()


def stage(kicker, title, sub="", level="main"):
    """Section header with a reading level: 'answer' (most important), 'main', or 'detail' (optional)."""
    st.markdown(f'<div class="stage {level}">' + (f'<div class="kicker">{kicker}</div>' if kicker else "")
                + f'<div class="stitle">{title}</div>'
                + (f'<div class="ssub">{sub}</div>' if sub else "") + "</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 1 - Home: the three questions, the recommendation and the comparison
# ---------------------------------------------------------------------------
def home():
    # ---------------------------------------------------------------------------
    # Title
    # ---------------------------------------------------------------------------
    st.markdown("""
    <div class="banner">
      <div class="overline">Swiss health insurance · 2027 premiums</div>
      <h1>Deduce Your Deductible</h1>
      <div class="tagline">Which health insurance deductible should you choose?</div>
      <p>This tool compares the six deductibles available to adults, based on your profile, your insurance and
      your attitude to risk. It uses official FOPH data on premiums and medical costs, and indicates how robust
      the recommendation is.</p>
    </div>""", unsafe_allow_html=True)


    # ---------------------------------------------------------------------------
    # Inputs: one panel with three questions side by side, above the results
    # ---------------------------------------------------------------------------
    stage("", "Answer three questions", "The result below updates as soon as you change an answer.", level="first")
    inputs_panel = st.container(key="inputs")    # one panel, three columns of equal height
    col_you, col_ins, col_risk = inputs_panel.columns([1.15, 1.1, 1], gap="large")

    with col_you:
        with st.container(key="card_you"):
            st.markdown('<div class="card-title"><span class="step">1</span>About you</div>'
                        '<div class="card-sub">Your profile determines your expected medical costs.</div>',
                        unsafe_allow_html=True)
            ages = sorted(expenses.age.unique(), key=lambda a: int(a[:2]))
            age = st.select_slider("Age group", ages, value="26-30")
            sex = st.segmented_control("Sex", ["Woman", "Man"], default="Man", required=True, width="stretch")
            health = st.pills("In the previous year, did you have…", [HOSP, MEDS], selection_mode="multi",
                              help="**3+ nights in hospital:** a hospital stay of at least three consecutive nights.  \n"
                                   "**Long-term medication:** a treatment taken for about six months or more "
                                   "for a chronic condition.")
            hospitalised, pcg = HOSP in health, MEDS in health
            with st.expander("Which conditions count as long‑term?"):
                st.markdown('<div class="pcg-list"><p>Chronic conditions on the official FOPH list '
                            '(pharmaceutical cost groups):</p><ul>'
                            + "".join(f"<li>{c}</li>" for c in PCG_CONDITIONS) + "</ul></div>",
                            unsafe_allow_html=True)

    with col_ins:
        with st.container(key="card_ins"):
            st.markdown('<div class="card-title"><span class="step">2</span>Your insurance</div>'
                        '<div class="card-sub">Your place of residence and insurer determine your premiums.</div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            canton_label = lambda c: f"{CANTON_NAMES.get(c, c)} ({c})"
            cantons = sorted(premiums_all.canton.unique(), key=canton_label)
            canton = c1.selectbox("Canton", cantons, index=cantons.index("VD"), format_func=canton_label)
            towns = region_table[region_table.canton == canton].sort_values("municipality")
            if towns.empty:
                region, town = "PR_REG_0", None
                c2.selectbox("Municipality", ["Whole canton"], disabled=True,
                             help="This canton has a single premium region.")
            else:
                names_list = towns.municipality.tolist()
                default = names_list.index(CAPITALS[canton]) if CAPITALS.get(canton) in names_list else 0
                town = c2.selectbox("Municipality", names_list, index=default, key=f"town_{canton}",
                                    help="Your municipality determines your premium region. Type to search.")
                region = f"PR_REG_{int(towns.loc[towns.municipality == town, 'region'].iloc[0])}"
            models = [k for k in MODEL_SHORT if k in premiums_all.model.unique()]
            model_type = st.pills("Insurance model", models, default="BASE", required=True,
                                  format_func=MODEL_SHORT.get,
                                  help="The Family doctor, Telmed and Flexible models offer lower premiums; in "
                                       "return, you first consult a designated point of contact.")
            age_class = "young_adult" if age == "21-25" else "adult"
            accident = st.toggle("Include accident cover", help="Select only if you are not already covered "
                                                                "through an employer (at least 8 hours of work per week).")
            schedules = premium_schedule(premiums_all, canton, region, age_class, accident, model_type)
            if schedules.empty:
                st.error("No insurer offers all six deductibles for this selection. Please choose another insurance model.")
                st.stop()
            name_of = lambda i: insurer_names.get(i, f"Insurer {i}")
            insurer_ids = sorted(schedules.index.get_level_values("insurer_id").unique(), key=name_of)
            by_p300 = schedules[300].groupby(level="insurer_id").min().sort_values()
            insurer = st.selectbox("Insurer", insurer_ids,
                                   index=insurer_ids.index(by_p300.index[len(by_p300) // 2]),
                                   format_func=name_of, help="Pre-selected: the insurer with the median premium.")
            keys = schedules.xs(insurer, level="insurer_id", drop_level=False).index.tolist()
            k = 0
            if len(keys) > 1:
                k = st.selectbox("Product", range(len(keys)),
                                 format_func=lambda j: "Standard" if keys[j][2] == "BASE" else keys[j][2])
            tariff_key = keys[k]
            premiums = {F: float(schedules.loc[tariff_key, F]) for F in DEDUCTIBLES_ADULT}

    with col_risk:
        with st.container(key="card_risk"):
            st.markdown('<div class="card-title"><span class="step">3</span>Your attitude to risk</div>'
                        '<div class="card-sub">Consider a coin flip: heads, you pay nothing; tails, you pay '
                        'CHF 2\'000. What is the <b>maximum</b> amount you would pay to avoid the coin flip?'
                        '</div>', unsafe_allow_html=True)
            w = st.slider("Your answer", 1000, 1999, 1000, step=1, format="CHF %d")
            persona, colour, detail = risk_persona(w)
            st.markdown(f'<div class="persona" style="--pc:{colour}">{persona}<span>{detail}</span></div>',
                        unsafe_allow_html=True)
            st.caption("There is no right or wrong answer. An answer of CHF\u00a01'000 indicates indifference to risk.")


    # ---------------------------------------------------------------------------
    # Calculations (all from model.py)
    # ---------------------------------------------------------------------------
    p, row = expense_distribution(expenses, age, "femmes" if sex == "Woman" else "hommes", hospitalised, pcg=pcg)
    answered = w > 1000                     # CHF 1'000 = risk-neutral: the advice is the expected-cost one
    a = m.a_from_answer(w)                  # = 0 for w = 1'000

    best_avg, ec = m.best_deductible(premiums, p, 0.0)                 # lowest expected cost
    best_you, ce = m.best_deductible(premiums, p, a)                    # CARA: lowest certainty equivalent
    rec = best_you
    worst = {F: premiums[F] + F + m.COPAY_CAP for F in DEDUCTIBLES_ADULT}
    thresholds = thresholds_for(tuple(premiums.items()), tuple(p))
    robust = m.robustness(w, thresholds)
    best_low = m.best_deductible(premiums, p, a, "lower")[0]           # everyone at the bottom of their bracket
    best_high = m.best_deductible(premiums, p, a, "upper")[0]          # ... at the top
    diff_rec = {F: m.difference_bounds(rec, F, premiums, p) for F in DEDUCTIBLES_ADULT if F != rec}

    # How sure is the recommendation? Two sources of doubt, explained in plain words.
    doubts = []          # (alternative deductible, reason)
    if robust is not None and robust["distance_chf"] < ROBUST_MARGIN_CHF:
        t = robust["nearest"]
        other = t["to"] if t["from"] == rec else t["from"]
        doubts.append((other, f"An answer of {chf(t['w_star'])} or more (instead of {chf(w)}) would lead to a "
                              f"recommendation of CHF {num(other)}" if t["w_star"] > w else
                              f"An answer below {chf(t['w_star'])} (instead of {chf(w)}) would lead to a "
                              f"recommendation of CHF {num(other)}"))
    bracket_alts = sorted({best_low, best_high} - {rec})
    for alt in bracket_alts:
        doubts.append((alt, None))
    if bracket_alts:     # one explanation for all deductibles that the cost brackets could favour
        doubts.append((None, f"The FOPH data report medical costs in ranges (e.g. CHF 1'000–2'000). Depending on "
                             f"the exact amounts within these ranges, "
                             f"{' or '.join('CHF ' + num(x) for x in bracket_alts)} could be preferable"))
    if rec == best_avg:
        for F, (lo, hi) in diff_rec.items():
            if hi >= 0 and F not in {d[0] for d in doubts} and F not in bracket_alts:
                doubts.append((F, f"CHF {num(F)} could have an expected cost up to {chf(hi)} lower per year, "
                                  "as the FOPH data report medical costs in ranges rather than exact amounts"))
    alternatives = sorted({d[0] for d in doubts if d[0] is not None})
    doubts = [d for d in doubts if d[1] is not None]

    edges = [1000] + [t["w_star"] for t in thresholds] + [2000]
    bests = [best_avg] + [t["to"] for t in thresholds]
    band = next(((edges[i], edges[i + 1]) for i in range(len(bests)) if edges[i] <= w < edges[i + 1]),
                (edges[-2], edges[-1]))


    def break_even(F_low, F_high):
        """Medical bills above which the lower deductible becomes cheaper than the higher one."""
        Ms = np.arange(0, 30001, 1.0)
        d = m.cost(F_low, Ms, premiums[F_low]) - m.cost(F_high, Ms, premiums[F_high])
        idx = np.flatnonzero(d < 0)
        return float(Ms[idx[0]]) if len(idx) else None


    # ---------------------------------------------------------------------------
    # 1. Recommendation
    # ---------------------------------------------------------------------------
    with st.container():
        stage("", "Our recommendation", level="answer")

        badge = ('<span class="badge close">Close call: see "How robust" below</span>' if alternatives
                 else '<span class="badge good">Clear choice</span>')
        if not answered:
            badge += ' <span class="badge info">Based on expected cost only</span>'

        # When the risk-adjusted recommendation differs from the lowest expected cost, say so explicitly
        differs = answered and rec != best_avg
        eyebrow = "Given your attitude to risk, we recommend" if differs else "Recommended deductible"
        ref = 300 if rec != 300 else 2500

        # One-sentence summary (the trade-off figures are explained in "Why this deductible?")
        headline = ("Of the six deductibles, this is the <b>best balance between premium and out-of-pocket costs</b> "
                    "for your profile" + (" and your attitude to risk." if answered else "."))
        extra_lines = ""
        if answered:
            extra_lines += f'<div class="minor">Risk-adjusted cost {live('m1', chf(ce[rec]))}, the lowest of the six deductibles.</div>'
        # Annual cost of the recommended deductible, broken down so each total can be read at a glance
        oop = ec[rec] - premiums[rec]                      # average out-of-pocket costs
        scale = worst[rec]
        seg = lambda cls, v, title: (f'<div class="bk-seg {cls}" style="width:{100 * v / scale:.2f}%" '
                                     f'title="{title}: {chf(v)}"></div>')
        breakdown = f"""
    <div class="bk-row">
      <div class="bk-head"><span class="bk-lab">Average year</span><span class="bk-val">{live('s2', chf(ec[rec]))}</span></div>
      <div class="bk-bar">{seg("prem", premiums[rec], "Premium")}{seg("oop", oop, "Average out-of-pocket costs")}</div>
      <div class="bk-note">Premium + average out-of-pocket costs</div>
    </div>
    <div class="bk-row">
      <div class="bk-head"><span class="bk-lab">Worst possible year</span><span class="bk-val wor">{live('s3', chf(worst[rec]))}</span></div>
      <div class="bk-bar">{seg("prem", premiums[rec], "Premium")}{seg("ded", rec, "Full deductible")}{seg("cap", m.COPAY_CAP, "Max co-payment")}</div>
      <div class="bk-note">Premium + full deductible + maximum co-payment (CHF 700)</div>
    </div>
    <div class="bk-key">
      <span><i class="prem"></i>Premium</span><span><i class="oop"></i>Average out-of-pocket costs</span>
      <span><i class="ded"></i>Full deductible</span><span><i class="cap"></i>Max co-payment (CHF 700)</span>
    </div>"""
        st.markdown(f"""
    <div class="hero2">
      <div class="htop">
        <div class="eyebrow">{eyebrow}</div>
        <div class="big">{live('rec', chf(rec))}</div>
        <div class="sub">Deductible with {name_of(insurer)}</div>
        <div class="badges">{badge}</div>
        <div class="prem-kpi">
          <div class="sl">Premium</div>
          <div class="sv">{live('s1', chf(premiums[rec] / 12))}</div>
          <div class="sn">Per month ({chf(premiums[rec])} per year)</div>
        </div>
      </div>
      <div class="hr">
        <div class="headline">{headline}</div>
        <div class="breakdown">{breakdown}</div>
        {extra_lines}
      </div>
    </div>""", unsafe_allow_html=True)

        # Why this deductible? The trade-off (gain vs risk), when it pays off (with a share-of-people meter),
        # and the role of the attitude to risk.
        lo_F, hi_F = min(rec, ref), max(rec, ref)
        M_be = break_even(lo_F, hi_F)
        if rec != 300:
            gain = ("What you gain", live("g1", chf(premiums[300] - premiums[rec])),
                    "Lower annual premium than with CHF 300. This saving is certain.")
            risk = ("What you risk at most", live("g2", chf(worst[rec] - worst[300])),
                    "Additional cost compared with CHF 300, incurred only in a year with high medical costs.")
        else:
            gain = ("What you gain", live("g1", chf(worst[2500] - worst[300])),
                    "Lower cost than with CHF 2'500 in a year with high medical costs.")
            risk = ("What it costs", live("g2", chf(premiums[300] - premiums[2500])),
                    "Additional annual premium compared with CHF 2'500. This cost is certain.")
        payoff = None       # (figure, explanation)
        if M_be is not None:
            exceed_lo, exceed_hi = float(np.sum(p[m.LOWER > M_be])), float(np.sum(p[m.UPPER > M_be]))
            share_lo, share_hi = (1 - exceed_hi, 1 - exceed_lo) if rec != 300 else (exceed_lo, exceed_hi)
            payoff = (live("be", chf(M_be)),
                      f"This deductible is advantageous in any year in which your medical costs "
                      f"{'remain below' if rec != 300 else 'exceed'} this amount. This was the case for "
                      f"<b>{live('bs', pct_range(share_lo, share_hi))}</b> of insured persons with your profile.")
        if answered and rec != best_avg:
            attitude = ("risk", "Your attitude to risk changes the result.",
                        f"On the basis of average costs alone, CHF {num(best_avg)} would be recommended, as it costs "
                        f"<b>{live('r1', chf(ec[rec] - ec[best_avg]))}</b> less per year on average. However, you prefer "
                        f"to avoid a high-cost year, and CHF {num(rec)} offers better protection against one.")
        elif answered:
            attitude = ("gain", "Your attitude to risk does not change the result.",
                        f"Taking it into account does not change the recommendation: CHF {num(rec)} is also the "
                        "deductible with the lowest average cost.")
        else:
            attitude = ("todo", "Your attitude to risk is not yet taken into account.",
                        "The recommendation is currently based on average costs only. Answer question 3 (the coin flip) "
                        "to take into account how strongly you wish to avoid a high-cost year.")

        stage("", "Why this deductible?",
              f"What you gain and what you risk compared with CHF {num(ref)}.")
        # One card, one row per point: label | figure | explanation (a statement-like list)
        rows = [("gain", *gain), ("risk", *risk)]
        if payoff is not None:
            rows.append(("pay", "When it pays off", payoff[0], payoff[1]))
        k, _, txt = attitude
        status = {"risk": "Changes the result", "gain": "Same result", "todo": "Not yet included"}[k]
        rows.append((f"att {k}", "Your attitude to risk", status, txt))
        st.markdown('<div class="why2">' + "".join(
            f'<div class="wrow {k}"><div class="wlab">{lab}</div><div class="wfig">{fig}</div><div class="wtxt">{txt}</div></div>'
            for k, lab, fig, txt in rows) + "</div>", unsafe_allow_html=True)
        if row["small_sample"]:
            st.warning(f"Only {num(row['n'])} persons in the FOPH data share your profile; these figures are "
                       "therefore less reliable.")


        # ---------------------------------------------------------------------------
        # 2. How robust is this recommendation?
        # ---------------------------------------------------------------------------
        stage("", "How robust is this recommendation?",
              "A single question only roughly measures your attitude to risk, so we check whether "
              "a different answer would change the recommendation.")
        robust_box = st.container(key="robust_box")
        c1, c2 = robust_box.columns([1.6, 1], gap="large", vertical_alignment="center")
        pos = lambda x: 100 * (min(max(x, 1000), 2000) - 1000) / 1000
        with c1:
            segs = ""
            px = pos(w)
            LABEL = 11          # approximate label width, in % of the track
            for i, F in enumerate(bests):
                col = BAND[DEDUCTIBLES_ADULT[::-1].index(F)]
                width = pos(edges[i + 1]) - pos(edges[i])
                mine = edges[i] <= w < edges[i + 1] or (i == len(bests) - 1 and w >= edges[i])
                L, R = pos(edges[i]), pos(edges[i + 1])
                place, show = "", width >= 9
                if show and L < px < R and abs(px - (L + R) / 2) < LABEL / 2 + 1:      # the line would cross the label
                    if px - L >= LABEL + 2:
                        place = f"justify-content:flex-start;padding-left:{(px - L - LABEL) / 2:.2f}%;"
                    elif R - px >= LABEL + 2:
                        place = f"justify-content:flex-end;padding-right:{(R - px - LABEL) / 2:.2f}%;"
                    else:
                        show = False
                segs += (f'<div class="seg{" mine" if mine else ""}" style="left:{L:.2f}%;width:{width:.2f}%;{place}'
                         f'background:{col};color:{"white" if BAND.index(col) < 3 else INK}" '
                         f'title="Answers {num(edges[i])}–{num(edges[i + 1])}: CHF {num(F)} recommended">'
                         + (f"CHF {num(F)}" if show else "") + "</div>")
            anchor = "left" if px < 12 else ("right" if px > 88 else "center")
            ticks = "".join(f'<span style="left:{pos(t):.0f}%">{num(t)}</span>' for t in range(1000, 2001, 200))
            st.markdown(f"""<div class="bandviz">
    <div class="bv-title">Recommended deductible for each answer to the coin-flip question</div>
    <div class="bv-track">{segs}<div class="pin {anchor}" style="left:{px:.2f}%"><div class="pinlab">Your answer
    <b>{chf(w)}</b></div></div></div>
    <div class="bv-ticks">{ticks}</div>
    <div class="bv-axis">Answer to the coin-flip question (CHF): the further right, the more you dislike risk</div>
    </div>""", unsafe_allow_html=True)
        with c2:
            if not alternatives:
                st.markdown(f'<div class="verdict good"><div class="vk">Verdict</div><div class="vt">Clear choice</div>'
                            f'<div class="vx">The recommendation remains <b>CHF {num(rec)}</b> for any answer between '
                            f'{live('v1', chf(band[0]))} and {live('v2', chf(band[1]))}.</div><div class="vx">It is not affected by the '
                            f'imprecision of the FOPH cost ranges.</div></div>', unsafe_allow_html=True)
            else:
                items = "".join(f"<li>{reason}.</li>" for _, reason in doubts)
                alt_names = [f"CHF {num(x)}" for x in alternatives]
                alt_txt = alt_names[0] if len(alt_names) == 1 else ", ".join(alt_names[:-1]) + " and " + alt_names[-1]
                st.markdown(f'<div class="verdict close"><div class="vk">Verdict</div><div class="vt">Close call</div>'
                            f'<div class="vx"><b>CHF {num(rec)}</b> is recommended, but {alt_txt} '
                            f'{"is a close alternative" if len(alternatives) == 1 else "are close alternatives"}:</div>'
                            f'<ul>{items}</ul></div>', unsafe_allow_html=True)


    # ---------------------------------------------------------------------------
    # 3. The six deductibles side by side (optional budget first)
    # ---------------------------------------------------------------------------
    stage("", "Compare all six deductibles",
          "For a closer look: a higher deductible lowers the premium but increases the share of medical costs you "
          "pay yourself.", level="detail")

    with st.container(key="budget_box"):
        b1, b2 = st.columns([1, 1.4], gap="large", vertical_alignment="center")
        with b1:
            budget = st.number_input("Annual budget (optional)",
                                     help="Total you can spend on health in a year: premium + out-of-pocket costs.",
                                     min_value=0, value=None, step=100,
                                     placeholder="Amount in CHF, e.g. 8000")
        with b2:
            if budget is None:
                st.caption("Enter an amount to see, for each deductible, the chance of exceeding it. "
                           "It does not affect the recommendation.")
            elif premiums[rec] >= budget:
                st.markdown(f'<div class="callout amber">With the CHF {num(rec)} deductible, the premium alone '
                            f'({live('b1', chf(premiums[rec]))}) already exceeds {chf(budget)}.</div>', unsafe_allow_html=True)
            elif worst[rec] <= budget:
                st.markdown(f'<div class="callout good">With the recommended CHF {num(rec)} deductible, your annual cost '
                            f'can never exceed {chf(budget)}: even the worst possible year ({live('b2', chf(worst[rec]))}) fits '
                            f'within this budget.</div>', unsafe_allow_html=True)
            else:
                lo, hi = budget_exceed_bounds(rec, premiums[rec], p, budget)
                st.markdown(f'<div class="callout">With the recommended CHF {num(rec)} deductible, the probability that '
                            f'your annual cost exceeds {chf(budget)} is <b>{live('b3', pct_range(lo, hi))}</b>.</div>',
                            unsafe_allow_html=True)

    top = max(worst.values())
    cards = []
    for F in DEDUCTIBLES_ADULT:
        is_rec = F == rec
        if is_rec:
            vs = "Our recommendation"
        elif answered:      # the recommendation minimises the risk-adjusted cost: compare on that basis
            vs = f"Risk-adjusted cost {chf(ce[F] - ce[rec])} higher than recommended"
        else:               # risk-neutral: the recommendation minimises the expected cost
            vs = f"Expected cost {chf(ec[F] - ec[rec])} higher than recommended"
        ce_row = (f'<div class="dline"><span>Risk-adjusted</span><b>{live(f'c{F}c', chf(ce[F]))}</b></div>'
                  f'<div class="dbar ce"><div style="width:{100 * ce[F] / top:.1f}%"></div></div>'
                  if answered else "")
        extra = ""
        if budget is not None:
            lo, hi = budget_exceed_bounds(F, premiums[F], p, budget)
            if premiums[F] >= budget:
                risk_txt = "Always"            # the premium alone already exceeds the budget
            elif worst[F] <= budget:
                risk_txt = "Never"             # even the worst possible year fits in the budget
            else:
                risk_txt = pct_range(lo, hi)
            extra = (f'<div class="dline"><span>Above budget</span><b>{live(f'c{F}b', risk_txt)}</b></div>')
        cards.append(f"""
        <div class="dcard{' rec' if is_rec else ''}">
          {'<div class="dtag">Recommended</div>' if is_rec else ''}
          <div class="dname">CHF {num(F)}</div>
          <div class="dprem">Premium<br><b>{live(f'c{F}p', chf(premiums[F] / 12))}</b> per month</div>
          <div class="dline"><span>Average year</span><b>{live(f'c{F}e', chf(ec[F]))}</b></div>
          <div class="dbar"><div style="width:{100 * ec[F] / top:.1f}%"></div></div>
          <div class="dline"><span>Worst year</span><b>{live(f'c{F}w', chf(worst[F]))}</b></div>
          <div class="dbar worst"><div style="width:{100 * worst[F] / top:.1f}%"></div></div>
          {ce_row}
          {extra}
          <div class="dvs">{vs}</div>
        </div>""")
    html = "".join(line.strip() for card in cards for line in card.splitlines())   # no blank lines in the HTML
    key = [(NAVY, "Average year:", "premium + average out-of-pocket costs", ""),
           (AMBER, "Worst year:", "premium + full deductible + maximum co-payment (CHF 700)", "")]
    if answered:
        key.append((MIDBLUE, "Risk-adjusted:", "the lowest is recommended",
                    "The certain annual amount you would consider equivalent to the deductible, given your attitude "
                    "to risk. It is not an amount you pay."))
    if budget is not None:
        key.append((MUTED, "Above budget:", f"probability that annual costs exceed {chf(budget)}",
                    "Given as a range because the FOPH data report medical costs in brackets. Always: the premium "
                    "alone exceeds the budget. Never: even the worst year fits within it."))
    st.markdown('<div class="dkey">' + "".join(
        f'<span class="k"><span class="sw" style="background:{c}"></span><b>{t}</b>&nbsp;{d}'
        + (f'<span class="itip">i<span class="tip">{tip}</span></span>' if tip else "") + '</span>'
        for c, t, d, tip in key) + '</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="dgrid">{html}</div>', unsafe_allow_html=True)
    st.caption("Not included: the hospital contribution of CHF 15 per day and services not covered by basic "
               "insurance.")

    st.markdown('<div class="footer">Data: Federal Office of Public Health (FOPH): premiums 2027 and medical '
                'costs per insured person 2025 (EFIND).</div>',
                unsafe_allow_html=True)



# ---------------------------------------------------------------------------
# Page 2 - Data & Assumptions: sources, assumptions and limitations (same text as app.py)
# ---------------------------------------------------------------------------
def data_and_assumptions():
    st.title("Data & Assumptions")
    st.markdown("""
### Sources
- Premiums: FOPH, *Health insurance premiums*, opendata.swiss, file Prämien_CH (premium year 2027).
- Insurer names: FOPH, *Verzeichnis der zugelassenen Krankenversicherer* (October 2026).
- Premium regions: annex of the FDHA ordinance on premium regions (SR 832.106), status 1 January 2026.
- Medical costs: FOPH, EFIND 2025, Table 3.6 (gross costs per insured person by age, sex,
  hospitalisation and PCG).
- Long-term conditions: FOPH, list of pharmaceutical cost groups (PCG list), Annex 1 of the VORA-EDI,
  version applicable to risk equalisation 2025.

### Main assumptions and limitations
- Costs are grouped in nine brackets; the main results use each bracket's midpoint, and the ranges show
  what happens at the bracket limits.
- You are treated like the average person with your profile. Medical costs are from 2025, premiums from 2027.
- People with high deductibles often do not submit small bills, and healthier people choose high
  deductibles, so the cost data partly reflect the deductibles people already chose.
- The cost formula ignores the daily hospital contribution and the higher co-payment on some medicines.
- The medical cost data are not split by insurance model. Treatment prices are the same in every model,
  but going through a family doctor or telmed service first may reduce the care you use a little, so for
  these models the tool may slightly overstate the costs you pay yourself.
- The medication question approximates the official PCG status, which depends on the exact medicines
  and number of doses bought.
- Risk aversion is measured with one question, which is why the switching points are shown.
""")


# ---------------------------------------------------------------------------
# Navigation: buttons at the top of the page
# ---------------------------------------------------------------------------
page = st.navigation([st.Page(home, title="Home", icon=":material/home:", default=True),
                      st.Page(data_and_assumptions, title="Data & Assumptions",
                              icon=":material/description:")],
                     position="top")
page.run()