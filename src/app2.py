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
AMBER, AMBER_DARK = "#D9822B", "#9A4F12"     # "risk side": worst year, user's answer
INK, MUTED, GRID, PAGE = "#1F2328", "#5F6368", "#E3E8EF", "#F4F6FA"
GOOD = "#2E7D4F"
BAND = ["#13306A", "#2A5592", "#3D7DC0", "#76A3D4", "#A9C6E6", "#D6E4F4"]   # CHF 2'500 ... 300

# This app's own theme, set for this server process only, so app.py and the shared
# .streamlit/config.toml are left untouched. The theme reaches the browser at the start of a run,
# hence one rerun the very first time.
THEME = {"theme.primaryColor": NAVY, "theme.backgroundColor": PAGE,
         "theme.secondaryBackgroundColor": "#E9EEF6", "theme.textColor": INK}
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
        font=dict(family="Source Sans Pro, Helvetica Neue, Arial, sans-serif", size=13, color=INK),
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
.block-container {{ padding-top: 1.2rem; max-width: 1240px; }}
h1, h2, h3 {{ color: {NAVY}; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Title banner */
.banner {{ background: linear-gradient(120deg, {NAVY} 0%, #1E4E92 55%, {MIDBLUE} 100%);
          border-radius: 20px; padding: 2rem 2.2rem 1.8rem 2.2rem; color: white; margin-bottom: 1.2rem;
          box-shadow: 0 10px 30px rgba(19,48,106,.18); }}
.banner h1 {{ color: white; font-size: 2.9rem; font-weight: 800; letter-spacing: -.01em;
             margin: 0 0 .35rem 0; padding: 0; line-height: 1.1; }}
.banner .tagline {{ color: white; font-size: 1.3rem; font-weight: 600; margin: 0 0 .5rem 0; }}
.banner p {{ color: #DCE6F3; margin: 0; font-size: 1.02rem; max-width: 820px; }}

/* Input cards (keyed containers) */
.st-key-card_you, .st-key-card_ins, .st-key-card_risk {{
  background: white; border-radius: 18px; padding: 1.1rem 1.2rem 1rem 1.2rem; min-height: 420px;
  box-shadow: 0 4px 18px rgba(19,48,106,.07); border-top: 5px solid {MIDBLUE}; }}
.st-key-card_ins {{ border-top-color: {NAVY}; }}
.st-key-card_risk {{ border-top-color: {AMBER}; }}
.card-title {{ font-size: 1.1rem; font-weight: 700; color: {NAVY}; margin-bottom: .1rem;
              display: flex; align-items: center; }}
.step {{ display: inline-flex; align-items: center; justify-content: center; width: 1.65rem; height: 1.65rem;
        border-radius: 50%; background: {NAVY}; color: white; font-size: .9rem; font-weight: 700;
        margin-right: .55rem; }}
.st-key-card_you .step {{ background: {MIDBLUE}; }}
.st-key-card_risk .step {{ background: {AMBER}; }}
[data-testid="stTooltipContent"]:has(ul) {{ max-height: 80vh !important; min-width: 560px; }}
[data-testid="stTooltipContent"] ul {{ column-count: 2; column-gap: 2rem; margin: 0; padding: 0 0 .8rem 0;
                                     list-style: none; }}
[data-testid="stTooltipContent"] li {{ break-inside: avoid; margin: 0 0 .1rem 0; font-size: .86rem; }}
.pcg-list {{ font-size: .82rem; line-height: 1.3; color: {INK}; }}
.pcg-list p {{ margin: 0 0 .4rem 0; color: {MUTED}; }}
.pcg-list ul {{ columns: 2; column-gap: 1rem; margin: 0; padding-left: 1rem; }}
.pcg-list li {{ break-inside: avoid; margin: 0 0 .15rem 0; }}
.hint {{ color: {MUTED}; font-size: .84rem; line-height: 1.45; background: {PALE};
        border-radius: 10px; padding: .55rem .75rem; margin-top: .2rem; }}
.card-sub {{ color: {MUTED}; font-size: .87rem; margin-bottom: .4rem; }}
.persona {{ border-radius: 12px; padding: .55rem .8rem; color: white; font-weight: 600; font-size: .95rem;
            margin-bottom: 1rem; }}

/* Selected choices (pills, Woman/Man): filled dark blue so the selection is obvious */
button[aria-checked="true"], button[aria-pressed="true"] {{
  background: {NAVY} !important; border-color: {NAVY} !important; color: white !important; }}
button[aria-checked="true"] *, button[aria-pressed="true"] * {{
  color: white !important; }}
button[aria-checked="false"]:hover, button[aria-pressed="false"]:hover {{
  border-color: {MIDBLUE} !important; color: {NAVY} !important; }}
.persona span {{ display:block; font-weight: 400; font-size: .83rem; opacity: .92; }}

/* Section titles */
.section {{ font-size: 1.55rem; font-weight: 800; color: {NAVY}; margin: 2rem 0 .2rem 0; }}
.section-sub {{ color: {MUTED}; font-size: .98rem; margin-bottom: .8rem; }}

/* Result blocks */
.hero {{ background: linear-gradient(135deg, {NAVY} 0%, #234C8C 100%); color: white; border-radius: 18px;
        padding: 1.4rem 1.6rem; min-height: 175px; box-shadow: 0 10px 26px rgba(19,48,106,.2); }}
.eyebrow {{ font-size: .76rem; letter-spacing: .09em; text-transform: uppercase; font-weight: 700; color: {LIGHT}; }}
.hero .big {{ font-size: 3rem; font-weight: 800; line-height: 1.05; margin: .25rem 0 .35rem 0; }}
.hero .sub {{ color: #DCE6F3; font-size: .98rem; }}
.hero .one {{ display: flex; gap: .3rem; white-space: nowrap; font-size: .92rem; }}
.hero .one .ins {{ overflow: hidden; text-overflow: ellipsis; min-width: 0; }}
.hero .one .prem {{ flex-shrink: 0; }}
.hero .alt {{ color: #DCE6F3; font-size: .88rem; margin-top: .7rem; padding-top: .55rem;
             border-top: 1px solid rgba(255,255,255,.22); }}
.hero .alt b {{ color: white; }}
.badge {{ display: inline-block; border-radius: 999px; padding: .28rem .8rem; font-size: .86rem;
         font-weight: 700; margin-top: .9rem; }}
.badge.good {{ background: #DDF1E4; color: {GOOD}; }}
.badge.close {{ background: #FFE9CF; color: {AMBER_DARK}; }}
.badge.info {{ background: rgba(255,255,255,.16); color: white; }}
.tile {{ background: white; border-radius: 16px; padding: 1rem 1.1rem; min-height: 175px;
        box-shadow: 0 4px 16px rgba(19,48,106,.07); border-left: 5px solid {MIDBLUE}; }}
.tile.worst {{ border-left-color: {AMBER}; }}
.tile.third {{ border-left-color: {NAVY}; }}
.tile .label {{ color: {MUTED}; font-size: .85rem; font-weight: 700; text-transform: uppercase;
               letter-spacing: .05em; }}
.tile .value {{ color: {INK}; font-size: 1.75rem; font-weight: 800; margin: .3rem 0; }}
.tile .note {{ color: {MUTED}; font-size: .88rem; line-height: 1.4; }}
.why {{ background: white; border-radius: 16px; padding: 1.1rem 1.4rem .7rem 1.4rem; margin-top: 1rem;
       box-shadow: 0 4px 16px rgba(19,48,106,.06); }}
.why .head {{ font-weight: 700; color: {NAVY}; font-size: 1.05rem; }}
.why ul {{ margin: .5rem 0 0 0; padding-left: 0; list-style: none; }}
.why li {{ margin-bottom: .6rem; padding-left: 1.4rem; position: relative; }}
.why li::before {{ content: ""; position: absolute; left: .15rem; top: .5rem; width: .6rem; height: .6rem;
                  border-radius: 50%; background: {MIDBLUE}; }}
.why li.risk::before {{ background: {AMBER}; }}
.callout {{ background: {PALE}; border-left: 4px solid {MIDBLUE}; border-radius: 10px; padding: .8rem 1rem;
           color: {INK}; margin: .2rem 0 .6rem 0; }}
.callout.good {{ background: #EAF6EE; border-left-color: {GOOD}; }}
.callout.amber {{ background: #FFF4E6; border-left-color: {AMBER}; }}
.dlegend {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: .4rem 1.5rem;
           margin: 1.1rem 0 0 0; font-size: .9rem; color: {MUTED}; }}
.dlegend b {{ color: {INK}; }}
.dlegend .sw {{ display: inline-block; width: 1.4rem; height: 6px; border-radius: 3px; margin-right: .45rem;
               vertical-align: middle; }}
.dgrid {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: .7rem; margin: 1rem 0 .5rem 0; }}
@media (max-width: 1100px) {{ .dgrid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@media (max-width: 640px) {{ .dgrid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.dcard {{ background: white; border-radius: 16px; padding: .8rem .85rem .9rem .85rem; border: 2px solid transparent;
         box-shadow: 0 4px 16px rgba(19,48,106,.07); }}
.dcard.rec {{ border-color: {NAVY}; box-shadow: 0 8px 24px rgba(19,48,106,.18); }}
.dtag {{ font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: white;
        background: {NAVY}; border-radius: 999px; display: inline-block; padding: .1rem .6rem; }}
.dcard:not(.rec) .dtag {{ background: transparent; }}
.dname {{ font-size: 1.45rem; font-weight: 800; color: {NAVY}; margin: .35rem 0 .1rem 0; }}
.dprem {{ color: {MUTED}; font-size: .82rem; line-height: 1.35; margin-bottom: .7rem; }}
.dprem b {{ color: {INK}; font-size: .95rem; }}
.dline {{ display: flex; justify-content: space-between; gap: .3rem; font-size: .84rem; color: {INK}; margin-top: .45rem; }}
.dline span {{ color: {MUTED}; }}
.dline b {{ white-space: nowrap; }}
.dbar {{ height: 7px; background: {GRID}; border-radius: 4px; margin-top: .25rem; overflow: hidden; }}
.dbar div {{ height: 100%; background: {NAVY}; border-radius: 4px; }}
.dbar.worst div {{ background: {AMBER}; }}
.dbar.ce div {{ background: {MIDBLUE}; }}
.dvs {{ margin-top: .8rem; padding-top: .6rem; border-top: 1px solid {GRID}; font-size: .82rem; color: {MUTED}; }}
.dcard.rec .dvs {{ color: {NAVY}; font-weight: 700; }}
.st-key-budget_box {{ background: white; border-radius: 16px; padding: 1rem 1.2rem;
                     box-shadow: 0 4px 16px rgba(19,48,106,.06); }}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{ background: white; border-radius: 14px; }}
.footer {{ color: {MUTED}; font-size: .82rem; margin-top: 2.2rem; border-top: 1px solid {GRID}; padding-top: .8rem; }}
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


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.markdown("""
<div class="banner">
  <h1>Deduce Your Deductible</h1>
  <div class="tagline">Which health insurance deductible should you choose?</div>
  <p>This tool compares the six deductibles available to adults, based on your profile, your insurance and
  your attitude to risk. It uses official FOPH data on premiums and medical costs, and indicates how robust
  the recommendation is.</p>
</div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Inputs: three cards side by side
# ---------------------------------------------------------------------------
col_you, col_ins, col_risk = st.columns([1, 1.15, 1.05], gap="medium")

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
        with st.expander("Which conditions count as long-term?"):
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
        st.markdown(f'<div class="persona" style="background:{colour}">{persona}<span>{detail}</span></div>',
                    unsafe_allow_html=True)
        st.caption("There is no right or wrong answer. An answer of CHF 1'000 indicates indifference to "
                   "risk; the higher the amount, the stronger your preference for avoiding it.")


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
    doubts.append((other, f"an answer of {chf(t['w_star'])} or more (instead of {chf(w)}) would lead to a "
                          f"recommendation of CHF {num(other)}" if t["w_star"] > w else
                          f"an answer below {chf(t['w_star'])} (instead of {chf(w)}) would lead to a "
                          f"recommendation of CHF {num(other)}"))
for alt in sorted({best_low, best_high} - {rec}):
    doubts.append((alt, f"the FOPH data report medical costs in ranges (e.g. CHF 1'000–2'000); depending on "
                        f"the exact amounts within these ranges, CHF {num(alt)} could be preferable"))
if rec == best_avg:
    for F, (lo, hi) in diff_rec.items():
        if hi >= 0 and F not in {d[0] for d in doubts}:
            doubts.append((F, f"CHF {num(F)} could have an expected cost up to {chf(hi)} lower per year, "
                              "as the FOPH data report medical costs in ranges rather than exact amounts"))
alternatives = sorted({d[0] for d in doubts})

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
st.markdown('<div class="section">Our recommendation</div>', unsafe_allow_html=True)

badge = ('<span class="badge close">Close call: see details below</span>' if alternatives
         else '<span class="badge good">Clear choice</span>')
if not answered:
    badge += ' <span class="badge info">Based on expected cost only</span>'

ce_line = (f'<div class="sub" style="margin-top:.45rem">Risk-adjusted cost {chf(ce[rec])}</div>'
           if answered else "")

# When the risk-adjusted recommendation differs from the lowest expected cost, say so explicitly
differs = answered and rec != best_avg
eyebrow = ("Given your level of risk tolerance, we recommend:" if differs else "Recommended deductible")
alt_line = (f'<div class="alt">But the deductible with the lowest expected cost is: <b>{chf(best_avg)}</b> '
            f'(expected cost {chf(ec[rec] - ec[best_avg])} lower)</div>' if differs else "")

left, right = st.columns([1.05, 1.7], gap="medium")
with left:
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">{eyebrow}</div>
      <div class="big">CHF {num(rec)}</div>
      <div class="sub one"><span class="ins" title="{name_of(insurer)}">with {name_of(insurer)}</span>
      <span class="prem">· {chf(premiums[rec] / 12)} per month ({chf(premiums[rec])} per year)</span></div>
      {ce_line}
      {alt_line}
      {badge}
    </div>""", unsafe_allow_html=True)
with right:
    ref = 300 if rec != 300 else 2500
    d_avg = ec[rec] - ec[ref]
    t1, t2, t3 = st.columns(3)
    t1.markdown(f"""<div class="tile"><div class="label">Typical year</div>
        <div class="value">{chf(ec[rec])}</div>
        <div class="note">Premium + average out-of-pocket costs.<br>
        <b>{chf(abs(d_avg))} {"lower" if d_avg < 0 else "higher"}</b> than with CHF {num(ref)}.</div></div>""",
                unsafe_allow_html=True)
    t2.markdown(f"""<div class="tile worst"><div class="label">Worst possible year</div>
        <div class="value">{chf(worst[rec])}</div>
        <div class="note">Premium + full deductible + CHF 700.</div></div>""",
                unsafe_allow_html=True)
    if rec != 300:
        t3.markdown(f"""<div class="tile third"><div class="label">Premium saved</div>
            <div class="value">{chf(premiums[300] - premiums[rec])}</div>
            <div class="note">Per year, compared with CHF 300.</div></div>""",
                    unsafe_allow_html=True)
    else:
        t3.markdown(f"""<div class="tile third"><div class="label">Price of protection</div>
            <div class="value">{chf(premiums[300] - premiums[2500])}</div>
            <div class="note">Extra premium per year, compared with CHF 2'500.</div></div>""",
                    unsafe_allow_html=True)

# Why this deductible? (one break-even sentence, from the cost formula for known bills)
why = []
lo_F, hi_F = min(rec, ref), max(rec, ref)
M_be = break_even(lo_F, hi_F)
if rec != 300:
    why.append(("", f"<b>If you remain healthy</b>, your premiums are {chf(premiums[300] - premiums[rec])} "
                        f"lower per year than with the minimum deductible (CHF 300)."))
    why.append(("risk", f"<b>In case of serious illness</b>, your annual cost is at most "
                       f"{chf(worst[rec] - worst[300])} higher than with CHF 300, since the co-payment (10% of "
                       f"costs beyond the deductible) is capped at CHF 700."))
else:
    why.append(("risk", f"<b>CHF 300 offers the best protection</b>: your maximum annual cost is "
                        f"{chf(worst[300])}, compared with {chf(worst[2500])} with a CHF 2'500 deductible."))
if M_be is not None:
    lo_share, hi_share = float(np.sum(p[m.LOWER > M_be])), float(np.sum(p[m.UPPER > M_be]))
    why.append(("", f"<b>A CHF {num(lo_F)} deductible only becomes advantageous</b> if your medical costs "
                        f"exceed {chf(M_be)} in the year, which is the case for {pct_range(lo_share, hi_share)} "
                        f"of insured persons with your profile."))
why.append(("", f"<b>Insured persons with your profile</b> (same age group, sex and health status: "
                    f"{num(row['n'])} persons in the FOPH data): {100 * (1 - share_above(p, 500)):.0f}% had medical costs "
                    f"below CHF 500 over the year, {100 * share_above(p, 2000):.0f}% more than CHF 2'000 and "
                    f"{100 * share_above(p, 5000):.0f}% more than CHF 5'000."))
if answered and rec != best_avg:
    why.append(("risk", f"<b>Given your aversion to risk</b>, CHF {num(rec)} is recommended rather than "
                    f"CHF {num(best_avg)}: its expected cost is {chf(ec[rec] - ec[best_avg])} higher per year, "
                    f"but its maximum annual cost is {chf(worst[best_avg] - worst[rec])} lower. Taking your "
                    f"attitude to risk into account, it has the lowest risk-adjusted cost "
                    f"({chf(ce[rec])}, against {chf(ce[best_avg])} for CHF {num(best_avg)})."))
elif answered:
    why.append(("risk", "<b>Your attitude to risk does not change the recommendation</b>: the deductible with "
                    "the lowest expected cost is also the most suitable for your risk profile."))
else:
    why.append(("risk", "<b>The coin-flip question (step 3) has not been answered yet</b>: the recommendation is "
                    "currently based on expected cost only."))
st.markdown('<div class="why"><div class="head">Why this deductible?</div><ul>'
            + "".join(f'<li class="{c}">{x}</li>' for c, x in why) + "</ul></div>",
            unsafe_allow_html=True)
if row["small_sample"]:
    st.warning(f"Only {num(row['n'])} persons in the FOPH data share your profile; these figures are "
               "therefore less reliable.")


# ---------------------------------------------------------------------------
# 2. How robust is this recommendation?
# ---------------------------------------------------------------------------
st.markdown('<div class="section">How robust is this recommendation?</div>'
            '<div class="section-sub">A single question provides only an approximate measure of your attitude '
            'to risk. We therefore check whether a different answer would change the recommendation.</div>',
            unsafe_allow_html=True)
c1, c2 = st.columns([1.6, 1], gap="large")
with c1:
    fig = go.Figure()
    for i, F in enumerate(bests):
        col = BAND[DEDUCTIBLES_ADULT[::-1].index(F)]
        fig.add_trace(go.Bar(
            y=[""], x=[edges[i + 1] - edges[i]], base=edges[i], orientation="h",
            marker=dict(color=col, line=dict(color="white", width=2)),
            text=f"CHF {num(F)}", textposition="inside", insidetextanchor="middle", textangle=0,
            textfont=dict(color="white" if BAND.index(col) < 3 else INK, size=13),
            hovertemplate=f"Answers {num(edges[i])}–{num(edges[i + 1])}: CHF {num(F)} recommended<extra></extra>"))
    fig.add_vline(x=w, line=dict(color=AMBER, width=4))
    fig.add_annotation(x=w, y=1, yref="paper", yanchor="bottom", showarrow=False,
                       xanchor="left" if w < 1150 else ("right" if w > 1850 else "center"),
                       text=f"<b>Your answer: {chf(w)}</b>", font=dict(color=AMBER_DARK, size=13))
    fig.update_layout(barmode="stack", bargap=0.1, uniformtext=dict(minsize=11, mode="hide"))
    fig.update_xaxes(title="Answer to the coin-flip question (CHF)", range=[1000, 2000], tickformat=",")
    st.plotly_chart(style(fig, height=200, legend=False), config=PLOT_CFG)
    st.caption("Each block shows the recommended deductible for the corresponding answer to the coin-flip "
               "question. The orange line marks your answer.")
with c2:
    if not alternatives:
        st.markdown(f'<div class="callout good"><b>Clear choice.</b> The recommendation remains the same for '
                    f'any answer between {chf(band[0])} and {chf(band[1])}, and is not affected by the '
                    f'imprecision of the FOPH cost ranges.</div>', unsafe_allow_html=True)
    else:
        items = "".join(f"<li>{reason}.</li>" for _, reason in doubts)
        st.markdown(f'<div class="callout amber"><b>Close call.</b> CHF {num(rec)} and '
                    f'{" / ".join("CHF " + num(x) for x in alternatives)} are '
                    f'{"both" if len(alternatives) == 1 else "all"} reasonable choices:'
                    f'<ul style="margin:.4rem 0 0 0">{items}</ul></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. The six deductibles side by side (optional budget first)
# ---------------------------------------------------------------------------
st.markdown('<div class="section">Compare all six deductibles</div>'
            '<div class="section-sub">A higher deductible lowers the premium but increases the share of '
            'medical costs you pay yourself.</div>', unsafe_allow_html=True)

with st.container(key="budget_box"):
    b1, b2 = st.columns([1, 1.4], gap="large", vertical_alignment="center")
    with b1:
        budget = st.number_input("Optional: annual health budget in CHF (premium + out-of-pocket costs)",
                                 min_value=0, value=None, step=100,
                                 placeholder="Amount in CHF, e.g. 8000")
    with b2:
        if budget is None:
            st.caption("Enter an amount to display, for each deductible, the probability that your annual "
                       "cost exceeds it. This information does not affect the recommendation.")
        elif premiums[rec] >= budget:
            st.markdown(f'<div class="callout amber">With the CHF {num(rec)} deductible, the premium alone '
                        f'({chf(premiums[rec])}) already exceeds {chf(budget)}.</div>', unsafe_allow_html=True)
        elif worst[rec] <= budget:
            st.markdown(f'<div class="callout good">With the recommended CHF {num(rec)} deductible, your annual cost '
                        f'can never exceed {chf(budget)}: even the worst possible year ({chf(worst[rec])}) fits '
                        f'within this budget.</div>', unsafe_allow_html=True)
        else:
            lo, hi = budget_exceed_bounds(rec, premiums[rec], p, budget)
            st.markdown(f'<div class="callout">With the recommended CHF {num(rec)} deductible, the probability that '
                        f'your annual cost exceeds {chf(budget)} is <b>{pct_range(lo, hi)}</b>.</div>',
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
    ce_row = (f'<div class="dline"><span>Risk-adjusted</span><b>{chf(ce[F])}</b></div>'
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
        extra = (f'<div class="dline"><span>Above budget</span><b>{risk_txt}</b></div>')
    cards.append(f"""
    <div class="dcard{' rec' if is_rec else ''}">
      <div class="dtag">{'Recommended' if is_rec else '&nbsp;'}</div>
      <div class="dname">CHF {num(F)}</div>
      <div class="dprem">Premium<br><b>{chf(premiums[F] / 12)}</b> per month</div>
      <div class="dline"><span>Typical year</span><b>{chf(ec[F])}</b></div>
      <div class="dbar"><div style="width:{100 * ec[F] / top:.1f}%"></div></div>
      <div class="dline"><span>Worst year</span><b>{chf(worst[F])}</b></div>
      <div class="dbar worst"><div style="width:{100 * worst[F] / top:.1f}%"></div></div>
      {ce_row}
      {extra}
      <div class="dvs">{vs}</div>
    </div>""")
html = "".join(line.strip() for card in cards for line in card.splitlines())   # no blank lines in the HTML
legend = [(NAVY, "Typical year", "expected annual cost (premium plus expected out-of-pocket costs, based on "
                                 "insured persons with your profile)."),
          (AMBER, "Worst year", "maximum annual cost in case of serious illness (premium, full deductible and "
                                "CHF 700 co-payment cap).")]
if answered:
    legend.append((MIDBLUE, "Risk-adjusted cost", "the certain annual amount you would consider equivalent to "
                                                  "this deductible, given your attitude to risk. It is not an "
                                                  "amount you pay; the recommended deductible has the lowest one."))
if budget is not None:
    legend.append((MUTED, "Above budget", f"chance that your total annual cost exceeds your budget of "
                                          f"{chf(budget)}. It is given as a range because the FOPH data only "
                                          f"report medical costs in brackets (e.g. CHF 500–1'000). \"Always\": "
                                          f"the premium alone exceeds the budget; \"Never\": even the worst "
                                          f"year fits within it."))
st.markdown('<div class="dlegend">' + "".join(
    f'<div><span class="sw" style="background:{c}"></span><b>{t}</b>: {d}</div>' for c, t, d in legend)
    + '</div>', unsafe_allow_html=True)
st.markdown(f'<div class="dgrid">{html}</div>', unsafe_allow_html=True)
st.caption("Not included: the hospital contribution of CHF 15 per day and services not covered by basic "
           "insurance.")

st.markdown('<div class="footer">Data: Federal Office of Public Health (FOPH): premiums 2027 and medical '
            'costs per insured person 2025 (EFIND).</div>',
            unsafe_allow_html=True)

