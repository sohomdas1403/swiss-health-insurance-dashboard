"""
Streamlit interface for the Swiss health insurance deductible tool.

Run with:   streamlit run app.py
Needs the clean files made by data.py:   data/clean/premiums_2027.csv, data/clean/expenses_2025.csv

All calculations are in model.py; this file only reads the inputs and shows the results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model as m
from data import BRACKET_LABELS, DEDUCTIBLES_ADULT, expense_distribution, premium_schedule

st.set_page_config(page_title="Deduce Your Deductible!", page_icon="🩺", layout="wide")

# Works whether app.py sits in the project folder or in src/
_HERE = Path(__file__).resolve().parent
DATA_DIR = next((d for d in [_HERE / "data" / "clean", _HERE.parent / "data" / "clean"] if d.exists()),
                _HERE.parent / "data" / "clean")
CHILD_AGES = ["00-05", "06-10", "11-15", "16-20"]   # not adults, or a mix (16-20): excluded
ROBUST_MARGIN_CHF = 100     # an answer closer than this to a switching point = "both defensible"

MODEL_LABELS = {
    "BASE": "Standard (free choice of doctor)",
    "PRAXIS": "Family doctor / HMO",
    "TEL_DIG": "Telmed / digital first",
    "FLEX": "Flexible model",
}
# FOPH list of pharmaceutical cost groups (PCG list 2025): the 34 groups
PCG_CONDITIONS = [
    "ADHD", "Addiction (excluding nicotine)", "Alzheimer's disease", "Asthma",
    "Autoimmune diseases", "Bipolar disorder", "Cancer", "Cancer, complex",
    "Central nervous system diseases (other than multiple sclerosis)", "Chronic pain (without opioids)",
    "COPD / severe asthma", "Crohn's disease / ulcerative colitis", "Cystic fibrosis / pancreatic enzymes",
    "Depression", "Diabetes, type 1", "Diabetes, type 2", "Epilepsy", "Glaucoma", "Growth disorders",
    "Heart disease", "High blood pressure", "High cholesterol", "HIV / AIDS",
    "Hormone-sensitive tumours", "Kidney disease", "Multiple sclerosis", "Neuropathic (nerve) pain",
    "Parkinson's disease", "Psoriasis", "Psychosis", "Pulmonary (arterial) hypertension",
    "Rheumatism", "Thyroid disease", "Transplants",
]
# Canton names as used locally (official language of each canton)
CANTON_NAMES = {
    "AG": "Aargau", "AI": "Appenzell Innerrhoden", "AR": "Appenzell Ausserrhoden", "BE": "Bern",
    "BL": "Basel-Landschaft", "BS": "Basel-Stadt", "FR": "Fribourg", "GE": "Genève", "GL": "Glarus",
    "GR": "Graubünden", "JU": "Jura", "LU": "Luzern", "NE": "Neuchâtel", "NW": "Nidwalden",
    "OW": "Obwalden", "SG": "St. Gallen", "SH": "Schaffhausen", "SO": "Solothurn", "SZ": "Schwyz",
    "TG": "Thurgau", "TI": "Ticino", "UR": "Uri", "VD": "Vaud", "VS": "Valais", "ZG": "Zug",
    "ZH": "Zürich",
}
# Default municipality per canton (the capital), for cantons with more than one premium region
CAPITALS = {"BE": "Bern", "BL": "Liestal", "FR": "Fribourg", "GR": "Chur", "LU": "Luzern",
            "SG": "St. Gallen", "SH": "Schaffhausen", "TI": "Bellinzona", "VD": "Lausanne",
            "VS": "Sion", "ZH": "Zürich"}
BLUE, ORANGE = "#257de0", "#f47230"                  # expected cost, perceived cost
BAND_COLOURS = ["#1a5fae", "#257de0", "#4e91e2", "#79aeea", "#a6caf2", "#cfe3f8"]  # 2500 ... 300


def chf(x):
    return f"CHF {x:,.0f}"


def black_text(fig):
    """Plotly charts: white background and black text (titles, axes, ticks, legend, hover)."""
    fig.update_layout(template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color="black"), title_font_color="black",
                      legend_font_color="black", hoverlabel=dict(font_color="black"))
    fig.update_xaxes(tickfont_color="black", title_font_color="black")
    fig.update_yaxes(tickfont_color="black", title_font_color="black")
    return fig


# Streamlit fades captions (60% opacity) and some labels: make them solid black. Disabled widgets keep
# their own greyed-out style, because only captions, metric labels and tab titles are targeted.
st.markdown("""
<style>
[data-testid="stCaptionContainer"] { opacity: 1 !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #000000 !important; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #000000 !important; }
button[data-baseweb="tab"] p { color: #000000 !important; }

/* Deep blue banner behind the page buttons at the top */
header[data-testid="stHeader"] { background-color: #0B3D91 !important; }
[data-testid="stTopNavLink"], [data-testid="stTopNavLink"] * { color: #FFFFFF !important; }
[data-testid="stTopNavLink"] { background-color: transparent !important; }
[data-testid="stTopNavLink"]:hover { background-color: rgba(255, 255, 255, 0.15) !important; }
[data-testid="stTopNavLink"][aria-current="page"] { background-color: rgba(255, 255, 255, 0.25) !important; }
header[data-testid="stHeader"] button, header[data-testid="stHeader"] button * { color: #FFFFFF !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data (loaded once, then reused on every rerun)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    premiums = pd.read_csv(DATA_DIR / "premiums_2027.csv")
    expenses = pd.read_csv(DATA_DIR / "expenses_2025.csv")
    expenses = expenses[~expenses.age.isin(CHILD_AGES)]
    # Insurer names: FOPH, list of authorised health insurers (October 2026). The premium file has codes only.
    insurers = pd.read_csv(DATA_DIR / "insurers_2026.csv")
    names = dict(zip(insurers.insurer_id, insurers.insurer_name))
    # Premium region of each municipality: FDHA ordinance on premium regions, annex (status 1 January 2026).
    # Only cantons with more than one region are listed; the others are one region (PR_REG_0).
    regions = pd.read_csv(DATA_DIR / "premium_regions_2026.csv")
    return premiums, expenses, names, regions


@st.cache_data
def thresholds_for(premium_items, p_tuple, values="mid"):
    """Cached wrapper: the switching points only change when the premiums or the profile change."""
    return m.critical_thresholds(dict(premium_items), np.array(p_tuple), values=values)


def budget_exceed_bounds(F, premium, p, budget):
    """Bounds on Pr(total cost > budget). C is increasing in M, so a bracket certainly exceeds
    the budget if its lowest expense does, and possibly does if its highest expense does."""
    low = float(np.sum(p[m.cost(F, m.LOWER, premium) > budget]))
    high = float(np.sum(p[m.cost(F, m.UPPER, premium) > budget]))
    return low, high


try:
    premiums_all, expenses, insurer_names, region_table = load_data()
except FileNotFoundError:
    st.error("The clean data files are missing. Run `python data.py` once to create them in data/clean/.")
    st.stop()


# ---------------------------------------------------------------------------
# Page 1 - Home: four steps at the top, results underneath
# ---------------------------------------------------------------------------
def home():
    # ---------------------------------------------------------------------------
    # Inputs: four steps at the top of the page, results underneath
    # ---------------------------------------------------------------------------
    st.title("Deduce Your Deductible!")
    st.caption("This is a dashboard to help you deduce your optimal deductible for Swiss basic health insurance, for adults. " \
               " All data used are from the Federal Office of Public Health (FOPH). Amounts are displayed in CHF per year. " \
               "To help us present the results most applicable to you, please answer the questions below as accurately as possible. The tool will then calculate your best deductible based on your profile, insurance options, and attitude to risk. " \
               "The results are approximate, and the tool does not replace professional advice.")

    with st.container(border=True):
        st.subheader("1. Your profile")
        c1, c2, c3 = st.columns(3)
        ages = sorted(expenses.age.unique(), key=lambda a: int(a[:2]))
        age = c1.selectbox("Age group", ages, index=ages.index("26-30"))
        sex = c2.radio("Sex", ["Male", "Female"], index=0, horizontal=True)
        c3.markdown(
            '<div style="font-size:14px; font-weight:400; line-height:1.4;">'
            'Hospitalised last year for at least three<br>consecutive nights?'
            '</div>',
            unsafe_allow_html=True)
        hospitalised = c3.checkbox("Yes")

        with st.expander("See the list of long-term conditions (FOPH pharmaceutical cost groups)"):
            half = (len(PCG_CONDITIONS) + 1) // 2
            left, right = st.columns(2)
            left.markdown("\n".join(f"- {c}" for c in PCG_CONDITIONS[:half]))
            right.markdown("\n".join(f"- {c}" for c in PCG_CONDITIONS[half:]))
            st.caption("Source: FOPH, list of pharmaceutical cost groups (PCG list), Annex 1 of the "
                       "VORA-EDI, version applicable to risk equalisation 2025.")
        pcg = st.checkbox(
            "In the past year, I took medication for at least about six months for one or more of "
            "the conditions listed above")

    with st.container(border=True):
        st.subheader("2. Your insurance")
        c1, c2, c3 = st.columns(3)
        canton_label = lambda c: f"{CANTON_NAMES.get(c, c)} ({c})"      # e.g. "Vaud (VD)"
        cantons = sorted(premiums_all.canton.unique(), key=canton_label)  # alphabetical by name
        canton = c1.selectbox("Canton", cantons, index=cantons.index("VD"), format_func=canton_label)
        # Premiums depend on the premium region, which is set by the municipality of residence.
        towns = region_table[region_table.canton == canton].sort_values("municipality")
        if towns.empty:                                    # canton with a single premium region
            region = "PR_REG_0"
            c2.selectbox("Municipality", ["N/A"], disabled=True,
                         help="This canton has a single premium region, so your municipality "
                              "does not affect your premium.")
        else:
            names_list = towns.municipality.tolist()
            default = names_list.index(CAPITALS[canton]) if CAPITALS.get(canton) in names_list else 0
            # The label shows the region of the current choice, so read that choice first
            # (one key per canton, so changing canton starts again from its capital).
            key = f"municipality_{canton}"
            current = st.session_state.get(key, names_list[default])
            if current not in names_list:
                current = names_list[default]
            region_nr = int(towns.loc[towns.municipality == current, "region"].iloc[0])
            town = c2.selectbox(f"Municipality (Premium Region {region_nr})", names_list,
                                index=names_list.index(current), key=key,
                                help="Your municipality of residence sets your premium region. "
                                     "Type to search.")
            region = f"PR_REG_{region_nr}"
        models = [k for k in MODEL_LABELS if k in premiums_all.model.unique()]
        model_type = c3.selectbox("Insurance model", models, format_func=MODEL_LABELS.get)

        c1, c2, c3 = st.columns(3)
        accident = c3.checkbox(
            "Include accident cover")
        age_class = "young_adult" if age == "21-25" else "adult"
        schedules = premium_schedule(premiums_all, canton, region, age_class, accident, model_type)
        if schedules.empty:
            st.error("No insurer offers all six deductibles for this combination. "
                     "Try another insurance model.")
            st.stop()

        # Insurer (company), then its tariff (product). Within one insurer, model and region,
        # every tariff name is unique, so the pair identifies exactly one premium schedule.
        name_of = lambda i: insurer_names.get(i, f"Insurer {i}")
        insurer_ids = sorted(schedules.index.get_level_values("insurer_id").unique(), key=name_of)
        by_p300 = schedules[300].groupby(level="insurer_id").min().sort_values()
        default_insurer = by_p300.index[len(by_p300) // 2]          # median insurer by premium
        insurer = c1.selectbox("Insurer", insurer_ids, index=insurer_ids.index(default_insurer),
                               format_func=name_of)
        own = schedules.xs(insurer, level="insurer_id", drop_level=False)
        keys = own.index.tolist()
        tariff_label = lambda name: MODEL_LABELS["BASE"] if name == "BASE" else name
        k = c2.selectbox("Tariff name", range(len(keys)), format_func=lambda j: tariff_label(keys[j][2]),
                         disabled=len(keys) == 1)
        tariff_key = keys[k]
        premiums = {F: float(schedules.loc[tariff_key, F]) for F in DEDUCTIBLES_ADULT}

    with st.container(border=True):
        st.subheader("3. How much risk are you willing to take?")
        st.markdown(
            "While we most certainly hope you stay healthy, we unfortunately cannot predict how sick you may "
            "get this year, or whether you will get sick at all. However, we can offer better recommendations based "
            "on how much risk you are comfortable with. To guage your risk tolerance, please consider the "
            "following situation.\n\n"
            "A fair coin is to be flipped with the outcome being tied to the following consequences. Heads, and "
            "you pay nothing at all. Tails, and you have to pay 2,000 CHF. However, you can choose to avoid "
            "this coin flip completely by paying a certain amount between 1,000–1,999 CHF. What is the highest "
            "amount you would be willing to pay to avoid the coin flip?")
        c1, _ = st.columns([1, 2])
        w = c1.number_input("Your answer (CHF)", min_value=1000, max_value=1999, value=None, step=25,
                            placeholder="Enter an amount between 1,000 and 1,999")

    with st.container(border=True):
        st.subheader("4. Budget")
        st.markdown("If you would like, we can compare each deductible with the most you can afford "
                    "to spend on healthcare in a year. The results will then show the chance "
                    "that your total cost (premium, deductible and co-payments) goes over that amount. If you would " \
                    "like to use this feature, please check the box and enter your yearly budget for premium + deductible + co-payments.")
        c1, c2 = st.columns([1, 2])
        use_budget = c1.checkbox("Compare with a yearly budget")
        budget = c2.number_input("Most you can spend in a year: premium + deductible + co-payments (CHF)",
                                 min_value=0, value=int(premiums[300]) + 1000, step=100,
                                 disabled=not use_budget)


    # The coin-flip box starts empty: wait for an answer before calculating anything
    if w is None:
        st.divider()
        st.info("Enter your answer to the coin-flip question in step 3 to see your results.")
        st.stop()

    # ---------------------------------------------------------------------------
    # Calculations (all in model.py)
    # ---------------------------------------------------------------------------
    p, row = expense_distribution(expenses, age, "femmes" if sex == "Female" else "hommes",
                                  hospitalised, pcg=pcg)
    a = m.a_from_answer(w)
    best_avg, ec = m.best_deductible(premiums, p, 0.0)
    best_you, ce = m.best_deductible(premiums, p, a)
    thresholds = thresholds_for(tuple(premiums.items()), tuple(p))
    robust = m.robustness(w, thresholds)
    best_low = m.best_deductible(premiums, p, a, "lower")[0]
    best_high = m.best_deductible(premiums, p, a, "upper")[0]
    # Exact check: bounds on E[C(best)] - E[C(F)] for every other deductible F, comparing both at the
    # same medical expenses. If the upper bound is not below 0, F may be just as cheap.
    diff = {F: m.difference_bounds(best_avg, F, premiums, p) for F in DEDUCTIBLES_ADULT if F != best_avg}
    close_calls = {F: (lo, hi) for F, (lo, hi) in diff.items() if hi >= 0}


    # ---------------------------------------------------------------------------
    # Main page
    # ---------------------------------------------------------------------------
    st.divider()
    st.header("Your results")

    if row["small_sample"]:
        st.warning(f"Only {int(row['n']):,} people in the data have this profile, "
                   "so its probabilities are less reliable.")

    c1, c2 = st.columns(2)
    c1.metric("Deductible with lowest expected cost", f"CHF {best_avg:,}",
              f"{ec[best_avg] - ec[300]:+,.0f} vs CHF 300 deductible", delta_color="inverse")
    for F, (lo, hi) in close_calls.items():
        c1.caption(f"CHF {F:,} may be just as cheap: depending on how bills are spread within the cost "
                   f"brackets, it could be up to {chf(hi)} cheaper or {chf(-lo)} more expensive per year.")
    c2.metric("Best deductible for your attitude to risk", f"CHF {best_you:,}")
    if best_you == best_avg:
        c2.caption("Same as the lowest expected cost: you do not need to pay extra to suit "
                   "your attitude to risk.")
    else:
        extra = ec[best_you] - ec[best_avg]
        worst_saving = (premiums[best_avg] + best_avg) - (premiums[best_you] + best_you)
        c2.caption(f"You pay {chf(extra)} more per year on average to reduce your risk: "
                   f"your worst possible year is {chf(worst_saving)} cheaper.")

    # How reliable is the recommendation?
    if robust is None:
        st.success(f"CHF {best_you:,} is the best choice for every answer between CHF 1,000 and 1,999.")
    else:
        t, dist = robust["nearest"], robust["distance_chf"]
        other = t["to"] if t["from"] == best_you else t["from"]
        if dist < ROBUST_MARGIN_CHF:
            st.warning(f"Your answer is only {chf(dist)} from the switching point at {chf(t['w_star'])}, "
                       f"so CHF {best_you:,} and CHF {other:,} are both defensible.")
        else:
            st.success(f"The nearest switching point is at {chf(t['w_star'])}, {chf(dist)} from your "
                       f"answer: the recommendation of CHF {best_you:,} is fairly reliable.")
    if best_low != best_you or best_high != best_you:
        st.info(f"Sensitivity to the cost brackets: if everyone sat at the bottom of their bracket the "
                f"best choice would be CHF {best_low:,}, at the top CHF {best_high:,}. "
                "Treat the recommendation as approximate.")

    tab_results, tab_switch, tab_exact, tab_data = st.tabs(
        ["Results", "When does the advice change?", "Exact check (expected cost)", "Medical costs of people like you"])

    # --- Results ---------------------------------------------------------------
    with tab_results:
        rows = []
        for F in DEDUCTIBLES_ADULT:
            lo, hi = m.expected_cost_bounds(F, premiums[F], p)
            r = {"Deductible": f"CHF {F:,}",
                 "Premium": premiums[F],
                 "Expected cost": ec[F],
                 "Expected cost range": f"{lo:,.0f} – {hi:,.0f}",
                 "Risk-adjusted cost": ce[F],
                 "Worst-Case Yearly Expense": premiums[F] + F + m.COPAY_CAP}
            if use_budget:
                plo, phi = budget_exceed_bounds(F, premiums[F], p, budget)
                r["Chance of exceeding budget"] = f"{100 * plo:.0f}% – {100 * phi:.0f}%"
            rows.append(r)
        table = pd.DataFrame(rows)
        money = {c: st.column_config.NumberColumn(c, format="%,.0f")
                 for c in ["Premium", "Expected cost", "Risk-adjusted cost", "Worst-Case Yearly Expense"]}
        st.dataframe(table, hide_index=True, column_config=money)
        st.caption(
            "- **Expected cost:** uses the midpoint of each cost bracket in the FOPH data.\n"
            "- **Expected cost range:** regardless of how people's expenses are distributed within each "
            "cost category defined by the FOPH, your expected cost falls within this range.\n"
            "- **Risk-adjusted cost:** this is not an amount you pay or are expected to pay, but your "
            "perceived cost of this option, accounting for risk and priced in CHF.\n"
            "- The deductible with the lowest risk-adjusted cost is the best one for your attitude to risk.\n"
            "- **Worst-Case Yearly Expense:** the highest yearly expense you may incur under basic "
            "insurance, excluding the daily hospital contribution and care that is not covered by "
            "basic insurance.")

        lows = np.array([m.expected_cost_bounds(F, premiums[F], p)[0] for F in DEDUCTIBLES_ADULT])
        highs = np.array([m.expected_cost_bounds(F, premiums[F], p)[1] for F in DEDUCTIBLES_ADULT])
        mids = np.array([ec[F] for F in DEDUCTIBLES_ADULT])
        x = DEDUCTIBLES_ADULT
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=mids, name="Expected cost", mode="lines+markers",
            line=dict(color=BLUE, width=2), marker=dict(size=9),
            error_y=dict(type="data", array=highs - mids, arrayminus=mids - lows, thickness=1.5, width=6),
            hovertemplate="Deductible CHF %{x:,}<br>Expected cost CHF %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=x, y=[ce[F] for F in DEDUCTIBLES_ADULT], name="Risk-adjusted cost (your attitude to risk)",
            mode="lines+markers", line=dict(color=ORANGE, width=2), marker=dict(size=9),
            hovertemplate="Deductible CHF %{x:,}<br>Risk-adjusted cost CHF %{y:,.0f}<extra></extra>"))
        fig.update_layout(
            title="Expected and risk-adjusted cost by deductible",
            xaxis=dict(title="Deductible (CHF)", tickvals=DEDUCTIBLES_ADULT, tickformat=","),
            yaxis_title="CHF per year", yaxis_tickformat=",",
            legend=dict(orientation="h", y=-0.25), margin=dict(t=50, b=10), hovermode="x unified")
        st.plotly_chart(black_text(fig), theme=None)

    # --- Switching points ------------------------------------------------------
    with tab_switch:
        st.markdown("One question only gives a rough idea of your risk aversion, so the tool finds the "
                    "answers at which the recommendation changes and shows where yours falls.")
        edges = [1000] + [t["w_star"] for t in thresholds] + [2000]
        bests = [best_avg] + [t["to"] for t in thresholds]
        fig2 = go.Figure()
        for k, F in enumerate(bests):
            colour = BAND_COLOURS[DEDUCTIBLES_ADULT[::-1].index(F)]
            fig2.add_trace(go.Bar(
                y=[""], x=[edges[k + 1] - edges[k]], base=edges[k], orientation="h",
                marker=dict(color=colour, line=dict(color="white", width=2)),
                name=f"CHF {F:,}", text=f"CHF {F:,}" if edges[k + 1] - edges[k] >= 60 else "",
                textposition="inside", insidetextanchor="middle", textangle=0,
                textfont=dict(color="white" if colour in BAND_COLOURS[:2] else "black"),
                hovertemplate=f"Answers {edges[k]:,.0f}–{edges[k + 1]:,.0f}: best CHF {F:,}<extra></extra>"))
        fig2.add_vline(x=w, line=dict(color=ORANGE, width=3),
                       annotation_text=f"Your answer: {chf(w)}", annotation_position="top",
                       annotation_font_color="black")
        fig2.update_layout(
            barmode="stack", showlegend=False, height=220, margin=dict(t=60, b=10),
            xaxis=dict(title="Answer to the coin-flip question (CHF)", range=[1000, 2000], tickformat=","),
            title="Best deductible for each possible answer")
        st.plotly_chart(black_text(fig2), theme=None)

        if thresholds:
            st.dataframe(pd.DataFrame([{
                "Switch": f"CHF {t['from']:,} → CHF {t['to']:,}",
                "If your answer is above (CHF)": f"{t['w_star']:,.0f}"} for t in thresholds]),
                hide_index=True)
        else:
            st.write(f"No switch: CHF {best_avg:,} is best for every answer.")

    # --- Exact check -----------------------------------------------------------
    with tab_exact:
        st.markdown(f"Does **CHF {best_avg:,}** keep the lowest expected cost whatever people spend inside "
                    "each bracket? Each row bounds the difference in expected cost against another "
                    "deductible, comparing both at the same medical expenses.")
        diff_rows = []
        for F, (lo, hi) in diff.items():
            verdict = "Always cheaper" if hi < 0 else ("Not certain" if lo < 0 else "Always more expensive")
            diff_rows.append({"Compared with": f"CHF {F:,}",
                              "Difference in expected cost (CHF)": f"{lo:+,.0f} to {hi:+,.0f}",
                              "Verdict": verdict})
        st.dataframe(pd.DataFrame(diff_rows), hide_index=True)

    # --- Medical costs of people like you ---------------------------------------
    with tab_data:
        st.markdown("**Your profile's medical cost distribution** (share of people in each bracket)")
        st.dataframe(pd.DataFrame({"Gross costs (CHF)": BRACKET_LABELS,
                                   "Share": [f"{100 * x:.2f}%" for x in p]}).T, hide_index=False)
        st.caption(f"Profile size in the data: {int(row['n']):,} people.")


# ---------------------------------------------------------------------------
# Page 2 - Data & Assumptions: sources, assumptions and limitations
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