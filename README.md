# Deduce Your Deductible

An interactive tool that helps an adult living in Switzerland choose a basic health insurance deductible
(CHF 300, 500, 1'000, 1'500, 2'000 or 2'500).

It compares the six deductibles using:
- the 2027 premiums of the user's insurer;
- FOPH data on medical costs for people with the same profile;
- the user's attitude to risk.

It then recommends a deductible and checks how robust that recommendation is.

## How to run it

Requirements: Python 3.12 or later.

```bash
cd swiss-health-insurance-dashboard
pip install -r requirements.txt
streamlit run src/app2.py
```

The app opens in your browser at http://localhost:8501. The cleaned data files are already in `data/clean/`,
so no other step is needed.

## How to use it

1. **About you:** choose your age group and sex, and say whether last year you had a hospital stay of three or
   more nights or long-term medication.
2. **Your insurance:** choose your canton, municipality, insurance model, insurer and, if you need it,
   accident cover.
3. **Your attitude to risk:** answer the coin-flip question. Leave it at CHF 1'000 to compare the deductibles
   on average cost only.

The page updates as soon as an answer changes. It shows:
- the recommended deductible;
- why it is recommended (what you gain, what you risk at most, and when it pays off);
- how robust the recommendation is;
- a comparison of all six deductibles, with an optional annual budget.

The **Data & Assumptions** page lists the sources and the limitations of the tool.

## Project structure

```
data/raw/      original FOPH files (Excel)
data/clean/    cleaned CSV files read by the app
src/app2.py    the app (interface)
src/model.py   the calculations: expected cost, certainty equivalent, switching points, robustness
src/data.py    reading and cleaning the raw files
src/app.py     earlier version of the interface
```

## Data sources

- **Premiums 2027:** FOPH, *Health insurance premiums*, opendata.swiss, file `Praemien_CH.xlsx`.
  The premiums in this file are monthly, in CHF.
- **Medical costs 2025:** FOPH, EFIND 2025, Table 3.6. It gives the gross costs per insured person by age,
  sex, hospitalisation and pharmaceutical cost group.
- **Premium regions:** annex of the FDHA ordinance on premium regions (SR 832.106), status 1 January 2026.
- **Insurer names:** FOPH, list of approved health insurers (October 2026).

## Limitations

The tool treats you like the average person with your profile, and it covers adults only. Do not rely on it
if you already expect a large medical expense, such as a planned operation or a pregnancy. See the
**Data & Assumptions** page for the full list.

## Attribution

Code was written by Sohom Das and Erin Anzallo, with the help of AI tools like Claude Code.
