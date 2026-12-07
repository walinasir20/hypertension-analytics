# Hypertension Risk Analytics and Decision-Support Application

CMP7005 Programming for Data Analysis — PRAC1

**Student name:** Muhammad Wali Nasir  
**Student ID:** st20351201  
**Repository:** https://github.com/walinasir20/Hypertension---Analytics

This project looks at 5,000 anonymised primary-care patient records to find out which demographic,
lifestyle and clinical factors go along with hypertension. It has two parts: a documented Jupyter
notebook with the analysis, and an interactive Streamlit tool for GPs and practice nurses.

> The application shows **population-level patterns** only. It is not a diagnostic tool and does
> not estimate risk for individual patients.

## Repository structure

```
Hypertension---Analytics/
├── data/
│   └── hypertension_dataset_5000.csv      # raw dataset (unchanged)
├── notebooks/
│   └── hypertension_analysis.ipynb        # Tasks 1, 2a–2c and 4 (all outputs visible)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                   # loading, auditing, cleaning, feature engineering
│   └── analysis.py                        # statistics (effect sizes, CIs) and plotting helpers
├── app/
│   └── streamlit_app.py                   # Task 3 application
├── reports/figures/                       # exported charts (optional)
├── requirements.txt
└── README.md
```

The notebook and the app both import `src/preprocessing.py`, so they always use the same cleaned data.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Notebook (run from the notebooks/ folder so relative paths resolve)
jupyter notebook notebooks/hypertension_analysis.ipynb

# Streamlit app (run from the repository root)
streamlit run app/streamlit_app.py
```

## Key data-handling decisions

| Decision | Reason |
|---|---|
| Systolic, diastolic and `BP_Category` excluded from risk-factor analysis | The label is exactly SBP ≥130 or DBP ≥80 (ACC/AHA 2017), so these variables *are* the outcome (target leakage) |
| Alcohol blanks (27%) recoded to `"None"` | There is no "None" level, and blanks have the lowest hypertension rate in every age band, consistent with non-drinkers |
| Numeric gaps (1–4%) filled with the median for each sex × age-band group | Robust to skew; respects sex and age differences in creatinine, waist, glucose and cholesterol |
| No scaling or normalisation | Required by the brief; keeps clinical units interpretable |
| Outliers kept | Plausible and clinically important extremes |

## Headline findings

1. Salt intake and physical inactivity show the strongest modifiable gradients (≈18% → 54% and 19% → 49%).
2. Lifestyle risks accumulate: adults aged 18–39 with 4+ risks (41%) match over-60s with 0–1 risks (42%).
3. Prevalence rises steeply with age; men are higher at every age, but the gap narrows after 60.
4. Hypertension clusters with impaired fasting glucose, cholesterol and creatinine.
5. The apparent "former smoker" excess is age confounding (adjusted OR ≈ 1.0).

## Version control

The project is tracked with Git, with a descriptive message on each commit. Run `git log --oneline`
to see the history.

## Data

Anonymised dataset supplied via Moodle for CMP7005 (5,000 records, 18 variables).
