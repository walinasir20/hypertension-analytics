"""
Hypertension Patterns Explorer — Streamlit decision-support & education tool.

Run from the repository root:
    streamlit run app/streamlit_app.py

This application shows POPULATION-LEVEL patterns in an anonymised clinic
dataset. It is NOT a diagnostic tool and does not estimate risk for
individual patients.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import load_clean
from src.analysis import prevalence_with_ci

DATA_PATH = ROOT / "data" / "hypertension_dataset_5000.csv"
MIN_GROUP = 30
HTN_COLORS = {"No": "#4C9BE8", "Yes": "#E8684C"}

st.set_page_config(page_title="Hypertension Patterns Explorer", page_icon="🩺", layout="wide")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_data
def get_data() -> pd.DataFrame:
    df = load_clean(DATA_PATH)
    df["Sleep_Band"] = pd.cut(df["Sleep_Hours"], [0, 5.999, 8, 24], labels=["<6 h", "6–8 h", ">8 h"])
    df["Central_Obesity_Label"] = np.where(df["Central_Obesity"] == 1, "Central obesity", "Normal waist")
    return df


df_all = get_data()
OVERALL = df_all["HTN"].mean() * 100

CATEGORICAL_FACTORS = {
    "Age band": "Age_Band",
    "Sex": "Gender",
    "Salt intake": "Salt_Intake",
    "Physical activity": "Physical_Activity",
    "Alcohol consumption": "Alcohol_Consumption",
    "Smoking status": "Smoking_Status",
    "Stress level": "Stress_Level",
    "Sleep duration": "Sleep_Band",
    "Family history of hypertension": "Family_History_HTN",
    "BMI category (WHO)": "BMI_Category",
    "Central obesity (waist)": "Central_Obesity_Label",
    "Fasting glucose category": "Glucose_Category",
    "Lifestyle risk group (0–6 count)": "Lifestyle_Risk_Group",
}
NUMERIC_FACTORS = {
    "Age (years)": "Age",
    "BMI (kg/m²)": "BMI",
    "Waist circumference (cm)": "Waist_Circumference_cm",
    "Sleep (hours)": "Sleep_Hours",
    "Fasting glucose (mg/dL)": "Fasting_Glucose_mg_dL",
    "Total cholesterol (mg/dL)": "Cholesterol_mg_dL",
    "Creatinine (mg/dL)": "Creatinine_mg_dL",
}
MODIFIABLE = {"Salt_Intake", "Physical_Activity", "Alcohol_Consumption", "Smoking_Status",
              "Stress_Level", "Sleep_Band", "Lifestyle_Risk_Group", "BMI_Category",
              "Central_Obesity_Label"}


def prevalence_chart(data: pd.DataFrame, col: str, title: str):
    """Bar chart of HTN prevalence per category with 95% CI and the clinic average."""
    t = prevalence_with_ci(data, col).reset_index()
    t[col] = t[col].astype(str)
    t = t[t["n"] > 0]
    fig = go.Figure(go.Bar(
        x=t[col], y=t["prevalence_%"],
        marker_color=["#E8684C" if n >= MIN_GROUP else "#CCCCCC" for n in t["n"]],
        error_y=dict(type="data", symmetric=False,
                     array=t["ci_high"] - t["prevalence_%"],
                     arrayminus=t["prevalence_%"] - t["ci_low"]),
        text=[f"{p:.0f}%<br>n={n}" for p, n in zip(t["prevalence_%"], t["n"])],
        textposition="outside",
        hovertemplate="%{x}<br>Prevalence: %{y:.1f}%<extra></extra>",
    ))
    fig.add_hline(y=OVERALL, line_dash="dash", line_color="grey",
                  annotation_text=f"Clinic average {OVERALL:.0f}%", annotation_position="top left")
    fig.update_layout(title=title, yaxis_title="Patients with hypertension (%)",
                      yaxis_range=[0, min(100, t["ci_high"].max() + 20)],
                      height=430, margin=dict(t=60, b=40))
    return fig, t


def small_group_note(t: pd.DataFrame, col: str):
    small = t.loc[t["n"] < MIN_GROUP, col].tolist()
    if small:
        st.caption(f"⚠️ Grey bars: fewer than {MIN_GROUP} patients ({', '.join(small)}). "
                   "Percentages for groups this small can't be trusted.")


# --------------------------------------------------------------------------
# Sidebar: navigation + population filters
# --------------------------------------------------------------------------
st.sidebar.title("🩺 Hypertension Patterns")
page = st.sidebar.radio("Section", ["1 · Population overview", "2 · Explore risk factors",
                                    "3 · Key findings", "About & limitations"])

st.sidebar.markdown("---")
st.sidebar.subheader("Focus on a patient group")
age_rng = st.sidebar.slider("Age range", 18, 90, (18, 90))
sexes = st.sidebar.multiselect("Sex", ["Female", "Male"], default=["Female", "Male"])
fam = st.sidebar.selectbox("Family history of hypertension", ["All", "Yes", "No"])

df = df_all[(df_all["Age"].between(*age_rng)) & (df_all["Gender"].astype(str).isin(sexes))]
if fam != "All":
    df = df[df["Family_History_HTN"].astype(str) == fam]
st.sidebar.metric("Patients in selection", f"{len(df):,}", f"of {len(df_all):,}", delta_color="off")
st.sidebar.markdown("---")
st.sidebar.caption("A teaching and decision-support tool. It shows patterns across our patients, "
                   "so please don't use it to diagnose or predict hypertension in any one person.")

st.info("ℹ️ This tool shows **patterns across our clinic population**. It isn't a diagnostic "
        "test, and it shouldn't be used to judge an individual patient's risk.", icon="🩺")

if len(df) < MIN_GROUP:
    st.warning(f"Your filters only pick out {len(df)} patients, which is too few to show a reliable "
               "pattern. Try widening the age range or including more groups.")
    st.stop()


# --------------------------------------------------------------------------
# Page 1: Population overview
# --------------------------------------------------------------------------
if page.startswith("1"):
    st.title("What is our patient population like?")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Patients", f"{len(df):,}")
    c2.metric("With hypertension", f"{df['HTN'].mean() * 100:.1f}%",
              f"{df['HTN'].mean() * 100 - OVERALL:+.1f} pts vs clinic" if len(df) < len(df_all) else None)
    c3.metric("Median age", f"{df['Age'].median():.0f} yrs")
    c4.metric("Female / male", f"{(df['Gender'] == 'Female').mean() * 100:.0f}% / "
                               f"{(df['Gender'] == 'Male').mean() * 100:.0f}%")
    c5.metric("Overweight or obese", f"{(df['BMI'] >= 25).mean() * 100:.0f}%")

    left, right = st.columns(2)
    with left:
        t = prevalence_with_ci(df, ["Age_Band", "Gender"]).reset_index()
        t["Age_Band"] = t["Age_Band"].astype(str)
        fig = px.line(t, x="Age_Band", y="prevalence_%", color="Gender", markers=True,
                      error_y=t["ci_high"] - t["prevalence_%"],
                      error_y_minus=t["prevalence_%"] - t["ci_low"],
                      color_discrete_map={"Female": "#B86BC9", "Male": "#3A7BBF"},
                      labels={"prevalence_%": "Patients with hypertension (%)", "Age_Band": "Age band"},
                      title="Hypertension climbs steeply with age, and men are higher at every age")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        cat = df["BP_Category"].value_counts().reindex(
            ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"]).fillna(0)
        fig = px.bar(x=cat.index, y=cat.values / len(df) * 100,
                     color=cat.index, color_discrete_sequence=["#9CC5A1", "#F2D06B", "#F2A66D", "#E8684C"],
                     labels={"x": "", "y": "% of patients"}, title="Blood-pressure category (ACC/AHA 2017)")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key characteristics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Family history of HTN", f"{(df['Family_History_HTN'] == 'Yes').mean() * 100:.0f}%")
    k2.metric("High / very high salt", f"{df['Salt_Intake'].isin(['High', 'Very High']).mean() * 100:.0f}%")
    k3.metric("Sedentary", f"{(df['Physical_Activity'] == 'Sedentary').mean() * 100:.0f}%")
    k4.metric("Impaired or diabetic-range glucose",
              f"{(df['Glucose_Category'] != 'Normal').mean() * 100:.0f}%")

    with st.expander("📋 Data notes: worth a read before you start exploring", expanded=True):
        st.markdown(f"""
- **What we mean by 'hypertension':** a systolic reading of 130 or more, **or** a diastolic of 80 or more
  (the US ACC/AHA 2017 definition), apparently from a single reading. UK NICE guidance (NG136) uses
  **140/90** in clinic and confirms with ambulatory or home monitoring, so this dataset labels **more**
  patients as hypertensive than a UK practice would.
- **Blood pressure is the outcome here, not a risk factor.** That's why you won't see it listed as a
  'cause' anywhere in this tool.
- **Alcohol:** 27% of records were blank, and there was no 'None' option to choose. Those patients behave
  like non-drinkers (they have less hypertension at every age), so I've treated the blanks as **'None'**.
- **Other gaps (1–4% per variable)** were filled using the median for that patient's sex and age group.
  I found no duplicates or impossible values, and no patients were removed.
- Lab values are in **mg/dL** (US units). For reference, glucose 100 mg/dL is about 5.6 mmol/L, and
  creatinine 1.0 mg/dL is about 88 µmol/L.
""")


# --------------------------------------------------------------------------
# Page 2: Explore risk factors
# --------------------------------------------------------------------------
elif page.startswith("2"):
    st.title("How do patient characteristics relate to hypertension?")
    tab1, tab2, tab3 = st.tabs(["One factor at a time", "Compare two groups", "Age × lifestyle"])

    with tab1:
        kind = st.radio("Type of factor", ["Category (e.g. salt intake)", "Measurement (e.g. BMI)"],
                        horizontal=True)
        if kind.startswith("Category"):
            label = st.selectbox("Choose a factor", list(CATEGORICAL_FACTORS), index=2)
            col = CATEGORICAL_FACTORS[label]
            fig, t = prevalence_chart(df, col, f"Hypertension by {label.lower()}")
            st.plotly_chart(fig, use_container_width=True)
            small_group_note(t, col)
            big = t[t["n"] >= MIN_GROUP]
            if len(big) >= 2:
                hi, lo = big.loc[big["prevalence_%"].idxmax()], big.loc[big["prevalence_%"].idxmin()]
                st.markdown(f"**How to read this:** in your selection, hypertension is most common in "
                            f"**{hi[col]}** ({hi['prevalence_%']:.0f}%) and least common in **{lo[col]}** "
                            f"({lo['prevalence_%']:.0f}%). The error bars show the 95% confidence interval, "
                            "so if two bars overlap, the gap between them could just be chance.")
            st.caption("🟢 A modifiable factor, so a possible focus for lifestyle advice."
                       if col in MODIFIABLE else "Not something a patient can change, or a clinical measure.")
        else:
            label = st.selectbox("Choose a measurement", list(NUMERIC_FACTORS))
            col = NUMERIC_FACTORS[label]
            fig = px.box(df, x="Hypertension", y=col, color="Hypertension", points=False,
                         category_orders={"Hypertension": ["No", "Yes"]},
                         color_discrete_map=HTN_COLORS, labels={col: label},
                         title=f"{label}: patients with vs without hypertension")
            st.plotly_chart(fig, use_container_width=True)
            med = df.groupby("Hypertension")[col].median()
            st.markdown(f"**Median {label.lower()}:** {med.get('Yes', np.nan):.1f} with hypertension vs "
                        f"{med.get('No', np.nan):.1f} without. Each box covers the middle 50% of patients.")

    with tab2:
        st.markdown("Pick two groups and see how their hypertension rates compare.")
        factor_label = st.selectbox("Compare by", list(CATEGORICAL_FACTORS), index=3, key="cmp")
        col = CATEGORICAL_FACTORS[factor_label]
        levels = [str(x) for x in df[col].dropna().unique()]
        levels = sorted(levels, key=lambda x: list(map(str, df_all[col].cat.categories)).index(x)
                        if hasattr(df_all[col], "cat") else x)
        a_col, b_col = st.columns(2)
        grp_a = a_col.multiselect("Group A", levels, default=levels[:1])
        grp_b = b_col.multiselect("Group B", levels, default=levels[-1:])
        if grp_a and grp_b and not set(grp_a) & set(grp_b):
            A = df[df[col].astype(str).isin(grp_a)]
            B = df[df[col].astype(str).isin(grp_b)]
            ra, rb = A["HTN"].mean() * 100, B["HTN"].mean() * 100
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Group A (n={len(A):,})", f"{ra:.1f}%")
            m2.metric(f"Group B (n={len(B):,})", f"{rb:.1f}%")
            m3.metric("Difference (B − A)", f"{rb - ra:+.1f} pts")
            comp = pd.concat([A.assign(Group="A: " + ", ".join(grp_a)),
                              B.assign(Group="B: " + ", ".join(grp_b))])
            prof = comp.groupby("Group").agg(**{
                "Median age": ("Age", "median"), "% male": ("Gender", lambda s: (s == "Male").mean() * 100),
                "Median BMI": ("BMI", "median"),
                "% family history": ("Family_History_HTN", lambda s: (s == "Yes").mean() * 100)}).round(1)
            st.markdown("**Are the two groups alike in other ways?** Differences in age or sex can account for "
                        "part of a gap. Former smokers, for example, are much older than current smokers.")
            st.dataframe(prof, use_container_width=True)
            if min(len(A), len(B)) < MIN_GROUP:
                st.warning("One of the groups has fewer than 30 patients, so take this comparison with a pinch of salt.")
        else:
            st.info("Choose at least one category for each group, and make sure the two groups don't share any.")

    with tab3:
        st.markdown("How do the **number of modifiable lifestyle risks** and **age** work together? "
                    "I've counted these risks: high salt, sedentary, heavy alcohol, current smoking, high stress and sleeping under 6 h.")
        piv = df.pivot_table(index="Age_Band", columns="Lifestyle_Risk_Group", values="HTN",
                             aggfunc="mean", observed=True) * 100
        cnt = df.pivot_table(index="Age_Band", columns="Lifestyle_Risk_Group", values="HTN",
                             aggfunc="size", observed=True)
        text = piv.round(0).astype("Int64").astype(str) + "%<br>n=" + cnt.astype("Int64").astype(str)
        fig = go.Figure(go.Heatmap(z=piv.values, x=[str(c) for c in piv.columns],
                                   y=[str(i) for i in piv.index], text=text.values,
                                   texttemplate="%{text}", colorscale="Reds", zmin=0, zmax=100,
                                   colorbar=dict(title="% HTN")))
        fig.update_layout(title="Hypertension (%) by age band and lifestyle risk group",
                          xaxis_title="Lifestyle risk group", yaxis_title="Age band", height=420)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("Try comparing the **top-right** and **bottom-left** cells. Younger patients with many "
                    "lifestyle risks can have hypertension rates close to those of much older patients with few.")


# --------------------------------------------------------------------------
# Page 3: Key findings
# --------------------------------------------------------------------------
elif page.startswith("3"):
    st.title("Key findings")
    st.caption("These figures are worked out from your current selection. Each one is an association in this dataset, not proof of cause.")

    st.subheader("1 · Salt and physical activity have the strongest links of anything patients can change")
    c1, c2 = st.columns(2)
    c1.plotly_chart(prevalence_chart(df, "Salt_Intake", "By salt intake")[0], use_container_width=True)
    c2.plotly_chart(prevalence_chart(df, "Physical_Activity", "By physical activity")[0], use_container_width=True)
    st.markdown("Hypertension roughly **triples** from low to very high salt, and from active to sedentary. "
                "Both links stay strong even after allowing for age, sex and other factors. *Keep in mind that lifestyle is self-reported.*")

    st.subheader("2 · Lifestyle risks add up")
    fig, _ = prevalence_chart(df[df["Lifestyle_Risk_Score"] <= 5], "Lifestyle_Risk_Score",
                              "By number of modifiable lifestyle risks (0–5)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("Each extra lifestyle risk goes with roughly **10 percentage points** more hypertension. "
                "Head to *Explore → Age × lifestyle* to see how that stacks up against age.")

    st.subheader("3 · Age and sex: the male excess shrinks with age")
    t = prevalence_with_ci(df, ["Age_Band", "Gender"])["prevalence_%"].unstack()
    st.dataframe(t.style.format("{:.1f}%"), use_container_width=True)
    st.markdown("Men have more hypertension at every age, but the gap narrows after 60, which fits with blood pressure "
                "rising in women after the menopause. Younger men are a group that tends to be missed by screening.")

    st.subheader("4 · Hypertension clusters with metabolic markers")
    st.plotly_chart(prevalence_chart(df, "Glucose_Category", "By fasting glucose category")[0],
                    use_container_width=True)
    st.markdown("Patients with impaired fasting glucose have much more hypertension, which is a good prompt to "
                "check glucose and kidney function whenever BP is raised.")

    st.subheader("5 · Beware simple comparisons")
    st.markdown("At first glance, former smokers seem to have *more* hypertension than current smokers. But they are "
                "on average **11 years older**, and once you compare people of the same age the oddity goes away. "
                "It's always worth checking age before drawing conclusions from a single chart.")


# --------------------------------------------------------------------------
# About & limitations
# --------------------------------------------------------------------------
else:
    st.title("About this tool and its limitations")
    st.markdown("""
**Purpose.** This tool is meant to help GPs and practice nurses see which patient characteristics go
along with hypertension in our clinic population. It can support patient education and help decide
where to focus screening and lifestyle advice.

**What this tool is not.** It isn't a diagnostic test and it doesn't estimate any individual patient's
risk. It shouldn't replace clinical judgement or validated tools such as QRISK3 or NICE NG136.

**Limitations**
- The data are cross-sectional, so they show associations, not causes. Patients who've already been
  diagnosed may have changed their behaviour.
- Hypertension is defined using the US 130/80 threshold, apparently from a single reading.
- Lifestyle answers are self-reported and fairly coarse, and I assumed alcohol blanks meant 'None'.
- Some important factors (ethnicity, medication, deprivation, diet quality) aren't recorded.
- Small filtered groups give unstable percentages, so groups under 30 patients are greyed out.
""")
