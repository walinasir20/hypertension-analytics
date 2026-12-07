"""
analysis.py
-----------
Reusable statistical and plotting helpers for the hypertension EDA.
Effect sizes are reported alongside p-values because with n = 5,000
almost any difference is 'significant'; the effect size tells us whether
it is clinically meaningful.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

HTN_PALETTE = {"No": "#4C9BE8", "Yes": "#E8684C"}
sns.set_theme(style="whitegrid", context="notebook")


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Cramér's V effect size for association between two categorical variables."""
    ct = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.values.sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    """Cohen's d (pooled SD) for the difference in means between two groups."""
    a, b = a.dropna(), b.dropna()
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled)


def categorical_association_table(df: pd.DataFrame, cols: list[str],
                                  target: str = "Hypertension") -> pd.DataFrame:
    """Chi-square test + Cramér's V + range of HTN prevalence for each categorical factor."""
    rows = []
    for c in cols:
        ct = pd.crosstab(df[c], df[target])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        rates = df.groupby(c, observed=True)["HTN"].mean() * 100
        rows.append({
            "factor": c, "chi2": round(chi2, 1), "dof": dof, "p_value": f"{p:.1e}",
            "cramers_v": round(cramers_v(df[c], df[target]), 3),
            "lowest_rate_%": f"{rates.min():.1f} ({rates.idxmin()})",
            "highest_rate_%": f"{rates.max():.1f} ({rates.idxmax()})",
        })
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)


def numeric_comparison_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Median by HTN group, Mann-Whitney U test and Cohen's d for numeric variables."""
    rows = []
    for c in cols:
        yes = df.loc[df["HTN"] == 1, c]
        no = df.loc[df["HTN"] == 0, c]
        u, p = stats.mannwhitneyu(yes, no)
        rows.append({
            "variable": c, "median_HTN": round(yes.median(), 2),
            "median_noHTN": round(no.median(), 2), "mann_whitney_p": f"{p:.1e}",
            "cohens_d": round(cohens_d(yes, no), 2),
        })
    return pd.DataFrame(rows).sort_values("cohens_d", key=abs, ascending=False).reset_index(drop=True)


def prevalence_with_ci(df: pd.DataFrame, by, z: float = 1.96) -> pd.DataFrame:
    """
    HTN prevalence (%) per group with a Wilson 95% confidence interval.
    Wilson is used instead of the simple Wald interval because it stays within
    0-100% and behaves well for small groups (e.g. underweight, n = 40).
    """
    g = df.groupby(by, observed=True)["HTN"].agg(["mean", "size"])
    p, n = g["mean"], g["size"]
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    g["prevalence_%"] = (p * 100).round(1)
    g["ci_low"] = ((centre - half) * 100).round(1)
    g["ci_high"] = ((centre + half) * 100).round(1)
    return g.drop(columns="mean").rename(columns={"size": "n"})


def interpret_v(v: float) -> str:
    """Conventional (Cohen) labels for Cramér's V with 1 degree-of-freedom-ish tables."""
    return "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_prevalence_bar(df: pd.DataFrame, col: str, ax=None, title: str | None = None,
                        overall: float | None = None, color: str = "#E8684C"):
    """Bar chart of HTN prevalence (%) per category with 95% CI error bars."""
    ax = ax or plt.gca()
    t = prevalence_with_ci(df, col).reset_index()
    x = t[col].astype(str)
    yerr = [t["prevalence_%"] - t["ci_low"], t["ci_high"] - t["prevalence_%"]]
    ax.bar(x, t["prevalence_%"], yerr=yerr, capsize=4, color=color, alpha=0.85)
    for i, (p, n) in enumerate(zip(t["prevalence_%"], t["n"])):
        ax.text(i, p + 4, f"{p:.0f}%\n(n={n})", ha="center", fontsize=8)
    if overall is not None:
        ax.axhline(overall, ls="--", color="grey", lw=1)
    ax.set_ylim(0, max(t["ci_high"]) + 15)
    ax.set_ylabel("Hypertension prevalence (%)")
    ax.set_xlabel("")
    ax.set_title(title or col.replace("_", " "))
    return ax


def plot_numeric_by_htn(df: pd.DataFrame, col: str, ax=None, title: str | None = None):
    """Violin + box plot of a numeric variable split by hypertension status."""
    ax = ax or plt.gca()
    sns.violinplot(data=df, x="Hypertension", y=col, hue="Hypertension", order=["No", "Yes"],
                   palette=HTN_PALETTE, inner="box", cut=0, ax=ax, legend=False)
    ax.set_title(title or col.replace("_", " "))
    ax.set_xlabel("Hypertension")
    return ax


def save(fig, name: str, folder: str = "../reports/figures"):
    """Save a figure for the README / presentation (silently skip if folder missing)."""
    try:
        fig.savefig(f"{folder}/{name}.png", dpi=120, bbox_inches="tight")
    except (FileNotFoundError, OSError):
        pass
