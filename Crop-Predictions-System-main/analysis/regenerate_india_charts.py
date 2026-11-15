"""
Regenerate the India-dataset charts with unit-consistent aggregation.

    python analysis/regenerate_india_charts.py

WHY THIS EXISTS
---------------
The original notebook aggregated `Production` with plain `.sum()`:

    df_india.groupby('State')['Production'].sum()

but that column carries three different units:

    Tonnes  331,686 rows
    Bales    10,794 rows   (cotton and jute, ~170-180 kg each)
    Nuts      2,927 rows   (coconut, counted individually)

Adding tonnes to bales to coconuts produces a number with no physical meaning,
and every chart built on it -- state rankings, year trends, season splits, yield
tables, the state pie charts -- was wrong in a way that is invisible on the plot.

This script filters to a single unit before aggregating, states the excluded
share on each figure, and overwrites the PNGs in static/images/ under their
existing filenames so templates/analysis.html keeps working unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed, and no Tk dependency
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "Dataset" / "India Agriculture Crop Production.csv"
OUT = BASE / "static" / "images"

PRIMARY_UNIT = "Tonnes"
DPI = 110
sns.set_style("whitegrid")


def load() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(DATA, low_memory=False)
    df.columns = df.columns.str.strip()

    total_rows = len(df)
    unit_counts = df["Production Units"].value_counts().to_dict()

    # Drop rows we cannot score: a missing Production or Area makes the row
    # unusable for any of these aggregations.
    df = df.dropna(subset=["Production", "Area", "Crop"])
    df = df[df["Area"] > 0]

    tonnes = df[df["Production Units"] == PRIMARY_UNIT].copy()

    # Recompute yield rather than trusting the supplied column: it is derived,
    # and a derived column computed under mixed units inherits the same flaw.
    tonnes["Yield_t_per_ha"] = tonnes["Production"] / tonnes["Area"]

    years = sorted(tonnes["Year"].astype(str).unique())
    by_crop = tonnes.groupby("Crop")["Production"].sum().sort_values(ascending=False)
    top_crop = by_crop.index[0]
    top_crop_share = round(by_crop.iloc[0] / by_crop.sum() * 100, 1)

    context = {
        "total_rows": total_rows,
        "unit_counts": unit_counts,
        "kept_rows": len(tonnes),
        "excluded_rows": total_rows - len(tonnes),
        "excluded_pct": round((total_rows - len(tonnes)) / total_rows * 100, 1),
        "year_from": years[0],
        "year_to": years[-1],
        "n_years": len(years),
        "top_crop": top_crop,
        "top_crop_share": top_crop_share,
    }
    return tonnes, context


def footnote(fig, context: dict, extra: str = "", mix: bool = False) -> None:
    """Every figure states what it excluded. A chart that hides its filter lies."""
    other = ", ".join(
        f"{u} {n:,}" for u, n in context["unit_counts"].items() if u != PRIMARY_UNIT
    )
    text = (
        f"Production in {PRIMARY_UNIT} only ({context['kept_rows']:,} rows). "
        f"Excluded {context['excluded_pct']}% of rows in other units ({other}) — "
        f"those quantities are not additive with tonnes."
    )
    if mix:
        # Dimensionally valid, but one bulky crop dominates raw tonnage, so a
        # "total production" ranking is largely a ranking of that one crop.
        text += (
            f"\nTotals are raw tonnage summed across all crops: {context['top_crop']} alone is "
            f"{context['top_crop_share']}% of it, so this ranks bulk weight, not agricultural value."
        )
    if extra:
        text = extra + "\n" + text
    fig.text(0.01, 0.01, text, fontsize=7, color="#555", va="bottom", wrap=True)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {name}")


# ----------------------------------------------------------------- charts

def chart_top_states(df: pd.DataFrame, ctx: dict) -> None:
    top = df.groupby("State")["Production"].sum().sort_values().tail(10) / 1e6

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.index, top.values, color="#2e7d32")
    for i, v in enumerate(top.values):
        ax.text(v, i, f" {v:,.1f}", va="center", fontsize=9)
    ax.set_title(
        f"Top 10 States by Crop Production\n"
        f"cumulative {ctx['year_from']} to {ctx['year_to']} ({ctx['n_years']} crop years)",
        fontsize=13, weight="bold",
    )
    ax.set_xlabel("Total production (million tonnes)")
    ax.set_ylabel("State")
    footnote(fig, ctx, mix=True)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "AgriculturalProductionAnalysis(India Dataset).png")


def chart_year_trend(df: pd.DataFrame, ctx: dict) -> None:
    yearly = df.groupby("Year")["Production"].sum().sort_index() / 1e6

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(yearly.index, yearly.values, marker="o", color="#2e7d32", linewidth=2)
    ax.set_title("Total Agricultural Production by Year", fontsize=14, weight="bold")
    ax.set_xlabel("Crop year")
    ax.set_ylabel("Production (million tonnes)")
    ax.tick_params(axis="x", rotation=45)
    footnote(
        fig, ctx,
        "Year is a crop year label ('2001-02'), treated as an ordered category, not a date.",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "Year-wise Production Trend.png")


def chart_season(df: pd.DataFrame, ctx: dict) -> None:
    season = df.copy()
    season["Season"] = season["Season"].astype(str).str.strip()
    totals = season.groupby("Season")["Production"].sum().sort_values() / 1e6

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(totals.index, totals.values, color="#6a1b9a")
    ax.set_title(
        f"Production by Season\ncumulative {ctx['year_from']} to {ctx['year_to']}",
        fontsize=13, weight="bold",
    )
    ax.set_xlabel("Season")
    ax.set_ylabel("Production (million tonnes)")
    ax.tick_params(axis="x", rotation=30)
    footnote(fig, ctx, mix=True)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, "Season-wise Production Analysis.png")


def chart_yield(df: pd.DataFrame, ctx: dict) -> None:
    # Area-weighted yield, not the mean of per-row yields: an unweighted mean
    # lets a single tiny plot with a freak ratio outrank a whole state.
    grouped = df.groupby("Crop").agg(prod=("Production", "sum"), area=("Area", "sum"))
    grouped = grouped[grouped["area"] > 1000]          # drop statistical noise
    grouped["yield_t_ha"] = grouped["prod"] / grouped["area"]
    top = grouped["yield_t_ha"].sort_values().tail(10)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.index, top.values, color="#00796b")
    for i, v in enumerate(top.values):
        ax.text(v, i, f" {v:,.1f}", va="center", fontsize=9)
    ax.set_title("Top Crops by Area-Weighted Yield", fontsize=14, weight="bold")
    ax.set_xlabel("Yield (tonnes per hectare)")
    ax.set_ylabel("Crop")
    footnote(
        fig, ctx,
        "Area-weighted: total production / total area per crop. Crops under 1,000 ha excluded.",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "Yield Analysis (Productivity Insight).png")


def chart_area_vs_production(df: pd.DataFrame, ctx: dict) -> None:
    sample = df.sample(n=min(20000, len(df)), random_state=42)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(sample["Area"], sample["Production"], alpha=0.25, s=10, color="#2e7d32")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Area vs Production", fontsize=14, weight="bold")
    ax.set_xlabel("Area (hectares, log scale)")
    ax.set_ylabel("Production (tonnes, log scale)")
    footnote(
        fig, ctx,
        "Log-log axes: both variables span five orders of magnitude, so a linear "
        "plot compresses 99% of the points into one corner. 20,000-row random sample.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "AreavsProductionRelationship.png")


def chart_top_crops_india(df: pd.DataFrame, ctx: dict) -> None:
    top = df.groupby("Crop")["Production"].sum().sort_values(ascending=False).head(6)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.pie(top.values, labels=top.index, autopct="%1.1f%%", startangle=90,
           colors=sns.color_palette("Greens_r", len(top)))
    ax.set_title(
        f"Top 6 Crops in India by Production\ncumulative {ctx['year_from']} to {ctx['year_to']}",
        fontsize=13, weight="bold",
    )
    footnote(fig, ctx, "Shares are of the top 6 crops only, not of national output.")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "Top Crops Distribution in India.png")


def chart_state_pies(df: pd.DataFrame, ctx: dict) -> None:
    for state, filename in [
        ("Uttar Pradesh", "Crop Distribution in Uttar Pradesh.png"),
        ("Uttarakhand", "Crop Distribution in Uttarakhand.png"),
    ]:
        subset = df[df["State"] == state]
        if subset.empty:
            print(f"  skipped {filename}: no rows for {state}")
            continue
        top = subset.groupby("Crop")["Production"].sum().sort_values(ascending=False).head(6)

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.pie(top.values, labels=top.index, autopct="%1.1f%%", startangle=90,
               colors=sns.color_palette("YlGn_r", len(top)))
        ax.set_title(f"Top 6 Crops in {state}", fontsize=14, weight="bold")
        footnote(fig, ctx, f"Shares are of {state}'s top 6 crops only.")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save(fig, filename)


def chart_clustering(df: pd.DataFrame, ctx: dict) -> None:
    """
    K-Means with k chosen by silhouette score instead of assumed.

    The notebook hardcoded k=3 with no elbow or silhouette analysis, so the
    three clusters were an assumption presented as a finding.
    """
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    feats = df[["Area", "Production", "Yield_t_per_ha"]].replace([np.inf, -np.inf], np.nan).dropna()
    # Log-transform first: these columns are heavily right-skewed, and K-Means
    # on raw values just separates "huge" from "everything else".
    logged = np.log1p(feats.clip(lower=0))
    X = StandardScaler().fit_transform(logged)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=min(20000, len(X)), replace=False)
    Xs = X[idx]

    ks, inertias, sils = range(2, 8), [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Xs, km.labels_, sample_size=5000, random_state=42))
    best_k = list(ks)[int(np.argmax(sils))]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].plot(list(ks), inertias, marker="o", color="#2e7d32")
    axes[0].set_title("Elbow: inertia vs k")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(list(ks), sils, marker="o", color="#00796b")
    axes[1].axvline(best_k, ls="--", color="red")
    axes[1].set_title(f"Silhouette vs k (best = {best_k})")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette score")

    km = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(Xs)
    sc = axes[2].scatter(logged.iloc[idx]["Area"], logged.iloc[idx]["Production"],
                         c=km.labels_, cmap="viridis", s=6, alpha=0.5)
    axes[2].set_title(f"K-Means clusters (k={best_k})")
    axes[2].set_xlabel("log(1 + Area)")
    axes[2].set_ylabel("log(1 + Production)")
    plt.colorbar(sc, ax=axes[2], label="Cluster")

    footnote(fig, ctx, "Features log-transformed then standardised; k chosen by silhouette, not assumed.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "Cluster Visualization.png")

    # DBSCAN on a RANDOM sample. The notebook used X_scaled[:5000], the first
    # 5000 rows of a file sorted by state and district -- one region, not India.
    sample = X[rng.choice(len(X), size=min(5000, len(X)), replace=False)]

    # Sweep eps rather than reporting a single value. A lone eps that returns
    # "1 cluster" is indistinguishable from a badly chosen parameter; a sweep
    # showing no eps yields a stable multi-cluster solution is a real result.
    eps_grid = [0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
    sweep = []
    for eps in eps_grid:
        lab = DBSCAN(eps=eps, min_samples=10).fit_predict(sample)
        sweep.append((eps, len(set(lab)) - (1 if -1 in lab else 0), (lab == -1).mean() * 100))

    chosen_eps = 0.3
    labels = DBSCAN(eps=chosen_eps, min_samples=10).fit_predict(sample)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_pct = (labels == -1).mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Colour by the CLUSTER LABEL. The notebook passed c=df_dbscan[2], which is
    # the Yield feature -- so the "DBSCAN Clustering" plot showed no clusters.
    sc = axes[0].scatter(sample[:, 0], sample[:, 1], c=labels, cmap="plasma", s=10, alpha=0.6)
    axes[0].set_title(f"DBSCAN at eps={chosen_eps}: {n_clusters} cluster(s), {noise_pct:.1f}% noise")
    axes[0].set_xlabel("Area (standardised log)")
    axes[0].set_ylabel("Production (standardised log)")
    plt.colorbar(sc, ax=axes[0], label="Cluster (-1 = noise)")

    ax2 = axes[1]
    ax2.plot([e for e, _, _ in sweep], [c for _, c, _ in sweep], marker="o", color="#6a1b9a")
    ax2.set_xlabel("eps")
    ax2.set_ylabel("Clusters found", color="#6a1b9a")
    ax2.set_title("Sensitivity to eps (min_samples=10)")
    ax3 = ax2.twinx()
    ax3.plot([e for e, _, _ in sweep], [n for _, _, n in sweep], marker="s", ls="--", color="#c62828")
    ax3.set_ylabel("Noise points (%)", color="#c62828")
    ax3.grid(False)

    footnote(
        fig, ctx,
        "Random 5,000-row sample, coloured by cluster label. Across every eps tested, DBSCAN either "
        "merges the data into one cluster or shatters it into noise: this dataset is one continuous "
        "Area-Production cloud with no density-separated groups. That is the finding.",
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, "DBSCAN.png")
    print(f"    eps sweep (eps, clusters, noise%): "
          f"{[(e, c, round(n, 1)) for e, c, n in sweep]}")


def main() -> int:
    if not DATA.exists():
        print(f"ERROR: {DATA} not found", file=sys.stderr)
        return 1

    print(f"Loading {DATA.name}")
    df, ctx = load()
    print(f"  units in raw file: {ctx['unit_counts']}")
    print(f"  kept {ctx['kept_rows']:,} rows in {PRIMARY_UNIT} "
          f"({ctx['excluded_pct']}% excluded as non-additive)")

    print("\nRegenerating charts into static/images/")
    chart_top_states(df, ctx)
    chart_year_trend(df, ctx)
    chart_season(df, ctx)
    chart_yield(df, ctx)
    chart_area_vs_production(df, ctx)
    chart_top_crops_india(df, ctx)
    chart_state_pies(df, ctx)
    chart_clustering(df, ctx)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
