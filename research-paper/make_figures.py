"""Publication figures for the WSI fusion study. Run experiment.py first."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
FIGURES = BASE / "figures"

INK, MUTED, RULE = "#1a1a1a", "#6b6b6b", "#d8d4cc"
HEAT, WATER, SAND, SLATE = "#c2562f", "#2f6b84", "#b89b5e", "#4a5568"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": RULE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.7,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote figures/{name}.png and .pdf")


def fig1_leaderboard(d):
    """Scores against the analytic floor and ceiling."""
    fused = [r for r in d["leaderboard"] if r["modality"] == "fused"]
    fused.sort(key=lambda r: r["rmse_mean"])
    names = [r["model"] for r in fused]
    rmse = [r["rmse_mean"] for r in fused]
    err = [r["rmse_std"] for r in fused]
    r2 = [r["r2_mean"] for r in fused]
    r2e = [r["r2_std"] for r in fused]
    floor = d["bayes_limit"]["rmse_floor"]
    ceil = d["bayes_limit"]["r2_ceiling"]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    ax[0].bar(names, rmse, yerr=err, capsize=4, color=SLATE,
              edgecolor=INK, linewidth=0.6, alpha=0.9)
    ax[0].axhline(floor, ls="--", lw=1.6, color=HEAT)
    ax[0].text(len(names) - 0.4, floor, f"  Bayes floor {floor:.2f}",
               color=HEAT, va="bottom", ha="right", fontsize=8.5, weight="bold")
    ax[0].set_ylabel("RMSE (WSI units)")
    ax[0].set_title("Test RMSE against the irreducible floor")
    ax[0].set_ylim(0, max(rmse) * 1.25)
    ax[0].tick_params(axis="x", rotation=18)
    for i, (v, e) in enumerate(zip(rmse, err)):
        ax[0].text(i, v + e, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax[1].bar(names, r2, yerr=r2e, capsize=4, color=WATER,
              edgecolor=INK, linewidth=0.6, alpha=0.9)
    ax[1].axhline(ceil, ls="--", lw=1.6, color=HEAT)
    ax[1].text(len(names) - 0.4, ceil, f"  R² ceiling {ceil:.4f}",
               color=HEAT, va="bottom", ha="right", fontsize=8.5, weight="bold")
    ax[1].set_ylabel("R²")
    ax[1].set_title("Test R² against the analytic ceiling")
    ax[1].set_ylim(0.93, ceil + 0.006)
    ax[1].tick_params(axis="x", rotation=18)

    fig.suptitle("Fig. 1  Every model is bounded by the noise the generator injects; "
                 "none exceeds the ceiling.", y=1.04, fontsize=10)
    save(fig, "fig1_leaderboard")


def fig2_ablation(d):
    """Tabular vs text vs fused, and the per-model fusion delta."""
    frame = pd.DataFrame(d["leaderboard"])
    piv = frame.pivot_table(index="model", columns="modality", values="r2_mean")
    piv = piv[["tabular", "text", "fused"]].sort_values("fused", ascending=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    piv.plot(kind="bar", ax=ax[0], color=[WATER, SAND, HEAT],
             edgecolor=INK, linewidth=0.5, width=0.78)
    ax[0].axhline(d["bayes_limit"]["r2_ceiling"], ls="--", lw=1.4, color=INK)
    ax[0].set_ylabel("R² (mean over 5 seeds)")
    ax[0].set_xlabel("")
    ax[0].set_title("Modality ablation")
    ax[0].legend(frameon=False, fontsize=8.5, ncol=3)
    ax[0].tick_params(axis="x", rotation=18)

    delta = (piv["fused"] - piv["tabular"]).sort_values()
    colors = [HEAT if v < 0 else WATER for v in delta]
    ax[1].barh(delta.index, delta.values, color=colors, edgecolor=INK, linewidth=0.5)
    ax[1].axvline(0, color=INK, lw=1)
    ax[1].set_xlabel("ΔR²  (fused − tabular)")
    ax[1].set_title("Fusion changes nothing, or costs accuracy")
    for i, v in enumerate(delta.values):
        ax[1].text(v, i, f" {v:+.4f}", va="center",
                   ha="left" if v >= 0 else "right", fontsize=8)

    fig.suptitle("Fig. 2  Text alone reaches R² ≈ 0.78–0.83, yet adds nothing to the "
                 "tabular stream it was written from.", y=1.04, fontsize=10)
    save(fig, "fig2_ablation")


def fig3_attribution(d):
    """Learned attribution against the analytic variance decomposition."""
    shares = d["bayes_limit"]["explained_share"]
    imp = {k: v for k, v in d["feature_importance"].items() if not k.startswith("__")}

    numeric = ["temperature_c", "humidity_pct", "rainfall_mm", "wind_speed_kmph"]
    analytic = [shares[n] for n in numeric]
    # Renormalise the analytic shares over the explained portion only, so the
    # two bars answer the same question: share of explainable variance.
    analytic = [a / sum(analytic) for a in analytic]
    learned = [imp.get(n, 0.0) for n in numeric]
    learned = [v / sum(learned) for v in learned]

    labels = ["Temperature", "Humidity", "Rainfall", "Wind (distractor)"]
    x = np.arange(len(labels))
    w = 0.38

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(x - w / 2, analytic, w, label="analytic variance share",
              color=SLATE, edgecolor=INK, linewidth=0.5)
    ax[0].bar(x + w / 2, learned, w, label="Random Forest importance",
              color=HEAT, edgecolor=INK, linewidth=0.5)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labels, rotation=12)
    ax[0].set_ylabel("Normalised share")
    ax[0].set_title("Learned attribution recovers the generator")
    ax[0].legend(frameon=False, fontsize=8.5)
    for i, (a, l) in enumerate(zip(analytic, learned)):
        ax[0].text(i - w / 2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax[0].text(i + w / 2, l, f"{l:.3f}", ha="center", va="bottom", fontsize=7.5)

    tfidf = [(k.replace("tfidf::", ""), v) for k, v in imp.items() if k.startswith("tfidf::")][:10]
    if tfidf:
        names = [t[0] for t in tfidf][::-1]
        vals = [t[1] for t in tfidf][::-1]
        ax[1].barh(names, vals, color=SAND, edgecolor=INK, linewidth=0.5)
    ax[1].set_xlabel("Gini importance (unnormalised)")
    ax[1].set_title(f"Top TF-IDF terms — {d['feature_importance'].get('__text_block_share__', 0) * 100:.1f}% "
                    f"of total importance")

    fig.suptitle("Fig. 3  The models recover the generating equation; the highest-ranked "
                 "tokens are stopwords, not meteorology.", y=1.04, fontsize=10)
    save(fig, "fig3_attribution")


def fig4_diagnostics(d):
    """Ridge residual behaviour against the injected noise."""
    import sys
    sys.path.insert(0, str(BASE))
    from experiment import (NOISE_SD, NUMERIC_FEATURES, TARGET, build_matrix,
                            build_models, stratified_split, synthesize)

    rng = np.random.default_rng(42)
    df = synthesize(3500, rng)
    tr, te = stratified_split(df, 42)
    X_tr, X_te, _ = build_matrix(tr, te, True, True)
    model = build_models(42)["Ridge"].fit(X_tr, tr[TARGET].to_numpy())
    pred = model.predict(X_te)
    y = te[TARGET].to_numpy()
    resid = y - pred

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    lim = [min(y.min(), pred.min()) - 1, max(y.max(), pred.max()) + 1]
    ax[0].scatter(y, pred, s=7, alpha=0.3, color=WATER, edgecolors="none")
    ax[0].plot(lim, lim, ls="--", lw=1.3, color=HEAT)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Observed WSI", ylabel="Predicted WSI",
              title="Ridge: predicted vs observed")

    ax[1].scatter(pred, resid, s=7, alpha=0.3, color=SLATE, edgecolors="none")
    ax[1].axhline(0, ls="--", lw=1.3, color=HEAT)
    ax[1].set(xlabel="Predicted WSI", ylabel="Residual",
              title="Residuals show no structure")

    ax[2].hist(resid, bins=40, density=True, color=SAND,
               edgecolor=INK, linewidth=0.4, alpha=0.85, label="residuals")
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax[2].plot(xs, (1 / (NOISE_SD * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (xs / NOISE_SD) ** 2),
               lw=2, color=HEAT, label=f"N(0, {NOISE_SD})")
    ax[2].set(xlabel="Residual", ylabel="Density",
              title="Residuals match the injected noise")
    ax[2].legend(frameon=False, fontsize=8.5)

    fig.suptitle("Fig. 4  The residual distribution is the noise term the generator added — "
                 "there is no remaining signal to learn.", y=1.04, fontsize=10)
    save(fig, "fig4_diagnostics")


def main():
    d = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    print("Rendering figures")
    fig1_leaderboard(d)
    fig2_ablation(d)
    fig3_attribution(d)
    fig4_diagnostics(d)
    print("Done.")


if __name__ == "__main__":
    main()
