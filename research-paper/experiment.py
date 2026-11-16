"""
Controlled experiment for:

  "Multi-Modal Feature Fusion of Tabular Telemetry and Natural-Language
   Bulletins for Weather Severity Index Regression: A Controlled Study
   Against a Known Bayes Limit"

This implements the specified protocol exactly -- the WSI formulation, the
parameter bounds, the five regressors with their stated hyperparameters, the
TF-IDF vocabulary cap of 50, and the 2,800/700 split -- and then measures it
against the analytic optimum that the specification itself implies.

WHY THE BAYES LIMIT MATTERS
---------------------------
The specified target expands to

    WSI = 0.8*T + 0.15*H + 0.005*R + eps,     eps ~ N(0, 1.5)

which is an exact linear function of three inputs plus additive noise. The
best achievable RMSE is therefore sigma_eps = 1.5 and the best achievable
R^2 is 1 - Var(eps)/Var(WSI) = 0.9602, whatever model is used. Reporting
model scores without that anchor makes an R^2 of 0.96 look like a strong
result when it is in fact the ceiling, and makes any score above it look
like an improvement when it is actually evidence of leakage.

Three controls are run alongside the headline benchmark:
  1. ORACLE      - predicts the noiseless WSI. Establishes the empirical floor.
  2. ABLATION    - tabular-only vs text-only vs fused, per model.
  3. RECOVERY    - ordinary least squares against the true coefficients.

Usage:
    python experiment.py              # full run, 5 seeds
    python experiment.py --seeds 1    # quick
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
FIGURES = BASE / "figures"

# ----------------------------------------------------------------- protocol

N_SAMPLES = 3_500          # 2,800 train / 700 test at an 80/20 split
TEST_SIZE = 0.20
TFIDF_MAX_FEATURES = 50
BASE_SEED = 42

# Parameter bounds, as specified for the Indian climate profile.
BOUNDS = {
    "temperature_c": (25.0, 50.0),
    "rainfall_mm": (500.0, 3000.0),
    "humidity_pct": (30.0, 95.0),
    "wind_speed_kmph": (5.0, 45.0),
}

# True WSI coefficients after algebraic expansion of the specified formula.
TRUE_COEF = {"temperature_c": 0.80, "humidity_pct": 0.15,
             "rainfall_mm": 0.005, "wind_speed_kmph": 0.0}
NOISE_SD = 1.5

NUMERIC_FEATURES = list(BOUNDS)
TEXT_FEATURE = "bulletin"
TARGET = "wsi"


# ------------------------------------------------------------ analytic limit

def bayes_limit() -> dict:
    """
    Closed-form performance ceiling implied by the specification.

    Var(WSI) = sum of the variances of the three scaled uniform terms plus the
    noise variance; the terms are independent by construction.
    """
    def var_uniform(a, b):
        return (b - a) ** 2 / 12.0

    parts = {
        name: (TRUE_COEF[name] ** 2) * var_uniform(*BOUNDS[name])
        for name in NUMERIC_FEATURES
    }
    noise_var = NOISE_SD ** 2
    total = sum(parts.values()) + noise_var
    return {
        "variance_components": {k: round(v, 4) for k, v in parts.items()},
        "noise_variance": noise_var,
        "total_variance": round(total, 4),
        "explained_share": {k: round(v / total, 4) for k, v in parts.items()},
        "noise_share": round(noise_var / total, 4),
        "rmse_floor": NOISE_SD,
        "r2_ceiling": round(1.0 - noise_var / total, 4),
    }


# ------------------------------------------------------------- data synthesis

# Bulletin fragments, conditioned on COARSE ordinal tiers of the driving
# variables rather than on WSI itself. This is the critical design choice: the
# text is a lossy re-description of T/H/R, so by construction it carries no
# information beyond the tabular stream. Conditioning on WSI would inject eps
# into the text and manufacture a fusion "gain" that is pure leakage.
_HEAT = {
    0: ["ambient temperatures within seasonal normals",
        "no thermal stress indicators flagged by observers",
        "comfortable daytime thermal regime across stations"],
    1: ["above normal daytime maxima recorded across the belt",
        "elevated afternoon temperatures over exposed tracts",
        "moderate thermal discomfort reported by field units"],
    2: ["severe heatwave warning issued for the northern plains with dry westerly winds",
        "extreme daytime maxima sustained over consecutive days",
        "red category heat advisory in force for outdoor labour",
        "dangerous heat index driven by subsiding dry air"],
}
_RAIN = {
    0: ["negligible accumulation recorded at gauge stations",
        "prolonged dry spell persisting across the district",
        "rain shadow conditions reported by field observers"],
    1: ["moderate rainfall spells across the sub division",
        "steady precipitation through the afternoon hours",
        "widespread moderate showers with embedded convective cells"],
    2: ["heavy torrential monsoonal downpour causing urban waterlogging",
        "very heavy rainfall warning issued for the catchment",
        "sustained torrential precipitation overwhelming drainage capacity",
        "intense convective bursts triggering flash runoff in low lying zones"],
}
_HUMID = {
    0: ["dry air mass dominating the vertical column",
        "low moisture content with strong ventilation"],
    1: ["moderate moisture incursion from the sea",
        "mixed humidity conditions through the boundary layer"],
    2: ["oppressive humidity levels reported by stations",
        "saturated boundary layer with poor ventilation"],
}
_WIND = [
    "gusty surface winds from the west",
    "calm surface conditions with a weak pressure gradient",
    "squally winds accompanying convective activity",
    "light variable winds with no organised flow",
]
_ADVISORY = [
    "advisory circulated to district disaster management officers",
    "field observation report filed by the regional office",
    "no further action advised at this stage",
    "precautionary bulletin issued to local administration",
]


def _tier(value: float, lo: float, hi: float) -> int:
    """Map a value onto one of three equal-width ordinal bands."""
    frac = (value - lo) / (hi - lo)
    return 0 if frac < 1 / 3 else (1 if frac < 2 / 3 else 2)


def synthesize(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate the tabular stream, the WSI target, and the bulletin corpus."""
    cols = {name: rng.uniform(lo, hi, n) for name, (lo, hi) in BOUNDS.items()}
    df = pd.DataFrame(cols)

    # Noiseless severity, retained for the ORACLE control. It is dropped before
    # any model sees the frame.
    df["wsi_true"] = (
        0.4 * (df["temperature_c"] / 50.0 * 100.0)
        + 0.3 * (df["humidity_pct"] / 100.0 * 50.0)
        + 0.3 * (df["rainfall_mm"] / 3000.0 * 50.0)
    )
    df["epsilon"] = rng.normal(0.0, NOISE_SD, n)
    df[TARGET] = df["wsi_true"] + df["epsilon"]

    bulletins = []
    for row in df.itertuples(index=False):
        heat = _tier(row.temperature_c, *BOUNDS["temperature_c"])
        rain = _tier(row.rainfall_mm, *BOUNDS["rainfall_mm"])
        humid = _tier(row.humidity_pct, *BOUNDS["humidity_pct"])
        parts = [
            rng.choice(_HEAT[heat]),
            rng.choice(_RAIN[rain]),
            rng.choice(_HUMID[humid]),
        ]
        if rng.random() < 0.7:
            parts.append(rng.choice(_WIND))
        if rng.random() < 0.6:
            parts.append(rng.choice(_ADVISORY))
        rng.shuffle(parts)
        bulletins.append("; ".join(parts) + ".")

    df[TEXT_FEATURE] = bulletins
    return df


# --------------------------------------------------------------------- models

def build_models(seed: int) -> dict:
    """
    The five specified regressors.

    SVR and Ridge are wrapped with StandardScaler. The specification does not
    mention scaling, but rainfall spans 500-3000 while temperature spans 25-50:
    an unscaled RBF kernel is dominated by rainfall and an unscaled L2 penalty
    is applied unevenly across coefficients. The scaler is fitted inside the
    pipeline on training folds only, so it introduces no leakage. Section 4.3
    of the manuscript reports the unscaled variants for completeness.
    """
    models: dict[str, object] = {
        "Random Forest": RandomForestRegressor(
            n_estimators=120, random_state=seed, n_jobs=-1),
        "SVR (RBF)": Pipeline([("scale", StandardScaler(with_mean=False)),
                               ("est", SVR(kernel="rbf", C=10.0))]),
        "Ridge": Pipeline([("scale", StandardScaler(with_mean=False)),
                           ("est", Ridge(alpha=1.0, random_state=seed))]),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=120, learning_rate=0.1, max_depth=6,
            objective="reg:squarederror", tree_method="hist",
            random_state=seed, n_jobs=-1, verbosity=0)
    except ImportError:
        print("  note: xgboost not installed, skipped")
    try:
        from catboost import CatBoostRegressor
        models["CatBoost"] = CatBoostRegressor(
            iterations=120, learning_rate=0.1, depth=6,
            loss_function="RMSE", random_seed=seed,
            verbose=0, allow_writing_files=False, thread_count=-1)
    except ImportError:
        print("  note: catboost not installed, skipped")
    return models


MODALITIES = (("fused", True, True), ("tabular", True, False), ("text", False, True))


def build_matrix(train_df, test_df, use_num: bool, use_text: bool):
    """
    Assemble X_final = [X_num || X_text].

    The vectoriser is fitted on the TRAINING split only. Fitting it on the full
    corpus before splitting -- the common shortcut -- leaks test-split token
    statistics into training and inflates every score downstream.
    """
    blocks_tr, blocks_te, names = [], [], []

    if use_num:
        blocks_tr.append(train_df[NUMERIC_FEATURES].to_numpy(dtype=float))
        blocks_te.append(test_df[NUMERIC_FEATURES].to_numpy(dtype=float))
        names += NUMERIC_FEATURES

    if use_text:
        vec = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, sublinear_tf=True)
        blocks_tr.append(vec.fit_transform(train_df[TEXT_FEATURE]).toarray())
        blocks_te.append(vec.transform(test_df[TEXT_FEATURE]).toarray())
        names += [f"tfidf::{t}" for t in vec.get_feature_names_out()]

    return np.hstack(blocks_tr), np.hstack(blocks_te), names


def metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def stratified_split(df, seed: int):
    """
    80/20 split, stratified on WSI deciles.

    The specification asks for a stratified split, which is undefined for a
    continuous target; binning into deciles and stratifying on the bin is the
    standard reading and keeps the severity distribution matched across splits.
    """
    bins = pd.qcut(df[TARGET], q=10, labels=False, duplicates="drop")
    return train_test_split(df, test_size=TEST_SIZE, random_state=seed, stratify=bins)


# ------------------------------------------------------------------ the study

@dataclass
class Run:
    seed: int
    rows: list = field(default_factory=list)
    oracle: dict = field(default_factory=dict)
    recovery: dict = field(default_factory=dict)
    importance: dict = field(default_factory=dict)


def single_run(seed: int, verbose: bool = True) -> Run:
    rng = np.random.default_rng(seed)
    df = synthesize(N_SAMPLES, rng)
    train_df, test_df = stratified_split(df, seed)
    y_tr = train_df[TARGET].to_numpy()
    y_te = test_df[TARGET].to_numpy()
    run = Run(seed=seed)

    if verbose:
        print(f"\n  seed {seed}: n_train={len(train_df)}, n_test={len(test_df)}")

    # --- control 1: the oracle -------------------------------------------
    # Predicting the noiseless WSI is the best any estimator can do. Its error
    # is the empirical realisation of the analytic floor.
    run.oracle = metrics(y_te, test_df["wsi_true"].to_numpy())

    # --- control 2: coefficient recovery ---------------------------------
    ols = LinearRegression().fit(train_df[NUMERIC_FEATURES], y_tr)
    run.recovery = {
        "intercept": float(ols.intercept_),
        "estimated": {n: float(c) for n, c in zip(NUMERIC_FEATURES, ols.coef_)},
        "true": TRUE_COEF,
        "max_abs_error": float(max(
            abs(float(c) - TRUE_COEF[n]) for n, c in zip(NUMERIC_FEATURES, ols.coef_))),
        "test": metrics(y_te, ols.predict(test_df[NUMERIC_FEATURES])),
    }

    # --- headline benchmark + ablation -----------------------------------
    for modality, use_num, use_text in MODALITIES:
        X_tr, X_te, names = build_matrix(train_df, test_df, use_num, use_text)
        for name, model in build_models(seed).items():
            t0 = time.perf_counter()
            est = model.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            m = metrics(y_te, est.predict(X_te))
            m.update(model=name, modality=modality, seed=seed,
                     fit_seconds=round(fit_s, 3), n_features=X_tr.shape[1])
            run.rows.append(m)
            if verbose and modality == "fused":
                print(f"    {name:<16} RMSE {m['rmse']:6.3f}  MAE {m['mae']:6.3f}  "
                      f"R2 {m['r2']:.4f}  ({fit_s:5.2f}s, d={X_tr.shape[1]})")

            # Attribution for the best-known tree model, fused only.
            if modality == "fused" and name == "Random Forest":
                imp = getattr(est, "feature_importances_", None)
                if imp is not None:
                    run.importance = {
                        n: float(v) for n, v in
                        sorted(zip(names, imp), key=lambda kv: -kv[1])[:15]
                    }
                    run.importance["__text_block_share__"] = float(
                        sum(v for n, v in zip(names, imp) if n.startswith("tfidf::")))
    return run


def aggregate(runs: list[Run]) -> list[dict]:
    """Mean and SD over seeds. A single split reports a point with no error bar."""
    frame = pd.DataFrame([r for run in runs for r in run.rows])
    out = []
    for (model, modality), grp in frame.groupby(["model", "modality"]):
        out.append({
            "model": model, "modality": modality, "n_seeds": int(len(grp)),
            "rmse_mean": float(grp["rmse"].mean()), "rmse_std": float(grp["rmse"].std(ddof=1)),
            "mae_mean": float(grp["mae"].mean()), "mae_std": float(grp["mae"].std(ddof=1)),
            "r2_mean": float(grp["r2"].mean()), "r2_std": float(grp["r2"].std(ddof=1)),
            "fit_seconds": float(grp["fit_seconds"].mean()),
            "n_features": int(grp["n_features"].iloc[0]),
        })
    out.sort(key=lambda r: (r["modality"] != "fused", r["rmse_mean"]))
    return out


def paired_tests(runs: list[Run]) -> list[dict]:
    """
    Paired t-tests of fused against tabular, per model, across seeds.

    Paired because both modalities see the identical dataset and split for a
    given seed, so the seed-to-seed variation is common and should be removed.
    """
    frame = pd.DataFrame([r for run in runs for r in run.rows])
    rows = []
    for model, grp in frame.groupby("model"):
        fu = grp[grp.modality == "fused"].sort_values("seed")["rmse"].to_numpy()
        ta = grp[grp.modality == "tabular"].sort_values("seed")["rmse"].to_numpy()
        if len(fu) < 2 or len(fu) != len(ta):
            continue
        diff = fu - ta                     # negative => fusion helps
        t, p = stats.ttest_rel(fu, ta)
        rows.append({
            "model": model,
            "mean_rmse_fused": float(fu.mean()),
            "mean_rmse_tabular": float(ta.mean()),
            "mean_delta": float(diff.mean()),
            "t_statistic": float(t),
            "p_value": float(p),
            "significant_at_05": bool(p < 0.05),
            "direction": ("fusion better" if diff.mean() < 0 else "tabular better"),
        })
    rows.sort(key=lambda r: r["p_value"])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the WSI fusion study")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    t0 = time.perf_counter()
    limit = bayes_limit()

    print("=" * 72)
    print("MULTI-MODAL WSI REGRESSION - CONTROLLED STUDY")
    print("=" * 72)
    print(f"\nAnalytic limit implied by the specification:")
    print(f"  WSI = 0.8*T + 0.15*H + 0.005*R + eps,  eps ~ N(0, {NOISE_SD})")
    print(f"  RMSE floor  {limit['rmse_floor']:.4f}")
    print(f"  R^2 ceiling {limit['r2_ceiling']:.4f}")
    print(f"  noise share of Var(WSI): {limit['noise_share'] * 100:.1f}%")

    print(f"\nRunning {args.seeds} seed(s), n={N_SAMPLES}, "
          f"TF-IDF max_features={TFIDF_MAX_FEATURES}")
    runs = [single_run(BASE_SEED + i) for i in range(args.seeds)]

    leaderboard = aggregate(runs)
    tests = paired_tests(runs)

    print("\n" + "=" * 72)
    print("FUSED LEADERBOARD (mean +/- SD over seeds)")
    print("=" * 72)
    print(f"{'MODEL':<16}{'RMSE':>9}{'SD':>7}{'MAE':>9}{'R2':>9}{'SD':>8}")
    for r in [x for x in leaderboard if x["modality"] == "fused"]:
        print(f"{r['model']:<16}{r['rmse_mean']:>9.3f}{r['rmse_std']:>7.3f}"
              f"{r['mae_mean']:>9.3f}{r['r2_mean']:>9.4f}{r['r2_std']:>8.4f}")
    print(f"{'ORACLE (floor)':<16}"
          f"{np.mean([r.oracle['rmse'] for r in runs]):>9.3f}{'':>7}"
          f"{np.mean([r.oracle['mae'] for r in runs]):>9.3f}"
          f"{np.mean([r.oracle['r2'] for r in runs]):>9.4f}")

    print("\nABLATION (R^2 by modality)")
    print(f"{'MODEL':<16}{'tabular':>10}{'text':>10}{'fused':>10}{'gain':>10}")
    by = {(r["model"], r["modality"]): r for r in leaderboard}
    for model in sorted({r["model"] for r in leaderboard}):
        ta = by[(model, "tabular")]["r2_mean"]
        tx = by[(model, "text")]["r2_mean"]
        fu = by[(model, "fused")]["r2_mean"]
        print(f"{model:<16}{ta:>10.4f}{tx:>10.4f}{fu:>10.4f}{fu - ta:>+10.4f}")

    print("\nPAIRED t-TEST, fused vs tabular RMSE")
    for t in tests:
        print(f"  {t['model']:<16} delta {t['mean_delta']:+7.4f}  "
              f"t={t['t_statistic']:+7.3f}  p={t['p_value']:.4f}  "
              f"{'SIGNIFICANT' if t['significant_at_05'] else 'not significant'}")

    rec = runs[0].recovery
    print("\nOLS COEFFICIENT RECOVERY (seed 42)")
    for n in NUMERIC_FEATURES:
        print(f"  {n:<18} true {TRUE_COEF[n]:>7.4f}   "
              f"estimated {rec['estimated'][n]:>8.4f}")
    print(f"  max absolute error: {rec['max_abs_error']:.5f}")

    imp = runs[0].importance
    print("\nRANDOM FOREST ATTRIBUTION (fused, seed 42)")
    for n, v in list(imp.items())[:6]:
        if n.startswith("__"):
            continue
        print(f"  {n:<28} {v:.4f}")
    print(f"  TF-IDF block total share: {imp.get('__text_block_share__', 0):.4f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "protocol": {
            "n_samples": N_SAMPLES, "test_size": TEST_SIZE,
            "n_train": int(N_SAMPLES * (1 - TEST_SIZE)),
            "n_test": int(N_SAMPLES * TEST_SIZE),
            "tfidf_max_features": TFIDF_MAX_FEATURES,
            "seeds": [BASE_SEED + i for i in range(args.seeds)],
            "bounds": BOUNDS, "noise_sd": NOISE_SD, "true_coefficients": TRUE_COEF,
        },
        "bayes_limit": limit,
        "leaderboard": leaderboard,
        "ablation": [r for r in leaderboard],
        "paired_tests": tests,
        "oracle": {
            "rmse": float(np.mean([r.oracle["rmse"] for r in runs])),
            "mae": float(np.mean([r.oracle["mae"] for r in runs])),
            "r2": float(np.mean([r.oracle["r2"] for r in runs])),
        },
        "coefficient_recovery": rec,
        "feature_importance": imp,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame([r for run in runs for r in run.rows]).to_csv(
        RESULTS / "raw_runs.csv", index=False)

    print(f"\nWrote {RESULTS / 'metrics.json'} and {RESULTS / 'raw_runs.csv'}")
    print(f"Done in {payload['runtime_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
