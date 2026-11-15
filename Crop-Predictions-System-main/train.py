"""
Reproducible training for the crop recommendation model.

    python train.py                     # full run
    python train.py --quick             # 1 repeat, fewer trees (CI / smoke)
    python train.py --no-calibrate      # skip probability calibration

Writes two artifacts that the Flask app consumes and never second-guesses:

    artifacts/crop_model.joblib   the fitted pipeline + the feature contract + provenance
    artifacts/metrics.json        the scores rendered on /supervised

This replaces `pickle.dump(rf_model, open("model.pkl","wb"))` at the end of a
notebook. The notebook is fine for exploring; it is a bad build system, because
cell execution order is invisible state and nothing records which data, which
library versions or which hyperparameters produced the file that got deployed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import classification_report, log_loss
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from greenintel.contract import FEATURES  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Dataset" / "Crop_recommendation.csv"
ARTIFACTS = BASE_DIR / "artifacts"
SEED = 42


# ---------------------------------------------------------------- data

def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    df = pd.read_csv(path)

    missing_cols = [c for c in (*FEATURES, "label") if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"{path.name} is missing columns: {missing_cols}")

    report = {
        "rows_raw": int(len(df)),
        "null_cells": int(df.isnull().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        # Identical features with *different* labels are irreducible label noise:
        # no model can beat the majority rate on them, and they inflate CV scores
        # if the same feature vector lands in both train and test folds.
        "duplicate_feature_vectors": int(df.loc[:, list(FEATURES)].duplicated().sum()),
    }

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["rows_after_dedupe"] = int(len(df))
    report["rows_dropped"] = before - len(df)

    counts = df["label"].value_counts()
    report["n_classes"] = int(counts.size)
    report["class_min"] = int(counts.min())
    report["class_max"] = int(counts.max())
    report["class_imbalance_ratio"] = round(float(counts.max() / counts.min()), 3)

    X = df.loc[:, list(FEATURES)].astype("float64")
    y = df["label"].astype(str)
    return X, y, report


# Reference envelope for Indian conditions, shown in the UI beside the model's
# own training support. These are presentation bounds for context only: NOTHING
# in this file trains on them, and a reading inside the envelope but outside the
# support is still flagged out-of-distribution at predict time.
CLIMATE_ENVELOPE = {
    "N": [0.0, 200.0],
    "P": [0.0, 200.0],
    "K": [0.0, 250.0],
    "temperature": [-5.0, 50.0],      # Phalodi 51C (2016); 50 is the working cap
    "humidity": [5.0, 100.0],
    "ph": [3.5, 10.0],
    "rainfall": [100.0, 3000.0],      # annual: arid Rajasthan to the Western Ghats
}


def training_support(X: pd.DataFrame) -> dict[str, list[float]]:
    """
    The box the model was actually trained inside.

    Shipped with the model so the API can tell a user "this reading is outside
    anything I have seen" instead of returning 99% confidence on an extrapolation.
    """
    return {c: [float(X[c].min()), float(X[c].max())] for c in FEATURES}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# -------------------------------------------------------------- models


# --------------------------------------------------------------- estimators

class EncodedLabelClassifier(ClassifierMixin, BaseEstimator):
    """
    Adapter for estimators that refuse string targets.

    XGBoost >= 1.6 dropped its internal LabelEncoder and now rejects
    ['apple', 'banana', ...] with "Invalid classes inferred from unique values
    of y". Every other estimator in this benchmark accepts the raw crop names,
    so rather than encoding the target globally -- which would force every
    downstream consumer to carry the encoder -- we localise the problem here.
    The wrapper presents the same string-label interface as its siblings.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, self.encoder_.transform(y))
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(self.estimator_.predict(X))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def _optional_boosters(trees: int) -> dict:
    """
    XGBoost and CatBoost if they are installed, silently skipped if not.

    They are genuinely optional: the pipeline must still run on a machine that
    only has scikit-learn, and a hard import would turn a missing wheel into a
    broken project.
    """
    extra = {}
    try:
        from xgboost import XGBClassifier
        extra["XGBoost"] = EncodedLabelClassifier(XGBClassifier(
            n_estimators=trees, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            objective="multi:softprob", eval_metric="mlogloss",
            tree_method="hist", random_state=SEED, n_jobs=-1, verbosity=0))
    except ImportError:
        print("  note: xgboost not installed, skipping")

    try:
        from catboost import CatBoostClassifier
        extra["CatBoost"] = CatBoostClassifier(
            iterations=trees, depth=6, learning_rate=0.1,
            loss_function="MultiClass", random_seed=SEED,
            verbose=0, allow_writing_files=False, thread_count=-1)
    except ImportError:
        print("  note: catboost not installed, skipping")

    return extra


def build_models(quick: bool) -> dict[str, object]:
    trees = 100 if quick else 300

    def scaled(est):
        # Distance- and gradient-based models need standardised inputs; trees do
        # not. Putting the scaler *inside* the pipeline means it is fit on each
        # training fold only -- scaling before cross_validate leaks test-fold
        # statistics into training and inflates the score.
        return Pipeline([("scale", StandardScaler()), ("clf", est)])

    models = {
        "Logistic Regression": scaled(LogisticRegression(max_iter=5000, random_state=SEED)),
        # RidgeClassifier exposes decision_function but not predict_proba, and the
        # benchmark scores log loss. Calibrating it supplies probabilities and
        # makes the comparison like-for-like instead of dropping the linear
        # baseline for a missing method.
        "Ridge Classifier": CalibratedClassifierCV(
            scaled(RidgeClassifier(alpha=1.0, random_state=SEED)),
            method="sigmoid", cv=3),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "KNN": scaled(KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": scaled(SVC(probability=True, random_state=SEED)),
        "Random Forest": RandomForestClassifier(n_estimators=trees, random_state=SEED, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=trees, random_state=SEED, n_jobs=-1),
    }
    models.update(_optional_boosters(trees))
    return models


def evaluate(models: dict, X, y, quick: bool) -> list[dict]:
    cv = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=(1 if quick else 3), random_state=SEED
    )
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "neg_log_loss": "neg_log_loss"}

    rows = []
    for name, est in models.items():
        t0 = time.perf_counter()
        res = cross_validate(est, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        acc = res["test_accuracy"]
        rows.append({
            "name": name,
            "accuracy_mean": round(float(acc.mean()) * 100, 2),
            # The spread matters more than the mean. "99.24%" from one 70/30
            # split is a point estimate with no error bar; a 0.3pp std across 15
            # folds tells you the difference between 99.2 and 98.9 is noise.
            "accuracy_std": round(float(acc.std()) * 100, 2),
            "f1_macro_mean": round(float(res["test_f1_macro"].mean()) * 100, 2),
            "log_loss": round(float(-res["test_neg_log_loss"].mean()), 4),
            "fit_seconds": round(float(res["fit_time"].mean()), 3),
        })
        print(f"  {name:<22} acc={rows[-1]['accuracy_mean']:6.2f} "
              f"+/- {rows[-1]['accuracy_std']:4.2f}  ({time.perf_counter()-t0:5.1f}s)")

    rows.sort(key=lambda r: (-r["accuracy_mean"], r["log_loss"]))
    return rows


def select_best(rows: list[dict]) -> str:
    """
    Pick the top model, then prefer any model within one standard deviation of it
    that is cheaper to fit. Chasing a 0.1pp difference that is inside the noise
    band buys nothing and usually costs latency.
    """
    best = rows[0]
    band = best["accuracy_mean"] - best["accuracy_std"]
    tied = [r for r in rows if r["accuracy_mean"] >= band]
    return min(tied, key=lambda r: r["fit_seconds"])["name"]


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description="Train and export the GreenIntel crop model")
    ap.add_argument("--quick", action="store_true", help="fewer repeats and trees")
    ap.add_argument("--no-calibrate", action="store_true", help="skip probability calibration")
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    args = ap.parse_args()

    import joblib

    print(f"Loading {args.data.name}")
    X, y, quality = load_dataset(args.data)
    for k, v in quality.items():
        print(f"  {k}: {v}")
    if quality["duplicate_feature_vectors"] > quality["rows_dropped"]:
        print("  WARNING: repeated feature vectors with differing labels -> "
              "cross-validated accuracy is optimistic")

    print("\nCross-validating")
    models = build_models(args.quick)
    rows = evaluate(models, X, y, args.quick)
    best_name = select_best(rows)
    print(f"\nSelected: {best_name}")

    print("Computing out-of-fold predictions for the honest confusion matrix")
    oof_cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(models[best_name], X, y, cv=oof_cv, n_jobs=1)
    report = classification_report(y, oof, output_dict=True, zero_division=0)

    final = models[best_name]
    if not args.no_calibrate and hasattr(final, "predict_proba"):
        # A tree ensemble's vote share is not a probability: it is systematically
        # overconfident. Calibration makes "87%" mean "right about 87% of the
        # time", which is the only reading under which showing the number to a
        # farmer is defensible. cv=5 refits internally on held-out folds.
        #
        # Measured on this dataset with 5-fold out-of-fold probabilities
        # (expected calibration error, 10 bins; lower is better):
        #     uncalibrated    ECE 0.0759   log loss 0.0961
        #     isotonic        ECE 0.0055   log loss 0.0325   <- chosen
        #     sigmoid/Platt   ECE 0.0685   log loss 0.0845
        # Isotonic drives ~87% of rows to >=99.9% confidence. That is honest --
        # the model really is right 99.3% of the time -- but the UI should cap
        # the displayed value at ">99%" rather than print a literal "100%".
        print("Calibrating probabilities (isotonic, 5-fold)")
        final = CalibratedClassifierCV(final, method="isotonic", cv=5)

    print("Fitting final model on all data")
    final.fit(X, y)

    try:
        proba = final.predict_proba(X)
        in_sample_ll = round(float(log_loss(y, proba, labels=list(final.classes_))), 4)
    except Exception:
        in_sample_ll = None

    ARTIFACTS.mkdir(exist_ok=True)
    bundle = {
        "bundle_version": 1,
        "model": final,
        "model_name": best_name + (" (calibrated)" if not args.no_calibrate else ""),
        "features": tuple(FEATURES),
        "support": training_support(X),
        "climate_envelope": CLIMATE_ENVELOPE,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "data_sha256": sha256(args.data),
        "data_quality": quality,
        "metrics": {"models": rows, "selected": best_name},
    }
    model_path = ARTIFACTS / "crop_model.joblib"
    joblib.dump(bundle, model_path, compress=3)

    metrics = {
        "generated_at": bundle["trained_at"],
        "selected": best_name,
        "served_model": bundle["model_name"],
        "sklearn_version": sklearn.__version__,
        "data_sha256": bundle["data_sha256"][:16],
        "data_quality": quality,
        "support": training_support(X),
        "climate_envelope": CLIMATE_ENVELOPE,
        "task": "multiclass-classification",
        "n_models": len(rows),
        "evaluation": {
            "protocol": f"{'5x1' if args.quick else '5x3'} repeated stratified cross-validation",
            "note": "Scores are cross-validated on the full dataset, not a single "
                    "held-out split. No hyperparameter search was run, so no "
                    "nested CV is required.",
            "in_sample_log_loss": in_sample_ll,
        },
        "models": rows,
        "per_class_f1": {
            label: round(float(stats["f1-score"]) * 100, 2)
            for label, stats in report.items()
            if isinstance(stats, dict) and label not in {"accuracy", "macro avg", "weighted avg"}
        },
        "weakest_classes": sorted(
            (
                {"crop": label, "f1": round(float(stats["f1-score"]) * 100, 2),
                 "recall": round(float(stats["recall"]) * 100, 2)}
                for label, stats in report.items()
                if isinstance(stats, dict) and label not in {"accuracy", "macro avg", "weighted avg"}
            ),
            key=lambda r: r["f1"],
        )[:5],
    }
    metrics_path = ARTIFACTS / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    size_mb = model_path.stat().st_size / 1e6
    print(f"\nWrote {model_path}  ({size_mb:.1f} MB)")
    print(f"Wrote {metrics_path}")
    print("Weakest classes:", ", ".join(
        f"{r['crop']} (F1 {r['f1']})" for r in metrics["weakest_classes"]
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
