"""HTML pages. No inference logic lives here."""

from __future__ import annotations

from flask import Blueprint, current_app, render_template

from ..extensions import model_service

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/")
def home():
    return render_template("index.html")


@pages_bp.route("/analysis")
def analysis():
    return render_template("analysis.html")


@pages_bp.route("/msp")
def msp():
    return render_template("msp.html")


@pages_bp.route("/cube")
def cube():
    # Filename case matters on Linux even though it does not on Windows.
    return render_template("Front.html")


@pages_bp.route("/supervised")
def supervised():
    """
    Model comparison page.

    Scores come from artifacts/metrics.json, written by train.py. They are never
    typed into this function or into the template: a number nobody recomputed is
    a number that silently stops being true after the next retrain.
    """
    metrics = current_app.config["MODEL_METRICS"]
    models = metrics.get("models", [])
    return render_template(
        "supervised.html",
        metrics=metrics,
        models=models,
        served_model=model_service.health().get("model_name"),
        evaluation=metrics.get("evaluation", {}),
        # Backwards compatibility with the current hand-written table.
        accuracy_rf=_score(models, "Random Forest"),
        accuracy_svm=_score(models, "SVM (RBF)") or _score(models, "SVM"),
        accuracy_knn=_score(models, "KNN"),
        accuracy_dt=_score(models, "Decision Tree"),
        accuracy_lr=_score(models, "Logistic Regression"),
    )


def _score(models: list[dict], name: str) -> float | None:
    for row in models:
        if row.get("name") == name:
            return row.get("accuracy_mean")
    return None
