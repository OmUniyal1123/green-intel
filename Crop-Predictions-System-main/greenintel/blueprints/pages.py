"""HTML pages. No inference logic lives here."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, abort, current_app, render_template, send_file

from ..extensions import model_service

pages_bp = Blueprint("pages", __name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent


@pages_bp.route("/")
def home():
    return render_template("index.html")


@pages_bp.route("/analysis")
def analysis():
    """
    Exploratory analysis.

    The chart gallery is discovered from static/images/ and rendered
    server-side. It used to be built in the browser from a hardcoded
    JavaScript array, which meant one scripting error anywhere on the page
    left the grid empty, and a renamed file produced a broken image with no
    warning. Rendering it on the server removes both failure modes: filters
    and the lightbox are progressive enhancements over markup that already
    works without them.
    """
    from ..charts import CATEGORIES, category_counts, discover_charts

    metrics = current_app.config.get("MODEL_METRICS") or {}
    charts = discover_charts(Path(current_app.static_folder) / "images")
    counts = category_counts(charts)

    return render_template(
        "analysis.html",
        metrics=metrics,
        per_class_f1=metrics.get("per_class_f1") or {},
        weakest=metrics.get("weakest_classes") or [],
        support=model_service.support,
        climate_envelope=metrics.get("climate_envelope") or {},
        charts=charts,
        categories=[(k, label, counts.get(k, 0)) for k, label in CATEGORIES
                    if counts.get(k, 0) > 0],
    )


@pages_bp.route("/climate")
def climate():
    """
    Indian climate parameters explorer.

    Shows two ranges side by side and never conflates them: the envelope of
    conditions that occur in India, and the narrower slice this model was
    actually trained on. The gap between them is the honest limit of what the
    recommender can answer for, so it gets its own page rather than a footnote.
    """
    metrics = current_app.config.get("MODEL_METRICS") or {}
    return render_template(
        "climate.html",
        metrics=metrics,
        support=model_service.support,
        climate_envelope=metrics.get("climate_envelope") or {},
        data_quality=metrics.get("data_quality") or {},
    )


@pages_bp.route("/research")
def research():
    """Render the manuscript from ../research-paper/manuscript.md."""
    from ..research import get_paper

    paper_dir = Path(current_app.config["PAPER_DIR"])
    paper = get_paper(paper_dir)
    return render_template("research.html", paper=paper)


@pages_bp.route("/research/figures/<path:name>")
def research_figure(name: str):
    """
    Serve one manuscript figure.

    The name is checked against an explicit allow-list rather than joined onto
    a directory. Joining a request-supplied path onto a base directory is how
    traversal bugs ship, and an allow-list cannot express "../../secrets".
    """
    from ..research import ALLOWED_FIGURES

    if name not in ALLOWED_FIGURES:
        abort(404)
    path = Path(current_app.config["PAPER_DIR"]) / "figures" / name
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)


@pages_bp.route("/research/download/<path:key>")
def research_download(key: str):
    """Serve one manuscript artefact, again from an explicit allow-list."""
    from ..research import ALLOWED_DOWNLOADS

    entry = ALLOWED_DOWNLOADS.get(key)
    if entry is None:
        abort(404)
    rel, mimetype, _label = entry
    path = Path(current_app.config["PAPER_DIR"]) / rel
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype=mimetype, as_attachment=True,
                     download_name=path.name, max_age=0)


@pages_bp.route("/msp")
def msp():
    """
    Minimum Support Price trends, read from the dataset rather than typed in.

    The previous template carried twelve years of prices for nine commodities
    as JavaScript literals. Hardcoded numbers stop being true the moment the
    source updates and nobody notices, so the figures now come from
    Dataset/RS_Session_266_AU_121_B_i.csv at request time.
    """
    return render_template("msp.html", **_load_msp())


def _load_msp() -> dict:
    import pandas as pd

    path = BASE_DIR / "Dataset" / "RS_Session_266_AU_121_B_i.csv"
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - a missing dataset must not 500
        current_app.logger.error("MSP dataset unavailable: %s", exc)
        return {"msp_error": f"Could not read {path.name}", "msp_rows": [], "msp_years": []}

    df.columns = df.columns.str.strip()

    # Select year columns BY NAME. A positional slice silently changes meaning
    # the moment a derived column is added -- the exact bug fixed in Model.ipynb.
    year_cols = [c for c in df.columns if c.strip().upper().startswith("KMS")]
    growth_col = next((c for c in df.columns if "increase" in c.lower()), None)

    rows = []
    for _, r in df.iterrows():
        series = [None if pd.isna(r[c]) else float(r[c]) for c in year_cols]
        valid = [v for v in series if v is not None]
        if not valid:
            continue
        rows.append({
            "commodity": str(r["Commodities"]).strip(),
            "series": series,
            "latest": valid[-1],
            "first": valid[0],
            "growth_pct": (None if not growth_col or pd.isna(r[growth_col])
                           else round(float(r[growth_col]), 1)),
            # Coefficient of variation, not raw variance: variance alone just
            # ranks expensive crops as "unstable" because their rupee values
            # are larger.
            "cv": (round(float(pd.Series(valid).std() / pd.Series(valid).mean()), 4)
                   if len(valid) > 1 and pd.Series(valid).mean() else None),
        })

    rows.sort(key=lambda r: -(r["latest"] or 0))
    return {
        "msp_error": None,
        "msp_rows": rows,
        "msp_years": [c.replace("KMS", "").strip() for c in year_cols],
        "msp_source": path.name,
    }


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
