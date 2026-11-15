"""
Prediction endpoints: one single-row, one batch CSV.

Both build their feature matrix through greenintel.contract, so they cannot drift
apart the way the original /predict (unnamed numpy array) and /upload
(lowercased DataFrame) did -- that drift is what made /upload raise ValueError on
every request while /predict kept working.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from flask import (
    Blueprint,
    current_app,
    flash,
    g,
    jsonify,
    render_template,
    request,
    send_file,
    url_for,
)

from ..contract import (
    FEATURES,
    HARD_LIMITS,
    ValidationError,
    canonicalise_columns,
    missing_features,
    parse_features,
)
from ..extensions import limiter, model_service
from ..model_service import ModelUnavailable
from ..storage import storage

log = logging.getLogger(__name__)
api_bp = Blueprint("api", __name__)


def _wants_json() -> bool:
    return (
        request.is_json
        or request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.accept_mimetypes.best == "application/json"
    )


@api_bp.route("/artifacts/metrics.json")
@limiter.exempt
def metrics_file():
    """
    Serve the training export to the dashboard.

    artifacts/ sits outside static/ on purpose -- it is a build output, not a
    shipped asset, and it is gitignored. Rather than move it under static/ (and
    have a stale copy committed by accident) we serve the one file the UI needs,
    by an explicit path, with no directory traversal surface.
    """
    path = Path(current_app.config["METRICS_PATH"])
    if not path.is_file():
        # 404 with a body the dashboard can show: it retries on this.
        return jsonify({
            "error": "metrics.json has not been generated yet",
            "hint": "run: python train.py",
        }), 404
    return send_file(path, mimetype="application/json", max_age=0)


def _predict_context() -> dict:
    """
    Context every render of predict.html needs.

    Built once here so the three render sites cannot drift apart. feedback_url
    is passed as a value rather than resolved with url_for() inside the
    template, because templates/ is shared with the legacy app.py, which has no
    feedback endpoint.
    """
    metrics = current_app.config.get("MODEL_METRICS") or {}
    return {
        "support": model_service.support,
        "crop_classes": model_service.classes(),
        "feedback_url": url_for("api.feedback"),
        "metrics_url": url_for("api.metrics_file"),
        # The envelope of Indian conditions, shown beside the model's own
        # training range so the two are never conflated.
        "climate_envelope": metrics.get("climate_envelope") or {},
        "hard_limits": {k: list(v) for k, v in HARD_LIMITS.items()},
        "served_model": model_service.health().get("model_name"),
    }


# --------------------------------------------------------------------------
# Single prediction
# --------------------------------------------------------------------------
@api_bp.route("/predict", methods=["GET", "POST"])
@limiter.limit("20 per minute")
def predict():
    if request.method == "GET":
        return render_template("predict.html", **_predict_context())

    json_mode = _wants_json()
    payload = request.get_json(silent=True) if request.is_json else request.form.to_dict()
    if payload is None:
        return _fail(json_mode, ["Request body is not valid JSON"], 400)

    try:
        fv = parse_features(payload, support=model_service.support)
    except ValidationError as exc:
        # Log the field names that failed, never the values: soil readings tied to
        # an IP are user data, and logs are the easiest place to leak them.
        log.info("validation rejected", extra={"fields": len(exc.errors)})
        return _fail(json_mode, exc.errors, 400)

    try:
        result = model_service.predict_one(fv)
    except ModelUnavailable as exc:
        log.error("prediction requested with no model: %s", exc)
        return _fail(json_mode, ["Prediction model is currently unavailable"], 503)
    except Exception:  # noqa: BLE001
        log.exception("inference failed")
        return _fail(json_mode, ["Prediction failed, please try again"], 500)

    log.info(
        "prediction served",
        extra={
            "crop": result.crop,
            "confidence": round(result.confidence, 2),
            "reliability": result.reliability,
            "ood_features": ",".join(result.out_of_support) or None,
        },
    )

    # Record after responding-relevant work is done but before returning, so the
    # id can be handed to the client for feedback. A storage failure is logged
    # inside record() and must never fail the prediction the user asked for.
    prediction_id = storage.record(
        values=fv.values,
        prediction=result.crop,
        confidence=result.confidence,
        reliability=result.reliability,
        out_of_support=result.out_of_support,
        model_name=model_service.health().get("model_name"),
        request_id=getattr(g, "request_id", None),
        source="api" if request.is_json else "web",
    )

    if json_mode:
        return jsonify({**result.as_dict(), "prediction_id": prediction_id})
    return render_template(
        "predict.html",
        prediction=result.crop,
        confidence=f"{result.confidence:.2f}",
        result=result.as_dict(),
        prediction_id=prediction_id,
        form_data=payload,
        **_predict_context(),
    )


# --------------------------------------------------------------------------
# Feedback: the only source of ground truth that is not the training set
# --------------------------------------------------------------------------
@api_bp.route("/feedback", methods=["POST"])
@limiter.limit("30 per minute")
def feedback():
    payload = request.get_json(silent=True) or request.form.to_dict()
    prediction_id = (payload.get("prediction_id") or "").strip()
    verdict = (payload.get("verdict") or "").strip().lower()

    if not prediction_id:
        return jsonify({"error": "prediction_id is required"}), 400
    if verdict not in {"correct", "incorrect"}:
        return jsonify({"error": "verdict must be 'correct' or 'incorrect'"}), 400
    if not storage.enabled:
        return jsonify({"error": "Feedback storage is not available"}), 503

    # Free text is accepted but bounded: it is written to a database and read
    # back into a page, so it is untrusted input with a length limit.
    actual = (payload.get("actual_crop") or "").strip()[:64] or None
    note = (payload.get("note") or "").strip()[:500] or None

    if actual and actual.lower() not in {c.lower() for c in model_service.classes()}:
        return jsonify({"error": f"'{actual}' is not a crop this model knows"}), 400

    if not storage.record_feedback(prediction_id, verdict, actual, note):
        return jsonify({"error": "Unknown prediction_id"}), 404

    log.info("feedback recorded", extra={"verdict": verdict, "actual_crop": actual})
    return jsonify({"status": "recorded", "verdict": verdict})


def _fail(json_mode: bool, errors: list[str], status: int):
    if json_mode:
        return jsonify({"error": errors[0], "errors": errors}), status
    for message in errors:
        flash(message, "danger")
    return render_template("predict.html", **_predict_context()), status


# --------------------------------------------------------------------------
# Batch CSV
# --------------------------------------------------------------------------
@api_bp.route("/upload", methods=["GET", "POST"])
@limiter.limit("10 per minute")
def upload():
    if request.method == "GET":
        return render_template("upload.html", required_columns=list(FEATURES))

    file = request.files.get("file")
    if file is None or not file.filename:
        return _upload_error("Please choose a CSV file.", 400)
    if not file.filename.lower().endswith(".csv"):
        return _upload_error("Only .csv files are accepted.", 400)

    max_rows = current_app.config["UPLOAD_MAX_ROWS"]
    try:
        # nrows caps the parse itself, so a 4 MB file of 500k rows never
        # materialises in memory. MAX_CONTENT_LENGTH caps the upload before this.
        df = pd.read_csv(file.stream, nrows=max_rows + 1)
    except pd.errors.EmptyDataError:
        return _upload_error("That file is empty.", 400)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        log.info("unparseable upload: %s", type(exc).__name__)
        return _upload_error("That file could not be read as CSV (check the delimiter and encoding).", 400)

    truncated = len(df) > max_rows
    if truncated:
        df = df.head(max_rows)
    if df.empty:
        return _upload_error("That file has a header but no data rows.", 400)

    df = canonicalise_columns(df)
    missing = missing_features(df)
    if missing:
        return _upload_error(f"Missing required columns: {', '.join(missing)}", 400)

    # Coerce to numeric and drop rows that cannot be scored, rather than letting a
    # single bad cell turn the whole column into object dtype and fail at predict.
    numeric = df.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    bad_rows = int(numeric.isna().any(axis=1).sum())
    numeric = numeric.dropna()
    if numeric.empty:
        return _upload_error("No row had valid numeric values in all seven feature columns.", 400)

    try:
        scored = model_service.predict_frame(numeric)
    except ModelUnavailable:
        return _upload_error("Prediction model is currently unavailable.", 503)
    except Exception:  # noqa: BLE001
        log.exception("batch inference failed")
        return _upload_error("Scoring failed. Please check the file and try again.", 500)

    flagged = int((scored["reliability"] != "ok").sum())
    log.info(
        "batch scored",
        extra={"rows": len(scored), "skipped_rows": bad_rows, "flagged": flagged,
               "truncated": truncated},
    )

    if truncated:
        flash(f"Only the first {max_rows:,} rows were scored.", "info")
    if bad_rows:
        flash(f"{bad_rows} row(s) were skipped because of non-numeric or missing values.", "warning")
    if flagged:
        flash(
            f"{flagged} row(s) fall outside the model's training range or scored below the "
            "confidence threshold - treat those predictions as unreliable.",
            "warning",
        )
    flash(f"Scored {len(scored):,} row(s).", "success")

    if _wants_json():
        return jsonify({
            "rows": len(scored),
            "skipped_rows": bad_rows,
            "truncated": truncated,
            "flagged": flagged,
            "results": scored.to_dict(orient="records"),
        })

    return render_template(
        "upload.html",
        required_columns=list(FEATURES),
        # to_html escapes cell contents by default; the template must render this
        # with |safe and must never be fed an un-escaped frame.
        table_html=scored.to_html(
            classes="table table-striped table-bordered table-sm", index=False, escape=True
        ),
        summary={"rows": len(scored), "skipped": bad_rows, "flagged": flagged},
    )


def _upload_error(message: str, status: int):
    if _wants_json():
        return jsonify({"error": message}), status
    flash(message, "danger")
    return render_template("upload.html", required_columns=list(FEATURES)), status


# --------------------------------------------------------------------------
# Operational endpoints
# --------------------------------------------------------------------------
@api_bp.route("/health")
@limiter.exempt
def health():
    """Liveness: the process is up. Always 200 so a 503 means the process is gone."""
    return jsonify({"status": "ok"})


@api_bp.route("/ready")
@limiter.exempt
def ready():
    """Readiness: this worker can actually serve predictions. Wire this to the LB."""
    state = model_service.health()
    return jsonify(state), (200 if state["model_loaded"] else 503)


@api_bp.route("/model-info")
@limiter.limit("30 per minute")
def model_info():
    """What is actually being served, for the UI and for support triage."""
    return jsonify({
        **model_service.health(),
        "features": list(FEATURES),
        "training_support": {k: list(v) for k, v in model_service.support.items()},
        "classes": model_service.classes(),
        "metrics": current_app.config["MODEL_METRICS"],
    })
