"""
Operator view of what the alpha is actually doing.

Guarded by ADMIN_TOKEN, supplied as ?token=... or an X-Admin-Token header.
This is deliberately the simplest thing that is not "open to the internet":
a shared secret, compared in constant time, over HTTPS. It is adequate for a
single-operator alpha and inadequate for anything with more than one operator,
at which point it should be replaced with real accounts rather than extended.
"""

from __future__ import annotations

import csv
import io
import secrets

from flask import Blueprint, Response, abort, current_app, jsonify, render_template, request

from ..extensions import limiter
from ..storage import storage

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


def _authorised() -> bool:
    expected = current_app.config.get("ADMIN_TOKEN")
    if not expected:
        # No token configured: allow only outside production. config.validate()
        # already refuses to start a production process without one.
        return current_app.config["ENV"] != "production"
    supplied = request.headers.get("X-Admin-Token") or request.args.get("token", "")
    # compare_digest, not ==, so the comparison does not leak the token's
    # length or prefix through timing.
    return secrets.compare_digest(supplied, expected)


@admin_bp.before_request
def _guard():
    if not _authorised():
        abort(404)  # 404, not 403: do not confirm the endpoint exists


@admin_bp.route("/")
@limiter.limit("60 per hour")
def dashboard():
    only_flagged = request.args.get("flagged") == "1"
    return render_template(
        "admin.html",
        summary=storage.summary(),
        rows=storage.recent(limit=200, only_flagged=only_flagged),
        only_flagged=only_flagged,
        token=request.args.get("token", ""),
    )


@admin_bp.route("/summary.json")
@limiter.limit("60 per hour")
def summary_json():
    return jsonify(storage.summary())


@admin_bp.route("/export.csv")
@limiter.limit("10 per hour")
def export_csv():
    """
    Export for failure analysis in pandas or a notebook.

    This is the file that turns an alpha into evidence: rows where
    feedback = 'incorrect' are the only real-world errors the project has.
    """
    rows = storage.recent(limit=1000)
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=greenintel-predictions.csv"},
    )
