"""
The regression tests that would have caught every bug found in the audit.

    pip install -r requirements-dev.txt
    pytest -q
"""

from __future__ import annotations

import io
import json
import re

import pytest

from greenintel import create_test_app
from greenintel.contract import FEATURES, ValidationError, parse_features

VALID = {"N": 90, "P": 42, "K": 43, "temperature": 20.9,
         "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    # Point the prediction store at a throwaway file so tests never touch
    # whatever real alpha data sits in instance/.
    from greenintel.config import TestConfig

    TestConfig.DATABASE_PATH = tmp_path_factory.mktemp("db") / "test.sqlite3"
    return create_test_app()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def model_ready(app):
    from greenintel.extensions import model_service
    if not model_service.ready:
        pytest.skip("no model artifact available")
    return model_service


# ------------------------------------------------------------ contract

def test_feature_order_is_frozen():
    """The bug: /upload built columns in a different case than fit time."""
    assert FEATURES == ("N", "P", "K", "temperature", "humidity", "ph", "rainfall")


def test_parse_reports_every_error_at_once():
    with pytest.raises(ValidationError) as exc:
        parse_features({"N": "abc", "P": 42})
    assert len(exc.value.errors) >= 2


@pytest.mark.parametrize("field,value", [("ph", 99), ("humidity", -1), ("N", "x"), ("rainfall", None)])
def test_rejects_bad_values(field, value):
    payload = {**VALID, field: value}
    with pytest.raises(ValidationError):
        parse_features(payload)


def test_out_of_support_is_flagged_not_rejected():
    """rainfall=2000 is physically possible but 7x anything the model ever saw."""
    fv = parse_features({**VALID, "rainfall": 2000})
    assert "rainfall" in fv.out_of_support


def test_in_support_is_not_flagged():
    assert parse_features(VALID).out_of_support == []


# --------------------------------------------------------------- health

def test_health_is_always_ok(client):
    assert client.get("/health").status_code == 200


def test_ready_reports_model_state(client):
    body = client.get("/ready").get_json()
    assert "model_loaded" in body and "degraded" in body


# -------------------------------------------------------------- predict

def test_predict_json_roundtrip(client, model_ready):
    res = client.post("/predict", json=VALID)
    assert res.status_code == 200
    body = res.get_json()
    assert body["prediction"]
    assert 0 <= body["confidence"] <= 100
    assert body["reliability"] == "ok"
    assert len(body["top_k"]) >= 1


def test_predict_flags_extrapolation(client, model_ready):
    """
    The audit's headline finding: rainfall=3000 scored 99.00% confidence, higher
    than a legitimate input. It must now come back flagged.
    """
    res = client.post("/predict", json={**VALID, "rainfall": 3000})
    assert res.status_code == 200
    assert res.get_json()["reliability"] == "out_of_distribution"


def test_predict_rejects_missing_field(client):
    bad = {k: v for k, v in VALID.items() if k != "ph"}
    res = client.post("/predict", json=bad)
    assert res.status_code == 400
    assert "ph" in json.dumps(res.get_json())


def test_predict_rejects_garbage_body(client):
    res = client.post("/predict", data="not json", content_type="application/json")
    assert res.status_code == 400


# --------------------------------------------------------------- upload

def _csv(rows: list[dict], header: list[str] | None = None) -> io.BytesIO:
    """Build a CSV whose header casing can differ from the canonical field names."""
    header = header or list(VALID)
    canonical = {h.lower(): h for h in VALID}
    lines = [",".join(header)]
    lines += [",".join(str(r[canonical[h.lower()]]) for h in header) for r in rows]
    return io.BytesIO("\n".join(lines).encode())


def test_upload_scores_rows(client, model_ready):
    """
    The regression: this path raised ValueError on EVERY request because the
    route lowercased the headers the model was fitted with.
    """
    data = {"file": (_csv([VALID, VALID]), "soil.csv")}
    res = client.post("/upload", data=data, content_type="multipart/form-data",
                      headers={"Accept": "application/json"})
    assert res.status_code == 200, res.get_data(as_text=True)[:300]
    body = res.get_json()
    assert body["rows"] == 2
    assert body["results"][0]["predicted_crop"]


def test_upload_accepts_lowercase_headers(client, model_ready):
    header = [h.lower() for h in VALID]
    data = {"file": (_csv([VALID], header=header), "soil.csv")}
    res = client.post("/upload", data=data, content_type="multipart/form-data",
                      headers={"Accept": "application/json"})
    assert res.status_code == 200


def test_upload_rejects_missing_column(client):
    header = [h for h in VALID if h != "ph"]
    data = {"file": (_csv([VALID], header=header), "soil.csv")}
    res = client.post("/upload", data=data, content_type="multipart/form-data",
                      headers={"Accept": "application/json"})
    assert res.status_code == 400
    assert "ph" in res.get_json()["error"]


def test_upload_skips_non_numeric_rows(client, model_ready):
    rows = [VALID, {**VALID, "N": "oops"}]
    data = {"file": (_csv(rows), "soil.csv")}
    res = client.post("/upload", data=data, content_type="multipart/form-data",
                      headers={"Accept": "application/json"})
    assert res.status_code == 200
    assert res.get_json()["skipped_rows"] == 1


def test_upload_flags_out_of_range_rows(client, model_ready):
    """Batch scoring must apply the same support check as single prediction."""
    rows = [VALID, {**VALID, "rainfall": 3000}]
    data = {"file": (_csv(rows), "soil.csv")}
    res = client.post("/upload", data=data, content_type="multipart/form-data",
                      headers={"Accept": "application/json"})
    assert res.status_code == 200
    results = res.get_json()["results"]
    assert results[0]["reliability"] == "ok"
    assert results[1]["reliability"] == "out_of_distribution"
    assert "rainfall" in results[1]["out_of_support"]


def test_upload_rejects_non_csv(client):
    data = {"file": (io.BytesIO(b"\x00\x01"), "payload.exe")}
    res = client.post("/upload", data=data, content_type="multipart/form-data",
                      headers={"Accept": "application/json"})
    assert res.status_code == 400


# ---------------------------------------------------------------- pages

@pytest.mark.parametrize(
    "route", ["/", "/analysis", "/msp", "/supervised", "/cube", "/climate", "/predict",
              "/upload", "/research"])
def test_pages_render(client, route):
    assert client.get(route).status_code == 200


NAV_LABELS = ["Overview", "Recommend", "Climate", "Models", "Analysis", "Paper",
              "Batch", "Prices"]


@pytest.mark.parametrize(
    "route", ["/", "/predict", "/climate", "/supervised", "/analysis", "/upload",
              "/msp", "/research"])
def test_every_page_carries_the_shared_nav(client, route):
    """
    The reported bug: the rebuilt predict page shipped with no navigation at
    all, so there was no way to reach any other page from it.
    """
    html = client.get(route).get_data(as_text=True)
    missing = [label for label in NAV_LABELS if f">{label}</a>" not in html]
    assert not missing, f"{route} is missing nav links: {missing}"
    assert "editorial.css" in html, f"{route} does not load the shared stylesheet"


EMOJI_RANGES = [
    (0x1F300, 0x1FAFF), (0x2600, 0x27BF), (0x2B00, 0x2BFF), (0x25A0, 0x25FF),
]


def _emoji_in(text: str) -> list[str]:
    return [c for c in text
            if any(lo <= ord(c) <= hi for lo, hi in EMOJI_RANGES)]


@pytest.mark.parametrize(
    "route", ["/", "/predict", "/climate", "/supervised", "/analysis", "/upload",
              "/msp", "/research"])
def test_no_emoji_used_as_icons(client, route):
    """
    Design rule: icons are inline SVG, never emoji.

    Emoji render differently on every platform, cannot inherit `color`, and are
    announced as prose by screen readers in the middle of a label.
    """
    found = _emoji_in(client.get(route).get_data(as_text=True))
    assert not found, f"{route} renders emoji: {found[:10]}"


@pytest.mark.parametrize(
    "route", ["/", "/predict", "/climate", "/supervised", "/analysis", "/upload",
              "/msp", "/research"])
def test_theme_toggle_and_no_flash_bootstrap(client, route):
    html = client.get(route).get_data(as_text=True)
    assert 'id="theme-toggle"' in html, f"{route} has no theme control"
    # The inline bootstrap must run before any stylesheet paints, otherwise a
    # dark-mode reader gets a white flash on every navigation.
    assert "gi-theme" in html, f"{route} is missing the no-flash theme bootstrap"


def test_light_is_the_default_theme(client):
    css = client.get("/static/editorial.css").get_data(as_text=True)
    assert "--paper: #fbf9f4" in css, "light palette is not the :root default"
    assert '[data-theme="dark"]' in css, "dark theme should remain available"
    # Dark must be an explicit choice, never inferred from the OS.
    assert "prefers-color-scheme" not in css


def test_css_respects_reduced_motion_and_focus(client):
    css = client.get("/static/editorial.css").get_data(as_text=True)
    assert "prefers-reduced-motion" in css
    assert ":focus-visible" in css


def test_analysis_gallery_is_server_rendered(client, app):
    """
    The reported bug: the gallery was built entirely in JavaScript from a
    hardcoded array, so one scripting error left the grid empty and a renamed
    file produced a broken image with no warning. Every chart must now be in
    the HTML the server sends.
    """
    from pathlib import Path

    from greenintel.charts import discover_charts

    on_disk = discover_charts(Path(app.static_folder) / "images")
    html = client.get("/analysis").get_data(as_text=True)

    figures = re.findall(r'<figure class="plate"[^>]*data-zoom', html)
    assert len(figures) == len(on_disk), (
        f"{len(on_disk)} charts on disk but {len(figures)} rendered")
    assert "const CHARTS" not in html, "gallery is still being built in JavaScript"


def test_every_gallery_image_resolves(client, app):
    """A referenced chart that 404s is exactly the 'not showing' symptom."""
    html = client.get("/analysis").get_data(as_text=True)
    srcs = re.findall(r'src="(/static/images/[^"]+)"', html)
    assert srcs, "no chart images referenced at all"
    broken = [s for s in srcs if client.get(s).status_code != 200]
    assert not broken, f"broken chart URLs: {broken[:5]}"


def test_no_chart_on_disk_is_omitted(client, app):
    """Discovery is filesystem-driven, so nothing can sit unreferenced."""
    import urllib.parse
    from pathlib import Path

    from greenintel.charts import discover_charts

    html = client.get("/analysis").get_data(as_text=True)

    # Decode what the page actually emitted rather than guessing how it was
    # encoded. url_for escapes spaces, parentheses and non-ASCII, and the exact
    # set differs from urllib.parse.quote's defaults -- comparing against a
    # re-encoded filename tests the guess, not the page.
    rendered = {
        urllib.parse.unquote(src).rsplit("/", 1)[-1]
        for src in re.findall(r'src="(/static/images/[^"]+)"', html)
    }
    on_disk = {c["file"] for c in discover_charts(Path(app.static_folder) / "images")}

    missing = sorted(on_disk - rendered)
    assert not missing, f"charts on disk but not on the page: {missing}"


def test_gallery_figures_are_zoomable(client):
    html = client.get("/analysis").get_data(as_text=True)
    assert html.count("data-zoom") >= 30, "figures are not marked zoomable"
    assert "data-reveal" in html, "reveal animation hooks are missing"


def test_lightbox_and_reveal_ship_in_shared_js(client):
    js = client.get("/static/editorial.js").get_data(as_text=True)
    assert "attachZoom" in js and "openLightbox" in js
    assert "attachReveal" in js
    # Reveal must arm from JS, never from CSS, or a script failure hides
    # content permanently.
    css = client.get("/static/editorial.css").get_data(as_text=True)
    assert "[data-reveal].reveal-armed" in css
    assert "prefers-reduced-motion" in css


def test_research_page_renders_the_manuscript(client):
    html = client.get("/research").get_data(as_text=True)
    assert "could not be loaded" not in html, "manuscript failed to load"
    assert '<article class="manuscript"' in html
    assert "Bayes" in html, "manuscript body is missing"
    assert html.count("<table>") >= 5, "manuscript tables did not render"


def test_research_math_survives_markdown(client):
    """
    Markdown's emphasis rule rewrites underscores, which corrupts every
    equation containing a subscript. Math spans must be protected before
    conversion and restored after.
    """
    html = client.get("/research").get_data(as_text=True)
    dollar = "$"
    pattern = re.escape(dollar) + r"[^" + re.escape(dollar) + r"\n]{1,120}" + re.escape(dollar)
    spans = re.findall(pattern, html)
    assert spans, "no math spans found at all"
    mangled = [s for s in spans if "<em>" in s or "<strong>" in s]
    assert not mangled, f"markdown mangled math: {mangled[:3]}"


def test_research_figures_are_allow_listed(client):
    """Figures live outside static/, so they are served by name allow-list."""
    assert client.get("/research/figures/fig1_leaderboard.png").status_code == 200
    # Anything not on the list is a 404, including traversal attempts.
    assert client.get("/research/figures/evil.png").status_code == 404
    assert client.get("/research/figures/../../manuscript.md").status_code == 404
    assert client.get("/research/figures/..%2f..%2fmanuscript.md").status_code == 404


@pytest.mark.parametrize("key", ["manuscript.md", "manuscript.tex", "metrics.json"])
def test_research_downloads(client, key):
    res = client.get(f"/research/download/{key}")
    assert res.status_code == 200
    assert len(res.data) > 1000
    assert "attachment" in res.headers.get("Content-Disposition", "")


def test_research_rejects_unknown_download(client):
    assert client.get("/research/download/secrets").status_code == 404
    assert client.get("/research/download/../config.py").status_code == 404


def test_msp_prices_come_from_the_dataset(client):
    """Prices used to be hardcoded in the template; they must come from the CSV."""
    html = client.get("/msp").get_data(as_text=True)
    assert "msp_rows" not in html          # the variable name must not leak
    assert "Sesamum" in html or "Paddy" in html


def test_404_renders_a_real_page(client):
    """The original app referenced templates/404.html, which did not exist."""
    res = client.get("/definitely-not-a-route")
    assert res.status_code == 404
    assert b"404" in res.data


def test_404_as_json(client):
    res = client.get("/nope", headers={"Accept": "application/json"})
    assert res.status_code == 404
    assert res.get_json()["status"] == 404


@pytest.mark.parametrize("template", ["predict.html", "supervised.html", "upload.html"])
def test_shared_templates_render_without_context(app, template):
    """
    templates/ is shared with the legacy app.py, which supplies none of the
    new context variables.

    This caught a real regression: predict.html called url_for("api.feedback")
    and supervised.html read metrics.data_quality, so running `python app.py`
    turned both pages into 500s. Jinja prints an undefined value as an empty
    string but raises the moment you read an attribute of one or pipe it
    through a filter -- these pages must degrade, not disappear.
    """
    # A request context, not just an app context: these templates call
    # csrf_token() and read `request`.
    with app.test_request_context("/"):
        from flask import render_template
        html = render_template(template)
    assert len(html) > 500


def test_error_pages_render_without_blueprint_endpoints(app):
    """The error template must not depend on an endpoint name."""
    with app.test_request_context("/"):
        from flask import render_template
        for code in (400, 404, 413, 429, 500):
            html = render_template(f"errors/{code}.html", title="t", detail="d")
            assert str(code) in html


def test_security_headers(client):
    headers = client.get("/").headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"


def test_request_id_is_echoed(client):
    res = client.get("/", headers={"X-Request-ID": "trace-abc"})
    assert res.headers["X-Request-ID"] == "trace-abc"


# -------------------------------------------------------- storage/feedback

ADMIN = {"token": "test-admin-token"}


def test_prediction_is_persisted(client, model_ready):
    body = client.post("/predict", json=VALID).get_json()
    assert body["prediction_id"], "prediction was not recorded"


def test_feedback_roundtrip(client, model_ready):
    pid = client.post("/predict", json=VALID).get_json()["prediction_id"]
    res = client.post("/feedback", json={"prediction_id": pid, "verdict": "correct"})
    assert res.status_code == 200
    assert res.get_json()["verdict"] == "correct"


def test_feedback_with_actual_crop(client, model_ready):
    pid = client.post("/predict", json=VALID).get_json()["prediction_id"]
    res = client.post("/feedback", json={
        "prediction_id": pid, "verdict": "incorrect", "actual_crop": "maize",
    })
    assert res.status_code == 200


def test_feedback_rejects_unknown_crop(client, model_ready):
    pid = client.post("/predict", json=VALID).get_json()["prediction_id"]
    res = client.post("/feedback", json={
        "prediction_id": pid, "verdict": "incorrect", "actual_crop": "dragonfruit",
    })
    assert res.status_code == 400


def test_feedback_rejects_unknown_id(client):
    res = client.post("/feedback", json={"prediction_id": "0" * 32, "verdict": "correct"})
    assert res.status_code == 404


def test_feedback_rejects_bad_verdict(client):
    res = client.post("/feedback", json={"prediction_id": "x", "verdict": "maybe"})
    assert res.status_code == 400


def test_admin_requires_token(client):
    """Wrong or missing token must look identical to a route that does not exist."""
    assert client.get("/admin/").status_code == 404
    assert client.get("/admin/?token=wrong").status_code == 404


def test_admin_renders_with_token(client, model_ready):
    client.post("/predict", json=VALID)
    res = client.get("/admin/", query_string=ADMIN)
    assert res.status_code == 200
    assert b"Alpha Dashboard" in res.data


def test_admin_summary_counts_predictions(client, model_ready):
    client.post("/predict", json=VALID)
    body = client.get("/admin/summary.json", query_string=ADMIN).get_json()
    assert body["enabled"] is True
    assert body["total"] >= 1


def test_admin_csv_export(client, model_ready):
    client.post("/predict", json=VALID)
    res = client.get("/admin/export.csv", query_string=ADMIN)
    assert res.status_code == 200
    assert "text/csv" in res.headers["Content-Type"]
    assert b"prediction" in res.data


def test_ood_prediction_is_recorded_as_flagged(client, model_ready):
    client.post("/predict", json={**VALID, "rainfall": 3000})
    body = client.get("/admin/summary.json", query_string=ADMIN).get_json()
    assert body["by_reliability"].get("out_of_distribution", 0) >= 1


# ------------------------------------------------- dependency declaration

def test_every_imported_package_is_declared():
    """
    Every third-party module the app imports must appear in a requirements file.

    This project has shipped this bug twice: flask-wtf and flask-limiter were
    imported but undeclared, so a clean install could not start the app; later
    markdown and bleach were imported by the research page, so /research
    degraded to an error state on any machine that did not happen to have them.
    Both only surfaced in CI, on a clean install. This test moves that check
    to the developer's machine.
    """
    import ast
    import re
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent

    declared = set()
    for name in ("requirements.txt", "requirements-dev.txt"):
        path = root / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if not line or line.startswith("-r"):
                continue
            pkg = re.split(r"[=<>!;\[]", line)[0].strip().lower()
            declared.add(pkg.replace("-", "_"))

    # Distribution name differs from the import name for these.
    ALIASES = {
        "sklearn": "scikit_learn",
        "flask_wtf": "flask_wtf",
        "flask_limiter": "flask_limiter",
        "dateutil": "python_dateutil",
        "yaml": "pyyaml",
    }

    imported: set[str] = set()
    for py in (root / "greenintel").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                # level > 0 is a relative import within the package.
                if node.level == 0 and node.module:
                    imported.add(node.module.split(".")[0])

    third_party = {
        name for name in imported
        if name not in sys.stdlib_module_names
        and name not in {"greenintel", "tests"}
    }

    missing = sorted(
        name for name in third_party
        if ALIASES.get(name, name) not in declared and name not in declared
    )
    assert not missing, (
        f"imported but not declared in requirements: {missing}. "
        "A clean install will fail or silently degrade."
    )
