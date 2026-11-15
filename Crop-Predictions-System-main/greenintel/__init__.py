"""GreenIntel application factory."""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Flask, jsonify, render_template, request, url_for
from flask_wtf.csrf import CSRFError

from . import logging_setup
from .config import BASE_DIR, Config, TestConfig, validate
from .extensions import csrf, limiter, model_service
from .model_service import load_metrics_file
from .storage import storage

log = logging.getLogger(__name__)

__version__ = "2.0.0"


def create_app(config: type[Config] | None = None) -> Flask:
    config = config or Config
    validate(config)

    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config.from_object(config)

    logging_setup.configure(app)
    _init_extensions(app)
    _load_artifacts(app, config)
    _register_blueprints(app)
    _register_endpoint_aliases(app)
    _register_error_handlers(app)
    _register_security_headers(app)

    log.info("GreenIntel %s started in %s mode", __version__, config.ENV)
    return app


def create_test_app() -> Flask:
    return create_app(TestConfig)


def _init_extensions(app: Flask) -> None:
    csrf.init_app(app)
    limiter.init_app(app)
    app.config.setdefault("RATELIMIT_STORAGE_URI", app.config["RATELIMIT_STORAGE_URI"])
    limiter.default_limits = app.config["RATELIMIT_DEFAULT"].split(";")


def _load_artifacts(app: Flask, config: type[Config]) -> None:
    """
    Load the model once per worker process, at startup rather than on first request.

    Doing it here means a broken artifact shows up in deploy logs and in /ready
    immediately, instead of as a 500 for whichever user happens to arrive first.
    """
    model_service.load(
        bundle_path=Path(app.config["MODEL_PATH"]),
        legacy_path=Path(app.config["LEGACY_MODEL_PATH"]),
        min_confidence=app.config["MIN_CONFIDENCE"],
        top_k=app.config["TOP_K"],
    )
    metrics = load_metrics_file(Path(app.config["METRICS_PATH"]))
    if not metrics:
        metrics = model_service.metrics()
    app.config["MODEL_METRICS"] = metrics

    if app.config["STORE_PREDICTIONS"]:
        storage.init(Path(app.config["DATABASE_PATH"]))
    else:
        log.info("prediction storage disabled by configuration")

    if not model_service.ready and config.ENV == "production":
        # Start anyway and report unready: a worker that exits here would be
        # restarted forever by the supervisor with no page explaining why.
        log.critical("starting WITHOUT a usable model; /ready will report 503")


def _register_blueprints(app: Flask) -> None:
    from .blueprints import admin_bp, api_bp, pages_bp

    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(admin_bp)


def _register_endpoint_aliases(app: Flask) -> None:
    """
    Compatibility shim for the existing templates.

    Moving routes into blueprints renames every endpoint: `home` becomes
    `pages.home`, `predict` becomes `api.predict`. The seven existing templates
    all call url_for('home'), url_for('predict') and so on, so without this they
    would every one raise BuildError at render time.

    Rather than rewrite templates as part of a structural refactor -- two risky
    changes in one step -- this resolves a bare endpoint name to the blueprint
    that owns it. Remove it once the templates have been updated; the test suite
    will tell you when nothing depends on it.
    """
    prefixes = ("pages", "api")

    def _retry(error: Exception, endpoint: str, values: dict):  # type: ignore[no-untyped-def]
        if "." not in endpoint:
            for prefix in prefixes:
                candidate = f"{prefix}.{endpoint}"
                if candidate in app.view_functions:
                    log.debug("url_for('%s') resolved to '%s'", endpoint, candidate)
                    return url_for(candidate, **values)
        raise error

    app.url_build_error_handlers.append(_retry)


def _wants_json() -> bool:
    return request.is_json or request.accept_mimetypes.best == "application/json"


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(400)
    def bad_request(error):  # type: ignore[no-untyped-def]
        return _error_response(400, "Bad request", str(getattr(error, "description", "")))

    @app.errorhandler(404)
    def not_found(error):  # type: ignore[no-untyped-def]
        return _error_response(404, "Page not found", "That page does not exist.")

    @app.errorhandler(413)
    def too_large(error):  # type: ignore[no-untyped-def]
        limit_mb = app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024)
        return _error_response(413, "File too large", f"Uploads are limited to {limit_mb:.0f} MB.")

    @app.errorhandler(429)
    def rate_limited(error):  # type: ignore[no-untyped-def]
        return _error_response(429, "Too many requests", "Please slow down and try again shortly.")

    @app.errorhandler(CSRFError)
    def csrf_error(error):  # type: ignore[no-untyped-def]
        log.warning("CSRF rejection on %s: %s", request.path, error.description)
        return _error_response(400, "Session expired", "Please reload the page and try again.")

    @app.errorhandler(500)
    @app.errorhandler(Exception)
    def internal_error(error):  # type: ignore[no-untyped-def]
        # Log the traceback; never put it in the response.
        log.exception("unhandled error on %s %s", request.method, request.path)
        return _error_response(500, "Something went wrong", "The error has been logged.")


def _error_response(status: int, title: str, detail: str):
    if _wants_json():
        return jsonify({"error": title, "detail": detail, "status": status}), status
    try:
        return render_template(f"errors/{status}.html", title=title, detail=detail), status
    except Exception:  # noqa: BLE001 - a missing error template must not mask the error
        log.error("error template errors/%s.html is missing", status)
        return f"<h1>{status} - {title}</h1><p>{detail}</p>", status


def _register_security_headers(app: Flask) -> None:
    @app.after_request
    def _headers(response):  # type: ignore[no-untyped-def]
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if app.config["ENV"] == "production":
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response
