"""
GREEN Intel - single entrypoint.

    python app.py                 start the app (trains first if artifacts are missing)
    python app.py --train         force a retrain, then start
    python app.py --train-only    retrain and exit, do not serve
    python app.py --quick         use the fast training profile
    python app.py --port 8080     serve on another port
    python app.py --no-browser    do not open a browser window

WHY THIS FILE LOOKS LIKE THIS
-----------------------------
It used to be a 278-line Flask monolith. That version is still in git history
(`git log -- app.py`) and was superseded by the `greenintel/` package, but it
kept its own routes and its own copies of the model metrics - so running
`python app.py` served a second, staler application than `wsgi.py` did, and
`/supervised` reported "No evaluation metrics found" because the monolith never
passed any.

Two entrypoints serving one set of templates is a bug factory. This file is now
a launcher over the real application: one command, one app, one set of numbers.
`wsgi.py` remains the production entrypoint for gunicorn.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# A Windows console is cp1252 by default and print() RAISES on a character it
# cannot encode rather than dropping it -- so a single arrow or em dash in a
# banner takes down the whole launcher after the app has already loaded. Ask
# for UTF-8 and fall back to replacement characters if the terminal refuses.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

MODEL_PATH = BASE_DIR / "artifacts" / "crop_model.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
TRAIN_SCRIPT = BASE_DIR / "train.py"


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def artifacts_present() -> bool:
    return MODEL_PATH.is_file() and METRICS_PATH.is_file()


def run_training(quick: bool = False) -> bool:
    """
    Run train.py in a subprocess.

    A subprocess rather than an import: training loads scikit-learn, CatBoost
    and XGBoost, fits nine models and holds the whole dataset in memory. Doing
    that inside the web process would leave every one of those objects resident
    for the lifetime of the server. When the subprocess exits, the memory goes
    with it and the parent only reads the artifact it wrote.
    """
    if not TRAIN_SCRIPT.is_file():
        print(f"  ERROR: {TRAIN_SCRIPT.name} not found", file=sys.stderr)
        return False

    cmd = [sys.executable, str(TRAIN_SCRIPT)]
    if quick:
        cmd.append("--quick")

    print("=" * 70)
    print("TRAINING - this runs once; later starts reuse the saved artifacts.")
    print(f"  {' '.join(cmd)}")
    print("=" * 70)

    started = time.perf_counter()
    try:
        result = subprocess.run(cmd, cwd=str(BASE_DIR), check=False)
    except KeyboardInterrupt:
        print("\n  training interrupted", file=sys.stderr)
        return False

    if result.returncode != 0:
        print(f"\n  training failed (exit {result.returncode})", file=sys.stderr)
        return False

    print(f"\n  training finished in {time.perf_counter() - started:.1f}s")
    return True


def ensure_artifacts(force: bool, quick: bool) -> bool:
    """Train when asked to, or when there is nothing to serve."""
    if force:
        return run_training(quick)

    if artifacts_present():
        print(f"  model   {MODEL_PATH.relative_to(BASE_DIR)} "
              f"({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
        print(f"  metrics {METRICS_PATH.relative_to(BASE_DIR)}")
        return True

    missing = [p.name for p in (MODEL_PATH, METRICS_PATH) if not p.is_file()]
    print(f"  missing artifact(s): {', '.join(missing)} - training now")
    return run_training(quick)


# --------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------

def open_browser_later(url: str, delay: float = 1.5) -> None:
    def _open():
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass        # a headless box has no browser; never fail the server for it
    threading.Thread(target=_open, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Start GREEN Intel (trains first if needed).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", action="store_true", help="force a retrain before starting")
    parser.add_argument("--train-only", action="store_true", help="retrain and exit without serving")
    parser.add_argument("--quick", action="store_true", help="fast training profile (fewer CV repeats)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="port (default 5000)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    parser.add_argument("--debug", action="store_true", help="enable the Flask reloader (development only)")
    args = parser.parse_args(argv)

    print("\n" + "=" * 70)
    print("  GREEN Intel - crop recommendation")
    print("=" * 70)

    # ---- artifacts ----
    print("\n[1/3] Artifacts")
    if not ensure_artifacts(force=args.train or args.train_only, quick=args.quick):
        print("\nCannot start without a model. Fix the training error above and retry.",
              file=sys.stderr)
        return 1

    if args.train_only:
        print("\n--train-only: artifacts written, not serving.")
        return 0

    # ---- configuration ----
    print("\n[2/3] Configuration")
    # A development default so `python app.py` works out of the box. Production
    # runs through wsgi.py with APP_ENV=production, where greenintel.config
    # refuses to start without a real SECRET_KEY and ADMIN_TOKEN.
    os.environ.setdefault("APP_ENV", "development")
    os.environ.setdefault("SECRET_KEY", "dev-only-insecure-key-do-not-deploy")
    if args.debug:
        os.environ["FLASK_DEBUG"] = "true"
    print(f"  env   {os.environ['APP_ENV']}")
    print(f"  debug {os.environ.get('FLASK_DEBUG', 'false')}")

    from greenintel import __version__, create_app
    from greenintel.extensions import model_service

    app = create_app()
    health = model_service.health()

    if not health["model_loaded"]:
        print(f"\n  WARNING: model did not load - {health.get('error')}", file=sys.stderr)
        print("  The site will start but /predict will answer 503.", file=sys.stderr)
    else:
        print(f"  model {health['model_name']} - {health['n_classes']} classes")
        if health.get("degraded"):
            print(f"  NOTE  {health.get('degraded_reason')}")

    # ---- serve ----
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"\n[3/3] Serving GREEN Intel {__version__}")
    print(f"\n  ->  {url}")
    print(f"     {url}/predict      recommendation + benchmark leaderboard")
    print(f"     {url}/supervised   model comparison")
    print(f"     {url}/analysis     exploratory charts")
    print(f"     {url}/admin        alpha dashboard (dev: no token needed)")
    print(f"     {url}/ready        readiness probe")
    print("\n  Ctrl+C to stop.\n")

    if not args.no_browser and not args.debug:
        # Skipped under --debug: the reloader spawns a second process and you
        # would get two browser tabs.
        open_browser_later(url + "/predict")

    try:
        # Werkzeug's dev server, threaded so the leaderboard fetch does not
        # queue behind the page request that triggered it. Not for production:
        # wsgi.py + gunicorn (or waitress on Windows) is the deployment path.
        app.run(host=args.host, port=args.port, debug=args.debug,
                threaded=True, use_reloader=args.debug)
    except KeyboardInterrupt:
        print("\n  stopped.")
    except OSError as exc:
        print(f"\n  Could not bind {args.host}:{args.port} - {exc}", file=sys.stderr)
        print(f"  Another process may be using it. Try: python app.py --port {args.port + 1}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
