"""
Production entrypoint.

    gunicorn --bind 0.0.0.0:8000 --workers 2 --timeout 30 wsgi:app

Development:

    python wsgi.py
"""

from greenintel import create_app

app = create_app()

if __name__ == "__main__":
    # 127.0.0.1, not 0.0.0.0: the dev server should not be reachable from the
    # network, especially with the debugger (which is an RCE console) enabled.
    app.run(host="127.0.0.1", port=5000, debug=app.config["DEBUG"])
