"""Application logging: one log file (logs/app.log) plus the console.

Every request gets a line with a request id, status and latency. Failed requests
carry the error message, and unhandled exceptions are logged with a traceback.
Environment variables: LOG_DIR (default <project>/logs), LOG_LEVEL (default INFO).
Request bodies, uploaded files and secrets are never logged.
"""
import logging
import os
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import g, got_request_exception, request

log = logging.getLogger("kolam")

# request settings and result fields worth recording for the API calls
REQUEST_KEYS = ("size", "rows", "cols", "symmetry", "shape", "target_loops", "seed", "method", "crop")
RESULT_KEYS = ("seed", "fingerprint", "loop_count", "time", "method", "code")


def _configure():
    log_dir = Path(os.environ.get("LOG_DIR") or Path(__file__).resolve().parent.parent / "logs")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handlers = [logging.StreamHandler()]
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(log_dir / "app.log", maxBytes=1_000_000,
                                            backupCount=3, encoding="utf-8"))
        problem = None
    except OSError as e:                       # read-only host: keep logging to the console
        problem = e
    log.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    log.propagate = False
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)
    if problem:
        log.warning("no log file, console only: %s", problem)


def init_logging(app):
    if not log.handlers:
        _configure()

    @app.before_request
    def start_timer():
        g.started = time.perf_counter()
        g.request_id = uuid.uuid4().hex[:8]

    @app.after_request
    def log_request(response):
        ms = (time.perf_counter() - g.get("started", time.perf_counter())) * 1000
        details, level = [], logging.INFO
        body = response.get_json(silent=True) if response.is_json else None
        body = body if isinstance(body, dict) else {}
        if request.path.startswith("/api/") and request.method == "POST":
            sent = request.get_json(silent=True) if request.is_json else None
            sent = sent if isinstance(sent, dict) else (request.form if request.form else {})
            details += [f"{k}={str(sent[k])[:40]!r}" for k in REQUEST_KEYS if sent.get(k) not in (None, "")]
            details += [f"result_{k}={body[k]!r}" for k in RESULT_KEYS if body.get(k) is not None]
        if response.status_code >= 400 or body.get("success") is False:
            level = logging.ERROR if response.status_code >= 500 else logging.WARNING
            if body.get("error"):
                details.append(f"error={str(body['error'])[:200]!r}")
        log.log(level, "request id=%s %s %s status=%s ms=%.0f %s", g.get("request_id", "-"),
                request.method, request.path, response.status_code, ms, " ".join(details))
        return response

    def log_exception(sender, exception, **extra):
        log.error("unhandled exception id=%s %s %s", g.get("request_id", "-"),
                  request.method, request.path, exc_info=exception)

    got_request_exception.connect(log_exception, app, weak=False)
    log.info("application started")
