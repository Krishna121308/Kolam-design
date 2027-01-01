"""Settings read from the environment. No secrets are written in the code."""
import os
import secrets

from webapp.logging_setup import log


def load_config(app):
    key = os.environ.get("SECRET_KEY")
    if not key:
        key = secrets.token_hex(32)      # random, lasts until the process restarts
        log.warning("SECRET_KEY is not set; using a temporary random key")
    app.config["SECRET_KEY"] = key
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB upload limit


def debug_enabled():
    return os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true")
