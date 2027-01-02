"""Settings read from the environment. No secrets are written in the code."""
import os
import secrets

from flask import abort, request

from webapp.logging_setup import log


def load_config(app):
    key = os.environ.get("SECRET_KEY")
    if not key:
        key = secrets.token_hex(32)      # random, lasts until the process restarts
        log.warning("SECRET_KEY is not set; using a temporary random key")
    app.config["SECRET_KEY"] = key
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB upload limit


    app.config["LABELLING_ENABLED"] = os.environ.get("DISABLE_LABELLING", "") != "1"

    @app.before_request
    def block_labelling():
        # the labelling tool writes files, so a public deployment can switch it off
        if not app.config["LABELLING_ENABLED"] and request.path.startswith(("/label", "/api/label")):
            abort(404)


def debug_enabled():
    return os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true")
