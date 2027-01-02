"""Logging and configuration."""
import logging

import pytest
from flask import Flask

from webapp.app import app
from webapp.config import load_config, debug_enabled
from webapp.logging_setup import init_logging, log


@pytest.fixture()
def lines():
    seen = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append(self.format(record))

    handler = Capture()
    log.addHandler(handler)
    yield seen
    log.removeHandler(handler)


def test_request_is_logged_with_settings_and_latency(lines):
    app.test_client().post("/api/kolam", json={"size": 6, "symmetry": "4-fold"})
    text = "\n".join(lines)
    assert "POST /api/kolam status=200" in text and "ms=" in text
    assert "size='6'" in text and "result_seed=" in text


def test_failed_request_logs_the_reason(lines):
    app.test_client().post("/api/kolam", json={"size": 7})
    assert any("status=400" in l and "error=" in l for l in lines)


def test_unhandled_exception_is_logged_with_traceback(lines):
    broken = Flask(__name__)
    init_logging(broken)

    @broken.route("/boom")
    def boom():
        raise RuntimeError("kaboom")

    assert broken.test_client().get("/boom").status_code == 500
    assert any("unhandled exception" in l and "kaboom" in l for l in lines)


def test_secret_key_comes_from_environment_and_is_not_logged(monkeypatch, lines):
    monkeypatch.setenv("SECRET_KEY", "from-env-value")
    a = Flask(__name__)
    load_config(a)
    assert a.config["SECRET_KEY"] == "from-env-value"
    assert not any("from-env-value" in l for l in lines)
    monkeypatch.delenv("SECRET_KEY")
    load_config(a)
    assert len(a.config["SECRET_KEY"]) == 64


def test_debug_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv("FLASK_DEBUG", raising=False)
    assert not debug_enabled()
    monkeypatch.setenv("FLASK_DEBUG", "1")
    assert debug_enabled()


def test_labelling_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("DISABLE_LABELLING", "1")
    public = Flask(__name__)
    load_config(public)
    public.add_url_rule("/label", "label", lambda: "tool")
    public.add_url_rule("/", "home", lambda: "home")
    assert public.test_client().get("/label").status_code == 404
    assert public.test_client().get("/").status_code == 200
