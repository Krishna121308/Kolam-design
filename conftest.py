"""Keeps test runs out of the real application log."""
import os
import tempfile

os.environ["LOG_DIR"] = tempfile.mkdtemp(prefix="kolam-test-logs-")
