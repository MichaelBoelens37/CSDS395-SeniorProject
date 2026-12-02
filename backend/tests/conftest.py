"""Shared test setup."""

import pytest

from app.routers import detect as detect_router


@pytest.fixture(autouse=True)
def no_database_writes(monkeypatch):
    """Tests must never write to the shared Supabase database. POST /api/detect
    saves every detection, so replace that save with a no-op for all tests.
    (POST /api/analyze takes its saver as a dependency; test_analyze.py fakes it.)"""
    monkeypatch.setattr(detect_router, "save_detection", lambda **_: None)
