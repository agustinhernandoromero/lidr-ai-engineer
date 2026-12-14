"""Shared fixtures for the whole suite."""

import pytest

from app.config import get_settings


@pytest.fixture(autouse=True)
def _service_token_off(monkeypatch):
    """Run every test with the service token check off.

    The single .env feeds local uvicorn, Docker and pytest alike. Once it carries
    AI_SERVICE_TOKEN, every TestClient call without the header would get a 401.
    Tests that exercise the check set the token themselves.
    """
    monkeypatch.setattr(get_settings(), "AI_SERVICE_TOKEN", None)
