"""Session 15: X-Service-Token guard in front of the whole AI service."""

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

client = TestClient(app)

TOKEN = "s15-test-token"

# Invalid body on purpose: once past the token check the route answers 422
# without touching Redis or the LLM, so 422 means "the guard let it through".
INVALID_ESTIMATE = {
    "description": "hola",
    "project_type": "web_saas",
    "detail_level": "summary",
    "output_format": "narrative",
}


@pytest.fixture
def token_on(monkeypatch):
    monkeypatch.setattr(get_settings(), "AI_SERVICE_TOKEN", TOKEN)


def test_without_a_configured_token_the_guard_is_off():
    response = client.post("/api/v1/estimate", json=INVALID_ESTIMATE)
    assert response.status_code == 422


def test_missing_token_is_rejected(token_on):
    response = client.post("/api/v1/estimate", json=INVALID_ESTIMATE)
    assert response.status_code == 401
    assert response.json()["detail"]["reason"] == "invalid_service_token"
    assert response.headers["WWW-Authenticate"] == "X-Service-Token"


def test_wrong_token_is_rejected(token_on):
    response = client.post(
        "/api/v1/estimate",
        json=INVALID_ESTIMATE,
        headers={"X-Service-Token": "not-the-token"},
    )
    assert response.status_code == 401


def test_valid_token_reaches_the_route(token_on):
    response = client.post(
        "/api/v1/estimate",
        json=INVALID_ESTIMATE,
        headers={"X-Service-Token": TOKEN},
    )
    assert response.status_code == 422


def test_other_routers_are_guarded_too(token_on):
    # The guard is app-wide: a router added later cannot be left out by mistake.
    response = client.get("/api/v1/estimate/multiagent/does-not-exist")
    assert response.status_code == 401


def test_health_stays_open_so_the_healthcheck_works(token_on):
    # Docker's HEALTHCHECK cannot send headers: guarding /health would keep the
    # container unhealthy and block every service that depends on it.
    response = client.get("/health")
    assert response.status_code == 200


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_docs_stay_open(token_on, path):
    assert client.get(path).status_code == 200


def test_cors_preflight_is_not_blocked(token_on):
    # Browsers never send custom headers on a preflight.
    response = client.options(
        "/api/v1/estimate",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200


def test_service_headers_carry_the_configured_token(token_on):
    from app.service_token import service_headers

    assert service_headers() == {"X-Service-Token": TOKEN}


def test_service_headers_are_empty_without_a_token():
    from app.service_token import service_headers

    assert service_headers() == {}


def test_a_client_using_service_headers_gets_through(token_on):
    from app.service_token import service_headers

    response = client.post("/api/v1/estimate", json=INVALID_ESTIMATE, headers=service_headers())
    assert response.status_code == 422


def test_rejected_requests_still_get_a_request_id(token_on):
    # The 401 goes through the logging middleware, so it is traceable in the logs.
    response = client.post("/api/v1/estimate", json=INVALID_ESTIMATE)
    assert response.status_code == 401
    assert "X-Request-ID" in response.headers
