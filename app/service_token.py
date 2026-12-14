"""Session 15: service-to-service authentication for the whole AI service.

Being inside the compose network is not a credential: the network keeps the host
away from port 8000, but any other container on it could still call the service.
The shared X-Service-Token is what turns "internal" into "authorised".

It runs as middleware, not as a per-router dependency, because none of the routes
had any authentication: a dependency only protects the routes someone remembers
to protect, and a middleware covers the ones added later as well.
"""

import secrets

import structlog
from fastapi import Request, status
from fastapi.responses import JSONResponse

from app.config import get_settings

SERVICE_TOKEN_HEADER = "X-Service-Token"

# /health must stay open: Docker's HEALTHCHECK and compose's service_healthy
# condition cannot send headers. It is safe because it reveals nothing and calls
# neither the LLM nor the database. The docs stay open so Swagger keeps working;
# the operations they describe are still guarded.
EXEMPT_PATHS = frozenset({"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})

logger = structlog.get_logger(__name__)


def service_headers() -> dict[str, str]:
    """Headers every caller of the AI service sends (Streamlit, scripts)."""
    token = get_settings().AI_SERVICE_TOKEN
    return {SERVICE_TOKEN_HEADER: token} if token else {}


async def service_token_middleware(request: Request, call_next):
    """Reject any request that does not carry the shared service token."""
    expected = get_settings().AI_SERVICE_TOKEN

    # Unset or empty: the guard is off (tests, local uvicorn without Docker).
    if not expected:
        return await call_next(request)

    # CORS preflights never carry custom headers.
    if request.method == "OPTIONS" or request.url.path in EXEMPT_PATHS:
        return await call_next(request)

    provided = request.headers.get(SERVICE_TOKEN_HEADER)
    # compare_digest, not ==: a plain comparison stops at the first differing
    # byte, and the response time would leak the token's prefix.
    if not provided or not secrets.compare_digest(provided.encode(), expected.encode()):
        logger.warning(
            "service_token_rejected",
            method=request.method,
            reason="missing" if not provided else "mismatch",  # never the value
        )
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "detail": {
                    "reason": "invalid_service_token",
                    "message": f"Missing or invalid {SERVICE_TOKEN_HEADER} header.",
                }
            },
            headers={"WWW-Authenticate": SERVICE_TOKEN_HEADER},
        )

    return await call_next(request)
