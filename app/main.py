"""FastAPI Application Entrypoint."""

import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.config import get_settings
from app.db.session import dispose_engine
from app.embedding_pipeline.router import router as embeddings_router
from app.embedding_pipeline.search import router as search_router
from app.graph.checkpointer import graph_runtime
from app.multiagent.agents import AGENT_TOOLS
from app.multiagent.security import verify_tool_grants
from app.observability import configure_logging, configure_tracing
from app.routers.agent import router as agent_router
from app.routers.estimations import router as estimations_router
from app.routers.graph import router as graph_router
from app.routers.multiagent import router as multiagent_router
from app.routers.sessions import router as sessions_router
from app.service_token import service_token_middleware

settings = get_settings()
configure_logging(settings.APP_ENV)

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Static check, no Postgres: every agent is wired only to the tools it is granted.
    verify_tool_grants(AGENT_TOOLS)
    yield
    # Cierra las conexiones a Postgres al apagar el servicio.
    await dispose_engine()
    await graph_runtime.close()


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "API de estimación de proyectos de software. Recibe una petición tipada "
        "(descripción, tipo de proyecto, nivel de detalle y formato de salida), renderiza "
        "un prompt versionado con Jinja2 y solicita al LLM la estimación técnica."
    ),
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)
configure_tracing(app)

# CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Starlette runs middleware in reverse order of registration. Registered between
# CORS and log_requests, the chain is log_requests -> service token -> CORS ->
# routers: every 401 is still logged with its request_id.
app.middleware("http")(service_token_middleware)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Asocia un request_id a todos los eventos structlog de la petición."""
    request_id = str(uuid.uuid4())[:8]
    structlog.contextvars.bind_contextvars(request_id=request_id, path=request.url.path)

    started = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        elapsed = time.perf_counter() - started

    logger.info(
        "http_request",
        method=request.method,
        status_code=response.status_code,
        elapsed_ms=round(elapsed * 1000, 1),
    )
    response.headers["X-Request-ID"] = request_id
    structlog.contextvars.clear_contextvars()
    return response


# Include API Routers
app.include_router(estimations_router, prefix="/api/v1")
app.include_router(agent_router, prefix="/api/v1")
app.include_router(graph_router, prefix="/api/v1")
app.include_router(multiagent_router, prefix="/api/v1")
app.include_router(sessions_router, prefix="/api/v1")
app.include_router(embeddings_router, prefix="/embeddings")
app.include_router(search_router, prefix="/search")


@app.get("/health", tags=["Health"], summary="Health check del servicio")
async def health_check():
    """Health check endpoint to verify service availability."""
    return {
        "status": "ok",
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "provider": "anthropic",
    }


@app.get("/", include_in_schema=False)
async def root():
    """Redirect root path to interactive Swagger documentation."""
    return RedirectResponse(url="/docs")
