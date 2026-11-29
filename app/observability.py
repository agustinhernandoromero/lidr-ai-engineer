"""Configuración de structlog y de las trazas (Logfire sobre OpenTelemetry) del servicio IA."""

import logging
import sys
from collections.abc import Sequence

import logfire
import structlog
from opentelemetry.sdk.trace import SpanProcessor
from pydantic import BaseModel

SERVICE_NAME = "ai-service"
_instrumented = False
_PLAIN_ARGUMENTS = (str, int, float, bool, type(None), list, dict, BaseModel)


def _request_attributes(request, attributes: dict) -> dict:
    """Keep the request's own arguments (body, path params); drop injected dependencies.

    Dependencies such as the compiled graph or the LLM client are not request data:
    their repr is only noise in the span.
    """
    values = {name: value for name, value in attributes.get("values", {}).items() if isinstance(value, _PLAIN_ARGUMENTS)}
    return {**attributes, "values": values}


def configure_tracing(app, span_processors: Sequence[SpanProcessor] = ()) -> None:
    """Logfire para todo el servicio, sin enviar nada fuera del proceso.

    send_to_logfire=False: los spans solo llegan a los span_processors que se pasen
    (el script de la sesión 13 pasa uno en memoria y vuelca la traza a reports/).
    Se puede llamar otra vez para cambiar los processors; las librerías se
    instrumentan una sola vez.
    """
    global _instrumented
    logfire.configure(
        service_name=SERVICE_NAME,
        send_to_logfire=False,
        console=False,
        metrics=False,
        additional_span_processors=list(span_processors),
    )
    if _instrumented:
        return
    logfire.instrument_fastapi(app, request_attributes_mapper=_request_attributes)  # la capa HTTP
    logfire.instrument_asyncpg()  # consultas de la búsqueda (pgvector + léxica)
    logfire.instrument_psycopg()  # escrituras y lecturas del checkpointer
    logfire.instrument_httpx()  # embeddings de Gemini (google-genai usa httpx)
    logfire.instrument_anthropic()  # llamadas a Claude: anthropic 1.x va sobre httpx2, no sobre httpx
    _instrumented = True


def configure_logging(env: str = "development") -> None:
    """Configura structlog una sola vez al arrancar la aplicación.

    En desarrollo se usa salida coloreada y legible; en cualquier otro entorno,
    JSON de una línea por evento, que es lo que esperan los agregadores de logs.
    """
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=logging.INFO)

    renderer = (
        structlog.dev.ConsoleRenderer()
        if env == "development"
        else structlog.processors.JSONRenderer()
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
