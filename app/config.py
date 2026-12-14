from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings loaded from environment variables or .env file."""

    APP_NAME: str = "CAG Software Estimator API"
    APP_ENV: str = "development"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # URL base del servicio IA, usada por el cliente Streamlit
    API_BASE_URL: str = "http://localhost:8000/api/v1"

    # Anthropic: proveedor principal (único; no hay switch de proveedor)
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_MODEL: str = "claude-haiku-4-5-20251001"
    # Precio por millón de tokens del modelo anterior (Haiku 4.5), para estimar
    # el coste de cada llamada en los logs. Ajustar si se cambia de modelo.
    ANTHROPIC_INPUT_USD_PER_MTOK: float = 1.0
    ANTHROPIC_OUTPUT_USD_PER_MTOK: float = 5.0

    # Gemini: proveedor de respaldo gratuito si el proveedor principal falla
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-flash-latest"

    # Versión de prompt por defecto
    PROMPT_VERSION: str = "v1"

    # Caché de respuestas del LLM (Redis)
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL: int = 86_400  # 24h

    # Memoria conversacional (sesión 05)
    MAX_TURNS: int = 6  # pares user+assistant que conserva la ventana deslizante
    SESSION_PROMPT_VERSION: str = "v2"  # versión de app/prompts/session5/

    # Adjuntos (camino B: extracción local de texto)
    MAX_ATTACHMENT_BYTES: int = 3_000_000
    MAX_ATTACHMENT_CHARS: int = 20_000

    # Sesión 05 (directo): salida estructurada, memoria comprimida y caché del turno 1
    HOURLY_RATE_EUR: int = 50  # el LLM estima horas; los euros los calcula el código
    STRUCTURED_MAX_RETRIES: int = 2  # reintentos si el JSON no cumple las reglas
    SUMMARY_MAX_TOKENS: int = 600  # tope del resumen acumulativo
    SESSION_CACHE_ENABLED: bool = True  # caché exacta + semántica del turno 1
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIMS: int = 768
    SEMANTIC_CACHE_THRESHOLD: float = 0.92  # similitud coseno mínima para servir
    SEMANTIC_CACHE_LOG_ONLY: bool = False  # True: mide similitudes sin servir hits

    # Sesión 04: guardrails de entrada. La moderación es una llamada
    # corta a Haiku; se puede apagar para no pagarla en pruebas.
    GUARDRAILS_MODERATION_ENABLED: bool = True

    # Sesión 05: Actor-Critic-Boss. Rondas máximas actor + crítico.
    ACB_MAX_ITERATIONS: int = 2

    # Sesión 07: embeddings de presupuestos históricos (solo embeddings;
    # el LLM sigue siendo Anthropic). Gemini por defecto (nivel gratuito,
    # modelo GEMINI_EMBEDDING_MODEL); "openai" usa text-embedding-3-small.
    EMBEDDING_PROVIDER: Literal["gemini", "openai"] = "gemini"
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Sesión 08: chunks y embeddings persistidos en Postgres + pgvector.
    # Dentro de compose el host es "postgres" (lo fija docker-compose.yml).
    DATABASE_URL: str = "postgresql+asyncpg://estimator:estimator@localhost:5432/estimator"

    # Session 10: retrieval. "vector" keeps the session 08 behavior.
    SEARCH_MODE: Literal["vector", "hybrid"] = "vector"
    RETRIEVAL_CANDIDATE_POOL: int = 50  # wide net: candidates each branch returns
    RRF_K: int = 60  # RRF smoothing constant (same default as fusion.RRF_SMOOTHING_K)
    RETRIEVAL_TOP_K: int = 5  # narrow output: chunks that reach the LLM
    RERANKING_ENABLED: bool = False  # cross-encoder over the candidate pool
    # Multilingual, so Spanish queries over the English budgets still work.
    RERANKER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    # Session 12: estimation agent (manual tool-use loop on Anthropic).
    AGENT_MODEL: str = "claude-sonnet-5-5"
    AGENT_EFFORT: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    AGENT_MAX_STEPS: int = 10  # model calls per run; a safety net on top of the natural exit

    # Session 14: signals that pause the multi-agent estimation for human review.
    HITL_CONFIDENCE_THRESHOLD: float = 0.6  # minimum share of components with a comparable reference
    HITL_BAND_TOLERANCE: float = 0.5  # out of range beyond [min x 0.5, max x 1.5] of past project totals

    # Session 15: shared secret between the interface and the AI service, sent in
    # X-Service-Token. Unset or empty turns the check off (tests, local uvicorn).
    AI_SERVICE_TOKEN: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
