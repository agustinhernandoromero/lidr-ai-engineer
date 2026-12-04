"""Postgres checkpointer of the estimation graph, on the project database.

The checkpointer persists the state after every node under the run's thread_id, so a
run can be inspected and resumed. It lives in the same Postgres as pgvector, in its own
schema (langgraph): its tables stay out of the ORM metadata that Alembic compares, and
run state stays apart from product data.

psycopg (the driver of AsyncPostgresSaver) cannot run on Windows' default
ProactorEventLoop; start uvicorn with `--loop asyncio:SelectorEventLoop` there.
"""

from __future__ import annotations

import asyncio
import sys

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.engine import make_url

from app.config import get_settings
from app.graph.build import build_graph
from app.multiagent.build import build_multiagent_graph

logger = structlog.get_logger(__name__)

CHECKPOINT_SCHEMA = "langgraph"
POOL_MAX_SIZE = 5


class CheckpointerUnavailable(RuntimeError):
    """The checkpointer cannot be opened in this process."""


def checkpointer_conninfo(database_url: str) -> str:
    """SQLAlchemy URL of the service (postgresql+asyncpg://...) -> libpq URL for psycopg."""
    return make_url(database_url).set(drivername="postgresql").render_as_string(hide_password=False)


def ensure_compatible_loop() -> None:
    if sys.platform == "win32" and isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
        raise CheckpointerUnavailable(
            "psycopg cannot run on Windows' ProactorEventLoop: start uvicorn with "
            "--loop asyncio:SelectorEventLoop (or --reload, which already uses it)"
        )


async def open_checkpointer(database_url: str) -> tuple[AsyncPostgresSaver, AsyncConnectionPool]:
    """Open a connection pool, create the schema and the checkpoint tables if missing."""
    ensure_compatible_loop()
    pool = AsyncConnectionPool(
        conninfo=checkpointer_conninfo(database_url),
        max_size=POOL_MAX_SIZE,
        open=False,
        kwargs={
            "autocommit": True,  # required by setup() to persist the tables
            "row_factory": dict_row,  # the saver reads rows by column name
            "prepare_threshold": 0,
            "options": f"-c search_path={CHECKPOINT_SCHEMA}",
        },
    )
    await pool.open(wait=True, timeout=10)
    try:
        async with pool.connection() as conn:
            await conn.execute(f"CREATE SCHEMA IF NOT EXISTS {CHECKPOINT_SCHEMA}")
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
    except BaseException:
        await pool.close()
        raise
    logger.info("graph_checkpointer_opened", schema=CHECKPOINT_SCHEMA)
    return saver, pool


class GraphRuntime:
    """The compiled graphs over the Postgres checkpointer, opened on first use and shared by requests.

    Opening it lazily keeps the rest of the service, and its tests, free of a
    Postgres dependency at start-up. The session 13 graph and the session 14
    multi-agent graph share one saver and one pool: their threads live in the
    same tables, so an estimation_id is unique across both.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._pool: AsyncConnectionPool | None = None
        self._saver: AsyncPostgresSaver | None = None
        self.graph = None
        self.multiagent_graph = None

    async def _open_saver(self) -> AsyncPostgresSaver:
        """Called with the lock held."""
        if self._saver is None:
            self._saver, self._pool = await open_checkpointer(get_settings().DATABASE_URL)
        return self._saver

    async def get(self):
        if self.graph is None:
            async with self._lock:
                if self.graph is None:
                    self.graph = build_graph(await self._open_saver())
        return self.graph

    async def get_multiagent(self):
        if self.multiagent_graph is None:
            async with self._lock:
                if self.multiagent_graph is None:
                    self.multiagent_graph = build_multiagent_graph(await self._open_saver())
        return self.multiagent_graph

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
        self._pool = None
        self._saver = None
        self.graph = None
        self.multiagent_graph = None


graph_runtime = GraphRuntime()
