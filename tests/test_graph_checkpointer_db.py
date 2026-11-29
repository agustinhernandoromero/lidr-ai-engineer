"""Session 13: graph checkpoints in the real Postgres of docker compose (scripted model, $0).

Uses the estimator_test database of the other db tests (created if missing), never the
development corpus. psycopg needs a SelectorEventLoop on Windows, so the scenario runs
in its own asyncio.run with that loop. Only with RUN_DB_TESTS=1:

    docker compose up -d postgres
    RUN_DB_TESTS=1 .venv/Scripts/python -m pytest tests/test_graph_checkpointer_db.py -v
"""

import asyncio
import os
import uuid

import asyncpg
import pytest
from sqlalchemy.engine import make_url

from app.config import get_settings
from app.graph.build import build_graph
from app.graph.checkpointer import CHECKPOINT_SCHEMA, open_checkpointer
from tests.test_graph import COMPONENTS, TRANSCRIPT, FakeSearch, context, item, scripted_llm

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(
        os.getenv("RUN_DB_TESTS") != "1",
        reason="Solo con RUN_DB_TESTS=1 y el Postgres de docker compose levantado",
    ),
]

TEST_DB = "estimator_test"


def _url(database: str) -> str:
    return make_url(get_settings().DATABASE_URL).set(database=database).render_as_string(hide_password=False)


async def _ensure_test_database() -> None:
    admin_dsn = make_url(_url("postgres")).set(drivername="postgresql").render_as_string(hide_password=False)
    admin = await asyncpg.connect(admin_dsn)
    try:
        if not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", TEST_DB):
            await admin.execute(f'CREATE DATABASE "{TEST_DB}"')
    finally:
        await admin.close()


async def _fetch(pool, sql, *params):
    async with pool.connection() as conn:
        return await (await conn.execute(sql, params)).fetchall()


def test_graph_state_is_persisted_in_postgres_and_read_back_after_a_restart():
    thread_id = f"test-{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    search = FakeSearch({"business backend with REST API": [item("B-1::C-1", 200, 0.21)]})  # nothing for SAP

    async def scenario():
        await _ensure_test_database()
        url = _url(TEST_DB)
        saver, pool = await open_checkpointer(url)
        try:
            final = await build_graph(saver).ainvoke({"transcript": TRANSCRIPT}, config, context=context(scripted_llm(COMPONENTS), search))
        finally:
            await pool.close()

        # A new pool and a new saver, as after a service restart.
        saver, pool = await open_checkpointer(url)
        try:
            snapshot = await build_graph(saver).aget_state(config)
            rows = await _fetch(pool, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", thread_id)
            tables = await _fetch(
                pool,
                "SELECT table_schema, table_name FROM information_schema.tables WHERE table_name LIKE 'checkpoint%%'",
            )
        finally:
            await pool.close()
        return final, snapshot, rows[0]["n"], tables

    final, snapshot, checkpoints, tables = asyncio.run(scenario(), loop_factory=asyncio.SelectorEventLoop)

    assert final["status"] == "needs_review"
    assert snapshot.values == final  # the state read back from Postgres is the final state
    assert snapshot.next == ()
    # One checkpoint per node (6, review branch included) plus the input and the empty start.
    assert checkpoints == 8
    assert {(schema, name) for schema, name in ((t["table_schema"], t["table_name"]) for t in tables)} >= {
        (CHECKPOINT_SCHEMA, "checkpoints"),
        (CHECKPOINT_SCHEMA, "checkpoint_blobs"),
        (CHECKPOINT_SCHEMA, "checkpoint_writes"),
        (CHECKPOINT_SCHEMA, "checkpoint_migrations"),
    }
    assert all(t["table_schema"] == CHECKPOINT_SCHEMA for t in tables)  # nothing in public, outside Alembic's view
