"""Session 14: a paused run survives a restart and resumes from the real Postgres ($0).

Same database and loop as tests/test_graph_checkpointer_db.py. Only with RUN_DB_TESTS=1:

    docker compose up -d postgres
    RUN_DB_TESTS=1 .venv/Scripts/python -m pytest tests/test_multiagent_checkpointer_db.py -v
"""

import asyncio
import os
import uuid

import pytest
from langgraph.types import Command

from app.graph.checkpointer import CHECKPOINT_SCHEMA, open_checkpointer
from app.multiagent.build import build_multiagent_graph
from app.multiagent.security import bind_run
from tests.multiagent_fakes import FakeAgentTools, ctx
from tests.test_graph_checkpointer_db import TEST_DB, _ensure_test_database, _fetch, _url
from tests.test_multiagent_graph import ONLY_BACKEND, TRANSCRIPT, scripted_llm

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(
        os.getenv("RUN_DB_TESTS") != "1",
        reason="Solo con RUN_DB_TESTS=1 y el Postgres de docker compose levantado",
    ),
]

GATE = {"next_agent": "human_review_gate", "reason": "SAP has no precedent in consultancy budgets"}
APPROVE = {"action": "approve", "reviewer": "ana", "comment": None, "component_hours": None}


def test_pause_survives_a_restart_and_resumes_from_postgres():
    thread_id = f"test-{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    llm, tools = scripted_llm(GATE), FakeAgentTools(ONLY_BACKEND)

    async def scenario():
        await _ensure_test_database()
        url = _url(TEST_DB)
        saver, pool = await open_checkpointer(url)
        try:
            with bind_run(thread_id):
                first = await build_multiagent_graph(saver).ainvoke(
                    {"transcript": TRANSCRIPT}, config, context=ctx(llm=llm, tools=tools, estimation_id=thread_id)
                )
        finally:
            await pool.close()

        # A new pool and a new saver, as after a service restart.
        saver, pool = await open_checkpointer(url)
        try:
            graph = build_multiagent_graph(saver)
            paused = await graph.aget_state(config)
            with bind_run(thread_id):
                final = await graph.ainvoke(
                    Command(resume=APPROVE), config, context=ctx(llm=llm, tools=tools, estimation_id=thread_id)
                )
            tables = await _fetch(
                pool,
                "SELECT table_schema, table_name FROM information_schema.tables WHERE table_name LIKE 'checkpoint%%'",
            )
        finally:
            await pool.close()
        return first, paused, final, tables

    first, paused, final, tables = asyncio.run(scenario(), loop_factory=asyncio.SelectorEventLoop)

    [pending] = first["__interrupt__"]
    assert paused.next == ("human_review_gate",)
    assert paused.interrupts[0].value == pending.value  # the reviewer's payload, read back after the restart
    assert final["status"] == "approved" and final["human_decision"] == APPROVE
    assert final["review_payload"] == pending.value
    assert tables and all(t["table_schema"] == CHECKPOINT_SCHEMA for t in tables)
