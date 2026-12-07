"""Session 14: the multi-agent endpoints, with an in-memory checkpointer shared with session 13 ($0)."""

import re

import httpx
import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import InMemorySaver

from app.graph import checkpointer as checkpointer_module
from app.graph.build import build_graph
from app.graph.checkpointer import CheckpointerUnavailable, GraphRuntime
from app.main import app
from app.multiagent import agents
from app.multiagent.build import build_multiagent_graph
from app.multiagent.security import ConfigurationError
from app.routers import graph as graph_router
from app.routers import multiagent as multiagent_router
from tests import test_graph as s13
from tests.multiagent_fakes import FakeAgentTools, FakeLLM, ctx, llm_response
from tests.test_multiagent_graph import ADJUST, CLEAN_SEARCHES, ONLY_BACKEND, SAP, TRANSCRIPT, scripted_llm

BASE = "/api/v1/estimate/multiagent"
GATE = {"next_agent": "human_review_gate", "reason": "SAP has no precedent in consultancy budgets"}
APPROVE = {"action": "approve", "reviewer": "ana"}


@pytest_asyncio.fixture
async def api():
    """One InMemorySaver under both graphs, as the shared Postgres checkpointer in the service."""
    saver = InMemorySaver()
    s13_graph, s14_graph = build_graph(saver), build_multiagent_graph(saver)
    holder = {}
    app.dependency_overrides[graph_router.get_graph] = lambda: s13_graph
    app.dependency_overrides[graph_router.get_graph_context] = lambda: holder["s13_context"]
    app.dependency_overrides[multiagent_router.get_multiagent_graph] = lambda: s14_graph
    app.dependency_overrides[multiagent_router.get_context_factory] = lambda: (
        lambda estimation_id: ctx(llm=holder["llm"], tools=holder["tools"], estimation_id=estimation_id)
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, holder
    app.dependency_overrides.clear()


async def post(client, **body):
    return await client.post(BASE, json={"transcript": TRANSCRIPT, **body})


async def paused(client, holder):
    holder["llm"], holder["tools"] = scripted_llm(GATE), FakeAgentTools(ONLY_BACKEND)
    response = await post(client)
    assert response.status_code == 200
    return response.json()


async def s13_run(client, holder):
    search = s13.FakeSearch({"business backend with REST API": [s13.item("B-1::C-1", 200, 0.21)]})
    holder["s13_context"] = s13.context(s13.scripted_llm(s13.COMPONENTS), search)
    response = await client.post("/api/v1/estimate/graph", json={"transcript": TRANSCRIPT})
    assert response.status_code == 200
    return response.json()["estimation_id"]


def estimation_id_in(detail):
    return re.search(r"estimation_id=([A-Za-z0-9_-]+)", detail).group(1)


# --- POST and GET --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_returns_a_validated_estimate(api):
    client, holder = api
    holder["llm"], holder["tools"] = scripted_llm(), FakeAgentTools(CLEAN_SEARCHES)

    response = await post(client)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "validated" and len(body["estimation_id"]) == 32
    assert body["confidence"] == 1.0 and len(body["routing_trail"]) == 5
    assert body["estimate"]["total_hours"] == 414.0 and body["pending_nodes"] == []
    assert body["prompt_version"] == "multiagent-v1" and body["usage"]["llm_calls"] == 2


@pytest.mark.asyncio
async def test_post_pauses_with_the_review_payload_instead_of_the_estimate(api):
    client, holder = api

    body = await paused(client, holder)

    assert body["status"] == "awaiting_human_review"
    assert body["estimate"] is None
    assert body["review_payload"]["estimate"]["total_hours"] == 230.0
    assert "no comparable historical budget for: SAP integration" in body["review_payload"]["reasons"]
    assert body["pending_nodes"] == ["human_review_gate"]


@pytest.mark.asyncio
async def test_get_of_a_paused_run_matches_the_post(api):
    client, holder = api
    body = await paused(client, holder)

    stored = await client.get(f"{BASE}/{body['estimation_id']}")

    assert stored.status_code == 200 and stored.json() == body


# --- resume --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resume_applies_the_decision_and_a_second_resume_is_409(api):
    client, holder = api
    estimation_id = (await paused(client, holder))["estimation_id"]

    resumed = await client.post(f"{BASE}/{estimation_id}/resume", json=ADJUST)

    assert resumed.status_code == 200
    body = resumed.json()
    assert body["status"] == "adjusted" and body["pending_nodes"] == []
    assert body["estimate"]["total_hours"] == 350.0 and body["proposed_estimate"]["total_hours"] == 230.0
    assert body["human_decision"] == ADJUST
    assert body["review_payload"]["estimate"]["total_hours"] == 230.0  # what the reviewer saw
    assert (await client.get(f"{BASE}/{estimation_id}")).json() == body

    again = await client.post(f"{BASE}/{estimation_id}/resume", json=APPROVE)

    assert again.status_code == 409
    assert again.json()["detail"] == f"estimation {estimation_id} is not awaiting human review"


@pytest.mark.asyncio
async def test_resume_errors(api):
    client, holder = api
    estimation_id = (await paused(client, holder))["estimation_id"]
    s13_id = await s13_run(client, holder)

    assert (await client.post(f"{BASE}/does-not-exist/resume", json=APPROVE)).status_code == 404
    assert (await client.post(f"{BASE}/{s13_id}/resume", json=APPROVE)).status_code == 404
    assert (await client.get(f"{BASE}/{s13_id}")).status_code == 404
    no_hours = await client.post(f"{BASE}/{estimation_id}/resume", json={"action": "adjust", "reviewer": "ana"})
    assert no_hours.status_code == 422
    unknown = await client.post(
        f"{BASE}/{estimation_id}/resume",
        json={"action": "adjust", "reviewer": "ana", "component_hours": {"sap integration": 120}},
    )
    assert unknown.status_code == 422
    assert unknown.json()["detail"] == [
        "unknown component(s): sap integration; valid names: Backend, SAP integration"
    ]
    # None of the rejected requests touched the paused run.
    assert (await client.get(f"{BASE}/{estimation_id}")).json()["status"] == "awaiting_human_review"


def adjust_body(hours: str) -> dict:
    body = '{"action": "adjust", "reviewer": "ana", "component_hours": {"SAP integration": ' + hours + "}}"
    return {"content": body, "headers": {"content-type": "application/json"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("hours", ["5001", "1e308"])
async def test_resume_rejects_hours_beyond_the_cap_and_keeps_the_pause(api, hours):
    client, holder = api
    estimation_id = (await paused(client, holder))["estimation_id"]

    response = await client.post(f"{BASE}/{estimation_id}/resume", **adjust_body(hours))

    assert response.status_code == 422
    assert (await client.get(f"{BASE}/{estimation_id}")).json()["status"] == "awaiting_human_review"


@pytest.mark.asyncio
async def test_resume_with_infinity_is_rejected_before_resuming(api):
    """Infinity is not JSON (RFC 8259) but json.loads accepts it. The decision is rejected before the
    graph resumes; FastAPI cannot render inf in the 422 body (ValueError), so the answer is a 500."""
    client, holder = api
    estimation_id = (await paused(client, holder))["estimation_id"]

    # Python 3.13 appends the value (": inf") to this message; 3.11 does not.
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        await client.post(f"{BASE}/{estimation_id}/resume", **adjust_body("Infinity"))

    assert (await client.get(f"{BASE}/{estimation_id}")).json()["status"] == "awaiting_human_review"


@pytest.mark.asyncio
async def test_estimation_id_from_the_caller(api):
    client, holder = api
    holder["llm"], holder["tools"] = scripted_llm(), FakeAgentTools(CLEAN_SEARCHES)

    first = await post(client, estimation_id="client-42")

    assert first.status_code == 200 and first.json()["estimation_id"] == "client-42"
    assert (await client.get(f"{BASE}/client-42")).json() == first.json()
    repeated = await post(client, estimation_id="client-42")
    assert repeated.status_code == 409
    assert repeated.json()["detail"] == "estimation_id client-42 already has a run"
    s13_id = await s13_run(client, holder)
    assert (await post(client, estimation_id=s13_id)).status_code == 409
    assert (await post(client, estimation_id="bad id!")).status_code == 422


# --- failures ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failures_are_502_and_keep_the_state(api):
    client, holder = api
    holder["llm"], holder["tools"] = FakeLLM(llm_response({}, stop_reason="refusal")), FakeAgentTools()

    refused = await post(client)

    assert refused.status_code == 502 and "LLMStepError" in refused.json()["detail"]
    stored = (await client.get(f"{BASE}/{estimation_id_in(refused.json()['detail'])}")).json()
    assert stored["status"] is None and stored["pending_nodes"] == ["requirements_extractor"]

    holder["llm"] = scripted_llm()
    holder["tools"] = FakeAgentTools({**ONLY_BACKEND, SAP["search_query"]: RuntimeError("embeddings API down")})

    crashed = await post(client)

    assert crashed.status_code == 502 and "search_budgets" in crashed.json()["detail"]
    stored = (await client.get(f"{BASE}/{estimation_id_in(crashed.json()['detail'])}")).json()
    assert stored["status"] is None and stored["pending_nodes"] == ["budget_searcher"]
    assert stored["requirements"] == ["Orders REST API", "SAP sync of invoices"]


@pytest.mark.asyncio
async def test_resume_of_a_crashed_run_is_409(api):
    client, holder = api
    holder["llm"] = scripted_llm()
    holder["tools"] = FakeAgentTools({SAP["search_query"]: RuntimeError("embeddings API down")})
    crashed = await post(client)
    estimation_id = estimation_id_in(crashed.json()["detail"])
    requests = len(holder["llm"].requests)

    response = await client.post(f"{BASE}/{estimation_id}/resume", json=APPROVE)

    assert response.status_code == 409
    assert len(holder["llm"].requests) == requests


@pytest.mark.asyncio
async def test_unavailable_checkpointer_is_503(monkeypatch):
    async def unavailable():
        raise CheckpointerUnavailable("no event loop support")

    monkeypatch.setattr(multiagent_router.graph_runtime, "get_multiagent", unavailable)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await post(client)

    assert response.status_code == 503
    assert "no event loop support" in response.json()["detail"]


# --- runtime and start-up ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runtime_opens_one_saver_for_both_graphs(monkeypatch):
    opened = []

    class FakePool:
        closed = False

        async def close(self):
            self.closed = True

    async def fake_open(url):
        opened.append(url)
        return InMemorySaver(), FakePool()

    monkeypatch.setattr(checkpointer_module, "open_checkpointer", fake_open)
    runtime = GraphRuntime()

    s13_graph, s14_graph = await runtime.get(), await runtime.get_multiagent()

    assert len(opened) == 1 and s13_graph.checkpointer is s14_graph.checkpointer
    assert await runtime.get_multiagent() is s14_graph and await runtime.get() is s13_graph
    pool = runtime._pool
    await runtime.close()
    assert pool.closed and runtime.graph is None and runtime.multiagent_graph is None


@pytest.mark.asyncio
async def test_startup_rejects_a_miswired_agent(monkeypatch):
    monkeypatch.setitem(agents.AGENT_TOOLS, "budget_searcher", frozenset({"search_budgets", "calculate_estimate"}))

    with pytest.raises(ConfigurationError):
        async with app.router.lifespan_context(app):
            pass
