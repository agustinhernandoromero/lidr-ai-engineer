"""Session 13: estimation graph with a scripted model, scripted searches and an in-memory checkpointer."""

import asyncio
import copy
import json
import re
import sys
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.loop import cost_usd
from app.agent.tools import SEARCH_BUDGETS, AgentTools, ToolOutcome
from app.graph import nodes
from app.graph.build import build_graph
from app.graph.checkpointer import CheckpointerUnavailable, checkpointer_conninfo, ensure_compatible_loop
from app.graph.state import GraphContext
from app.main import app
from app.routers import graph as graph_router
from tests.retrieval_fakes import FakeBranchesRepository
from tests.test_agent import FakeEmbedder, budget_row

MODEL = "claude-sonnet-5-5"
RATE = 50
TRANSCRIPT = "Cliente: necesitamos un backend con API y una integración con SAP."


def llm_response(payload, *, stop_reason="end_turn", input_tokens=1000, output_tokens=200):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=None,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=json.dumps(payload)),
        ],
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class FakeLLM:
    """Stands in for AsyncAnthropic: returns queued responses and records each request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def item(source_id, hours, distance):
    return {"source_id": source_id, "estimated_hours": hours, "distance": distance}


class FakeSearch:
    """search_budgets results keyed by query; a query mapped to an Exception fails."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    async def execute(self, name, arguments):
        self.calls.append((name, arguments))
        result = self.results.get(arguments["query"], [])
        if isinstance(result, Exception):
            return ToolOutcome(content="{}", summary=f"search_budgets failed: {result}", is_error=True)
        return ToolOutcome(content="{}", summary=f"{len(result)} items", data={"items": result})


def context(llm=None, search=None) -> GraphContext:
    return GraphContext(
        llm=llm or FakeLLM(), search_tools=search or FakeSearch({}), model=MODEL, effort="medium", hourly_rate_eur=RATE
    )


def runtime(ctx: GraphContext):
    return SimpleNamespace(context=ctx)


COMPONENTS = [
    {"name": "Backend", "category": "backend", "search_query": "business backend with REST API"},
    {"name": "SAP integration", "category": "integration", "search_query": "SAP ERP integration"},
]


# --- state ---------------------------------------------------------------------------------


def test_accumulator_fields_use_a_reducer_and_the_rest_overwrite():
    channels = build_graph().channels

    for field in ("budget_matches", "errors", "llm_calls"):
        assert type(channels[field]).__name__ == "BinaryOperatorAggregate"
    for field in ("requirements", "components", "estimate", "status"):
        assert type(channels[field]).__name__ == "LastValue"


# --- LLM nodes ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_requirements_returns_only_its_fields_and_constrains_the_output():
    llm = FakeLLM(llm_response({"requirements": ["  Orders REST API ", "", "SAP sync of invoices"]}))
    state = {"transcript": TRANSCRIPT}
    before = copy.deepcopy(state)

    update = await nodes.extract_requirements(state, runtime(context(llm)))

    assert state == before  # the node never mutates what it receives
    assert set(update) == {"requirements", "llm_calls"}
    assert update["requirements"] == ["Orders REST API", "SAP sync of invoices"]
    request = llm.requests[0]
    assert request["model"] == MODEL
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"]["effort"] == "medium"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert TRANSCRIPT in request["messages"][0]["content"]
    call = update["llm_calls"][0]
    assert (call["node"], call["input_tokens"], call["output_tokens"]) == ("extract_requirements", 1000, 200)
    assert call["cost_usd"] == round(cost_usd(MODEL, 1000, 200), 6) == 0.004  # 1000 x 2 $/M + 200 x 10 $/M


@pytest.mark.asyncio
async def test_classify_components_reads_the_requirements_and_keeps_names_unique():
    payload = {
        "components": [
            {"name": "Backend", "category": "backend", "search_query": "orders backend "},
            {"name": "backend", "category": "backend", "search_query": "admin backend"},
        ]
    }
    llm = FakeLLM(llm_response(payload))

    update = await nodes.classify_components({"requirements": ["Orders REST API"]}, runtime(context(llm)))

    assert set(update) == {"components", "llm_calls"}
    assert [c["name"] for c in update["components"]] == ["Backend", "backend (2)"]
    assert update["components"][0]["search_query"] == "orders backend"
    assert "- Orders REST API" in llm.requests[0]["messages"][0]["content"]


def test_component_category_is_constrained_by_the_schema():
    schema = nodes.COMPONENTS_SCHEMA
    ref = schema["properties"]["components"]["items"]["$ref"].rsplit("/", 1)[-1]
    category = schema["$defs"][ref]["properties"]["category"]

    assert "mobile" in category["enum"] and "integration" in category["enum"]


@pytest.mark.asyncio
async def test_a_model_call_that_does_not_end_normally_raises():
    llm = FakeLLM(llm_response({}, stop_reason="refusal"))

    with pytest.raises(nodes.LLMStepError, match="extract_requirements: stop_reason=refusal"):
        await nodes.extract_requirements({"transcript": TRANSCRIPT}, runtime(context(llm)))


# --- search_budgets -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_budgets_runs_one_search_per_component_and_records_failures():
    search = FakeSearch(
        {
            "business backend with REST API": [item("B-1::C-1", 200, 0.21), item("B-2::C-4", None, 0.30)],
            "SAP ERP integration": RuntimeError("quota exceeded"),
        }
    )

    update = await nodes.search_budgets({"components": COMPONENTS}, runtime(context(search=search)))

    assert [args["query"] for _, args in search.calls] == ["business backend with REST API", "SAP ERP integration"]
    assert all(name == SEARCH_BUDGETS and args["filters"] is None for name, args in search.calls)
    # The item without recorded hours is skipped; the failing search leaves a gap, not a crash.
    assert update["budget_matches"] == [
        {"component": "Backend", "reference_budget_id": "B-1::C-1", "amount": 200.0, "distance": 0.21}
    ]
    assert update["errors"] == ["search_budgets failed for SAP integration: search_budgets failed: quota exceeded"]


@pytest.mark.asyncio
async def test_search_budgets_reuses_the_session_12_search_tool():
    tools = AgentTools(FakeBranchesRepository(vector_rows=[budget_row(1, "Orders API", 180, distance=0.25)]), FakeEmbedder(), RATE)

    update = await nodes.search_budgets({"components": COMPONENTS[:1]}, runtime(context(search=tools)))

    assert update == {
        "budget_matches": [
            {"component": "Backend", "reference_budget_id": "BUD-2024-001::C-001", "amount": 180.0, "distance": 0.25}
        ]
    }


# --- deterministic nodes --------------------------------------------------------------------


def test_generate_estimate_counts_only_close_references():
    state = {
        "components": COMPONENTS,
        "budget_matches": [
            {"component": "Backend", "reference_budget_id": "B-1::C-1", "amount": 100.0, "distance": 0.20},
            {"component": "Backend", "reference_budget_id": "B-2::C-2", "amount": 300.0, "distance": 0.36},  # limit: in
            {"component": "Backend", "reference_budget_id": "B-3::C-3", "amount": 900.0, "distance": 0.37},  # out
            {"component": "SAP integration", "reference_budget_id": "B-4::C-1", "amount": 190.0, "distance": 0.38},
            {"component": "SAP integration", "reference_budget_id": "B-5::C-1", "amount": 150.0, "distance": None},
        ],
    }

    update = nodes.generate_estimate(state, runtime(context()))

    backend, sap = update["estimate"]["components"]
    assert backend["references"] == ["B-1::C-1", "B-2::C-2"]
    assert backend["estimated_hours"] == 230.0  # median(100, 300) = 200, + 15 %
    assert backend["estimated_eur"] == 11500
    assert sap["unbudgeted"] is True and sap["references"] == []
    assert update["estimate"]["total_hours"] == 230.0
    assert update["estimate"]["match_distance_max"] == 0.36


def _estimate(*components):
    return {
        "components": [{"name": n, "unbudgeted": u} for n, u in components],
        "total_hours": 0.0 if all(u for _, u in components) else 230.0,
    }


def test_validation_passes_when_every_component_is_budgeted_and_nothing_failed():
    update = nodes.validate_and_consolidate({"components": COMPONENTS[:1], "estimate": _estimate(("Backend", False))})

    assert update == {"status": "validated", "review_reasons": []}


def test_validation_lists_every_reason_for_review():
    state = {
        "components": COMPONENTS,
        "estimate": _estimate(("Backend", False), ("SAP integration", True)),
        "errors": ["search_budgets failed for SAP integration: timeout"],
    }

    update = nodes.validate_and_consolidate(state)

    assert update["status"] == "needs_review"
    assert update["review_reasons"] == [
        "no comparable historical budget for: SAP integration",
        "1 step error(s) during the run",
    ]


def test_validation_without_components_needs_review():
    update = nodes.validate_and_consolidate({"components": [], "estimate": None})

    assert update["review_reasons"] == ["no components were identified in the transcript", "no estimate was generated"]


def test_routing_reads_the_status_only():
    assert nodes.route_after_validation({"status": "validated"}) == "__end__"
    assert nodes.route_after_validation({"status": "needs_review"}) == nodes.FLAG_FOR_REVIEW


# --- the whole graph --------------------------------------------------------------------------


def scripted_llm(components):
    return FakeLLM(
        llm_response({"requirements": ["Orders REST API", "SAP sync of invoices"]}),
        llm_response({"components": components}, input_tokens=800, output_tokens=300),
    )


async def run(graph, ctx, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    order = []
    async for chunk in graph.astream({"transcript": TRANSCRIPT}, config, context=ctx, stream_mode="updates"):
        order.extend(chunk)
    return order, await graph.aget_state(config)


@pytest.mark.asyncio
async def test_graph_runs_the_five_nodes_in_sequence_and_ends_validated():
    search = FakeSearch(
        {
            "business backend with REST API": [item("B-1::C-1", 200, 0.21)],
            "SAP ERP integration": [item("B-7::C-2", 160, 0.29), item("B-8::C-1", 240, 0.33)],
        }
    )
    graph = build_graph(InMemorySaver())

    order, snapshot = await run(graph, context(scripted_llm(COMPONENTS), search), "estimation-1")

    assert order == [
        "extract_requirements",
        "classify_components",
        "search_budgets",
        "generate_estimate",
        "validate_and_consolidate",
    ]
    state = snapshot.values
    assert snapshot.next == ()  # finished: nothing pending in this thread
    assert state["status"] == "validated"
    assert "review_note" not in state
    assert len(state["budget_matches"]) == 3  # accumulated across both components
    assert state["estimate"]["total_hours"] == round(200 * 1.15 + 200 * 1.15, 1)
    assert nodes.usage_totals(state) == {
        "llm_calls": 2,
        "input_tokens": 1800,
        "output_tokens": 500,
        "cost_usd": round(cost_usd(MODEL, 1000, 200) + cost_usd(MODEL, 800, 300), 6),
    }


@pytest.mark.asyncio
async def test_a_failed_validation_is_routed_to_review():
    search = FakeSearch({"business backend with REST API": [item("B-1::C-1", 200, 0.21)]})  # nothing for SAP
    graph = build_graph(InMemorySaver())

    order, snapshot = await run(graph, context(scripted_llm(COMPONENTS), search), "estimation-2")

    assert order[-2:] == ["validate_and_consolidate", "flag_for_review"]
    state = snapshot.values
    assert state["status"] == "needs_review"
    assert state["review_note"] == "Needs review before it is sent: no comparable historical budget for: SAP integration."


@pytest.mark.asyncio
async def test_each_node_leaves_a_checkpoint_under_the_thread_id():
    graph = build_graph(InMemorySaver())
    await run(graph, context(scripted_llm(COMPONENTS[:1]), FakeSearch({})), "estimation-3")
    config = {"configurable": {"thread_id": "estimation-3"}}

    history = [snap async for snap in graph.aget_state_history(config)]

    # Newest first: one checkpoint per node, plus the input and the empty start.
    writers = [snap.metadata.get("source") for snap in history]
    assert len(history) == 8 and writers[-1] == "input"
    other = await graph.aget_state({"configurable": {"thread_id": "another-estimation"}})
    assert other.values == {}


@pytest.mark.asyncio
async def test_reusing_a_thread_id_duplicates_the_accumulators():
    """Why every estimation gets its own thread_id: the reducer appends to what was saved."""
    search = FakeSearch({"business backend with REST API": [item("B-1::C-1", 200, 0.21)]})
    graph = build_graph(InMemorySaver())
    llm = FakeLLM(*scripted_llm(COMPONENTS[:1]).responses, *scripted_llm(COMPONENTS[:1]).responses)

    await run(graph, context(llm, search), "same-thread")
    _, snapshot = await run(graph, context(llm, search), "same-thread")

    assert len(snapshot.values["budget_matches"]) == 2
    assert len(snapshot.values["llm_calls"]) == 4


# --- checkpointer helpers ---------------------------------------------------------------------


def test_conninfo_turns_the_sqlalchemy_url_into_a_libpq_url():
    url = "postgresql+asyncpg://estimator:secret@localhost:5432/estimator_s10"

    assert checkpointer_conninfo(url) == "postgresql://estimator:secret@localhost:5432/estimator_s10"


@pytest.mark.skipif(sys.platform != "win32", reason="ProactorEventLoop exists only on Windows")
def test_the_checkpointer_refuses_windows_proactor_loop_with_a_clear_message():
    async def check():
        ensure_compatible_loop()

    with pytest.raises(CheckpointerUnavailable, match="--loop asyncio:SelectorEventLoop"):
        asyncio.run(check(), loop_factory=asyncio.ProactorEventLoop)
    asyncio.run(check(), loop_factory=asyncio.SelectorEventLoop)  # no error


# --- endpoint ---------------------------------------------------------------------------------------


@pytest_asyncio.fixture
async def api():
    """Client over the app with an in-memory checkpointer and a given GraphContext."""
    graph = build_graph(InMemorySaver())
    holder = {}
    app.dependency_overrides[graph_router.get_graph] = lambda: graph
    app.dependency_overrides[graph_router.get_graph_context] = lambda: holder["context"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, holder
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_post_returns_the_estimate_and_get_reads_the_same_run_back(api):
    client, holder = api
    search = FakeSearch(
        {"business backend with REST API": [item("B-1::C-1", 200, 0.21)], "SAP ERP integration": [item("B-7::C-2", 160, 0.29)]}
    )
    holder["context"] = context(scripted_llm(COMPONENTS), search)

    response = await client.post("/api/v1/estimate/graph", json={"transcript": TRANSCRIPT})

    assert response.status_code == 200
    body = response.json()
    assert len(body["estimation_id"]) == 32
    assert body["status"] == "validated"
    assert body["estimate"]["total_hours"] == 414.0  # 200 x 1.15 + 160 x 1.15
    assert body["usage"]["llm_calls"] == 2 and body["pending_nodes"] == []
    assert [c["node"] for c in body["llm_calls"]] == ["extract_requirements", "classify_components"]

    stored = await client.get(f"/api/v1/estimate/graph/{body['estimation_id']}")

    assert stored.status_code == 200
    assert stored.json() == body


@pytest.mark.asyncio
async def test_get_of_an_unknown_run_is_404(api):
    client, _ = api

    response = await client.get("/api/v1/estimate/graph/does-not-exist")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_a_failed_model_call_is_502_and_keeps_the_state_of_the_finished_nodes(api):
    client, holder = api
    llm = FakeLLM(llm_response({"requirements": ["Orders REST API"]}), llm_response({}, stop_reason="refusal"))
    holder["context"] = context(llm)

    response = await client.post("/api/v1/estimate/graph", json={"transcript": TRANSCRIPT})

    assert response.status_code == 502
    estimation_id = re.search(r"estimation_id=([0-9a-f]{32})", response.json()["detail"]).group(1)
    stored = (await client.get(f"/api/v1/estimate/graph/{estimation_id}")).json()
    assert stored["requirements"] == ["Orders REST API"]  # extract_requirements finished and was saved
    assert stored["pending_nodes"] == ["classify_components"]
    assert stored["status"] is None


@pytest.mark.asyncio
async def test_an_unavailable_checkpointer_is_503(monkeypatch):
    async def unavailable():
        raise CheckpointerUnavailable("no event loop support")

    monkeypatch.setattr(graph_router.graph_runtime, "get", unavailable)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/estimate/graph", json={"transcript": TRANSCRIPT})

    assert response.status_code == 503
    assert "no event loop support" in response.json()["detail"]
