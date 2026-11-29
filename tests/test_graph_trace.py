"""Session 13: Logfire spans of a graph run, with the real Anthropic SDK over a mocked HTTP transport ($0)."""

import json

import anthropic
import httpx
import httpx2
import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.state import GraphContext
from app.graph.trace import SpanCollector, is_llm, node_table, render_trace, spans_to_json
from app.main import app
from app.observability import configure_tracing
from app.routers import graph as graph_router
from tests.test_graph import COMPONENTS, TRANSCRIPT, FakeSearch, item

MODEL = "claude-sonnet-5-5"


def anthropic_handler(request: httpx2.Request) -> httpx2.Response:
    """Answers the Messages API like the real service: extract first, then classify."""
    body = json.loads(request.content)
    if "extract requirements" in body["system"]:
        payload = {"requirements": ["Orders REST API", "SAP sync of invoices"]}
    else:
        payload = {"components": COMPONENTS}
    return httpx2.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        },
    )


@pytest_asyncio.fixture
async def traced_run():
    collector = SpanCollector()
    configure_tracing(app, [collector.processor])
    llm = anthropic.AsyncAnthropic(
        api_key="test", http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(anthropic_handler))
    )
    search = FakeSearch({"business backend with REST API": [item("B-1::C-1", 200, 0.21)]})  # nothing for SAP
    context = GraphContext(llm=llm, search_tools=search, model=MODEL, effort="medium", hourly_rate_eur=50)
    graph = build_graph(InMemorySaver())
    app.dependency_overrides[graph_router.get_graph] = lambda: graph
    app.dependency_overrides[graph_router.get_graph_context] = lambda: context
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ai-service") as client:
            response = await client.post("/api/v1/estimate/graph", json={"transcript": TRANSCRIPT})
        yield response.json(), collector.spans()
    finally:
        app.dependency_overrides.clear()
        configure_tracing(app)  # back to no span processor


def by_name(spans, prefix):
    return [s for s in spans if s.name.startswith(prefix)]


@pytest.mark.asyncio
async def test_every_node_has_its_span_under_the_graph_run_span(traced_run):
    result, spans = traced_run

    (request,) = by_name(spans, "POST /api/v1/estimate/graph")
    (run,) = by_name(spans, "graph run")
    nodes = sorted(by_name(spans, "node: "), key=lambda s: s.start_time)
    assert run.parent.span_id == request.context.span_id
    assert [s.name for s in nodes] == [
        "node: extract_requirements",
        "node: classify_components",
        "node: search_budgets",
        "node: generate_estimate",
        "node: validate_and_consolidate",
        "node: flag_for_review",
    ]
    assert all(s.parent.span_id == run.context.span_id for s in nodes)
    assert run.attributes["thread_id"] == result["estimation_id"]
    assert run.attributes["status"] == "needs_review"
    assert run.attributes["llm_cost_usd"] == result["usage"]["cost_usd"] == 0.008


@pytest.mark.asyncio
async def test_model_calls_are_traced_with_their_tokens_inside_their_node(traced_run):
    _, spans = traced_run

    llm_spans = [s for s in spans if is_llm(s)]
    parents = {s.context.span_id: s.name for s in spans}

    assert len(llm_spans) == 2  # instrument_anthropic works over anthropic 1.x (httpx2)
    assert [parents[s.parent.span_id] for s in sorted(llm_spans, key=lambda s: s.start_time)] == [
        "node: extract_requirements",
        "node: classify_components",
    ]
    assert all(s.attributes["gen_ai.usage.input_tokens"] == 1000 for s in llm_spans)


@pytest.mark.asyncio
async def test_the_request_span_keeps_the_body_but_not_the_injected_dependencies(traced_run):
    _, spans = traced_run

    (request,) = by_name(spans, "POST /api/v1/estimate/graph")

    assert json.loads(request.attributes["fastapi.arguments.values"]) == {"payload": {"transcript": TRANSCRIPT}}


@pytest.mark.asyncio
async def test_text_trace_has_the_result_the_node_table_and_the_tree(traced_run):
    result, spans = traced_run

    text = render_trace(result, spans, title="on test", model=MODEL, read_back="same result: True")
    table = node_table(spans)

    assert "status=needs_review" in text
    assert "SAP integration: 0.0 h = 0 EUR (0 references: -)  UNBUDGETED" in text
    assert "usage: 2 LLM calls, 2000 input + 400 output tokens, 0.008 $" in text
    assert table[1].split()[:1] == ["extract_requirements"] and "1000/200" in table[1]
    assert table[-1].startswith("graph run (total)")
    assert "  · estimate flagged for review  reasons=1" in text
    exported = spans_to_json(spans)
    assert exported[0]["name"] == "POST /api/v1/estimate/graph" and exported[0]["parent_id"] is None
