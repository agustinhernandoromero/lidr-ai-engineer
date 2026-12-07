"""Session 14: Logfire spans of a paused and resumed run, with the real Anthropic SDK over a
mocked HTTP transport ($0)."""

import json

import anthropic
import httpx
import httpx2
import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import InMemorySaver
from structlog.testing import capture_logs

from app.graph.trace import SpanCollector, descendants
from app.main import app
from app.multiagent.build import build_multiagent_graph
from app.multiagent.state import MultiAgentContext
from app.multiagent.trace import AUDIT_EVENTS, audit_lines, render_multiagent_trace, routing_table, run_table
from app.observability import configure_tracing
from app.routers import multiagent as multiagent_router
from tests.multiagent_fakes import FakeAgentTools
from tests.test_multiagent_graph import ADJUST, BACKEND, ONLY_BACKEND, SAP, TRANSCRIPT

MODEL = "claude-sonnet-5-5"
BASE = "/api/v1/estimate/multiagent"
AGENT_SPANS = {
    "agent: requirements_extractor",
    "agent: budget_searcher",
    "agent: estimate_generator",
    "agent: coherence_validator",
}


def anthropic_handler(request: httpx2.Request) -> httpx2.Response:
    """Answers the Messages API by the system prompt: extraction, classification or supervisor."""
    body = json.loads(request.content)
    if "extract requirements" in body["system"]:
        payload = {"requirements": ["Orders REST API", "SAP sync of invoices"]}
    elif "alternative_query" in body["system"]:
        payload = {"components": [BACKEND, SAP]}
    else:
        payload = {"next_agent": "human_review_gate", "reason": "SAP has no precedent in consultancy budgets"}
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
async def traced_flow():
    collector = SpanCollector()
    configure_tracing(app, [collector.processor])
    llm = anthropic.AsyncAnthropic(
        api_key="test", http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(anthropic_handler))
    )
    tools = FakeAgentTools(ONLY_BACKEND)
    graph = build_multiagent_graph(InMemorySaver())
    app.dependency_overrides[multiagent_router.get_multiagent_graph] = lambda: graph
    app.dependency_overrides[multiagent_router.get_context_factory] = lambda: (
        lambda estimation_id: MultiAgentContext(
            llm=llm, tools=tools, model=MODEL, effort="medium", hourly_rate_eur=50, estimation_id=estimation_id
        )
    )
    try:
        with capture_logs() as logs:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ai-service") as client:
                first = (await client.post(BASE, json={"transcript": TRANSCRIPT})).json()
                resumed = (await client.post(f"{BASE}/{first['estimation_id']}/resume", json=ADJUST)).json()
                stored = (await client.get(f"{BASE}/{first['estimation_id']}")).json()
        audit = [event for event in logs if event["event"] in AUDIT_EVENTS]
        yield first, resumed, stored, collector.spans(), audit, tools
    finally:
        app.dependency_overrides.clear()
        configure_tracing(app)  # back to no span processor


def by_name(spans, prefix):
    return sorted((s for s in spans if s.name.startswith(prefix)), key=lambda s: s.start_time)


@pytest.mark.asyncio
async def test_every_routing_decision_is_a_span_with_its_attributes(traced_flow):
    _, _, stored, spans, _, _ = traced_flow

    routes = by_name(spans, "supervisor.route")

    assert len(routes) == len(stored["routing_trail"])
    for span, step in zip(routes, stored["routing_trail"]):
        assert span.attributes["routing_step"] == step["step"]
        assert span.attributes["next_agent"] == step["next_agent"]
        assert span.attributes["reason"] == step["reason"]
        assert span.attributes["decided_by"] == step["decided_by"]
    assert {s.name for s in by_name(spans, "agent: ")} == AGENT_SPANS


@pytest.mark.asyncio
async def test_pause_and_resume_appear_as_two_runs(traced_flow):
    first, _, _, spans, _, _ = traced_flow

    (run,) = by_name(spans, "graph run")
    (resume,) = by_name(spans, "graph resume")

    assert run.attributes["thread_id"] == resume.attributes["thread_id"] == first["estimation_id"]
    assert run.attributes["status"] == "awaiting_human_review"
    assert resume.attributes["action"] == "adjust" and resume.attributes["status"] == "adjusted"
    [gate] = [s for s in descendants(run, spans) if s.name == "review: human_review_gate"]
    assert gate.attributes["paused"] is True
    assert "review: finalize" in {s.name for s in descendants(resume, spans)}


@pytest.mark.asyncio
async def test_rendered_trace_has_every_section_and_the_audit(traced_flow):
    first, resumed, stored, spans, audit, tools = traced_flow

    text = render_multiagent_trace(
        first=first, resumed=resumed, stored=stored, spans=spans, audit_events=audit, title="on test", model=MODEL
    )

    headers = [
        "S14 MULTI-AGENT TRACE",
        "RESULT AFTER THE FIRST REQUEST",
        "REVIEW PAYLOAD",
        "RESULT AFTER RESUME",
        "ROUTING (supervisor decisions)",
        "PER AGENT",
        "AUDIT",
        "SPAN TREE",
    ]
    positions = [text.index(header) for header in headers]
    assert positions == sorted(positions)
    assert "awaiting_human_review" in text and "adjusted" in text
    actions = [e for e in audit if e["event"] == "agent_action"]
    assert len(actions) == len(tools.calls) == len(audit_lines(actions))
    assert all(line in text for line in audit_lines(actions))
    assert all(line in text for line in routing_table(stored["routing_trail"]))
    (run,) = by_name(spans, "graph run")
    table = run_table(spans, run)
    assert table[-1].startswith("graph run (total)")
    # extractor, searcher, generator, validator and the model's call to the gate
    assert any(row.startswith("supervisor.route (5 decisions)") for row in table)


@pytest.mark.asyncio
async def test_the_resume_audits_the_reviewer_decision_once(traced_flow):
    first, resumed, _, _, audit, _ = traced_flow

    (decision,) = [e for e in audit if e["event"] == "human_decision"]

    assert decision["estimation_id"] == first["estimation_id"]
    assert decision["reviewer"] == ADJUST["reviewer"] and decision["action"] == "adjust"
    assert decision["status"] == resumed["status"] == "adjusted"
    assert decision["component_hours"] == ADJUST["component_hours"]
    assert decision["final_total_hours"] == resumed["estimate"]["total_hours"]


def test_audit_lines_show_the_reviewer_decision():
    event = {
        "event": "human_decision",
        "estimation_id": "run-1",
        "reviewer": "ana",
        "action": "adjust",
        "status": "adjusted",
        "component_hours": {"B": 120.0, "C": 40.0},
        "comment": "B from the vendor quote",
        "proposed_total_hours": 230.0,
        "final_total_hours": 390.0,
    }

    (line,) = audit_lines([event])

    assert line.startswith("human_decision  ana")
    assert "adjust" in line and "status=adjusted" in line and "total 230.0 -> 390.0 h" in line
    assert "hours: B=120.0, C=40.0" in line and "comment: B from the vendor quote" in line
