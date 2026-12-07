"""Session 14: the whole multi-agent graph with a scripted model, canned searches and an
in-memory checkpointer ($0)."""

import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from structlog.testing import capture_logs

from app.agent.tools import CALCULATE_ESTIMATE, SEARCH_BUDGETS, VALIDATE_ESTIMATE
from app.multiagent import agents
from app.multiagent.build import build_multiagent_graph
from app.multiagent.security import AGENT_TOOL_GRANTS, ConfigurationError, ToolExecutionError, bind_run
from app.multiagent.supervisor import MAX_ROUTING_STEPS
from tests.multiagent_fakes import FakeAgentTools, FakeLLM, ctx, item, llm_response

TRANSCRIPT = "Cliente: necesitamos un backend con API y una integración con SAP."
BACKEND = {
    "name": "Backend",
    "category": "backend",
    "search_query": "business backend with REST API",
    "alternative_query": "server application exposing web services",
}
SAP = {
    "name": "SAP integration",
    "category": "integration",
    "search_query": "SAP ERP integration",
    "alternative_query": "enterprise resource planning connector",
}
CLEAN_SEARCHES = {
    BACKEND["search_query"]: [item("B-1::C-1", 200, 0.21)],
    SAP["search_query"]: [item("B-7::C-2", 160, 0.29)],
}
ONLY_BACKEND = {BACKEND["search_query"]: [item("B-1::C-1", 200, 0.21)]}  # nothing comparable for SAP
ADJUST = {"action": "adjust", "reviewer": "ana", "comment": None, "component_hours": {"SAP integration": 120}}


def scripted_llm(*supervisor_answers):
    return FakeLLM(
        llm_response({"requirements": ["Orders REST API", "SAP sync of invoices"]}),
        llm_response({"components": [BACKEND, SAP]}, input_tokens=800, output_tokens=300),
        *(llm_response(answer) for answer in supervisor_answers),
    )


def config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


async def run(graph, llm, tools, thread_id, payload=None):
    with bind_run(thread_id):
        result = await graph.ainvoke(
            payload or {"transcript": TRANSCRIPT},
            config(thread_id),
            context=ctx(llm=llm, tools=tools, estimation_id=thread_id),
        )
    return result, await graph.aget_state(config(thread_id))


def trail_of(snapshot):
    return [(step["next_agent"], step["decided_by"]) for step in snapshot.values["routing_trail"]]


def assert_trail_invariants(trail):
    agents_in_order = [step["next_agent"] for step in trail]
    assert [step["step"] for step in trail] == list(range(1, len(trail) + 1))
    assert len(trail) <= MAX_ROUTING_STEPS
    assert agents_in_order[-1] == "human_review_gate"
    for i, agent in enumerate(agents_in_order):
        before = agents_in_order[:i]
        if agent == "budget_searcher":
            assert "requirements_extractor" in before
        if agent == "estimate_generator":
            assert "budget_searcher" in before
        if agent == "coherence_validator":
            last_search = max(j for j, a in enumerate(before) if a == "budget_searcher")
            assert "estimate_generator" in before[last_search:]


# --- scenarios -----------------------------------------------------------------------------


async def clean_run():
    tools = FakeAgentTools(CLEAN_SEARCHES)
    result, snapshot = await run(build_multiagent_graph(InMemorySaver()), scripted_llm(), tools, "clean")
    return result, snapshot, tools


async def paused_run():
    graph = build_multiagent_graph(InMemorySaver())
    llm = scripted_llm({"next_agent": "human_review_gate", "reason": "SAP has no precedent in consultancy budgets"})
    tools = FakeAgentTools(ONLY_BACKEND)
    result, snapshot = await run(graph, llm, tools, "paused")
    return graph, llm, tools, result, snapshot


async def retry_run():
    llm = scripted_llm({"next_agent": "budget_searcher", "reason": "SAP may be described as an ERP connector"})
    tools = FakeAgentTools({**ONLY_BACKEND, SAP["alternative_query"]: [item("B-9::C-9", 90, 0.40)]})
    result, snapshot = await run(build_multiagent_graph(InMemorySaver()), llm, tools, "retry")
    return result, snapshot, tools


# --- tests ---------------------------------------------------------------------------------


def test_accumulators_are_reducers():
    channels = build_multiagent_graph().channels

    for field in ("budget_matches", "alternatives_tried", "routing_trail", "llm_calls", "errors"):
        assert type(channels[field]).__name__ == "BinaryOperatorAggregate", field
    for field in ("estimate", "validation", "status", "search_round"):
        assert type(channels[field]).__name__ == "LastValue", field


@pytest.mark.asyncio
async def test_clean_estimate_ends_validated_without_pause_or_model_routing():
    result, snapshot, _ = await clean_run()

    assert "__interrupt__" not in result
    assert snapshot.values["status"] == "validated" and snapshot.interrupts == () and snapshot.next == ()
    assert trail_of(snapshot) == [
        ("requirements_extractor", "rule"),
        ("budget_searcher", "rule"),
        ("estimate_generator", "rule"),
        ("coherence_validator", "rule"),
        ("human_review_gate", "rule"),
    ]
    assert [c["node"] for c in snapshot.values["llm_calls"]] == ["extract_requirements", "classify_components"]


@pytest.mark.asyncio
async def test_low_confidence_pauses_and_resumes_with_the_reviewer_decision():
    graph, llm, tools, result, snapshot = await paused_run()

    assert trail_of(snapshot)[-2:] == [("coherence_validator", "rule"), ("human_review_gate", "model")]
    [pending] = result["__interrupt__"]
    assert "no comparable historical budget for: SAP integration" in pending.value["reasons"]
    assert snapshot.next == ("human_review_gate",)
    requests, calls = len(llm.requests), len(tools.calls)

    with bind_run("paused"):
        final = await graph.ainvoke(
            Command(resume=ADJUST), config("paused"), context=ctx(llm=llm, tools=tools, estimation_id="paused")
        )

    assert final["status"] == "adjusted" and final["human_decision"] == ADJUST
    proposed = {line["name"]: line["estimated_hours"] for line in final["proposed_estimate"]["components"]}
    adjusted = {line["name"]: line["estimated_hours"] for line in final["estimate"]["components"]}
    assert proposed["SAP integration"] == 0.0 and adjusted["SAP integration"] == 120.0
    assert final["estimate"]["total_hours"] == 350.0
    assert len(llm.requests) == requests and len(tools.calls) == calls  # the gate re-ran without side effects


@pytest.mark.asyncio
async def test_the_supervisor_model_can_retry_the_search_with_the_alternative_query():
    result, snapshot, tools = await retry_run()

    assert trail_of(snapshot) == [
        ("requirements_extractor", "rule"),
        ("budget_searcher", "rule"),
        ("estimate_generator", "rule"),
        ("coherence_validator", "rule"),
        ("budget_searcher", "model"),
        ("estimate_generator", "rule"),
        ("coherence_validator", "rule"),
        ("human_review_gate", "rule"),
    ]
    state = snapshot.values
    assert state["search_round"] == 2 and state["alternatives_tried"] == ["SAP integration"]
    assert len(state["llm_calls"]) == 3
    assert (SEARCH_BUDGETS, {"query": SAP["alternative_query"], "filters": None}) in tools.calls
    assert result["__interrupt__"]  # SAP is still without precedent: a person decides


@pytest.mark.asyncio
async def test_routing_invariants_hold():
    for scenario in (clean_run, retry_run):
        _, snapshot, _ = await scenario()
        assert_trail_invariants(snapshot.values["routing_trail"])
    *_, snapshot = await paused_run()
    assert_trail_invariants(snapshot.values["routing_trail"])


@pytest.mark.asyncio
async def test_transcript_without_requirements_pauses_without_crashing():
    llm = FakeLLM(llm_response({"requirements": []}))
    tools = FakeAgentTools()

    result, snapshot = await run(
        build_multiagent_graph(InMemorySaver()), llm, tools, "empty", {"transcript": "Cliente: ya os llamaremos."}
    )

    assert len(llm.requests) == 1
    [pending] = result["__interrupt__"]
    assert pending.value["signals"]["no_precedent"] is True
    assert "no components were identified in the transcript" in pending.value["reasons"]
    assert [name for name, _ in tools.calls] == [VALIDATE_ESTIMATE]
    assert snapshot.next == ("human_review_gate",)


@pytest.mark.asyncio
async def test_a_denied_action_ends_the_run_as_failed(monkeypatch):
    graph = build_multiagent_graph(InMemorySaver())  # built with the real grants
    monkeypatch.setitem(AGENT_TOOL_GRANTS, "budget_searcher", frozenset())  # then revoked at run time
    tools = FakeAgentTools(CLEAN_SEARCHES)

    with capture_logs() as logs:
        result, snapshot = await run(graph, scripted_llm(), tools, "denied")

    assert "__interrupt__" not in result
    assert snapshot.values["status"] == "failed"
    assert snapshot.values["routing_trail"][-1]["reason"] == "a specialist failed; closing the run"
    assert snapshot.values["errors"] == [
        "budget_searcher: action denied: budget_searcher is not granted search_budgets"
    ]
    assert [e["reason"] for e in logs if e["event"] == "action_denied"] == [
        "budget_searcher is not granted search_budgets"
    ]
    assert tools.calls == []


@pytest.mark.asyncio
async def test_an_infrastructure_failure_stops_the_run():
    graph = build_multiagent_graph(InMemorySaver())
    tools = FakeAgentTools({**ONLY_BACKEND, SAP["search_query"]: RuntimeError("embeddings API down")})

    with pytest.raises(ToolExecutionError):
        await run(graph, scripted_llm(), tools, "infra")

    snapshot = await graph.aget_state(config("infra"))
    assert snapshot.next == ("budget_searcher",)
    assert snapshot.values["requirements"] == ["Orders REST API", "SAP sync of invoices"]


@pytest.mark.asyncio
async def test_concurrent_runs_keep_their_own_estimation_id():
    graph = build_multiagent_graph(InMemorySaver())

    async def one(estimation_id):
        return await run(graph, scripted_llm(), FakeAgentTools(CLEAN_SEARCHES), estimation_id)

    with capture_logs() as logs:
        results = await asyncio.gather(one("run-a"), one("run-b"))

    assert [snapshot.values["status"] for _, snapshot in results] == ["validated", "validated"]
    assert [e for e in logs if e["event"] == "action_denied"] == []
    audited = [e["estimation_id"] for e in logs if e["event"] == "agent_action"]
    # Per run: two searches, calculate_estimate and validate_estimate.
    assert sorted(audited) == ["run-a"] * 4 + ["run-b"] * 4


def test_a_miswired_agent_fails_the_build(monkeypatch):
    monkeypatch.setitem(agents.AGENT_TOOLS, "budget_searcher", frozenset({SEARCH_BUDGETS, CALCULATE_ESTIMATE}))

    with pytest.raises(ConfigurationError, match="budget_searcher has ungranted tools: calculate_estimate"):
        build_multiagent_graph()
