"""Session 14: the four specialist agents, each with only its granted tool ($0)."""

import copy
from types import SimpleNamespace

import pytest

from app.agent.tools import CALCULATE_ESTIMATE, SEARCH_BUDGETS, VALIDATE_ESTIMATE
from app.multiagent.agents import budget_searcher, coherence_validator, estimate_generator, requirements_extractor
from app.multiagent.security import AGENT_TOOL_GRANTS, ToolExecutionError, bind_run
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


def match(component, source_id, hours, distance, search_round, query):
    return {
        "component": component,
        "reference_budget_id": source_id,
        "amount": hours,
        "distance": distance,
        "search_round": search_round,
        "query": query,
    }


async def run(agent, state, *, llm=None, tools=None):
    with bind_run("run-1"):
        return await agent(state, SimpleNamespace(context=ctx(llm=llm, tools=tools)))


# --- requirements_extractor ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_extractor_returns_requirements_and_components_with_alternatives():
    llm = FakeLLM(
        llm_response({"requirements": ["Backend with a REST API", "Integration with SAP"]}),
        llm_response({"components": [BACKEND, SAP]}),
    )

    command = await run(requirements_extractor, {"transcript": TRANSCRIPT}, llm=llm)

    assert command.goto == "supervisor"
    assert set(command.update) == {"requirements", "components", "llm_calls"}
    assert command.update["requirements"] == ["Backend with a REST API", "Integration with SAP"]
    assert command.update["components"][0]["alternative_query"] == "server application exposing web services"
    assert len(llm.requests) == 2 and "alternative_query" in llm.requests[1]["system"]
    assert [c["node"] for c in command.update["llm_calls"]] == ["extract_requirements", "classify_components"]


@pytest.mark.asyncio
async def test_extractor_without_requirements_skips_classification():
    llm = FakeLLM(llm_response({"requirements": []}))

    command = await run(requirements_extractor, {"transcript": "Cliente: hola, ya os llamaremos."}, llm=llm)

    assert len(llm.requests) == 1
    assert command.update["requirements"] == [] and command.update["components"] == []


@pytest.mark.asyncio
async def test_extractor_touches_no_business_tool():
    tools = FakeAgentTools()
    llm = FakeLLM(llm_response({"requirements": ["Backend"]}), llm_response({"components": [BACKEND]}))

    await run(requirements_extractor, {"transcript": TRANSCRIPT}, llm=llm, tools=tools)

    assert tools.calls == []


# --- budget_searcher -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_searcher_first_round_uses_the_primary_queries():
    tools = FakeAgentTools({BACKEND["search_query"]: [item("B-1::C-1", 200, 0.21)]})

    command = await run(budget_searcher, {"components": [BACKEND, SAP]}, tools=tools)

    assert command.goto == "supervisor"
    assert [args["query"] for _, args in tools.calls] == [BACKEND["search_query"], SAP["search_query"]]
    assert command.update["search_round"] == 1
    assert command.update["budget_matches"] == [
        match("Backend", "B-1::C-1", 200.0, 0.21, 1, BACKEND["search_query"])
    ]
    assert not command.update.get("alternatives_tried")


@pytest.mark.asyncio
async def test_searcher_second_round_only_retries_components_without_close_references():
    state = {
        "components": [BACKEND, SAP],
        "search_round": 1,
        "budget_matches": [
            match("Backend", "B-1::C-1", 200.0, 0.21, 1, BACKEND["search_query"]),
            match("SAP integration", "B-7::C-3", 90.0, 0.37, 1, SAP["search_query"]),  # too far to count
        ],
    }
    tools = FakeAgentTools({SAP["alternative_query"]: [item("B-9::C-2", 80, 0.33)]})

    command = await run(budget_searcher, state, tools=tools)

    assert tools.calls == [(SEARCH_BUDGETS, {"query": SAP["alternative_query"], "filters": None})]
    assert command.update["alternatives_tried"] == ["SAP integration"]
    assert command.update["search_round"] == 2
    assert command.update["budget_matches"] == [
        match("SAP integration", "B-9::C-2", 80.0, 0.33, 2, SAP["alternative_query"])
    ]


@pytest.mark.asyncio
async def test_searcher_infrastructure_failure_raises():
    tools = FakeAgentTools({SAP["search_query"]: RuntimeError("embeddings API down")})

    with pytest.raises(ToolExecutionError):
        await run(budget_searcher, {"components": [BACKEND, SAP]}, tools=tools)


# --- estimate_generator --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generator_dedupes_references_across_rounds():
    state = {
        "components": [BACKEND, SAP],
        "search_round": 2,
        "budget_matches": [
            match("Backend", "B-1::C-1", 200.0, 0.21, 1, BACKEND["search_query"]),
            match("Backend", "B-1::C-1", 200.0, 0.21, 2, BACKEND["alternative_query"]),
            match("SAP integration", "B-7::C-3", 90.0, 0.37, 1, SAP["search_query"]),
        ],
    }
    before = copy.deepcopy(state)
    tools = FakeAgentTools()

    command = await run(estimate_generator, state, tools=tools)

    assert state == before  # agents never mutate the state they receive
    assert tools.calls[0][0] == CALCULATE_ESTIMATE
    assert tools.calls[0][1]["components"] == [
        {"name": "Backend", "reference_amounts": [200.0]},
        {"name": "SAP integration", "reference_amounts": []},
    ]
    estimate = command.update["estimate"]
    backend, sap = estimate["components"]
    assert backend["references"] == ["B-1::C-1"] and backend["estimated_hours"] == 230.0
    assert sap["references"] == [] and sap["unbudgeted"] is True
    assert estimate["based_on_round"] == 2 and estimate["match_distance_max"] == 0.36


@pytest.mark.asyncio
async def test_generator_without_components_does_not_call_the_tool():
    tools = FakeAgentTools()

    command = await run(estimate_generator, {"components": [], "search_round": 1}, tools=tools)

    estimate = command.update["estimate"]
    assert tools.calls == []
    assert estimate["total_hours"] == 0.0 and estimate["components"] == [] and estimate["total_eur"] == 0
    assert estimate["summary"] == "no components to estimate" and estimate["based_on_round"] == 1


# --- coherence_validator -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_validator_sends_every_distance_and_records_the_round():
    state = {
        "components": [BACKEND],
        "search_round": 1,
        "budget_matches": [
            match("Backend", "B-1::C-1", 200.0, 0.21, 1, BACKEND["search_query"]),
            match("Backend", "B-4::C-2", 400.0, 0.37, 1, BACKEND["search_query"]),
        ],
        "estimate": {"components": [{"name": "Backend", "estimated_hours": 230.0}], "total_hours": 230.0},
    }
    tools = FakeAgentTools()

    command = await run(coherence_validator, state, tools=tools)

    evidence = [{"name": "Backend", "estimated_hours": 230.0, "distances": [0.21, 0.37]}]
    assert tools.calls == [(VALIDATE_ESTIMATE, {"components": evidence, "total_hours": 230.0})]
    validation = command.update["validation"]
    assert validation["based_on_round"] == 1
    assert command.update["confidence"] == validation["confidence"] == 1.0


# --- denial --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_denied_action_marks_the_run_failed(monkeypatch):
    monkeypatch.setitem(AGENT_TOOL_GRANTS, "budget_searcher", frozenset())
    tools = FakeAgentTools()

    command = await run(budget_searcher, {"components": [BACKEND]}, tools=tools)

    assert command.goto == "supervisor"
    assert command.update == {
        "status": "failed",
        "errors": ["budget_searcher: action denied: budget_searcher is not granted search_budgets"],
    }
    assert tools.calls == []
