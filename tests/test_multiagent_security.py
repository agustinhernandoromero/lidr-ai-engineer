"""Session 14, level 3: state, least privilege, the action guard and the audit trail ($0)."""

import operator
from typing import get_args, get_type_hints

import pytest
from structlog.testing import capture_logs

from app.agent.tools import CALCULATE_ESTIMATE, SEARCH_BUDGETS, VALIDATE_ESTIMATE
from app.multiagent.security import (
    AGENT_TOOL_GRANTS,
    ActionDeniedError,
    ActionRequest,
    ConfigurationError,
    GuardDecision,
    ScopedTools,
    ToolExecutionError,
    bind_run,
    current_estimation_id,
    guard_action,
    verify_tool_grants,
)
from app.multiagent.state import MultiAgentState
from tests.multiagent_fakes import FakeAgentTools, item

AUDIT_EVENTS = ("agent_action", "action_denied")


def audit_events(logs):
    return [entry for entry in logs if entry["event"] in AUDIT_EVENTS]


# --- state ---------------------------------------------------------------------------------


def test_state_accumulators_and_status_values():
    hints = get_type_hints(MultiAgentState, include_extras=True)
    for field in ("budget_matches", "alternatives_tried", "routing_trail", "llm_calls", "errors"):
        assert operator.add in hints[field].__metadata__, field
    status = get_args(hints["status"])[0]  # Optional[Literal[...]] -> Literal[...]
    assert set(get_args(status)) == {"validated", "awaiting_human_review", "approved", "adjusted", "rejected", "failed"}


# --- grants and guard ----------------------------------------------------------------------


def test_grants_table():
    assert AGENT_TOOL_GRANTS == {
        "supervisor": frozenset(),
        "requirements_extractor": frozenset(),
        "budget_searcher": frozenset({SEARCH_BUDGETS}),
        "estimate_generator": frozenset({CALCULATE_ESTIMATE}),
        "coherence_validator": frozenset({VALIDATE_ESTIMATE}),
        "human_review_gate": frozenset(),
        "finalize": frozenset(),
    }


def test_guard_denies_an_ungranted_tool():
    with bind_run("run-1"):
        decision = guard_action(
            ActionRequest("requirements_extractor", SEARCH_BUDGETS, {"query": "x", "filters": None}, "run-1")
        )
    assert decision == GuardDecision(False, "requirements_extractor is not granted search_budgets")


def test_guard_denies_another_run():
    request = ActionRequest("budget_searcher", SEARCH_BUDGETS, {"query": "x"}, "run-2")
    with bind_run("run-1"):
        assert guard_action(request) == GuardDecision(False, "estimation_id run-2 does not match the current run run-1")
    assert current_estimation_id.get() is None  # bind_run restores the previous value
    assert guard_action(request) == GuardDecision(False, "no estimation run is bound")


COMPONENT = {"name": "Backend", "reference_amounts": [120.0]}
EVIDENCE = {"name": "Backend", "estimated_hours": 138.0, "distances": [0.3]}


@pytest.mark.parametrize(
    ("agent", "tool", "args", "reason"),
    [
        ("budget_searcher", SEARCH_BUDGETS, {"query": ""}, "search_budgets query must be 1-500 characters"),
        ("budget_searcher", SEARCH_BUDGETS, {"query": "x" * 501}, "search_budgets query must be 1-500 characters"),
        (
            "estimate_generator",
            CALCULATE_ESTIMATE,
            {"components": []},
            "calculate_estimate needs at least one component",
        ),
        (
            "estimate_generator",
            CALCULATE_ESTIMATE,
            {"components": [{"name": "Backend", "reference_amounts": [5001.0]}]},
            "reference hours must be between 0 and 5000",
        ),
        (
            "coherence_validator",
            VALIDATE_ESTIMATE,
            {"components": [EVIDENCE], "total_hours": -1},
            "total_hours must not be negative",
        ),
        ("budget_searcher", SEARCH_BUDGETS, {"query": "x" * 500, "filters": None}, "ok"),
        ("estimate_generator", CALCULATE_ESTIMATE, {"components": [COMPONENT]}, "ok"),
        ("coherence_validator", VALIDATE_ESTIMATE, {"components": [EVIDENCE], "total_hours": 138.0}, "ok"),
    ],
)
def test_guard_checks_arguments(agent, tool, args, reason):
    with bind_run("run-1"):
        decision = guard_action(ActionRequest(agent, tool, args, "run-1"))
    assert decision == GuardDecision(reason == "ok", reason)


def test_verify_tool_grants_rejects_an_extra_tool():
    verify_tool_grants({"budget_searcher": {SEARCH_BUDGETS}, "requirements_extractor": set()})
    with pytest.raises(ConfigurationError, match="budget_searcher has ungranted tools: calculate_estimate"):
        verify_tool_grants({"budget_searcher": {SEARCH_BUDGETS, CALCULATE_ESTIMATE}})
    with pytest.raises(ConfigurationError, match="intruder has ungranted tools: search_budgets"):
        verify_tool_grants({"intruder": {SEARCH_BUDGETS}})


# --- scoped tools and audit ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_scoped_tools_executes_and_audits():
    tools = FakeAgentTools({"business backend": [item("B1::C1", 120, 0.3)]})
    scoped = ScopedTools("budget_searcher", tools, "run-1")

    with bind_run("run-1"), capture_logs() as logs:
        outcome = await scoped.execute(SEARCH_BUDGETS, {"query": "business backend", "filters": None})

    assert outcome.data["items"] == [item("B1::C1", 120, 0.3)]
    [event] = audit_events(logs)
    assert event["event"] == "agent_action"
    assert event["allowed"] is True
    assert event["agent"] == "budget_searcher"
    assert event["tool"] == SEARCH_BUDGETS
    assert event["risk"] == "read"
    assert event["args"] == {"query": "business backend"}
    assert event["result"] == outcome.summary
    assert event["is_error"] is False
    assert event["estimation_id"] == "run-1"
    assert event["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_scoped_tools_denies_raises_and_audits():
    tools = FakeAgentTools({"x": [item("B1::C1", 120, 0.3)]})
    scoped = ScopedTools("requirements_extractor", tools, "run-1")

    with bind_run("run-1"), capture_logs() as logs:
        with pytest.raises(ActionDeniedError) as denied:
            await scoped.execute(SEARCH_BUDGETS, {"query": "x"})

    assert denied.value.reason == "requirements_extractor is not granted search_budgets"
    assert tools.calls == []
    events = audit_events(logs)
    assert [e["event"] for e in events] == ["agent_action", "action_denied"]
    assert events[0]["allowed"] is False
    assert events[1]["reason"] == denied.value.reason
    assert events[1]["estimation_id"] == "run-1"


@pytest.mark.asyncio
async def test_scoped_tools_turns_an_infrastructure_error_into_an_exception():
    tools = FakeAgentTools({"SAP ERP integration": RuntimeError("embeddings API down")})
    scoped = ScopedTools("budget_searcher", tools, "run-1")

    with bind_run("run-1"), capture_logs() as logs:
        with pytest.raises(ToolExecutionError) as failed:
            await scoped.execute(SEARCH_BUDGETS, {"query": "SAP ERP integration"})

    assert failed.value.agent == "budget_searcher" and failed.value.tool == SEARCH_BUDGETS
    assert "embeddings API down" in failed.value.detail
    [event] = audit_events(logs)
    assert event["allowed"] is True and event["is_error"] is True


@pytest.mark.asyncio
async def test_audit_never_logs_the_transcript():
    tools = FakeAgentTools()
    components = [
        {"name": "Backend", "reference_amounts": [100.0, 120.0]},
        {"name": "SAP", "reference_amounts": [80.0]},
    ]
    evidence = [{"name": "Backend", "estimated_hours": 127.0, "distances": [0.3]}]

    with bind_run("run-1"), capture_logs() as logs:
        await ScopedTools("estimate_generator", tools, "run-1").execute(CALCULATE_ESTIMATE, {"components": components})
        await ScopedTools("coherence_validator", tools, "run-1").execute(
            VALIDATE_ESTIMATE, {"components": evidence, "total_hours": 127.0}
        )

    assert [e["args"] for e in audit_events(logs)] == [
        {"components": 2, "references": 3},
        {"components": 1, "total_hours": 127.0},
    ]
