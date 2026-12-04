"""Session 14: the hybrid supervisor. Rules first; the model only judges a second search ($0)."""

from types import SimpleNamespace

import anthropic
import httpx
import pytest

from app.multiagent.supervisor import build_state_digest, route_by_rules, second_search_possible, supervisor
from tests.multiagent_fakes import FakeLLM, ctx, llm_response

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
NO_SIGNAL = {"low_confidence": False, "out_of_range": False, "no_precedent": False}


def match(component, distance, search_round=1):
    return {
        "component": component,
        "reference_budget_id": f"B-{distance}::C-1",
        "amount": 100.0,
        "distance": distance,
        "search_round": search_round,
        "query": "q",
    }


def validated(signals=NO_SIGNAL, based_on_round=1, confidence=1.0, concerns=()):
    return {
        "signals": dict(signals),
        "based_on_round": based_on_round,
        "confidence": confidence,
        "concerns": list(concerns),
    }


BASE = {"transcript": TRANSCRIPT, "requirements": ["Backend with a REST API", "Integration with SAP"]}
SEARCHED = {**BASE, "components": [BACKEND, SAP], "search_round": 1}
ESTIMATED = {**SEARCHED, "estimate": {"based_on_round": 1, "total_hours": 230.0}}
WITH_SIGNALS = {
    **ESTIMATED,
    "budget_matches": [match("Backend", 0.21), match("SAP integration", 0.362)],
    "confidence": 0.5,
    "validation": validated(
        {**NO_SIGNAL, "low_confidence": True, "no_precedent": True},
        confidence=0.5,
        concerns=[
            "confidence 0.50 is below the threshold 0.60",
            "no comparable historical budget for: SAP integration",
        ],
    ),
}


def runtime(llm=None):
    return SimpleNamespace(context=ctx(llm=llm))


# --- rules ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({**WITH_SIGNALS, "routing_steps": 12}, ("finalize", "routing budget exhausted after 12 steps")),
        ({**WITH_SIGNALS, "status": "failed"}, ("finalize", "a specialist failed; closing the run")),
        ({"transcript": TRANSCRIPT}, ("requirements_extractor", "requirements have not been extracted yet")),
        ({**BASE, "components": [BACKEND]}, ("budget_searcher", "budgets have not been searched yet")),
        (SEARCHED, ("estimate_generator", "the estimate is missing or older than the last search")),
        (ESTIMATED, ("coherence_validator", "the estimate has not been validated since the last search")),
        ({**ESTIMATED, "validation": validated()}, ("human_review_gate", "validation raised no signal")),
    ],
)
def test_rules_follow_the_preconditions_in_order(state, expected):
    assert route_by_rules(state) == expected


def test_a_second_search_round_makes_the_estimate_stale():
    state = {**WITH_SIGNALS, "search_round": 2}  # estimate and validation still from round 1
    assert route_by_rules(state) == ("estimate_generator", "the estimate is missing or older than the last search")


def test_a_transcript_without_requirements_still_goes_to_the_search():
    # [] means extracted and empty, not pending: the run goes on and ends at the gate.
    assert route_by_rules({**BASE, "requirements": [], "components": []})[0] == "budget_searcher"


@pytest.mark.parametrize(
    ("state", "possible"),
    [
        (WITH_SIGNALS, True),
        ({**WITH_SIGNALS, "search_round": 2}, False),
        ({**WITH_SIGNALS, "alternatives_tried": ["SAP integration"]}, False),
        ({**WITH_SIGNALS, "components": [BACKEND, {**SAP, "alternative_query": "  "}]}, False),
        ({**WITH_SIGNALS, "budget_matches": [match("Backend", 0.21), match("SAP integration", 0.36)]}, False),
    ],
)
def test_second_search_possible(state, possible):
    assert second_search_possible(state) is possible


def test_no_second_search_when_every_alternative_was_tried():
    state = {**WITH_SIGNALS, "alternatives_tried": ["SAP integration"]}
    assert route_by_rules(state) == (
        "human_review_gate",
        "validation raised signals and no further search is possible",
    )


def test_judgement_is_needed_only_with_signals_and_a_possible_second_search():
    assert route_by_rules(WITH_SIGNALS) is None


# --- supervisor node -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rules_never_call_the_model():
    llm = FakeLLM()  # no responses: any model call would raise IndexError
    state = {**ESTIMATED, "validation": validated(), "routing_steps": 4}

    command = await supervisor(state, runtime(llm))

    assert command.goto == "human_review_gate"
    assert command.update["routing_steps"] == 5
    assert command.update["routing_trail"] == [
        {"step": 5, "next_agent": "human_review_gate", "reason": "validation raised no signal", "decided_by": "rule"}
    ]
    assert "llm_calls" not in command.update and llm.requests == []


@pytest.mark.asyncio
async def test_the_model_decides_only_with_signals_and_a_possible_second_search():
    llm = FakeLLM(llm_response({"next_agent": "budget_searcher", "reason": "near miss at 0.362"}))

    command = await supervisor(WITH_SIGNALS, runtime(llm))

    assert command.goto == "budget_searcher"
    [step] = command.update["routing_trail"]
    assert step["decided_by"] == "model" and step["reason"] == "near miss at 0.362"
    assert [c["node"] for c in command.update["llm_calls"]] == ["supervisor"]
    [request] = llm.requests
    assert request["output_config"]["format"]["type"] == "json_schema"
    user = request["messages"][0]["content"]
    assert user == build_state_digest(WITH_SIGNALS)
    assert TRANSCRIPT not in user


@pytest.mark.asyncio
async def test_a_failed_model_call_falls_back_to_the_gate():
    llm = FakeLLM(llm_response({"next_agent": "budget_searcher", "reason": "x"}, stop_reason="refusal"))

    command = await supervisor(WITH_SIGNALS, runtime(llm))

    assert command.goto == "human_review_gate"
    [step] = command.update["routing_trail"]
    assert step["decided_by"] == "rule_fallback"
    assert step["reason"] == "supervisor model call failed; deferring to human review"
    assert command.update["errors"] == ["supervisor: stop_reason=refusal category=None"]


@pytest.mark.asyncio
async def test_an_unusable_model_answer_falls_back_to_the_gate():
    llm = FakeLLM(llm_response({"next_agent": "finalize", "reason": "skip the review"}))  # not an allowed target

    command = await supervisor(WITH_SIGNALS, runtime(llm))

    assert command.goto == "human_review_gate"
    assert command.update["routing_trail"][0]["decided_by"] == "rule_fallback"
    assert command.update["errors"] == ["supervisor: ValidationError"]


class FailingLLM:
    def __init__(self, exc):
        self.exc = exc
        self.messages = self

    async def create(self, **kwargs):
        raise self.exc


@pytest.mark.asyncio
async def test_an_api_error_falls_back_to_the_gate():
    exc = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))

    command = await supervisor(WITH_SIGNALS, runtime(FailingLLM(exc)))

    assert command.goto == "human_review_gate"
    assert command.update["errors"] == ["supervisor: APIConnectionError"]


@pytest.mark.asyncio
async def test_the_routing_budget_closes_the_run_as_failed():
    command = await supervisor({**WITH_SIGNALS, "routing_steps": 12}, runtime(FakeLLM()))

    assert command.goto == "finalize"
    assert command.update["status"] == "failed"
    assert command.update["errors"] == ["supervisor: routing budget exhausted after 12 steps"]
    assert command.update["routing_steps"] == 13


# --- digest --------------------------------------------------------------------------------


def test_digest_is_compact():
    digest = build_state_digest(WITH_SIGNALS)

    assert digest.splitlines() == [
        "requirements: 2",
        "components: 2",
        "search_round: 1",
        "- Backend: best_distance=0.21 band=close alternative_tried=no",
        "- SAP integration: best_distance=0.362 band=none alternative_tried=no",
        "confidence: 0.5",
        "signals: low_confidence, no_precedent",
        "concerns:",
        "- confidence 0.50 is below the threshold 0.60",
        "- no comparable historical budget for: SAP integration",
    ]
    assert TRANSCRIPT not in digest and "REST API" not in digest
