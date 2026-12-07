"""Session 14, level 2: the human review gate, the reviewer's decision and finalize ($0)."""

import copy
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from app.agent.tools import calculate_estimate, ComponentReferences
from app.multiagent.review import (
    HumanDecision,
    apply_human_decision,
    build_review_payload,
    decision_errors,
    finalize,
    human_review_gate,
    requires_human_review,
)
from tests.multiagent_fakes import RATE, ctx

NO_SIGNAL = {"low_confidence": False, "out_of_range": False, "no_precedent": False}


def match(component, source_id, hours, distance, search_round=1):
    return {
        "component": component,
        "reference_budget_id": source_id,
        "amount": hours,
        "distance": distance,
        "search_round": search_round,
        "query": "q",
    }


def estimate_of(**references):
    """calculate_estimate over {component: [hours]}, as the generator leaves it in the state."""
    estimate = calculate_estimate(
        [ComponentReferences(name=name, reference_amounts=hours) for name, hours in references.items()], RATE
    )
    estimate["based_on_round"] = 1
    return estimate


ESTIMATE = estimate_of(A=[200.0], B=[])  # A = 230 h, B unbudgeted
VALIDATION = {
    "confidence": 0.5,
    "signals": {**NO_SIGNAL, "low_confidence": True, "no_precedent": True},
    "concerns": ["confidence 0.50 is below the threshold 0.60", "no comparable historical budget for: B"],
    "components": [
        {"name": "A", "best_distance": 0.21, "band": "close", "score": 1.0},
        {"name": "B", "best_distance": 0.41, "band": "none", "score": 0.0},
    ],
    "historical_band": {"min": 140.0, "max": 720.0, "low": 70.0, "high": 1080.0, "tolerance": 0.5},
    "threshold": 0.6,
    "based_on_round": 1,
}
STATE = {
    "transcript": "Cliente: ...",
    "requirements": ["a", "b"],
    "components": [
        {"name": "A", "category": "backend", "search_query": "a", "alternative_query": "aa"},
        {"name": "B", "category": "integration", "search_query": "b", "alternative_query": "bb"},
    ],
    "search_round": 1,
    "budget_matches": [
        match("A", "B-1::C-1", 200.0, 0.21),
        match("A", "B-1::C-1", 200.0, 0.21, search_round=2),
        match("B", "B-5::C-4", 60.0, 0.41),
    ],
    "estimate": ESTIMATE,
    "validation": VALIDATION,
    "confidence": 0.5,
    "routing_trail": [{"step": 1, "next_agent": "requirements_extractor", "reason": "r", "decided_by": "rule"}],
}


def runtime():
    return SimpleNamespace(context=ctx())


# --- gate and payload ----------------------------------------------------------------------


def test_gate_passes_through_without_signals():
    state = {**STATE, "validation": {**VALIDATION, "signals": NO_SIGNAL}}

    command = human_review_gate(state)

    assert requires_human_review(state) is False
    assert command.goto == "finalize" and command.update is None


def test_any_signal_requires_review():
    assert requires_human_review(STATE) is True
    assert requires_human_review({**STATE, "validation": None}) is False


def test_review_payload_is_plain_json_with_the_evidence():
    payload = build_review_payload(STATE)

    assert json.loads(json.dumps(payload)) == payload
    assert set(payload) == {
        "reasons",
        "signals",
        "confidence",
        "threshold",
        "estimate",
        "components",
        "historical_band",
        "routing_trail",
    }
    assert payload["reasons"] == VALIDATION["concerns"]
    a, b = payload["components"]
    assert a == {
        "name": "A",
        "estimated_hours": 230.0,
        "band": "close",
        "best_distance": 0.21,
        "references": [{"reference_budget_id": "B-1::C-1", "distance": 0.21, "amount": 200.0}],
    }
    assert b["references"] == [{"reference_budget_id": "B-5::C-4", "distance": 0.41, "amount": 60.0}]


# --- the reviewer's decision ---------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"action": "adjust", "reviewer": "ana"},
        {"action": "adjust", "reviewer": "ana", "component_hours": {}},
        {"action": "approve", "reviewer": "ana", "component_hours": {"A": 10}},
        {"action": "reject", "reviewer": "ana", "component_hours": {"A": 10}},
        {"action": "approve", "reviewer": "   "},
        {"action": "approve", "reviewer": "x" * 101},
        {"action": "adjust", "reviewer": "ana", "component_hours": {"A": -1}},
        {"action": "adjust", "reviewer": "ana", "component_hours": {"A": 5001}},
        {"action": "adjust", "reviewer": "ana", "component_hours": {"A": float("inf")}},
        {"action": "adjust", "reviewer": "ana", "component_hours": {"A": float("nan")}},
        {"action": "approve", "reviewer": "ana", "comment": "x" * 2001},
        {"action": "ship it", "reviewer": "ana"},
    ],
)
def test_human_decision_rules(fields):
    with pytest.raises(ValidationError):
        HumanDecision(**fields)


def test_the_hours_cap_is_inclusive():
    decision = HumanDecision(action="adjust", reviewer="ana", component_hours={"A": 5000})
    assert decision.component_hours == {"A": 5000.0}


def test_a_valid_decision_trims_the_reviewer():
    decision = HumanDecision(action="adjust", reviewer="  ana ", component_hours={"B": 120})
    assert decision.reviewer == "ana" and decision.component_hours == {"B": 120.0}


def test_decision_errors_list_the_valid_names():
    estimate = estimate_of(**{"Driver Mobile App": [100.0], "Backend": [200.0]})
    decision = HumanDecision(action="adjust", reviewer="ana", component_hours={"driver mobile app ": 90})

    assert decision_errors(decision, estimate) == [
        "unknown component(s): driver mobile app ; valid names: Driver Mobile App, Backend"
    ]
    assert decision_errors(HumanDecision(action="approve", reviewer="ana"), estimate) == []


def test_adjust_recomputes_hours_euros_and_totals():
    before = copy.deepcopy(ESTIMATE)

    adjusted = apply_human_decision(ESTIMATE, {"action": "adjust", "component_hours": {"B": 120}}, RATE)

    assert ESTIMATE == before  # a copy, the original is kept as the proposal
    a, b = adjusted["components"]
    assert a["estimated_hours"] == 230.0 and "adjusted_by_reviewer" not in a
    assert b["estimated_hours"] == 120.0 and b["estimated_eur"] == 6000
    assert b["adjusted_by_reviewer"] is True and b["unbudgeted"] is True
    assert adjusted["total_hours"] == 350.0 and adjusted["total_eur"] == 17500
    assert adjusted["summary"] == (
        "total=350.0h (17,500 EUR) across 2 components; unbudgeted: B; adjusted by reviewer: B"
    )


# --- finalize ------------------------------------------------------------------------------


ADJUST = {"action": "adjust", "reviewer": "ana", "comment": None, "component_hours": {"B": 120.0}}


@pytest.mark.parametrize(
    ("extra", "status"),
    [
        ({}, "validated"),
        ({"status": "failed"}, "failed"),
        ({"human_decision": {"action": "approve", "reviewer": "ana"}}, "approved"),
        ({"human_decision": ADJUST}, "adjusted"),
        ({"human_decision": {"action": "reject", "reviewer": "ana", "comment": "SAP needs a spike"}}, "rejected"),
    ],
)
def test_finalize_sets_the_final_status(extra, status):
    state = {**STATE, **extra}

    update = finalize(state, runtime())

    assert update["status"] == status
    if "human_decision" not in extra:
        assert set(update) == {"status"}
        return
    assert update["review_payload"] == build_review_payload(STATE)
    if status == "adjusted":
        assert update["proposed_estimate"] == ESTIMATE
        assert update["estimate"]["total_hours"] == 350.0
    else:
        assert "estimate" not in update and "proposed_estimate" not in update  # the estimate is kept as it was


@pytest.mark.parametrize(
    ("decision", "status", "final_total"),
    [
        ({**ADJUST, "comment": "B from the vendor quote"}, "adjusted", 350.0),
        ({"action": "approve", "reviewer": "ana", "comment": None}, "approved", 230.0),
        ({"action": "reject", "reviewer": "ana", "comment": "SAP needs a spike"}, "rejected", None),
    ],
)
def test_finalize_audits_the_reviewer_decision(decision, status, final_total):
    with capture_logs() as logs:
        finalize({**STATE, "human_decision": decision}, runtime())

    assert [event for event in logs if event["event"] == "human_decision"] == [
        {
            "event": "human_decision",
            "log_level": "info",
            "estimation_id": "run-1",
            "reviewer": "ana",
            "action": decision["action"],
            "status": status,
            "component_hours": decision.get("component_hours"),
            "comment": decision["comment"],
            "proposed_total_hours": 230.0,
            "final_total_hours": final_total,
        }
    ]


@pytest.mark.parametrize("extra", [{}, {"status": "failed"}])
def test_finalize_without_a_reviewer_audits_nothing(extra):
    with capture_logs() as logs:
        finalize({**STATE, **extra}, runtime())

    assert [event for event in logs if event["event"] == "human_decision"] == []
