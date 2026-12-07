"""Session 14: validate_estimate, the deterministic tool of the coherence validator ($0)."""

import pytest

from app.agent.tools import (
    COMPARABLE_DISTANCE_MAX,
    VALIDATE_ESTIMATE,
    AgentTools,
    ComponentEvidence,
    validate_estimate,
)
from app.graph.nodes import MATCH_DISTANCE_MAX

TOTALS = [140.0, 480.0, 720.0]


def ev(name, hours, *distances):
    return ComponentEvidence(name=name, estimated_hours=hours, distances=list(distances))


def test_confidence_is_the_share_of_components_with_a_comparable_reference():
    result = validate_estimate(
        [ev("A", 230, 0.25, 0.40), ev("B", 120, 0.33), ev("C", 0)], 350, TOTALS, threshold=0.6, tolerance=0.5
    )
    assert result["confidence"] == 0.667  # 2 of 3 components have a reference within 0.36
    assert [c["band"] for c in result["components"]] == ["close", "related", "none"]
    assert [c["score"] for c in result["components"]] == [1.0, 1.0, 0.0]
    assert [c["best_distance"] for c in result["components"]] == [0.25, 0.33, None]
    assert result["signals"] == {"low_confidence": False, "out_of_range": False, "no_precedent": True}
    assert result["concerns"] == ["no comparable historical budget for: C"]
    assert result["threshold"] == 0.6


def test_low_coverage_is_low_confidence():
    result = validate_estimate(
        [ev("A", 230, 0.2), ev("B", 0, 0.37), ev("C", 0)], 230, TOTALS, threshold=0.6, tolerance=0.5
    )
    assert result["confidence"] == 0.333
    assert result["signals"]["low_confidence"] is True
    assert result["concerns"] == [
        "confidence 0.33 is below the threshold 0.60",
        "no comparable historical budget for: B, C",
    ]


def test_band_limits_are_inclusive():
    result = validate_estimate(
        [ev("A", 1, 0.30), ev("B", 1, 0.36), ev("C", 1, 0.3601)], 3, TOTALS, threshold=0.6, tolerance=0.5
    )
    assert [c["band"] for c in result["components"]] == ["close", "related", "none"]


def test_a_total_far_outside_the_historical_range_is_a_signal():
    result = validate_estimate([ev("A", 1200, 0.2)], 1200, TOTALS, threshold=0.6, tolerance=0.5)
    assert result["signals"]["out_of_range"] is True
    assert result["historical_band"] == {"min": 140.0, "max": 720.0, "low": 70.0, "high": 1080.0, "tolerance": 0.5}
    assert result["concerns"] == [
        "total of 1200 h is outside the historical range 70-1080 h (projects of 140-720 h, tolerance 50%)"
    ]


def test_a_clean_estimate_raises_no_signal():
    result = validate_estimate([ev("A", 230, 0.2), ev("B", 300, 0.28)], 530, TOTALS, threshold=0.6, tolerance=0.5)
    assert result["confidence"] == 1.0 and not any(result["signals"].values()) and result["concerns"] == []


def test_no_components_means_no_precedent():
    result = validate_estimate([], 0, TOTALS, threshold=0.6, tolerance=0.5)
    assert result["confidence"] == 0.0 and result["signals"]["no_precedent"] is True
    assert "no components were identified in the transcript" in result["concerns"]


def test_without_components_the_range_is_not_evaluated():
    result = validate_estimate([], 0, TOTALS, threshold=0.6, tolerance=0.5)
    assert result["signals"]["out_of_range"] is False
    assert not any("historical range" in concern for concern in result["concerns"])


def test_the_comparable_cut_is_the_graph_match_cut():
    """The supervisor (second search) and the validator (no_precedent) must use the same cut."""
    assert COMPARABLE_DISTANCE_MAX == MATCH_DISTANCE_MAX


def test_without_historical_totals_the_range_is_not_evaluated():
    result = validate_estimate([ev("A", 230, 0.2)], 230, [], threshold=0.6, tolerance=0.5)
    assert result["historical_band"] is None and result["signals"]["out_of_range"] is False


class TotalsRepository:
    """Only what validate_estimate reads from the repository."""

    def __init__(self, totals):
        self.totals = totals
        self.calls = 0

    async def historical_project_totals(self):
        self.calls += 1
        return list(self.totals)


@pytest.mark.asyncio
async def test_agent_tools_runs_validate_estimate_with_the_configured_threshold():
    repository = TotalsRepository(TOTALS)
    tools = AgentTools(repository, None, 50, confidence_threshold=0.9, band_tolerance=0.5)
    args = {
        "components": [
            {"name": "Backend", "estimated_hours": 230, "distances": [0.33]},
            {"name": "SAP", "estimated_hours": 0, "distances": []},
        ],
        "total_hours": 230,
    }

    outcome = await tools.execute(VALIDATE_ESTIMATE, args)

    assert outcome.is_error is False
    assert outcome.data["confidence"] == 0.5
    assert outcome.data["signals"]["low_confidence"] is True
    assert outcome.data["threshold"] == 0.9
    assert outcome.summary == "confidence=0.5 signals=low_confidence, no_precedent"
    assert repository.calls == 1


@pytest.mark.asyncio
async def test_validate_estimate_rejects_unknown_fields():
    tools = AgentTools(TotalsRepository(TOTALS), None, 50)

    outcome = await tools.execute(VALIDATE_ESTIMATE, {"components": [], "total_hours": 1, "threshold": 0.1})

    assert outcome.is_error is True  # the threshold is configuration, never chosen by the caller
