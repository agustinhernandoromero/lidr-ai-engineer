"""Session 14, level 2: the human review gate, the reviewer's decision and finalize.

The gate pauses the run with interrupt() when validation raised any signal. LangGraph
re-runs the gate from the top when the run is resumed, so nothing before interrupt() does
more than read the state. finalize closes the run with the final status, keeps the proposal
next to the estimate the reviewer adjusted, and audits the reviewer's decision.
"""

from __future__ import annotations

import copy
from typing import Annotated, Any, Literal

import logfire
import structlog
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.agent.tools import distance_band
from app.multiagent.security import AUDIT_LOGGER, MAX_REFERENCE_HOURS
from app.multiagent.state import FINALIZE, MultiAgentContext, MultiAgentState


def requires_human_review(state: MultiAgentState) -> bool:
    return any(((state.get("validation") or {}).get("signals") or {}).values())


def _references(state: MultiAgentState, component: str) -> list[dict[str, Any]]:
    """Every match found for the component, one per reference id (the closest), nearest first."""
    best: dict[str, dict[str, Any]] = {}
    for found in state.get("budget_matches", []):
        if found["component"] != component:
            continue
        current = best.get(found["reference_budget_id"])
        distance = found["distance"]
        closer = distance is not None and (current is None or current["distance"] is None or distance < current["distance"])
        if current is None or closer:
            best[found["reference_budget_id"]] = {
                "reference_budget_id": found["reference_budget_id"],
                "distance": distance,
                "amount": found["amount"],
            }
    return sorted(best.values(), key=lambda ref: (ref["distance"] is None, ref["distance"] or 0.0))


def build_review_payload(state: MultiAgentState) -> dict[str, Any]:
    """What the reviewer sees: why it paused, the proposal and the evidence behind each component."""
    validation = state.get("validation") or {}
    estimate = state.get("estimate") or {}
    hours = {line["name"]: line["estimated_hours"] for line in estimate.get("components", [])}
    rows = {row["name"]: row for row in validation.get("components", [])}
    components = []
    for component in state.get("components", []):
        name = component["name"]
        references = _references(state, name)
        row = rows.get(name)
        if row:
            best = row["best_distance"]
        else:
            best = next((ref["distance"] for ref in references if ref["distance"] is not None), None)
        components.append(
            {
                "name": name,
                "estimated_hours": hours.get(name, 0.0),
                "band": row["band"] if row else distance_band(best),
                "best_distance": best,
                "references": references,
            }
        )
    return copy.deepcopy(
        {
            "reasons": list(validation.get("concerns", [])),
            "signals": dict(validation.get("signals", {})),
            "confidence": validation.get("confidence"),
            "threshold": validation.get("threshold"),
            "estimate": estimate,
            "components": components,
            "historical_band": validation.get("historical_band"),
            "routing_trail": [dict(step) for step in state.get("routing_trail", [])],
        }
    )


def human_review_gate(state: MultiAgentState) -> Command[Literal["finalize"]]:
    with logfire.span("review: human_review_gate") as span:
        if not requires_human_review(state):
            span.set_attribute("paused", False)
            return Command(goto=FINALIZE)
        span.set_attribute("paused", True)
        # Re-executed from here on resume: interrupt() then returns the reviewer's decision.
        decision = interrupt(build_review_payload(state))
        return Command(goto=FINALIZE, update={"human_decision": decision})


Reviewer = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class HumanDecision(BaseModel):
    """The reviewer's answer to a paused estimate."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "adjust", "reject"]
    reviewer: Reviewer
    comment: str | None = Field(default=None, max_length=2000)
    # Same cap as the guard on reference hours; without it 1e308 h overflow in finalize.
    component_hours: dict[str, Annotated[float, Field(ge=0, le=MAX_REFERENCE_HOURS, allow_inf_nan=False)]] | None = None

    @model_validator(mode="after")
    def _hours_only_with_adjust(self) -> HumanDecision:
        if self.action == "adjust" and not self.component_hours:
            raise ValueError("adjust needs component_hours with at least one component")
        if self.action != "adjust" and self.component_hours is not None:
            raise ValueError(f"component_hours is only allowed with adjust, not with {self.action}")
        return self


def decision_errors(decision: HumanDecision, estimate: dict[str, Any]) -> list[str]:
    """Problems a valid decision can still have against this estimate. Names match exactly."""
    valid = [line["name"] for line in estimate.get("components", [])]
    unknown = [name for name in (decision.component_hours or {}) if name not in valid]
    if not unknown:
        return []
    return [f"unknown component(s): {', '.join(unknown)}; valid names: {', '.join(valid)}"]


def apply_human_decision(estimate: dict[str, Any], decision: dict[str, Any], hourly_rate_eur: float) -> dict[str, Any]:
    """A copy of the estimate with the reviewer's hours; euros and totals recomputed in code."""
    adjusted = copy.deepcopy(estimate)
    hours = decision.get("component_hours") or {}
    for line in adjusted["components"]:
        if line["name"] in hours:
            line["estimated_hours"] = float(hours[line["name"]])
            line["estimated_eur"] = round(line["estimated_hours"] * hourly_rate_eur)
            line["adjusted_by_reviewer"] = True
    total_hours = round(sum(line["estimated_hours"] for line in adjusted["components"]), 1)
    adjusted["total_hours"] = total_hours
    adjusted["total_eur"] = round(total_hours * hourly_rate_eur)

    count = len(adjusted["components"])
    summary = f"total={total_hours}h ({round(total_hours * hourly_rate_eur):,} EUR) across {count} component"
    summary += "s" if count != 1 else ""
    unbudgeted = [line["name"] for line in adjusted["components"] if line.get("unbudgeted")]
    if unbudgeted:
        summary += f"; unbudgeted: {', '.join(unbudgeted)}"
    changed = [line["name"] for line in adjusted["components"] if line.get("adjusted_by_reviewer")]
    adjusted["summary"] = f"{summary}; adjusted by reviewer: {', '.join(changed)}"
    return adjusted


def finalize(state: MultiAgentState, runtime: Runtime[MultiAgentContext]) -> dict[str, Any]:
    with logfire.span("review: finalize") as span:
        decision = state.get("human_decision")
        if not decision:
            status = "failed" if state.get("status") == "failed" else "validated"
            span.set_attribute("status", status)
            return {"status": status}

        update: dict[str, Any] = {"review_payload": build_review_payload(state)}
        action = decision["action"]
        estimate = state.get("estimate") or {}
        if action == "adjust":
            # The rate the estimate was costed with, so a changed setting does not mix two rates.
            rate = estimate.get("hourly_rate_eur") or runtime.context.hourly_rate_eur
            adjusted = apply_human_decision(estimate, decision, rate)
            update.update(status="adjusted", proposed_estimate=copy.deepcopy(estimate), estimate=adjusted)
            final_total = adjusted["total_hours"]
        else:
            update["status"] = "approved" if action == "approve" else "rejected"
            final_total = estimate.get("total_hours") if action == "approve" else None
        span.set_attribute("status", update["status"])
        # Level 3: the reviewer's decision goes to the same audit log as the agents' actions.
        structlog.get_logger(AUDIT_LOGGER).info(
            "human_decision",
            estimation_id=runtime.context.estimation_id,
            reviewer=decision["reviewer"],
            action=action,
            status=update["status"],
            component_hours=decision.get("component_hours"),
            comment=decision.get("comment"),
            proposed_total_hours=estimate.get("total_hours"),
            final_total_hours=final_total,
        )
        return update
