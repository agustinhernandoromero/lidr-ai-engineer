"""Shared state (the blackboard) of the multi-agent estimation and the run-time dependencies.

Extends the session 13 EstimationState. The accumulators (Annotated[..., operator.add])
grow as agents report; the rest is overwritten. The state keeps distilled data only (ids,
hours, distances), never raw model output: the checkpointer stores it after every node.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Optional, TypedDict

from app.graph.state import BudgetMatch, Component, EstimationState

SUPERVISOR = "supervisor"
REQUIREMENTS_EXTRACTOR = "requirements_extractor"
BUDGET_SEARCHER = "budget_searcher"
ESTIMATE_GENERATOR = "estimate_generator"
COHERENCE_VALIDATOR = "coherence_validator"
HUMAN_REVIEW_GATE = "human_review_gate"
FINALIZE = "finalize"

MultiAgentStatus = Literal["validated", "awaiting_human_review", "approved", "adjusted", "rejected", "failed"]


class SearchComponent(Component):
    alternative_query: str  # a broader wording of the same component, for the second search round


class SearchMatch(BudgetMatch):
    search_round: int
    query: str


class RoutingStep(TypedDict):
    step: int
    next_agent: str
    reason: str
    decided_by: Literal["rule", "model", "rule_fallback"]


class MultiAgentState(EstimationState, total=False):
    components: list[SearchComponent]
    budget_matches: Annotated[list[SearchMatch], operator.add]
    status: Optional[MultiAgentStatus]
    # Accumulators.
    alternatives_tried: Annotated[list[str], operator.add]  # components already searched with alternative_query
    routing_trail: Annotated[list[RoutingStep], operator.add]
    # Overwritten.
    search_round: int
    validation: Optional[dict[str, Any]]
    confidence: Optional[float]
    routing_steps: int
    review_payload: Optional[dict[str, Any]]
    human_decision: Optional[dict[str, Any]]
    proposed_estimate: Optional[dict[str, Any]]


@dataclass(frozen=True)
class MultiAgentContext:
    """Dependencies of one run, passed as LangGraph runtime context, never stored in the state."""

    llm: Any  # anthropic.AsyncAnthropic, or a test double with the same messages.create
    tools: Any  # app.agent.tools.AgentTools; each agent only reaches it through a ScopedTools
    model: str
    effort: str
    hourly_rate_eur: float
    estimation_id: str
