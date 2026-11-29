"""Shared state of the estimation graph and the run-time dependencies its nodes receive.

Every node reads EstimationState and returns only the fields it changes. A field is
overwritten by default; the Annotated[..., operator.add] fields are accumulators, so
each update is appended to what is already there. The state holds distilled data only
(ids, hours, distances): it is serialised by the checkpointer after every node.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Optional, TypedDict

EstimationStatus = Literal["validated", "needs_review"]


class Component(TypedDict):
    name: str
    category: str
    search_query: str  # short English description: the budget corpus is in English


class BudgetMatch(TypedDict):
    component: str
    reference_budget_id: str  # source_id "budget_id::component_id"
    amount: float  # estimated_hours of the historical reference
    distance: Optional[float]


class LLMCall(TypedDict):
    node: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class EstimationState(TypedDict, total=False):
    transcript: str
    requirements: list[str]
    components: list[Component]
    # Accumulators: grow as the flow runs.
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    errors: Annotated[list[str], operator.add]
    llm_calls: Annotated[list[LLMCall], operator.add]
    # Overwritten: only the last value matters.
    estimate: Optional[dict[str, Any]]
    status: Optional[EstimationStatus]
    review_reasons: list[str]
    review_note: Optional[str]


@dataclass(frozen=True)
class GraphContext:
    """Dependencies of one run, passed as LangGraph runtime context, never stored in the state."""

    llm: Any  # anthropic.AsyncAnthropic, or a test double with the same messages.create
    search_tools: Any  # app.agent.tools.AgentTools: reuses the session 12 search_budgets
    model: str
    effort: str
    hourly_rate_eur: float
