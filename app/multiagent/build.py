"""Wiring of the multi-agent graph: a supervisor and its team, no fixed path between them.

    START -> supervisor <-> requirements_extractor | budget_searcher | estimate_generator
                        <-> coherence_validator
             supervisor  -> human_review_gate (interrupt() when there are signals) -> finalize -> END
             supervisor  -> finalize (a specialist failed or the routing budget ran out) -> END

Only START -> supervisor and finalize -> END are edges. Every other hop is a Command returned
by a node; LangGraph reads the possible targets from each node's return type.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.multiagent.agents import (
    AGENT_TOOLS,
    budget_searcher,
    coherence_validator,
    estimate_generator,
    requirements_extractor,
)
from app.multiagent.review import finalize, human_review_gate
from app.multiagent.security import verify_tool_grants
from app.multiagent.state import (
    BUDGET_SEARCHER,
    COHERENCE_VALIDATOR,
    ESTIMATE_GENERATOR,
    FINALIZE,
    HUMAN_REVIEW_GATE,
    REQUIREMENTS_EXTRACTOR,
    SUPERVISOR,
    MultiAgentContext,
    MultiAgentState,
)
from app.multiagent.supervisor import supervisor


def build_multiagent_graph(checkpointer: Any = None):
    """Check every agent's wiring against its grants, then compile the graph."""
    verify_tool_grants(AGENT_TOOLS)
    builder = StateGraph(MultiAgentState, context_schema=MultiAgentContext)
    builder.add_node(SUPERVISOR, supervisor)
    builder.add_node(REQUIREMENTS_EXTRACTOR, requirements_extractor)
    builder.add_node(BUDGET_SEARCHER, budget_searcher)
    builder.add_node(ESTIMATE_GENERATOR, estimate_generator)
    builder.add_node(COHERENCE_VALIDATOR, coherence_validator)
    builder.add_node(HUMAN_REVIEW_GATE, human_review_gate)
    builder.add_node(FINALIZE, finalize)

    builder.add_edge(START, SUPERVISOR)
    builder.add_edge(FINALIZE, END)
    return builder.compile(checkpointer=checkpointer)
