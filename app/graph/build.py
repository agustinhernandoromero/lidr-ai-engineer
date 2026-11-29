"""Wiring of the estimation graph: the nodes do the work, the edges decide what runs next.

    START -> extract_requirements -> classify_components -> search_budgets
          -> generate_estimate -> validate_and_consolidate -> END              (validated)
                                                           -> flag_for_review -> END  (needs_review)
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    CLASSIFY_COMPONENTS,
    EXTRACT_REQUIREMENTS,
    FLAG_FOR_REVIEW,
    GENERATE_ESTIMATE,
    SEARCH_BUDGETS_NODE,
    VALIDATE_AND_CONSOLIDATE,
    classify_components,
    extract_requirements,
    flag_for_review,
    generate_estimate,
    route_after_validation,
    search_budgets,
    validate_and_consolidate,
)
from app.graph.state import EstimationState, GraphContext


def build_graph(checkpointer: Any = None):
    """Compile the graph; with a checkpointer, every node's output is persisted under the run's thread_id."""
    builder = StateGraph(EstimationState, context_schema=GraphContext)
    builder.add_node(EXTRACT_REQUIREMENTS, extract_requirements)
    builder.add_node(CLASSIFY_COMPONENTS, classify_components)
    builder.add_node(SEARCH_BUDGETS_NODE, search_budgets)  # sequential for now
    builder.add_node(GENERATE_ESTIMATE, generate_estimate)
    builder.add_node(VALIDATE_AND_CONSOLIDATE, validate_and_consolidate)
    builder.add_node(FLAG_FOR_REVIEW, flag_for_review)

    builder.add_edge(START, EXTRACT_REQUIREMENTS)
    builder.add_edge(EXTRACT_REQUIREMENTS, CLASSIFY_COMPONENTS)
    builder.add_edge(CLASSIFY_COMPONENTS, SEARCH_BUDGETS_NODE)
    builder.add_edge(SEARCH_BUDGETS_NODE, GENERATE_ESTIMATE)
    builder.add_edge(GENERATE_ESTIMATE, VALIDATE_AND_CONSOLIDATE)
    # Level 3: the only real decision point of the flow.
    builder.add_conditional_edges(VALIDATE_AND_CONSOLIDATE, route_after_validation, [FLAG_FOR_REVIEW, END])
    builder.add_edge(FLAG_FOR_REVIEW, END)
    return builder.compile(checkpointer=checkpointer)
