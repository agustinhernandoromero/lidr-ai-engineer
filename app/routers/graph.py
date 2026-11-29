"""POST /api/v1/estimate/graph: the estimation flow as a LangGraph graph with persisted state.

The caller sends the transcript and gets the structured estimate with its status, as
with the session 12 agent; the graph, its checkpoints and its model calls stay inside
the service. Each run gets an estimation_id that is also its checkpointer thread_id:
GET /api/v1/estimate/graph/{estimation_id} reads that run back from Postgres.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

import anthropic
import logfire
import psycopg
import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.agent.schemas import AgentRequest, AgentUsage
from app.agent.tools import AgentTools
from app.config import get_settings
from app.graph.checkpointer import CheckpointerUnavailable, graph_runtime
from app.graph.nodes import PROMPT_VERSION, LLMStepError, usage_totals
from app.graph.state import EstimationStatus, GraphContext
from app.routers.agent import get_agent_tools

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="", tags=["Graph"])


class GraphEstimateResult(BaseModel):
    estimation_id: str  # also the checkpointer thread_id of the run
    status: Optional[EstimationStatus]  # validated | needs_review; None while the run is unfinished
    estimate: Optional[dict[str, Any]]
    review_reasons: list[str] = []
    review_note: Optional[str] = None
    requirements: list[str] = []
    components: list[dict[str, Any]] = []
    errors: list[str] = []
    llm_calls: list[dict[str, Any]] = []  # node, model, tokens and cost of each model call
    usage: AgentUsage
    prompt_version: str = PROMPT_VERSION
    pending_nodes: list[str] = []  # empty once the run has finished


def result_from_state(estimation_id: str, values: dict[str, Any], pending: tuple[str, ...] = ()) -> GraphEstimateResult:
    return GraphEstimateResult(
        estimation_id=estimation_id,
        status=values.get("status"),
        estimate=values.get("estimate"),
        review_reasons=values.get("review_reasons", []),
        review_note=values.get("review_note"),
        requirements=values.get("requirements", []),
        components=values.get("components", []),
        errors=values.get("errors", []),
        llm_calls=values.get("llm_calls", []),
        usage=AgentUsage(**usage_totals(values)),
        pending_nodes=list(pending),
    )


async def get_graph():
    """The compiled graph over the Postgres checkpointer (overridden in tests)."""
    try:
        return await graph_runtime.get()
    except (CheckpointerUnavailable, psycopg.Error, TimeoutError) as exc:
        logger.exception("graph_checkpointer_unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The graph checkpointer is not available: {exc}",
        )


def get_graph_context(search_tools: AgentTools = Depends(get_agent_tools)) -> GraphContext:
    settings = get_settings()
    return GraphContext(
        llm=anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY),
        search_tools=search_tools,
        model=settings.AGENT_MODEL,
        effort=settings.AGENT_EFFORT,
        hourly_rate_eur=settings.HOURLY_RATE_EUR,
    )


def _config(estimation_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": estimation_id}}


@router.post(
    "/estimate/graph",
    response_model=GraphEstimateResult,
    summary="Estimate a meeting transcript with the LangGraph flow",
    description=(
        "Runs extract_requirements -> classify_components -> search_budgets -> generate_estimate -> "
        "validate_and_consolidate, persisting the state after every node in Postgres. Returns the "
        "estimate with status validated, or needs_review with the reasons."
    ),
)
async def estimate_with_graph(
    payload: AgentRequest,
    graph=Depends(get_graph),
    context: GraphContext = Depends(get_graph_context),
) -> GraphEstimateResult:
    estimation_id = uuid.uuid4().hex
    structlog.contextvars.bind_contextvars(estimation_id=estimation_id)
    try:
        # Parent span of the nodes and of the checkpoint writes between them; its attributes
        # give the cost per estimation (S13.6) by thread_id.
        with logfire.span("graph run {thread_id}", thread_id=estimation_id, model=context.model) as span:
            values = await graph.ainvoke({"transcript": payload.transcript}, _config(estimation_id), context=context)
            totals = usage_totals(values)
            span.set_attribute("status", values.get("status") or "")
            span.set_attribute("llm_cost_usd", totals["cost_usd"])
            span.set_attribute("llm_calls", totals["llm_calls"])
    except (anthropic.APIError, LLMStepError) as exc:
        logger.exception("graph_llm_failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                f"The language model call failed: {type(exc).__name__}. estimation_id={estimation_id}; "
                "the state up to the last finished node is saved."
            ),
        )
    logger.info("graph_finished", status=values.get("status"), **totals)
    return result_from_state(estimation_id, values)


@router.get(
    "/estimate/graph/{estimation_id}",
    response_model=GraphEstimateResult,
    summary="Read a graph run back from its checkpoints",
)
async def get_graph_estimate(estimation_id: str, graph=Depends(get_graph)) -> GraphEstimateResult:
    snapshot = await graph.aget_state(_config(estimation_id))
    if not snapshot.values:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No graph run with id {estimation_id}")
    return result_from_state(estimation_id, snapshot.values, snapshot.next)
