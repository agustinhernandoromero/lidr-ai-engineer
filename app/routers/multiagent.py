"""Session 14: multi-agent estimation with human review, same contract as /estimate/graph.

    POST /api/v1/estimate/multiagent                    run; may pause for human review
    POST /api/v1/estimate/multiagent/{id}/resume        the reviewer's decision resumes it
    GET  /api/v1/estimate/multiagent/{id}               read a run back from its checkpoints

The estimation_id is the checkpointer thread_id. The three endpoints build their answer from
the checkpoint (aget_state), so a POST, its resume and a later GET agree. A paused run answers
status "awaiting_human_review" with estimate=null and the proposal in review_payload.

HTTP errors mean infrastructure (502 model or tool, 503 checkpointer); a 200 is a result of
the system, "failed" included. The 409 checks are not atomic: two identical concurrent
requests must be serialised by the business backend that calls this service.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any, Optional

import anthropic
import logfire
import psycopg
import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from langgraph.types import Command
from pydantic import Field

from app.agent.schemas import AgentRequest, AgentUsage
from app.agent.tools import AgentTools
from app.config import get_settings
from app.graph.checkpointer import CheckpointerUnavailable, graph_runtime
from app.graph.nodes import LLMStepError, usage_totals
from app.multiagent.agents import PROMPT_VERSION
from app.multiagent.review import HumanDecision, decision_errors
from app.multiagent.security import ToolExecutionError, bind_run
from app.multiagent.state import MultiAgentContext, MultiAgentStatus
from app.routers.agent import get_agent_tools
from app.routers.graph import GraphEstimateResult

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="", tags=["Multi-agent"])

ESTIMATION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class MultiAgentRequest(AgentRequest):
    estimation_id: Optional[str] = Field(
        default=None,
        pattern=ESTIMATION_ID_PATTERN,
        description="Optional id of the run (its checkpointer thread_id); a new one is generated if omitted.",
    )


class MultiAgentEstimateResult(GraphEstimateResult):
    # validated | awaiting_human_review | approved | adjusted | rejected | failed; None while unfinished
    status: Optional[MultiAgentStatus]
    confidence: Optional[float] = None
    validation: Optional[dict[str, Any]] = None
    review_payload: Optional[dict[str, Any]] = None  # what the reviewer sees (or saw)
    routing_trail: list[dict[str, Any]] = []
    human_decision: Optional[dict[str, Any]] = None
    proposed_estimate: Optional[dict[str, Any]] = None  # the estimate before the reviewer's adjustment
    prompt_version: str = PROMPT_VERSION


def result_from_values(
    estimation_id: str, values: dict[str, Any], pending: tuple[str, ...] = (), interrupts: tuple[Any, ...] = ()
) -> MultiAgentEstimateResult:
    values = {key: value for key, value in values.items() if key != "__interrupt__"}
    awaiting = bool(interrupts)
    return MultiAgentEstimateResult(
        estimation_id=estimation_id,
        status="awaiting_human_review" if awaiting else values.get("status"),
        estimate=None if awaiting else values.get("estimate"),
        requirements=values.get("requirements") or [],
        components=values.get("components", []),
        errors=values.get("errors", []),
        llm_calls=values.get("llm_calls", []),
        usage=AgentUsage(**usage_totals(values)),
        pending_nodes=list(pending),
        confidence=values.get("confidence"),
        validation=values.get("validation"),
        review_payload=interrupts[0].value if awaiting else values.get("review_payload"),
        routing_trail=values.get("routing_trail", []),
        human_decision=values.get("human_decision"),
        proposed_estimate=values.get("proposed_estimate"),
    )


async def get_multiagent_graph():
    """The compiled multi-agent graph over the Postgres checkpointer (overridden in tests)."""
    try:
        return await graph_runtime.get_multiagent()
    except (CheckpointerUnavailable, psycopg.Error, TimeoutError) as exc:
        logger.exception("graph_checkpointer_unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The graph checkpointer is not available: {exc}",
        )


def get_context_factory(tools: AgentTools = Depends(get_agent_tools)) -> Callable[[str], MultiAgentContext]:
    """Run-time dependencies of one run, bound to its estimation_id."""
    settings = get_settings()
    llm = anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)

    def factory(estimation_id: str) -> MultiAgentContext:
        return MultiAgentContext(
            llm=llm,
            tools=tools,
            model=settings.AGENT_MODEL,
            effort=settings.AGENT_EFFORT,
            hourly_rate_eur=settings.HOURLY_RATE_EUR,
            estimation_id=estimation_id,
        )

    return factory


def _config(estimation_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": estimation_id}}


def _failure(exc: Exception, estimation_id: str) -> HTTPException:
    if isinstance(exc, ToolExecutionError):
        cause = f"The {exc.tool} tool of {exc.agent} failed"
    else:
        cause = f"The language model call failed: {type(exc).__name__}"
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"{cause}. estimation_id={estimation_id}; the state up to the last finished node is saved.",
    )


async def _snapshot(graph, estimation_id: str):
    """The run's checkpoint; 404 if there is none or it is not a multi-agent run."""
    snapshot = await graph.aget_state(_config(estimation_id))
    if not snapshot.values or "routing_steps" not in snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"No multi-agent run with id {estimation_id}"
        )
    return snapshot


async def _answer(graph, estimation_id: str, span) -> MultiAgentEstimateResult:
    snapshot = await graph.aget_state(_config(estimation_id))
    result = result_from_values(estimation_id, snapshot.values, snapshot.next, snapshot.interrupts)
    span.set_attribute("status", result.status or "")
    span.set_attribute("llm_cost_usd", result.usage.cost_usd)
    span.set_attribute("llm_calls", result.usage.llm_calls)
    return result


@router.post(
    "/estimate/multiagent",
    response_model=MultiAgentEstimateResult,
    summary="Estimate a meeting transcript with a supervised team of agents",
    description=(
        "A supervisor routes the transcript through requirements_extractor, budget_searcher, "
        "estimate_generator and coherence_validator, each limited to its own tool. A validated "
        "estimate is returned; one with low confidence, a total out of the historical range or "
        "components without precedent pauses with status awaiting_human_review."
    ),
)
async def estimate_with_agents(
    payload: MultiAgentRequest,
    graph=Depends(get_multiagent_graph),
    factory: Callable[[str], MultiAgentContext] = Depends(get_context_factory),
) -> MultiAgentEstimateResult:
    estimation_id = payload.estimation_id or uuid.uuid4().hex
    config = _config(estimation_id)
    # The saver, not this graph: an id already used by a session 13 run also counts.
    if payload.estimation_id and await graph.checkpointer.aget_tuple(config) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"estimation_id {estimation_id} already has a run"
        )
    context = factory(estimation_id)
    try:
        with bind_run(estimation_id), logfire.span(
            "graph run {thread_id}", thread_id=estimation_id, model=context.model
        ) as span:
            await graph.ainvoke({"transcript": payload.transcript}, config, context=context)
            result = await _answer(graph, estimation_id, span)
    except (anthropic.APIError, LLMStepError, ToolExecutionError) as exc:
        logger.exception("multiagent_run_failed", estimation_id=estimation_id)
        raise _failure(exc, estimation_id)
    logger.info("multiagent_finished", estimation_id=estimation_id, status=result.status)
    return result


@router.post(
    "/estimate/multiagent/{estimation_id}/resume",
    response_model=MultiAgentEstimateResult,
    summary="Resume a paused estimation with the reviewer's decision",
)
async def resume_estimation(
    estimation_id: str,
    decision: HumanDecision,
    graph=Depends(get_multiagent_graph),
    factory: Callable[[str], MultiAgentContext] = Depends(get_context_factory),
) -> MultiAgentEstimateResult:
    snapshot = await _snapshot(graph, estimation_id)
    if not snapshot.interrupts:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"estimation {estimation_id} is not awaiting human review"
        )
    problems = decision_errors(decision, snapshot.values.get("estimate") or {})
    if problems:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=problems)
    try:
        with bind_run(estimation_id), logfire.span(
            "graph resume {thread_id}", thread_id=estimation_id, action=decision.action
        ) as span:
            await graph.ainvoke(
                Command(resume=decision.model_dump()), _config(estimation_id), context=factory(estimation_id)
            )
            result = await _answer(graph, estimation_id, span)
    except (anthropic.APIError, LLMStepError, ToolExecutionError) as exc:
        logger.exception("multiagent_resume_failed", estimation_id=estimation_id)
        raise _failure(exc, estimation_id)
    logger.info("multiagent_resumed", estimation_id=estimation_id, action=decision.action, status=result.status)
    return result


@router.get(
    "/estimate/multiagent/{estimation_id}",
    response_model=MultiAgentEstimateResult,
    summary="Read a multi-agent run back from its checkpoints",
)
async def get_multiagent_estimate(estimation_id: str, graph=Depends(get_multiagent_graph)) -> MultiAgentEstimateResult:
    snapshot = await _snapshot(graph, estimation_id)
    return result_from_values(estimation_id, snapshot.values, snapshot.next, snapshot.interrupts)
