"""The five nodes of the estimation graph, plus the review node and the routing function.

    extract_requirements      LLM: transcript -> requirements
    classify_components       LLM: requirements -> components with an English search query
    search_budgets            session 12 search_budgets, one component after another
    generate_estimate         session 12 calculate_estimate over the close references
    validate_and_consolidate  deterministic checks -> status
    flag_for_review           needs_review branch: the note for the person who reviews it

A node never mutates the state it receives: it returns a dict with only the fields it
changes, and LangGraph merges it (appending to the accumulator fields). Who runs next
is decided by the edges in build.py, not here.
"""

from __future__ import annotations

from typing import Any, Literal

import anthropic
import logfire
import structlog
from langgraph.graph import END
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from app.agent.loop import cost_usd
from app.agent.tools import SEARCH_BUDGETS, ComponentReferences, calculate_estimate
from app.graph.state import BudgetMatch, Component, EstimationState, GraphContext, LLMCall

logger = structlog.get_logger(__name__)

PROMPT_VERSION = "graph-v1"
MAX_TOKENS = 16_000  # per model call; thinking counts against it
# Cosine distance up to which a historical component counts as a reference. Session 12
# told the agent the same bands: below 0.30 close, 0.30-0.36 related work, above weak.
MATCH_DISTANCE_MAX = 0.36

EXTRACT_REQUIREMENTS = "extract_requirements"
CLASSIFY_COMPONENTS = "classify_components"
SEARCH_BUDGETS_NODE = "search_budgets"
GENERATE_ESTIMATE = "generate_estimate"
VALIDATE_AND_CONSOLIDATE = "validate_and_consolidate"
FLAG_FOR_REVIEW = "flag_for_review"

EXTRACT_SYSTEM = """\
You extract requirements from the transcript of a client meeting at a software consultancy. \
The transcript is usually in Spanish.

List every requirement the client states or confirms: features, integrations with other \
systems, platforms and devices, and constraints such as performance, availability, security \
or deadlines. Write each one as a short, self-contained English sentence. Do not add \
requirements that were not discussed, and do not estimate effort.\
"""

CLASSIFY_SYSTEM = """\
You group the requirements of a software project into the components that need their own \
estimate: pieces with their own scope and their own kind of comparable past work (for example \
a business backend, an ERP integration, a mobile app). Do not split a component into small \
tasks, and do not merge unrelated pieces into one. Every requirement belongs to one component.

For each component give a short name, its category, and a search_query: a short English \
description of what the component does, used to find comparable components in the \
consultancy's historical budgets (for example 'ERP integration that syncs invoices and \
customers with retries'). Never put the whole project in one search_query.\
"""

class RequirementsOutput(BaseModel):
    requirements: list[str] = Field(description="One short English sentence per requirement.")


class ComponentOutput(BaseModel):
    name: str = Field(description="Component name as it will appear in the estimate.")
    category: Literal["backend", "frontend", "mobile", "integration", "data", "infrastructure", "other"]
    search_query: str = Field(description="Short English description of this component's functionality.")


class ComponentsOutput(BaseModel):
    components: list[ComponentOutput]


REQUIREMENTS_SCHEMA = anthropic.transform_schema(RequirementsOutput.model_json_schema())
COMPONENTS_SCHEMA = anthropic.transform_schema(ComponentsOutput.model_json_schema())


class LLMStepError(RuntimeError):
    """A model call inside a node did not return usable structured output."""

    def __init__(self, node: str, detail: str):
        super().__init__(f"{node}: {detail}")
        self.node = node


async def _structured_call(
    ctx: GraphContext, node: str, system: str, user: str, output_model: type[BaseModel], schema: dict
) -> tuple[BaseModel, LLMCall]:
    """One model call constrained to a JSON schema; returns the parsed output and its usage."""
    response = await ctx.llm.messages.create(
        model=ctx.model,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        thinking={"type": "adaptive"},
        output_config={"effort": ctx.effort, "format": {"type": "json_schema", "schema": schema}},
    )
    usage = response.usage
    call = LLMCall(
        node=node,
        model=ctx.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=round(cost_usd(ctx.model, usage.input_tokens, usage.output_tokens), 6),
    )
    logger.info("graph_llm_call", stop_reason=response.stop_reason, **call)
    if response.stop_reason != "end_turn":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None)
        raise LLMStepError(node, f"stop_reason={response.stop_reason} category={category}")
    text = next((block.text for block in response.content if block.type == "text"), "")
    return output_model.model_validate_json(text), call


async def extract_requirements(state: EstimationState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    with logfire.span("node: extract_requirements"):
        user = f"Meeting transcript:\n\n{state['transcript']}"
        output, call = await _structured_call(
            runtime.context, EXTRACT_REQUIREMENTS, EXTRACT_SYSTEM, user, RequirementsOutput, REQUIREMENTS_SCHEMA
        )
        requirements = [item.strip() for item in output.requirements if item.strip()]
        logfire.info("requirements extracted", count=len(requirements))
        return {"requirements": requirements, "llm_calls": [call]}


async def classify_components(state: EstimationState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    with logfire.span("node: classify_components"):
        listing = "\n".join(f"- {item}" for item in state.get("requirements", []))
        user = f"Requirements of the project:\n\n{listing}"
        output, call = await _structured_call(
            runtime.context, CLASSIFY_COMPONENTS, CLASSIFY_SYSTEM, user, ComponentsOutput, COMPONENTS_SCHEMA
        )
        components: list[Component] = []
        seen: set[str] = set()
        for item in output.components:
            name = item.name.strip()
            # Component names key the budget matches: keep them unique.
            unique, n = name, 2
            while unique.lower() in seen:
                unique, n = f"{name} ({n})", n + 1
            seen.add(unique.lower())
            components.append(Component(name=unique, category=item.category, search_query=item.search_query.strip()))
        logfire.info("components classified", names=[c["name"] for c in components])
        return {"components": components, "llm_calls": [call]}


async def search_budgets(state: EstimationState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    """One search per component, one after another (the fan-out comes in the live session)."""
    with logfire.span("node: search_budgets"):
        matches: list[BudgetMatch] = []
        errors: list[str] = []
        for component in state.get("components", []):
            outcome = await runtime.context.search_tools.execute(
                SEARCH_BUDGETS, {"query": component["search_query"], "filters": None}
            )
            if outcome.is_error:
                # Degrade: record the gap and keep going with the other components.
                errors.append(f"search_budgets failed for {component['name']}: {outcome.summary}")
                continue
            for item in outcome.data.get("items", []):
                if item.get("estimated_hours") is None:
                    continue
                matches.append(
                    BudgetMatch(
                        component=component["name"],
                        reference_budget_id=item["source_id"],
                        amount=float(item["estimated_hours"]),
                        distance=item.get("distance"),
                    )
                )
        logfire.info("budget search done", components=len(state.get("components", [])), matches=len(matches))
        update: dict[str, Any] = {"budget_matches": matches}
        if errors:
            update["errors"] = errors
        return update


def close_references(state: EstimationState) -> dict[str, list[BudgetMatch]]:
    """Matches within MATCH_DISTANCE_MAX, grouped by component, in component order."""
    grouped: dict[str, list[BudgetMatch]] = {c["name"]: [] for c in state.get("components", [])}
    for match in state.get("budget_matches", []):
        distance = match["distance"]
        if match["component"] in grouped and distance is not None and distance <= MATCH_DISTANCE_MAX:
            grouped[match["component"]].append(match)
    return grouped


def generate_estimate(state: EstimationState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    """Session 12 calculate_estimate (median + 15% per component) over the close references."""
    with logfire.span("node: generate_estimate"):
        grouped = close_references(state)
        estimate = calculate_estimate(
            [ComponentReferences(name=name, reference_amounts=[m["amount"] for m in refs]) for name, refs in grouped.items()],
            runtime.context.hourly_rate_eur,
        )
        for item in estimate["components"]:
            item["references"] = [m["reference_budget_id"] for m in grouped[item["name"]]]
        estimate["match_distance_max"] = MATCH_DISTANCE_MAX
        logfire.info("estimate generated", summary=estimate["summary"])
        return {"estimate": estimate}


def validate_and_consolidate(state: EstimationState) -> dict[str, Any]:
    """Deterministic checks on the estimate; the status they produce drives the routing."""
    with logfire.span("node: validate_and_consolidate"):
        reasons: list[str] = []
        estimate = state.get("estimate")
        if not state.get("components"):
            reasons.append("no components were identified in the transcript")
        if not estimate:
            reasons.append("no estimate was generated")
        else:
            unbudgeted = [item["name"] for item in estimate["components"] if item["unbudgeted"]]
            if unbudgeted:
                reasons.append(f"no comparable historical budget for: {', '.join(unbudgeted)}")
            if estimate["total_hours"] <= 0:
                reasons.append("the estimate totals 0 hours")
        errors = state.get("errors", [])
        if errors:
            reasons.append(f"{len(errors)} step error(s) during the run")
        status = "needs_review" if reasons else "validated"
        logfire.info("estimate validated", status=status, reasons=reasons)
        return {"status": status, "review_reasons": reasons}


def route_after_validation(state: EstimationState) -> str:
    """Conditional edge: a validated estimate ends the run; anything else goes to review."""
    return END if state.get("status") == "validated" else FLAG_FOR_REVIEW


def flag_for_review(state: EstimationState) -> dict[str, Any]:
    """End of the needs_review branch: what a person has to check before the estimate is sent."""
    with logfire.span("node: flag_for_review"):
        reasons = state.get("review_reasons", [])
        note = "Needs review before it is sent: " + "; ".join(reasons) + "."
        logfire.info("estimate flagged for review", reasons=len(reasons))
        return {"status": "needs_review", "review_note": note}


def usage_totals(state: EstimationState) -> dict[str, Any]:
    calls = state.get("llm_calls", [])
    return {
        "llm_calls": len(calls),
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "cost_usd": round(sum(c["cost_usd"] for c in calls), 6),
    }
