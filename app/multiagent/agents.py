"""The four specialist agents of the multi-agent estimation.

    requirements_extractor  LLM x2: transcript -> requirements -> components (no business tool)
    budget_searcher         search_budgets: round 1 primary queries, round 2 alternatives
    estimate_generator      calculate_estimate over the comparable references
    coherence_validator     validate_estimate -> validation and confidence

Every agent returns a Command back to the supervisor with only the fields it changes; it
never mutates the state it receives. Tools are reached through a ScopedTools bound to the
agent's name, so the guard and the audit see every call. A denied action ends the agent's
turn with status "failed"; an infrastructure failure (ToolExecutionError) or a model failure
(LLMStepError) propagates and stops the run.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

import anthropic
import logfire
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.tools import CALCULATE_ESTIMATE, CONTINGENCY_FACTOR, SEARCH_BUDGETS, VALIDATE_ESTIMATE
from app.graph.nodes import (
    CLASSIFY_COMPONENTS,
    CLASSIFY_SYSTEM,
    EXTRACT_REQUIREMENTS,
    EXTRACT_SYSTEM,
    MATCH_DISTANCE_MAX,
    REQUIREMENTS_SCHEMA,
    ComponentOutput,
    RequirementsOutput,
    _structured_call,
)
from app.multiagent.security import ActionDeniedError, ScopedTools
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
    SearchComponent,
    SearchMatch,
)

PROMPT_VERSION = "multiagent-v1"

# What each node is wired to call. verify_tool_grants checks it against AGENT_TOOL_GRANTS
# when the service starts and when the graph is built.
AGENT_TOOLS: dict[str, frozenset[str]] = {
    SUPERVISOR: frozenset(),
    REQUIREMENTS_EXTRACTOR: frozenset(),
    BUDGET_SEARCHER: frozenset({SEARCH_BUDGETS}),
    ESTIMATE_GENERATOR: frozenset({CALCULATE_ESTIMATE}),
    COHERENCE_VALIDATOR: frozenset({VALIDATE_ESTIMATE}),
    HUMAN_REVIEW_GATE: frozenset(),
    FINALIZE: frozenset(),
}

CLASSIFY_SYSTEM_V2 = (
    CLASSIFY_SYSTEM
    + """

For each component also give an alternative_query: a second, broader English wording of the \
same functionality, used when the first search finds no comparable past work. Describe what \
the component does in more general terms (for example 'connector that exchanges business \
documents with an external enterprise system' for an SAP invoice integration) and do not \
repeat the words of its search_query.\
"""
)


class ComponentOutputV2(ComponentOutput):
    alternative_query: str = Field(description="Broader English wording of the same functionality.")


class ComponentsOutputV2(BaseModel):
    components: list[ComponentOutputV2]


COMPONENTS_SCHEMA_V2 = anthropic.transform_schema(ComponentsOutputV2.model_json_schema())

ToSupervisor = Command[Literal["supervisor"]]


def _denied(agent: str, exc: ActionDeniedError) -> ToSupervisor:
    return Command(goto=SUPERVISOR, update={"status": "failed", "errors": [f"{agent}: action denied: {exc.reason}"]})


def _scoped(agent: str, context: MultiAgentContext) -> ScopedTools:
    return ScopedTools(agent, context.tools, context.estimation_id)


def _comparable(distance: float | None) -> bool:
    return distance is not None and distance <= MATCH_DISTANCE_MAX


def _unique_components(outputs: list[ComponentOutputV2]) -> list[SearchComponent]:
    """Component names key the budget matches: keep them unique."""
    components: list[SearchComponent] = []
    seen: set[str] = set()
    for output in outputs:
        name = output.name.strip()
        unique, n = name, 2
        while unique.lower() in seen:
            unique, n = f"{name} ({n})", n + 1
        seen.add(unique.lower())
        components.append(
            SearchComponent(
                name=unique,
                category=output.category,
                search_query=output.search_query.strip(),
                alternative_query=output.alternative_query.strip(),
            )
        )
    return components


async def requirements_extractor(state: MultiAgentState, runtime: Runtime[MultiAgentContext]) -> ToSupervisor:
    with logfire.span("agent: requirements_extractor"):
        context = runtime.context
        user = f"Meeting transcript:\n\n{state['transcript']}"
        output, extract_call = await _structured_call(
            context, EXTRACT_REQUIREMENTS, EXTRACT_SYSTEM, user, RequirementsOutput, REQUIREMENTS_SCHEMA
        )
        requirements = [line.strip() for line in output.requirements if line.strip()]
        calls = [extract_call]
        components: list[SearchComponent] = []
        if requirements:
            listing = "\n".join(f"- {line}" for line in requirements)
            classified, classify_call = await _structured_call(
                context,
                CLASSIFY_COMPONENTS,
                CLASSIFY_SYSTEM_V2,
                f"Requirements of the project:\n\n{listing}",
                ComponentsOutputV2,
                COMPONENTS_SCHEMA_V2,
            )
            components = _unique_components(classified.components)
            calls.append(classify_call)
        logfire.info(
            "requirements extracted", requirements=len(requirements), components=[c["name"] for c in components]
        )
        return Command(
            goto=SUPERVISOR, update={"requirements": requirements, "components": components, "llm_calls": calls}
        )


async def budget_searcher(state: MultiAgentState, runtime: Runtime[MultiAgentContext]) -> ToSupervisor:
    """Round 1 searches every component; round 2 retries, with the alternative wording, only
    the components still without a comparable reference."""
    with logfire.span("agent: budget_searcher"):
        search_round = state.get("search_round", 0) + 1
        components = state.get("components", [])
        if search_round == 1:
            targets = [(c, c["search_query"]) for c in components]
        else:
            covered = {m["component"] for m in state.get("budget_matches", []) if _comparable(m["distance"])}
            targets = [
                (c, c.get("alternative_query", "").strip())
                for c in components
                if c["name"] not in covered and c.get("alternative_query", "").strip()
            ]

        tools = _scoped(BUDGET_SEARCHER, runtime.context)
        matches: list[SearchMatch] = []
        try:
            for component, query in targets:
                outcome = await tools.execute(SEARCH_BUDGETS, {"query": query, "filters": None})
                for found in outcome.data.get("items", []):
                    if found.get("estimated_hours") is None:
                        continue
                    matches.append(
                        SearchMatch(
                            component=component["name"],
                            reference_budget_id=found["source_id"],
                            amount=float(found["estimated_hours"]),
                            distance=found.get("distance"),
                            search_round=search_round,
                            query=query,
                        )
                    )
        except ActionDeniedError as exc:
            return _denied(BUDGET_SEARCHER, exc)

        update: dict[str, Any] = {"budget_matches": matches, "search_round": search_round}
        if search_round > 1:
            update["alternatives_tried"] = [component["name"] for component, _ in targets]
        logfire.info("budget search done", search_round=search_round, searches=len(targets), matches=len(matches))
        return Command(goto=SUPERVISOR, update=update)


def _references(state: MultiAgentState) -> dict[str, list[SearchMatch]]:
    """Comparable matches per component, in component order, one per reference id."""
    grouped: dict[str, list[SearchMatch]] = {c["name"]: [] for c in state.get("components", [])}
    seen: set[tuple[str, str]] = set()
    for found in state.get("budget_matches", []):
        key = (found["component"], found["reference_budget_id"])
        if found["component"] in grouped and _comparable(found["distance"]) and key not in seen:
            seen.add(key)
            grouped[found["component"]].append(found)
    return grouped


async def estimate_generator(state: MultiAgentState, runtime: Runtime[MultiAgentContext]) -> ToSupervisor:
    with logfire.span("agent: estimate_generator"):
        context = runtime.context
        based_on_round = state.get("search_round", 0)
        grouped = _references(state)
        if not grouped:
            estimate: dict[str, Any] = {
                "components": [],
                "total_hours": 0.0,
                "hourly_rate_eur": context.hourly_rate_eur,
                "total_eur": 0,
                "contingency_factor": CONTINGENCY_FACTOR,
                "summary": "no components to estimate",
            }
        else:
            arguments = {
                "components": [
                    {"name": name, "reference_amounts": [m["amount"] for m in refs]} for name, refs in grouped.items()
                ]
            }
            try:
                outcome = await _scoped(ESTIMATE_GENERATOR, context).execute(CALCULATE_ESTIMATE, arguments)
            except ActionDeniedError as exc:
                return _denied(ESTIMATE_GENERATOR, exc)
            estimate = copy.deepcopy(outcome.data)
            for line in estimate["components"]:
                line["references"] = [m["reference_budget_id"] for m in grouped[line["name"]]]
        estimate["match_distance_max"] = MATCH_DISTANCE_MAX
        estimate["based_on_round"] = based_on_round
        logfire.info("estimate generated", summary=estimate["summary"], based_on_round=based_on_round)
        return Command(goto=SUPERVISOR, update={"estimate": estimate})


async def coherence_validator(state: MultiAgentState, runtime: Runtime[MultiAgentContext]) -> ToSupervisor:
    """validate_estimate gets every distance found per component, also the far ones: the tool
    decides what is comparable."""
    with logfire.span("agent: coherence_validator"):
        estimate = state.get("estimate") or {}
        hours = {line["name"]: line["estimated_hours"] for line in estimate.get("components", [])}
        evidence = [
            {
                "name": component["name"],
                "estimated_hours": hours.get(component["name"], 0.0),
                "distances": [
                    m["distance"]
                    for m in state.get("budget_matches", [])
                    if m["component"] == component["name"] and m["distance"] is not None
                ],
            }
            for component in state.get("components", [])
        ]
        arguments = {"components": evidence, "total_hours": estimate.get("total_hours", 0.0)}
        try:
            outcome = await _scoped(COHERENCE_VALIDATOR, runtime.context).execute(VALIDATE_ESTIMATE, arguments)
        except ActionDeniedError as exc:
            return _denied(COHERENCE_VALIDATOR, exc)
        validation = {**copy.deepcopy(outcome.data), "based_on_round": state.get("search_round", 0)}
        logfire.info("estimate validated", summary=outcome.summary)
        return Command(goto=SUPERVISOR, update={"validation": validation, "confidence": validation["confidence"]})
