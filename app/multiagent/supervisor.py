"""The hybrid supervisor: plain rules route the run; the model only judges a second search.

Rules, in order (none calls the model):
    1. routing budget exhausted                -> finalize (status failed)
    2. a specialist failed                     -> finalize
    3. requirements not extracted              -> requirements_extractor
    4. budgets not searched                    -> budget_searcher
    5. estimate missing or older than search   -> estimate_generator
    6. validation missing or older than search -> coherence_validator
    7. validation raised no signal             -> human_review_gate (lets it through)
    8. signals, no second search possible      -> human_review_gate
Judgement: with signals and a possible second search, the model chooses between searching
again with the alternative wording and sending the estimate to a person. It sees a compact
digest of the state, never the transcript. If its call fails, the run falls back to rule 8.
"""

from __future__ import annotations

from typing import Any, Literal

import anthropic
import logfire
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from app.agent.tools import distance_band
from app.graph.nodes import MATCH_DISTANCE_MAX, LLMStepError, _structured_call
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
    RoutingStep,
)

MAX_ROUTING_STEPS = 12  # safety net: a run with these rules takes at most 9 routing steps
MAX_SEARCH_ROUNDS = 2
FALLBACK_REASON = "supervisor model call failed; deferring to human review"

SUPERVISOR_SYSTEM = """\
You supervise a team that estimates software projects from a consultancy's historical \
budgets. The current estimate has been validated and raised signals: low confidence, a \
total outside the historical range, or components without comparable past work. Distances \
are cosine distances to the closest historical component: close up to 0.30, related up to \
0.36, none above.

Choose the next step:
- budget_searcher: search again, only for the components without a comparable reference, \
with a broader wording of each one. Choose it only when a different wording can plausibly \
find comparable work in a software consultancy's past budgets, for example a near miss just \
above 0.36 or a component described in unusually narrow terms.
- human_review_gate: send the estimate to a person. Choose it when a component has no \
plausible equivalent in a corpus of consultancy budgets (a technology, device or integration \
without precedent), so another search would only find unrelated work.

Give a one-sentence reason that names the components behind the decision.\
"""


class SupervisorDecision(BaseModel):
    next_agent: Literal["budget_searcher", "human_review_gate"]
    reason: str


SUPERVISOR_SCHEMA = anthropic.transform_schema(SupervisorDecision.model_json_schema())

Route = Command[
    Literal[
        "requirements_extractor",
        "budget_searcher",
        "estimate_generator",
        "coherence_validator",
        "human_review_gate",
        "finalize",
    ]
]


def _best_distances(state: MultiAgentState) -> dict[str, float | None]:
    best: dict[str, float | None] = {c["name"]: None for c in state.get("components", [])}
    for found in state.get("budget_matches", []):
        distance = found["distance"]
        if found["component"] in best and distance is not None:
            current = best[found["component"]]
            best[found["component"]] = distance if current is None else min(current, distance)
    return best


def second_search_possible(state: MultiAgentState) -> bool:
    """Another round is left and some component without a comparable reference has an
    untried alternative wording."""
    if state.get("search_round", 0) >= MAX_SEARCH_ROUNDS:
        return False
    best = _best_distances(state)
    tried = set(state.get("alternatives_tried", []))
    return any(
        (best[c["name"]] is None or best[c["name"]] > MATCH_DISTANCE_MAX)
        and c["name"] not in tried
        and c.get("alternative_query", "").strip()
        for c in state.get("components", [])
    )


def _signals(state: MultiAgentState) -> dict[str, bool]:
    return (state.get("validation") or {}).get("signals", {})


def route_by_rules(state: MultiAgentState) -> tuple[str, str] | None:
    """(next_agent, reason), or None when the next step needs judgement."""
    search_round = state.get("search_round", 0)
    if state.get("routing_steps", 0) >= MAX_ROUTING_STEPS:
        return FINALIZE, f"routing budget exhausted after {MAX_ROUTING_STEPS} steps"
    if state.get("status") == "failed":
        return FINALIZE, "a specialist failed; closing the run"
    if state.get("requirements") is None:
        return REQUIREMENTS_EXTRACTOR, "requirements have not been extracted yet"
    if not search_round:
        return BUDGET_SEARCHER, "budgets have not been searched yet"
    estimate = state.get("estimate")
    if not estimate or estimate.get("based_on_round") != search_round:
        return ESTIMATE_GENERATOR, "the estimate is missing or older than the last search"
    validation = state.get("validation")
    if not validation or validation.get("based_on_round") != search_round:
        return COHERENCE_VALIDATOR, "the estimate has not been validated since the last search"
    if not any(_signals(state).values()):
        return HUMAN_REVIEW_GATE, "validation raised no signal"
    if not second_search_possible(state):
        return HUMAN_REVIEW_GATE, "validation raised signals and no further search is possible"
    return None


def build_state_digest(state: MultiAgentState) -> str:
    """What the supervisor model sees: counts, distances and signals. No transcript, no requirements."""
    tried = set(state.get("alternatives_tried", []))
    lines = [
        f"requirements: {len(state.get('requirements') or [])}",
        f"components: {len(state.get('components', []))}",
        f"search_round: {state.get('search_round', 0)}",
    ]
    for name, best in _best_distances(state).items():
        shown = "none" if best is None else f"{round(best, 3)}"
        alternative = "yes" if name in tried else "no"
        lines.append(f"- {name}: best_distance={shown} band={distance_band(best)} alternative_tried={alternative}")
    active = [name for name, raised in _signals(state).items() if raised]
    lines.append(f"confidence: {state.get('confidence')}")
    lines.append(f"signals: {', '.join(active) or 'none'}")
    lines.append("concerns:")
    lines.extend(f"- {concern}" for concern in (state.get("validation") or {}).get("concerns", []))
    return "\n".join(lines)


async def supervisor(state: MultiAgentState, runtime: Runtime[MultiAgentContext]) -> Route:
    step = state.get("routing_steps", 0) + 1
    with logfire.span("supervisor.route", routing_step=step) as span:
        update: dict[str, Any] = {}
        ruled = route_by_rules(state)
        if ruled is not None:
            (next_agent, reason), decided_by = ruled, "rule"
            if state.get("routing_steps", 0) >= MAX_ROUTING_STEPS:
                update.update(status="failed", errors=[f"{SUPERVISOR}: {reason}"])
        else:
            try:
                decision, call = await _structured_call(
                    runtime.context,
                    SUPERVISOR,
                    SUPERVISOR_SYSTEM,
                    build_state_digest(state),
                    SupervisorDecision,
                    SUPERVISOR_SCHEMA,
                )
                next_agent, reason, decided_by = decision.next_agent, decision.reason, "model"
                update["llm_calls"] = [call]
            except (LLMStepError, anthropic.APIError, ValidationError) as exc:
                # LLMStepError already reads "supervisor: ..."; the others only name their type.
                error = str(exc) if isinstance(exc, LLMStepError) else f"{SUPERVISOR}: {type(exc).__name__}"
                next_agent, reason, decided_by = HUMAN_REVIEW_GATE, FALLBACK_REASON, "rule_fallback"
                update["errors"] = [error]
        span.set_attribute("next_agent", next_agent)
        span.set_attribute("reason", reason)
        span.set_attribute("decided_by", decided_by)
        update["routing_steps"] = step
        update["routing_trail"] = [RoutingStep(step=step, next_agent=next_agent, reason=reason, decided_by=decided_by)]
        return Command(goto=next_agent, update=update)
