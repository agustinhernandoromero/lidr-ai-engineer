"""Session 14, level 3: least privilege, a guard before every tool call and an audit trail.

Each agent reaches the tools through a ScopedTools bound to its name. Before running
anything, guard_action checks, in plain code: the tool is granted to that agent, the action
belongs to the run in progress, and the arguments are within bounds. Every action is
audited with structlog (agent_action), and every denial once more (action_denied).

A denied action is an error, not a reason for review: ActionDeniedError. A tool that fails
for reasons outside the guard (embeddings API, database) raises ToolExecutionError: the run
stops and the endpoint answers 502.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any

import structlog

from app.agent.tools import CALCULATE_ESTIMATE, SEARCH_BUDGETS, VALIDATE_ESTIMATE, ToolOutcome
from app.multiagent.state import (
    BUDGET_SEARCHER,
    COHERENCE_VALIDATOR,
    ESTIMATE_GENERATOR,
    FINALIZE,
    HUMAN_REVIEW_GATE,
    REQUIREMENTS_EXTRACTOR,
    SUPERVISOR,
)

AUDIT_LOGGER = "app.multiagent.audit"
MAX_QUERY_CHARS = 500
MAX_REFERENCE_HOURS = 5000


class ToolRisk(str, Enum):
    PURE = "pure"  # no I/O
    READ = "read"  # reads the service's data
    WRITE = "write"  # changes data (none in this service)
    EXTERNAL = "external"  # acts outside the service (none in this service)


TOOL_RISK: dict[str, ToolRisk] = {
    SEARCH_BUDGETS: ToolRisk.READ,
    CALCULATE_ESTIMATE: ToolRisk.PURE,
    VALIDATE_ESTIMATE: ToolRisk.READ,
}

AGENT_TOOL_GRANTS: dict[str, frozenset[str]] = {
    SUPERVISOR: frozenset(),
    REQUIREMENTS_EXTRACTOR: frozenset(),
    BUDGET_SEARCHER: frozenset({SEARCH_BUDGETS}),
    ESTIMATE_GENERATOR: frozenset({CALCULATE_ESTIMATE}),
    COHERENCE_VALIDATOR: frozenset({VALIDATE_ESTIMATE}),
    HUMAN_REVIEW_GATE: frozenset(),
    FINALIZE: frozenset(),
}


class ConfigurationError(RuntimeError):
    """An agent is wired to a tool it is not granted."""


class ActionDeniedError(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class ToolExecutionError(RuntimeError):
    """A granted tool failed for reasons outside the guard (infrastructure)."""

    def __init__(self, agent: str, tool: str, detail: str):
        super().__init__(f"{agent}: {detail}")
        self.agent = agent
        self.tool = tool
        self.detail = detail


current_estimation_id: ContextVar[str | None] = ContextVar("current_estimation_id", default=None)


@contextmanager
def bind_run(estimation_id: str) -> Iterator[None]:
    """Mark estimation_id as the run in progress, for the guard and for every log line."""
    token = current_estimation_id.set(estimation_id)
    try:
        with structlog.contextvars.bound_contextvars(estimation_id=estimation_id):
            yield
    finally:
        current_estimation_id.reset(token)


@dataclass(frozen=True)
class ActionRequest:
    agent: str
    tool: str
    args: dict[str, Any]
    estimation_id: str


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    reason: str


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _argument_problem(tool: str, args: dict[str, Any]) -> str | None:
    if tool == SEARCH_BUDGETS:
        query = args.get("query")
        if not isinstance(query, str) or not 1 <= len(query) <= MAX_QUERY_CHARS:
            return f"search_budgets query must be 1-{MAX_QUERY_CHARS} characters"
    elif tool == CALCULATE_ESTIMATE:
        components = args.get("components")
        if not isinstance(components, list) or not components:
            return "calculate_estimate needs at least one component"
        for component in components:
            amounts = component.get("reference_amounts", []) if isinstance(component, dict) else [None]
            if not all(_is_number(hours) and 0 <= hours <= MAX_REFERENCE_HOURS for hours in amounts):
                return f"reference hours must be between 0 and {MAX_REFERENCE_HOURS}"
    elif tool == VALIDATE_ESTIMATE:
        total = args.get("total_hours")
        if not _is_number(total) or total < 0:
            return "total_hours must not be negative"
    return None


def guard_action(request: ActionRequest) -> GuardDecision:
    """Privilege, then run, then arguments. The first failed check is the reason."""
    if request.tool not in AGENT_TOOL_GRANTS.get(request.agent, frozenset()):
        return GuardDecision(False, f"{request.agent} is not granted {request.tool}")
    current = current_estimation_id.get()
    if current is None:
        return GuardDecision(False, "no estimation run is bound")
    if request.estimation_id != current:
        return GuardDecision(False, f"estimation_id {request.estimation_id} does not match the current run {current}")
    problem = _argument_problem(request.tool, request.args)
    if problem is not None:
        return GuardDecision(False, problem)
    return GuardDecision(True, "ok")


def verify_tool_grants(wiring: Mapping[str, Iterable[str]]) -> None:
    """Static check: the tools each agent is wired to are a subset of what it is granted."""
    for agent, tools in wiring.items():
        extra = set(tools) - AGENT_TOOL_GRANTS.get(agent, frozenset())
        if extra:
            raise ConfigurationError(f"{agent} has ungranted tools: {', '.join(sorted(extra))}")


def summarize_args(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """What the audit keeps of the arguments: sizes and short queries, never the transcript."""
    if tool == SEARCH_BUDGETS:
        summary = {"query": args.get("query")}
        if args.get("filters"):
            summary["filters"] = args["filters"]
        return summary
    components = args.get("components") if isinstance(args.get("components"), list) else []
    if tool == CALCULATE_ESTIMATE:
        references = sum(len(c.get("reference_amounts", [])) for c in components if isinstance(c, dict))
        return {"components": len(components), "references": references}
    if tool == VALIDATE_ESTIMATE:
        return {"components": len(components), "total_hours": args.get("total_hours")}
    return {"keys": sorted(args)}


def _audit():
    # Looked up on every event: with cache_logger_on_first_use=True a module-level logger
    # that has already logged ignores structlog.testing.capture_logs.
    return structlog.get_logger(AUDIT_LOGGER)


class ScopedTools:
    """The tools as one agent sees them: guarded, audited, limited to its grants."""

    def __init__(self, agent: str, tools, estimation_id: str):
        self._agent = agent
        self._tools = tools
        self._estimation_id = estimation_id

    async def execute(self, tool: str, args: dict[str, Any]) -> ToolOutcome:
        started = time.perf_counter()
        decision = guard_action(ActionRequest(self._agent, tool, args, self._estimation_id))
        risk = TOOL_RISK[tool].value if tool in TOOL_RISK else "unknown"
        fields = {
            "agent": self._agent,
            "tool": tool,
            "risk": risk,
            "args": summarize_args(tool, args),
            "estimation_id": self._estimation_id,
        }
        if not decision.allowed:
            _audit().warning("agent_action", allowed=False, reason=decision.reason, **fields)
            _audit().warning("action_denied", reason=decision.reason, **fields)
            raise ActionDeniedError(decision.reason)

        try:
            outcome = await self._tools.execute(tool, args)
        except Exception as exc:  # the tools are expected to return errors, not raise them
            detail = f"{type(exc).__name__}: {exc}"
            _audit().error(
                "agent_action", allowed=True, result=detail, is_error=True, duration_ms=_ms(started), **fields
            )
            raise ToolExecutionError(self._agent, tool, detail) from exc

        log = _audit().error if outcome.is_error else _audit().info
        log(
            "agent_action",
            allowed=True,
            result=outcome.summary,
            is_error=outcome.is_error,
            duration_ms=_ms(started),
            **fields,
        )
        if outcome.is_error:
            raise ToolExecutionError(self._agent, tool, outcome.summary)
        return outcome


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
