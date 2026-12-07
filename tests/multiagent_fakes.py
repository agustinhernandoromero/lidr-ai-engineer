"""Session 14 test doubles: scripted model, canned searches, real calculate/validate tools."""

import copy
import json

from app.agent.tools import AgentTools, ToolOutcome
from app.multiagent.state import MultiAgentContext
from tests.test_graph import MODEL, RATE, FakeLLM, llm_response

__all__ = ["MODEL", "PROJECT_TOTALS", "RATE", "FakeAgentTools", "FakeLLM", "ctx", "item", "llm_response"]

PROJECT_TOTALS = [140.0, 480.0, 720.0]


def item(source_id, hours, distance):
    return {"source_id": source_id, "estimated_hours": hours, "distance": distance}


class _TotalsRepository:
    def __init__(self, totals):
        self.totals = list(totals)

    async def historical_project_totals(self):
        return list(self.totals)


class FakeAgentTools(AgentTools):
    """search_budgets answers from a dict keyed by query (an Exception value fails the search);
    calculate_estimate and validate_estimate are the real ones. Every call is recorded."""

    def __init__(self, searches=None, *, project_totals=PROJECT_TOTALS, confidence_threshold=0.6, band_tolerance=0.5):
        super().__init__(
            _TotalsRepository(project_totals),
            None,
            RATE,
            confidence_threshold=confidence_threshold,
            band_tolerance=band_tolerance,
        )
        self.searches = dict(searches or {})
        self.calls: list[tuple[str, dict]] = []

    async def execute(self, name, arguments):
        self.calls.append((name, copy.deepcopy(arguments)))
        return await super().execute(name, arguments)

    async def _search_budgets(self, args):
        result = self.searches.get(args.query, [])
        if isinstance(result, Exception):
            raise result
        payload = {"query": args.query, "items": result}
        return ToolOutcome(content=json.dumps(payload), summary=f"{len(result)} items", data=payload)


def ctx(llm=None, tools=None, estimation_id="run-1") -> MultiAgentContext:
    return MultiAgentContext(
        llm=llm or FakeLLM(),
        tools=tools or FakeAgentTools(),
        model=MODEL,
        effort="medium",
        hourly_rate_eur=RATE,
        estimation_id=estimation_id,
    )
