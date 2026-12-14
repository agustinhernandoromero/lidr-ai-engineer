"""Session 14: --violate of scripts/run_multiagent_s14.py, a real denial of the action guard
inside a whole run, with the test doubles ($0: no model, no Postgres, no embeddings)."""

import argparse
import importlib.util
from pathlib import Path

import pytest

from app.config import get_settings
from app.graph.trace import SpanCollector
from app.main import app
from app.observability import configure_tracing

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("run_multiagent_s14", ROOT / "scripts" / "run_multiagent_s14.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

DENIAL = "search_budgets query must be 1-500 characters"
TRANSCRIPT = (ROOT / "data" / "course" / "session-14" / "sample_transcript_edge_case.txt").read_text(encoding="utf-8")


def violate_args() -> argparse.Namespace:
    return argparse.Namespace(
        decision="approve", unbudgeted_hours=None, hours=[], reviewer="s14-script", comment=None, violate=True
    )


@pytest.mark.asyncio
async def test_violate_ends_the_run_failed_with_the_denied_search_in_the_audit():
    try:
        first, resumed, stored, audit = await script.run(TRANSCRIPT, violate_args(), SpanCollector())
    finally:
        configure_tracing(app)  # back to no span processor

    assert first["status"] == stored["status"] == "failed" and resumed is None
    assert first["errors"] == [f"budget_searcher: action denied: {DENIAL}"]
    assert [(e["event"], e["agent"], e["tool"], e.get("allowed")) for e in audit] == [
        ("agent_action", "budget_searcher", "search_budgets", True),
        ("agent_action", "budget_searcher", "search_budgets", False),
        ("action_denied", "budget_searcher", "search_budgets", None),
    ]
    assert audit[-1]["reason"] == DENIAL and audit[-1]["estimation_id"] == first["estimation_id"]
    assert [step["next_agent"] for step in first["routing_trail"]] == [
        "requirements_extractor",
        "budget_searcher",
        "finalize",
    ]
    assert first["usage"]["cost_usd"] == 0
    assert app.dependency_overrides == {}  # the doubles do not outlive the run


@pytest.mark.asyncio
async def test_the_script_gets_through_the_service_token_guard(monkeypatch):
    # Session 15: inside the container AI_SERVICE_TOKEN is set, and the in-process
    # client goes through the same middleware as any HTTP caller.
    monkeypatch.setattr(get_settings(), "AI_SERVICE_TOKEN", "s15-script-token")
    try:
        first, _, stored, _ = await script.run(TRANSCRIPT, violate_args(), SpanCollector())
    finally:
        configure_tracing(app)

    assert first["status"] == stored["status"] == "failed"  # the guard denial, not a 401
