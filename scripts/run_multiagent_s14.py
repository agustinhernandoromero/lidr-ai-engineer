"""Run the multi-agent estimation on one transcript, review it if it pauses, and save the trace (session 14).

Usage (from the repository root, Postgres of docker compose running, course corpus):

    DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_s10 \
        .venv/Scripts/python scripts/run_multiagent_s14.py \
        data/course/session-14/sample_transcript_edge_case.txt \
        --decision adjust --unbudgeted-hours 120 --reviewer "<name>"

The requests go through the FastAPI app in this process: POST /api/v1/estimate/multiagent;
if the run pauses for human review, POST .../{estimation_id}/resume with the decision given
here; then GET .../{estimation_id} reads it back from the Postgres checkpointer. A run that
does not pause is not resumed. Runs on a SelectorEventLoop, which psycopg needs on Windows.

--decision adjust needs hours: --unbudgeted-hours H gives H hours to every component the
proposal left unbudgeted, and --hours "Name=H" (repeatable) sets one component by its exact
name, overriding the former.

Writes reports/s14_multiagent_trace_<transcript>_<model>.txt (readable trace), a .json with
the three results and every span, and reports/s14_audit_<transcript>_<model>.jsonl with the
audit events of the action guard and of the reviewer's decision.

API calls: two LLM calls (extraction, classification), at most one more for the supervisor,
and one query embedding per search.

--violate shows a real denial of the action guard inside a whole run, at $0: the test
doubles stand in for the model, the searches and Postgres (no API calls, no database), and
the scripted classifier writes a search query over the guard's 500-character limit. The
first search runs, the guard denies the second before it reaches the tool, and the run ends
failed. Files: reports/s14_multiagent_trace_<transcript>_violate.txt and the rest as above.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Scripts run from the repository root without installing the package.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from structlog.testing import capture_logs  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.session import dispose_engine  # noqa: E402
from app.graph.checkpointer import graph_runtime  # noqa: E402
from app.graph.trace import SpanCollector, dumps, spans_to_json  # noqa: E402
from app.main import app  # noqa: E402
from app.multiagent.trace import AUDIT_EVENTS, render_multiagent_trace  # noqa: E402
from app.observability import configure_tracing  # noqa: E402
from app.service_token import service_headers  # noqa: E402

REPORTS_DIR = ROOT / "reports"
BASE = "/api/v1/estimate/multiagent"
TIMEOUT_S = 600
VIOLATE_MODEL = "scripted model (test doubles, $0)"
# What a classifier can do when it copies the transcript into the query: over the 500-character limit.
OVERLONG_QUERY = "integration with the legacy customs mainframe, " + "fixed-length records sent over FTP, " * 14


def install_violation() -> None:
    """--violate: the test doubles behind the same endpoints, so the guard and the audit are the real ones."""
    from langgraph.checkpoint.memory import InMemorySaver

    from app.multiagent.build import build_multiagent_graph
    from app.routers import multiagent as multiagent_router
    from tests.multiagent_fakes import FakeAgentTools, FakeLLM, ctx, item, llm_response

    no_tokens = {"input_tokens": 0, "output_tokens": 0}
    llm = FakeLLM(
        llm_response({"requirements": ["Ingest antenna telemetry", "Send traffic reports to customs"]}, **no_tokens),
        llm_response(
            {
                "components": [
                    {
                        "name": "Antenna telemetry ingestion",
                        "category": "backend",
                        "search_query": "telemetry ingestion pipeline",
                        "alternative_query": "data ingestion pipeline",
                    },
                    {
                        "name": "Customs mainframe integration",
                        "category": "integration",
                        "search_query": OVERLONG_QUERY,
                        "alternative_query": "legacy mainframe file integration",
                    },
                ]
            },
            **no_tokens,
        ),
    )
    tools = FakeAgentTools({"telemetry ingestion pipeline": [item("BUD-2024-013::TELE-001", 170, 0.316)]})
    graph = build_multiagent_graph(InMemorySaver())
    app.dependency_overrides[multiagent_router.get_multiagent_graph] = lambda: graph
    app.dependency_overrides[multiagent_router.get_context_factory] = lambda: (
        lambda estimation_id: ctx(llm=llm, tools=tools, estimation_id=estimation_id)
    )


def parse_hours(values: list[str]) -> dict[str, float]:
    hours = {}
    for value in values:
        name, sep, amount = value.rpartition("=")
        if not sep or not name:
            raise SystemExit(f"--hours expects Name=H, got {value!r}")
        hours[name] = float(amount)
    return hours


def build_decision(args: argparse.Namespace, payload: dict) -> dict:
    decision: dict = {"action": args.decision, "reviewer": args.reviewer, "comment": args.comment}
    if args.decision != "adjust":
        return decision
    hours: dict[str, float] = {}
    if args.unbudgeted_hours is not None:
        estimate = payload.get("estimate") or {}
        hours = {line["name"]: args.unbudgeted_hours for line in estimate.get("components", []) if line["unbudgeted"]}
    hours.update(parse_hours(args.hours))
    if not hours:
        raise SystemExit("--decision adjust needs --unbudgeted-hours or --hours Name=H")
    decision["component_hours"] = hours
    return decision


async def run(transcript: str, args: argparse.Namespace, collector: SpanCollector):
    configure_tracing(app, [collector.processor])
    if args.violate:
        install_violation()
    transport = httpx.ASGITransport(app=app)
    try:
        with capture_logs() as logs:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://ai-service", timeout=TIMEOUT_S, headers=service_headers()
            ) as client:
                response = await client.post(BASE, json={"transcript": transcript})
                if response.status_code != 200:
                    raise SystemExit(f"POST {BASE} -> {response.status_code}: {response.text}")
                first = response.json()
                estimation_id = first["estimation_id"]
                resumed = None
                if first["status"] == "awaiting_human_review":
                    decision = build_decision(args, first["review_payload"])
                    response = await client.post(f"{BASE}/{estimation_id}/resume", json=decision)
                    if response.status_code != 200:
                        raise SystemExit(f"POST {BASE}/{estimation_id}/resume -> {response.status_code}: {response.text}")
                    resumed = response.json()
                stored = await client.get(f"{BASE}/{estimation_id}")
                stored.raise_for_status()
        audit = [event for event in logs if event["event"] in AUDIT_EVENTS]
        return first, resumed, stored.json(), audit
    finally:
        app.dependency_overrides.clear()
        await graph_runtime.close()
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transcript", type=Path, help="Text file with the meeting transcript.")
    parser.add_argument("--decision", choices=["approve", "adjust", "reject"], default="approve")
    parser.add_argument("--unbudgeted-hours", type=float, help="Hours for every unbudgeted component (adjust).")
    parser.add_argument("--hours", action="append", default=[], metavar="NAME=H", help="Hours for one component.")
    parser.add_argument("--reviewer", default="s14-script", help="Name recorded as the reviewer.")
    parser.add_argument("--comment", help="Reviewer's comment.")
    parser.add_argument("--violate", action="store_true", help="$0 run with the test doubles and a denied action.")
    args = parser.parse_args()

    collector = SpanCollector()
    first, resumed, stored, audit = asyncio.run(
        run(args.transcript.read_text(encoding="utf-8"), args, collector), loop_factory=asyncio.SelectorEventLoop
    )
    model = VIOLATE_MODEL if args.violate else get_settings().AGENT_MODEL
    spans = collector.spans()
    trace = render_multiagent_trace(
        first=first,
        resumed=resumed,
        stored=stored,
        spans=spans,
        audit_events=audit,
        title=f"on {args.transcript.name}",
        model=model,
    )
    print(trace)

    REPORTS_DIR.mkdir(exist_ok=True)
    stem = f"{args.transcript.stem}_{'violate' if args.violate else model}"
    (REPORTS_DIR / f"s14_multiagent_trace_{stem}.txt").write_text(trace, encoding="utf-8")
    (REPORTS_DIR / f"s14_multiagent_trace_{stem}.json").write_text(
        dumps(
            {
                "first": first,
                "resumed": resumed,
                "stored": stored,
                "read_back_equal": stored == (resumed or first),
                "spans": spans_to_json(spans),
            }
        ),
        encoding="utf-8",
    )
    (REPORTS_DIR / f"s14_audit_{stem}.jsonl").write_text(
        "".join(json.dumps(event, ensure_ascii=False, default=str) + "\n" for event in audit), encoding="utf-8"
    )
    print(f"Saved reports/s14_multiagent_trace_{stem}.txt, .json and reports/s14_audit_{stem}.jsonl")


if __name__ == "__main__":
    main()
