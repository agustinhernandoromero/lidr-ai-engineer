"""Run the estimation graph on one transcript and save its Logfire trace (session 13).

Usage (from the repository root, Postgres of docker compose running, course corpus):

    DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_s10 \
        .venv/Scripts/python scripts/run_graph_s13.py \
        data/course/session-12/sample_transcript_complex.txt

The request goes through the FastAPI app in this process (POST /api/v1/estimate/graph),
so the trace starts at the HTTP span; then GET /api/v1/estimate/graph/{estimation_id}
reads the run back from the Postgres checkpointer. Runs on a SelectorEventLoop, which
psycopg needs on Windows. Writes reports/s13_graph_trace_<transcript>_<model>.txt
(readable trace) and a .json with the result and every span.

API calls: two LLM calls (extract_requirements, classify_components) and one query
embedding per component.
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Scripts run from the repository root without installing the package.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.session import dispose_engine  # noqa: E402
from app.graph.checkpointer import graph_runtime  # noqa: E402
from app.graph.trace import SpanCollector, dumps, render_trace, spans_to_json  # noqa: E402
from app.main import app  # noqa: E402
from app.observability import configure_tracing  # noqa: E402
from app.service_token import service_headers  # noqa: E402

REPORTS_DIR = ROOT / "reports"
TIMEOUT_S = 600


async def run(transcript: str, collector: SpanCollector) -> tuple[dict, dict]:
    configure_tracing(app, [collector.processor])
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://ai-service", timeout=TIMEOUT_S, headers=service_headers()
        ) as client:
            response = await client.post("/api/v1/estimate/graph", json={"transcript": transcript})
            if response.status_code != 200:
                raise SystemExit(f"POST /api/v1/estimate/graph -> {response.status_code}: {response.text}")
            result = response.json()
            stored = await client.get(f"/api/v1/estimate/graph/{result['estimation_id']}")
            stored.raise_for_status()
            return result, stored.json()
    finally:
        await graph_runtime.close()
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transcript", type=Path, help="Text file with the meeting transcript.")
    args = parser.parse_args()

    collector = SpanCollector()
    result, stored = asyncio.run(
        run(args.transcript.read_text(encoding="utf-8"), collector), loop_factory=asyncio.SelectorEventLoop
    )
    model = get_settings().AGENT_MODEL
    read_back = (
        f"GET /api/v1/estimate/graph/{result['estimation_id']} from the Postgres checkpointer "
        f"returned the same result: {stored == result} (pending_nodes={stored['pending_nodes']})"
    )
    spans = collector.spans()
    trace = render_trace(result, spans, title=f"on {args.transcript.name}", model=model, read_back=read_back)
    print(trace)

    REPORTS_DIR.mkdir(exist_ok=True)
    stem = f"s13_graph_trace_{args.transcript.stem}_{model}"
    (REPORTS_DIR / f"{stem}.txt").write_text(trace, encoding="utf-8")
    (REPORTS_DIR / f"{stem}.json").write_text(
        dumps({"result": result, "read_back_equal": stored == result, "spans": spans_to_json(spans)}), encoding="utf-8"
    )
    print(f"Saved reports/{stem}.txt and .json")


if __name__ == "__main__":
    main()
