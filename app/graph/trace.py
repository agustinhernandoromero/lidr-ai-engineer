"""Logfire spans of a graph run, captured in memory and written out as a readable trace.

Logfire runs with send_to_logfire=False: the only exporter is the in-memory one below,
so nothing leaves the process. The text trace has three parts: the result, one line per
node (latency, share of the run, tokens, SQL queries and HTTP calls under it) and the
whole span tree (HTTP request -> graph run -> nodes -> model calls, SQL, HTTP).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

NODE_PREFIX = "node: "
GRAPH_RUN_PREFIX = "graph run"
SQL_CHARS = 72


class SpanCollector:
    """Span processor that keeps every finished span in memory."""

    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self.processor = SimpleSpanProcessor(self.exporter)

    def spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())


def duration_ms(span: ReadableSpan) -> float:
    return (span.end_time - span.start_time) / 1_000_000


def _attr(span: ReadableSpan, *names: str) -> Any:
    attributes = span.attributes or {}
    return next((attributes[name] for name in names if name in attributes), None)


def sql_of(span: ReadableSpan) -> str | None:
    return _attr(span, "db.query.text", "db.statement")


def is_sql(span: ReadableSpan) -> bool:
    return sql_of(span) is not None


def is_http_client(span: ReadableSpan) -> bool:
    return _attr(span, "url.full", "http.url") is not None and _attr(span, "http.route") is None


def is_llm(span: ReadableSpan) -> bool:
    return _attr(span, "gen_ai.usage.input_tokens") is not None


def is_log(span: ReadableSpan) -> bool:
    return _attr(span, "logfire.span_type") == "log"


def label(span: ReadableSpan) -> str:
    sql = sql_of(span)
    if sql:
        return "SQL " + " ".join(str(sql).split())[:SQL_CHARS]
    if is_http_client(span):
        method = _attr(span, "http.request.method", "http.method") or ""
        url = str(_attr(span, "url.full", "http.url")).split("?")[0]
        return f"HTTP {method} {url}"
    return str(_attr(span, "logfire.msg") or span.name)


def details(span: ReadableSpan) -> str:
    """The few attributes worth reading in the tree."""
    parts: list[str] = []
    if is_llm(span):
        parts.append(f"in={_attr(span, 'gen_ai.usage.input_tokens')} out={_attr(span, 'gen_ai.usage.output_tokens')}")
    status_code = _attr(span, "http.response.status_code", "http.status_code")
    if status_code is not None:
        parts.append(f"[{status_code}]")
    if span.name.startswith(GRAPH_RUN_PREFIX):
        parts.append(f"status={_attr(span, 'status')} llm_cost_usd={_attr(span, 'llm_cost_usd')}")
    if is_log(span):
        hidden = ("logfire.", "code.")
        parts += [f"{k}={v}" for k, v in (span.attributes or {}).items() if not k.startswith(hidden)]
    return " ".join(parts)


def walk(spans: list[ReadableSpan]) -> Iterator[tuple[int, ReadableSpan]]:
    """Depth-first over the span tree, children in start order."""
    ids = {span.context.span_id for span in spans}
    children: dict[int | None, list[ReadableSpan]] = defaultdict(list)
    for span in spans:
        parent = span.parent.span_id if span.parent and span.parent.span_id in ids else None
        children[parent].append(span)

    def visit(parent: int | None, depth: int) -> Iterator[tuple[int, ReadableSpan]]:
        for span in sorted(children[parent], key=lambda s: s.start_time):
            yield depth, span
            yield from visit(span.context.span_id, depth + 1)

    yield from visit(None, 0)


def descendants(span: ReadableSpan, spans: list[ReadableSpan]) -> list[ReadableSpan]:
    tree = list(walk(spans))
    for index, (depth, candidate) in enumerate(tree):
        if candidate is span:
            found = []
            for child_depth, child in tree[index + 1 :]:
                if child_depth <= depth:
                    break
                found.append(child)
            return found
    return []


def render_tree(spans: list[ReadableSpan], width: int = 100) -> list[str]:
    lines = []
    for depth, span in walk(spans):
        text = "  " * depth + ("· " if is_log(span) else "") + label(span)
        extra = details(span)
        if extra:
            text += "  " + extra
        if is_log(span):
            lines.append(text)
        else:
            lines.append(f"{text[: width - 12]:<{width - 12}}{duration_ms(span):>10.1f} ms")
    return lines


def node_table(spans: list[ReadableSpan]) -> list[str]:
    runs = [s for s in spans if s.name.startswith(GRAPH_RUN_PREFIX)]
    run_ms = duration_ms(runs[0]) if runs else 0.0
    lines = [f"{'node':<26}{'ms':>10}{'% run':>8}{'LLM in/out':>14}{'SQL':>6}{'HTTP':>6}"]
    node_spans = sorted((s for s in spans if s.name.startswith(NODE_PREFIX)), key=lambda s: s.start_time)
    for span in node_spans:
        below = descendants(span, spans)
        llm = [s for s in below if is_llm(s)]
        tokens = (
            f"{sum(int(_attr(s, 'gen_ai.usage.input_tokens')) for s in llm)}/"
            f"{sum(int(_attr(s, 'gen_ai.usage.output_tokens')) for s in llm)}"
            if llm
            else "-"
        )
        share = 100 * duration_ms(span) / run_ms if run_ms else 0.0
        lines.append(
            f"{span.name.removeprefix(NODE_PREFIX):<26}{duration_ms(span):>10.1f}{share:>8.1f}{tokens:>14}"
            f"{sum(is_sql(s) for s in below):>6}{sum(is_http_client(s) for s in below):>6}"
        )
    if runs:
        between = [s for s in descendants(runs[0], spans) if is_sql(s) and not _inside_node(s, spans)]
        lines.append(
            f"{'checkpointer (between nodes)':<26}{sum(duration_ms(s) for s in between):>10.1f}"
            f"{'':>8}{'-':>14}{len(between):>6}{0:>6}"
        )
        lines.append(f"{'graph run (total)':<26}{run_ms:>10.1f}{100.0:>8.1f}")
    return lines


def _inside_node(span: ReadableSpan, spans: list[ReadableSpan]) -> bool:
    by_id = {s.context.span_id: s for s in spans}
    parent = span.parent.span_id if span.parent else None
    while parent in by_id:
        if by_id[parent].name.startswith(NODE_PREFIX):
            return True
        parent = by_id[parent].parent.span_id if by_id[parent].parent else None
    return False


def render_result(result: dict[str, Any]) -> list[str]:
    estimate = result.get("estimate") or {}
    usage = result.get("usage") or {}
    lines = [
        f"estimation_id={result.get('estimation_id')}  status={result.get('status')}  prompt={result.get('prompt_version')}",
        f"requirements: {len(result.get('requirements', []))}   components: {len(result.get('components', []))}",
    ]
    for component in result.get("components", []):
        lines.append(f"  - {component['name']} [{component['category']}]  query: {component['search_query']}")
    if estimate:
        lines.append(
            f"estimate: {estimate['total_hours']} h = {estimate['total_eur']:,} EUR "
            f"(median of references within distance {estimate.get('match_distance_max')} + "
            f"{round(100 * estimate['contingency_factor'])} % contingency, {estimate['hourly_rate_eur']} EUR/h)"
        )
        for item in estimate["components"]:
            refs = item.get("references", [])
            flag = "  UNBUDGETED" if item["unbudgeted"] else ""
            lines.append(
                f"  {item['name']}: {item['estimated_hours']} h = {item['estimated_eur']:,} EUR "
                f"({len(refs)} reference{'s' if len(refs) != 1 else ''}: {', '.join(refs) or '-'}){flag}"
            )
    if result.get("review_note"):
        lines.append(f"review: {result['review_note']}")
    for error in result.get("errors", []):
        lines.append(f"error: {error}")
    lines.append(
        f"usage: {usage.get('llm_calls')} LLM calls, {usage.get('input_tokens')} input + "
        f"{usage.get('output_tokens')} output tokens, {usage.get('cost_usd')} $"
    )
    return lines


def render_trace(result: dict[str, Any], spans: list[ReadableSpan], *, title: str, model: str, read_back: str) -> str:
    sections = [
        f"S13 ESTIMATION GRAPH TRACE  {title}",
        f"model={model}  service=ai-service  spans={len(spans)}  "
        "exported by Logfire (OpenTelemetry, send_to_logfire=False) to this file",
        "",
        "RESULT",
        *("  " + line for line in render_result(result)),
        f"  persisted: {read_back}",
        "",
        "PER NODE",
        *("  " + line for line in node_table(spans)),
        "",
        "SPAN TREE (HTTP request -> graph run -> nodes -> model calls, SQL, HTTP; · = log record)",
        *("  " + line for line in render_tree(spans)),
    ]
    return "\n".join(sections) + "\n"


def _json_value(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def spans_to_json(spans: list[ReadableSpan]) -> list[dict[str, Any]]:
    return [
        {
            "name": span.name,
            "label": label(span),
            "span_id": f"{span.context.span_id:016x}",
            "parent_id": f"{span.parent.span_id:016x}" if span.parent else None,
            "start": datetime.fromtimestamp(span.start_time / 1e9, tz=timezone.utc).isoformat(),
            "duration_ms": round(duration_ms(span), 3),
            "attributes": {k: _json_value(v) for k, v in (span.attributes or {}).items()},
        }
        for _, span in walk(spans)
    ]


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
