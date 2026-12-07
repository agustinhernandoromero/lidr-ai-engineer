"""Readable trace of a multi-agent run: result before and after the human review, the
supervisor's routing, a table per run, the audit trail and the span tree.

Reuses the session 13 helpers in app.graph.trace without changing their output.
"""

from __future__ import annotations

from typing import Any

from opentelemetry.sdk.trace import ReadableSpan

from app.graph.trace import descendants, duration_ms, is_http_client, is_llm, is_sql, render_result, render_tree

AUDIT_EVENTS = ("agent_action", "action_denied", "human_decision")
AGENT_PREFIX = "agent: "
REVIEW_PREFIX = "review: "
ROUTE_SPAN = "supervisor.route"
RUN_PREFIXES = ("graph run", "graph resume")


def routing_table(routing_trail: list[dict[str, Any]]) -> list[str]:
    lines = [f"{'step':>4}  {'decided_by':<15}{'next_agent':<24}reason"]
    for step in routing_trail:
        lines.append(f"{step['step']:>4}  {step['decided_by']:<15}{step['next_agent']:<24}{step['reason']}")
    return lines


def _tokens(spans: list[ReadableSpan]) -> str:
    llm = [s for s in spans if is_llm(s)]
    if not llm:
        return "-"
    total_in = sum(int(s.attributes["gen_ai.usage.input_tokens"]) for s in llm)
    total_out = sum(int(s.attributes["gen_ai.usage.output_tokens"]) for s in llm)
    return f"{total_in}/{total_out}"


def _row(name: str, ms: float, run_ms: float, below: list[ReadableSpan]) -> str:
    share = 100 * ms / run_ms if run_ms else 0.0
    return (
        f"{name:<34}{ms:>10.1f}{share:>8.1f}{_tokens(below):>14}"
        f"{sum(is_sql(s) for s in below):>6}{sum(is_http_client(s) for s in below):>6}"
    )


def run_table(spans: list[ReadableSpan], run_span: ReadableSpan) -> list[str]:
    """One row per agent or review span under the run, one row for all the routing decisions,
    the checkpointer's SQL between them and the run total."""
    run_ms = duration_ms(run_span)
    inside = descendants(run_span, spans)
    lines = [f"{'agent':<34}{'ms':>10}{'% run':>8}{'LLM in/out':>14}{'SQL':>6}{'HTTP':>6}"]
    covered: set[int] = set()
    steps = sorted(
        (s for s in inside if s.name.startswith((AGENT_PREFIX, REVIEW_PREFIX))), key=lambda s: s.start_time
    )
    for span in steps:
        below = descendants(span, spans)
        covered.update(s.context.span_id for s in below)
        lines.append(_row(span.name, duration_ms(span), run_ms, below))
    routes = [s for s in inside if s.name == ROUTE_SPAN]
    if routes:
        below = [child for route in routes for child in descendants(route, spans)]
        covered.update(s.context.span_id for s in below)
        lines.append(_row(f"{ROUTE_SPAN} ({len(routes)} decisions)", sum(map(duration_ms, routes)), run_ms, below))
    between = [s for s in inside if is_sql(s) and s.context.span_id not in covered]
    lines.append(_row("checkpointer (between agents)", sum(map(duration_ms, between)), run_ms, between))
    lines.append(f"{run_span.name.split(' {')[0] + ' (total)':<34}{run_ms:>10.1f}{100.0:>8.1f}")
    return lines


def _decision_line(event: dict[str, Any]) -> str:
    final = event.get("final_total_hours")
    line = (
        f"{event['event']:<16}{event.get('reviewer', ''):<22}{event.get('action', ''):<20}"
        f"status={event.get('status')}  total {event.get('proposed_total_hours')} -> {'-' if final is None else final} h"
    )
    hours = event.get("component_hours") or {}
    if hours:
        line += "  hours: " + ", ".join(f"{name}={value}" for name, value in hours.items())
    if event.get("comment"):
        line += f"  comment: {event['comment']}"
    return line


def audit_lines(events: list[dict[str, Any]]) -> list[str]:
    lines = []
    for event in events:
        if event["event"] == "human_decision":
            lines.append(_decision_line(event))
            continue
        outcome = event.get("reason") if event.get("reason") else event.get("result", "")
        duration = event.get("duration_ms")
        lines.append(
            f"{event['event']:<16}{event.get('agent', ''):<22}{event.get('tool', ''):<20}"
            f"allowed={event.get('allowed', False)!s:<6}{'' if duration is None else f'{duration:>8.1f} ms'}  {outcome}"
        )
    return lines


def _review_payload(payload: dict[str, Any] | None) -> list[str]:
    if not payload:
        return ["not paused"]
    band = payload.get("historical_band") or {}
    lines = [
        f"confidence={payload.get('confidence')} threshold={payload.get('threshold')}  "
        f"signals: {', '.join(k for k, v in payload.get('signals', {}).items() if v) or 'none'}",
        *(f"reason: {reason}" for reason in payload.get("reasons", [])),
    ]
    if band:
        lines.append(
            f"historical range: {band['low']:g}-{band['high']:g} h "
            f"(past projects {band['min']:g}-{band['max']:g} h, tolerance {band['tolerance']:.0%})"
        )
    estimate = payload.get("estimate") or {}
    if estimate:
        lines.append(f"proposed estimate: {estimate.get('summary')}")
    for component in payload.get("components", []):
        refs = ", ".join(
            f"{ref['reference_budget_id']} d={ref['distance']} {ref['amount']:g}h" for ref in component["references"]
        )
        lines.append(
            f"  {component['name']}: {component['estimated_hours']} h  band={component['band']} "
            f"best={component['best_distance']}  references: {refs or '-'}"
        )
    return lines


def _resumed(resumed: dict[str, Any] | None) -> list[str]:
    if not resumed:
        return ["not paused"]
    decision = resumed.get("human_decision") or {}
    lines = [
        f"decision: {decision.get('action')} by {decision.get('reviewer')}"
        + (f"  hours: {decision['component_hours']}" if decision.get("component_hours") else "")
        + (f"  comment: {decision['comment']}" if decision.get("comment") else ""),
        *render_result(resumed),
    ]
    proposed = resumed.get("proposed_estimate")
    if proposed:
        adjusted = [line["name"] for line in resumed["estimate"]["components"] if line.get("adjusted_by_reviewer")]
        lines.append(
            f"proposed {proposed['total_hours']} h -> final {resumed['estimate']['total_hours']} h "
            f"(adjusted by reviewer: {', '.join(adjusted)})"
        )
    return lines


def render_multiagent_trace(
    *,
    first: dict[str, Any],
    resumed: dict[str, Any] | None,
    stored: dict[str, Any],
    spans: list[ReadableSpan],
    audit_events: list[dict[str, Any]],
    title: str,
    model: str,
) -> str:
    final = resumed or first
    runs = sorted((s for s in spans if s.name.startswith(RUN_PREFIXES)), key=lambda s: s.start_time)
    per_run: list[str] = []
    for run in runs:
        attributes = run.attributes or {}
        header = f"{run.name.split(' {')[0]} {attributes.get('thread_id')}"
        if attributes.get("action"):
            header += f"  action={attributes['action']}"
        per_run += [header, *("  " + line for line in run_table(spans, run)), ""]
    sections = [
        f"S14 MULTI-AGENT TRACE  {title}",
        f"model={model}  service=ai-service  spans={len(spans)}  "
        "exported by Logfire (OpenTelemetry, send_to_logfire=False) to this file",
        "",
        "RESULT AFTER THE FIRST REQUEST",
        *("  " + line for line in render_result(first)),
        f"  confidence={first.get('confidence')}  pending_nodes={first.get('pending_nodes')}",
        "",
        "REVIEW PAYLOAD",
        *("  " + line for line in _review_payload(first.get("review_payload") if resumed else None)),
        "",
        "RESULT AFTER RESUME",
        *("  " + line for line in _resumed(resumed)),
        f"  read back: GET /api/v1/estimate/multiagent/{final.get('estimation_id')} from the checkpointer "
        f"returned the same result: {stored == final}",
        "",
        "ROUTING (supervisor decisions)",
        *("  " + line for line in routing_table(stored.get("routing_trail", []))),
        "",
        "PER AGENT",
        *("  " + line if line else "" for line in per_run),
        "AUDIT (structlog events of the action guard and of the reviewer's decision)",
        *("  " + line for line in audit_lines(audit_events)),
        "",
        "SPAN TREE (HTTP request -> graph run/resume -> supervisor, agents, review -> model calls, SQL, HTTP)",
        *("  " + line for line in render_tree(spans)),
    ]
    return "\n".join(sections) + "\n"
