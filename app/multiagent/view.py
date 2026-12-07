"""What the Streamlit tab shows of a multi-agent run, as pure functions over the API result.

The client only has the JSON of POST /estimate/multiagent, its resume or GET: the path
comes from routing_trail and, while the run is paused, the proposal from review_payload.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.graph.view import DONE, IDLE, IDLE_EDGE, REVIEW, TAKEN_EDGE
from app.multiagent.security import MAX_REFERENCE_HOURS
from app.multiagent.state import (
    BUDGET_SEARCHER,
    COHERENCE_VALIDATOR,
    ESTIMATE_GENERATOR,
    FINALIZE,
    HUMAN_REVIEW_GATE,
    REQUIREMENTS_EXTRACTOR,
    SUPERVISOR,
)

AGENTS = [REQUIREMENTS_EXTRACTOR, BUDGET_SEARCHER, ESTIMATE_GENERATOR, COHERENCE_VALIDATOR, HUMAN_REVIEW_GATE, FINALIZE]
DECIDED_BY = {"rule": "regla", "model": "modelo", "rule_fallback": "regla (fallo del modelo)"}
MODEL_EDGE = 'color="#e37400" fontcolor="#e37400" penwidth=2.2'
FINISHED = {"validated", "approved", "adjusted", "rejected", "failed"}
AWAITING = "awaiting_human_review"


def routing_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "Paso": step["step"],
            "Decidió": DECIDED_BY.get(step["decided_by"], step["decided_by"]),
            "Agente": step["next_agent"],
            "Motivo": step["reason"],
        }
        for step in result.get("routing_trail", [])
    ]


def shown_estimate(result: dict[str, Any]) -> dict[str, Any]:
    """The estimate on screen: the proposal while paused, the final one otherwise."""
    if result.get("status") == AWAITING:
        return (result.get("review_payload") or {}).get("estimate") or {}
    return result.get("estimate") or {}


def _evidence(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = (result.get("validation") or {}).get("components") or (result.get("review_payload") or {}).get(
        "components", []
    )
    return {row["name"]: row for row in rows}


def component_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    evidence = _evidence(result)
    before = {line["name"]: line["estimated_hours"] for line in (result.get("proposed_estimate") or {}).get("components", [])}
    rows = []
    for line in shown_estimate(result).get("components", []):
        name = line["name"]
        row = evidence.get(name, {})
        adjusted = ""
        if line.get("adjusted_by_reviewer"):
            adjusted = f"sí (antes {before[name]} h)" if name in before else "sí"
        rows.append(
            {
                "Componente": name,
                "Horas": line["estimated_hours"],
                "€": line["estimated_eur"],
                "Mejor distancia": row.get("best_distance"),
                "Banda": row.get("band"),
                "Ajustado": adjusted,
                "Referencias": ", ".join(line.get("references", [])) or "—",  # last: the widest column
            }
        )
    return rows


def signal_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    validation = result.get("validation") or {}
    signals = validation.get("signals", {})
    band = validation.get("historical_band")
    unprecedented = [row["name"] for row in validation.get("components", []) if row["band"] == "none"]

    def yes(name: str) -> str:
        return "sí" if signals.get(name) else "no"

    return [
        {
            "Señal": "Confianza baja",
            "Activa": yes("low_confidence"),
            "Detalle": f"{validation.get('confidence')} frente al umbral {validation.get('threshold')}",
        },
        {
            "Señal": "Total fuera del rango histórico",
            "Activa": yes("out_of_range"),
            "Detalle": f"rango {band['low']:g}-{band['high']:g} h" if band else "sin totales históricos",
        },
        {
            "Señal": "Componentes sin precedente",
            "Activa": yes("no_precedent"),
            "Detalle": ", ".join(unprecedented)
            or ("no se identificaron componentes" if not validation.get("components") else "—"),
        },
    ]


def decision_body(
    action: str, reviewer: str, comment: str | None, hours: dict[str, float], proposed: dict[str, Any]
) -> dict[str, Any]:
    """Body of POST .../resume. With adjust, only the components whose hours the reviewer changed."""
    body: dict[str, Any] = {"action": action, "reviewer": reviewer.strip(), "comment": (comment or "").strip() or None}
    if action == "adjust":
        before = {line["name"]: line["estimated_hours"] for line in proposed.get("components", [])}
        body["component_hours"] = {name: value for name, value in hours.items() if before.get(name) != value}
    return body


def hours_input_max(proposed_hours: float) -> float:
    """Upper limit of a component's hours input: the API cap, or the proposal if it is above it
    (it carries the contingency), so the form can always show the proposed value."""
    return max(float(MAX_REFERENCE_HOURS), float(proposed_hours))


def delivered_trace_id(reports: Iterable[Path]) -> str:
    """estimation_id of the newest readable trace in reports/. A --violate run lives in memory
    only, so its trace is skipped: the API would not find its id."""
    for report in sorted(reports, key=lambda path: path.stat().st_mtime, reverse=True):
        if report.stem.endswith("_violate"):
            continue
        try:
            return json.loads(report.read_text(encoding="utf-8"))["stored"]["estimation_id"]
        except (OSError, ValueError, KeyError):
            continue
    return ""


def path_dot(result: dict[str, Any]) -> str:
    """Graphviz: the supervisor in the middle, one numbered edge per routing decision."""
    trail = result.get("routing_trail", [])
    visited = {step["next_agent"] for step in trail}
    status = result.get("status")
    finished = status in FINISHED

    def style(node: str) -> str:
        if node == HUMAN_REVIEW_GATE and status == AWAITING:
            return ", ".join(REVIEW)
        if node == FINALIZE and finished:
            return ", ".join(DONE)
        return ", ".join(DONE if node in visited else IDLE)

    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.6;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, penwidth=1.4];',
        '  edge [fontname="Helvetica", fontsize=10, fontcolor="#5f6368", arrowsize=0.7];',
        '  START [shape=circle, label="", width=0.18, style=filled, fillcolor="#5f6368", color="#5f6368"];',
        f'  END [shape=doublecircle, label="", width=0.16, style=filled, '
        f'fillcolor="{"#5f6368" if finished else "#dadce0"}", color="#5f6368"];',
        f'  {SUPERVISOR} [label="{SUPERVISOR}", shape=ellipse, {", ".join(DONE if trail else IDLE)}];',
    ]
    for node in AGENTS:
        lines.append(f'  {node} [label="{node}", {style(node)}];')
    lines.append(f"  START -> {SUPERVISOR} [{TAKEN_EDGE if trail else IDLE_EDGE}];")
    for step in trail:
        edge = MODEL_EDGE if step["decided_by"] == "model" else TAKEN_EDGE
        lines.append(f'  {SUPERVISOR} -> {step["next_agent"]} [label="{step["step"]}", {edge}];')
    gate_done = finished and HUMAN_REVIEW_GATE in visited
    lines.append(f"  {HUMAN_REVIEW_GATE} -> {FINALIZE} [{TAKEN_EDGE if gate_done else IDLE_EDGE}];")
    lines.append(f"  {FINALIZE} -> END [{TAKEN_EDGE if finished else IDLE_EDGE}];")
    lines.append("}")
    return "\n".join(lines)
