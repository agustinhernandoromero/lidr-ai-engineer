"""What the Streamlit client shows of a graph run, as pure functions over the API result.

The client only has the JSON of POST /estimate/graph or GET /estimate/graph/{id}: the
path the run took is read from it (status, pending_nodes), not from the trace.
"""

from __future__ import annotations

from typing import Any

from app.graph.nodes import (
    CLASSIFY_COMPONENTS,
    EXTRACT_REQUIREMENTS,
    FLAG_FOR_REVIEW,
    GENERATE_ESTIMATE,
    SEARCH_BUDGETS_NODE,
    VALIDATE_AND_CONSOLIDATE,
)

SEQUENCE = [EXTRACT_REQUIREMENTS, CLASSIFY_COMPONENTS, SEARCH_BUDGETS_NODE, GENERATE_ESTIMATE, VALIDATE_AND_CONSOLIDATE]

# Colours readable on light and dark themes.
DONE = ('fillcolor="#d2e3fc"', 'color="#1a73e8"', 'fontcolor="#174ea6"')
REVIEW = ('fillcolor="#feefc3"', 'color="#e37400"', 'fontcolor="#7a4100"')
PENDING = ('fillcolor="#fce8e6"', 'color="#d93025"', 'fontcolor="#a50e0e"')
IDLE = ('fillcolor="#f1f3f4"', 'color="#9aa0a6"', 'fontcolor="#5f6368"')
TAKEN_EDGE = 'color="#1a73e8" penwidth=2.2'
IDLE_EDGE = 'color="#9aa0a6"'


def run_path(result: dict[str, Any]) -> tuple[list[str], str | None]:
    """Nodes that finished, and the node the run stopped before (None if it finished)."""
    pending = result.get("pending_nodes") or []
    if pending:
        stop = pending[0]
        done = SEQUENCE[: SEQUENCE.index(stop)] if stop in SEQUENCE else list(SEQUENCE)
        return done, stop
    done = list(SEQUENCE)
    if result.get("status") == "needs_review":
        done.append(FLAG_FOR_REVIEW)
    return done, None


def graph_dot(result: dict[str, Any]) -> str:
    """Graphviz diagram of the graph with the path of this run highlighted."""
    done, stop = run_path(result)
    finished = stop is None

    def style(node: str) -> str:
        if node == stop:
            return ", ".join(PENDING)
        if node == FLAG_FOR_REVIEW and node in done:
            return ", ".join(REVIEW)
        return ", ".join(DONE if node in done else IDLE)

    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.35;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, penwidth=1.4];',
        '  edge [fontname="Helvetica", fontsize=9, fontcolor="#80868b", arrowsize=0.7];',
        '  START [shape=circle, label="", width=0.18, style=filled, fillcolor="#5f6368", color="#5f6368"];',
        f'  END [shape=doublecircle, label="", width=0.16, style=filled, fillcolor="{"#5f6368" if finished else "#dadce0"}", color="#5f6368"];',
    ]
    for node in [*SEQUENCE, FLAG_FOR_REVIEW]:
        lines.append(f'  {node} [label="{node}", {style(node)}];')

    chain = ["START", *SEQUENCE]
    for source, target in zip(chain, chain[1:]):
        taken = target in done or target == stop
        lines.append(f"  {source} -> {target} [{TAKEN_EDGE if taken else IDLE_EDGE}];")
    validated = finished and result.get("status") == "validated"
    to_review = FLAG_FOR_REVIEW in done or stop == FLAG_FOR_REVIEW
    lines.append(
        f'  {VALIDATE_AND_CONSOLIDATE} -> END [style=dashed, label="validated", {TAKEN_EDGE if validated else IDLE_EDGE}];'
    )
    lines.append(
        f'  {VALIDATE_AND_CONSOLIDATE} -> {FLAG_FOR_REVIEW} [style=dashed, label="needs_review", '
        f"{TAKEN_EDGE if to_review else IDLE_EDGE}];"
    )
    lines.append(f"  {FLAG_FOR_REVIEW} -> END [{TAKEN_EDGE if FLAG_FOR_REVIEW in done else IDLE_EDGE}];")
    lines.append("}")
    return "\n".join(lines)


def component_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per component: what classify_components decided and what generate_estimate costed."""
    classified = {c["name"]: c for c in result.get("components", [])}
    estimate = result.get("estimate") or {}
    costed = {item["name"]: item for item in estimate.get("components", [])}
    rows = []
    for name, component in classified.items():
        item = costed.get(name)
        references = item.get("references", []) if item else []
        rows.append(
            {
                "Componente": name,
                "Categoría": component["category"],
                "Horas": item["estimated_hours"] if item else None,
                "Euros": item["estimated_eur"] if item else None,
                "Referencias": len(references) if item else None,
                "Histórico": ("sin histórico" if item["unbudgeted"] else "con histórico") if item else "sin calcular",
                "IDs de referencia": ", ".join(references),
                "Consulta de búsqueda": component["search_query"],
            }
        )
    return rows


def es_number(value: float | int, decimals: int = 0) -> str:
    """Spanish number format: 15525 -> '15.525', 310.5 -> '310,5'."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")
