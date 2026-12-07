"""Session 14: what the Streamlit tab shows of a multi-agent run, from the API JSON alone ($0)."""

import json
import os

from app.multiagent.view import (
    component_rows,
    decision_body,
    delivered_trace_id,
    hours_input_max,
    path_dot,
    routing_rows,
    signal_rows,
)


def step(number, agent, decided_by="rule", reason="r"):
    return {"step": number, "next_agent": agent, "reason": reason, "decided_by": decided_by}


TRAIL = [
    step(1, "requirements_extractor"),
    step(2, "budget_searcher"),
    step(3, "estimate_generator"),
    step(4, "coherence_validator"),
    step(5, "human_review_gate", "model", "SAP has no precedent"),
]
PROPOSAL = {
    "components": [
        {
            "name": "Backend",
            "estimated_hours": 207.0,
            "estimated_eur": 10350,
            "unbudgeted": False,
            "references": ["B-1::C-1"],
        },
        {
            "name": "Driver Mobile App",
            "estimated_hours": 0.0,
            "estimated_eur": 0,
            "unbudgeted": True,
            "references": [],
        },
    ],
    "total_hours": 207.0,
    "total_eur": 10350,
}
VALIDATION = {
    "confidence": 0.5,
    "threshold": 0.6,
    "signals": {"low_confidence": True, "out_of_range": False, "no_precedent": True},
    "concerns": ["confidence 0.50 is below the threshold 0.60", "no comparable historical budget for: Driver Mobile App"],
    "components": [
        {"name": "Backend", "best_distance": 0.21, "band": "close", "score": 1.0},
        {"name": "Driver Mobile App", "best_distance": 0.407, "band": "none", "score": 0.0},
    ],
    "historical_band": {"min": 140.0, "max": 720.0, "low": 70.0, "high": 1080.0, "tolerance": 0.5},
}
PAUSED = {
    "estimation_id": "run-1",
    "status": "awaiting_human_review",
    "estimate": None,
    "validation": VALIDATION,
    "confidence": 0.5,
    "routing_trail": TRAIL,
    "review_payload": {
        "estimate": PROPOSAL,
        "components": [
            {"name": "Backend", "estimated_hours": 207.0, "band": "close", "best_distance": 0.21, "references": []},
            {
                "name": "Driver Mobile App",
                "estimated_hours": 0.0,
                "band": "none",
                "best_distance": 0.407,
                "references": [],
            },
        ],
    },
}


def test_routing_rows_translate_who_decided():
    trail = [*TRAIL[:4], step(5, "human_review_gate", "rule_fallback", "supervisor model call failed")]

    rows = routing_rows({"routing_trail": trail})

    assert rows[0] == {"Paso": 1, "Decidió": "regla", "Agente": "requirements_extractor", "Motivo": "r"}
    assert rows[4]["Decidió"] == "regla (fallo del modelo)"
    assert routing_rows({"routing_trail": TRAIL})[4]["Decidió"] == "modelo"


def test_component_rows_use_the_proposal_while_paused():
    rows = component_rows(PAUSED)

    assert [row["Componente"] for row in rows] == ["Backend", "Driver Mobile App"]
    assert rows[0] == {
        "Componente": "Backend",
        "Horas": 207.0,
        "€": 10350,
        "Referencias": "B-1::C-1",
        "Mejor distancia": 0.21,
        "Banda": "close",
        "Ajustado": "",
    }
    assert rows[1]["Banda"] == "none" and rows[1]["Referencias"] == "—"


def test_component_rows_mark_the_reviewer_adjustments():
    adjusted = {
        **PROPOSAL,
        "components": [
            PROPOSAL["components"][0],
            {**PROPOSAL["components"][1], "estimated_hours": 120.0, "estimated_eur": 6000, "adjusted_by_reviewer": True},
        ],
    }
    result = {**PAUSED, "status": "adjusted", "estimate": adjusted, "proposed_estimate": PROPOSAL}

    rows = component_rows(result)

    assert rows[1]["Horas"] == 120.0 and rows[1]["Ajustado"] == "sí (antes 0.0 h)"
    assert rows[1]["Mejor distancia"] == 0.407  # evidence from the validation, not from the payload


def test_signal_rows_explain_each_signal():
    rows = signal_rows(PAUSED)

    assert [(row["Señal"], row["Activa"]) for row in rows] == [
        ("Confianza baja", "sí"),
        ("Total fuera del rango histórico", "no"),
        ("Componentes sin precedente", "sí"),
    ]
    assert rows[0]["Detalle"] == "0.5 frente al umbral 0.6"
    assert rows[1]["Detalle"] == "rango 70-1080 h"
    assert rows[2]["Detalle"] == "Driver Mobile App"


def test_decision_body_keeps_only_changed_hours():
    hours = {"Driver Mobile App": 120.0, "Backend": 207.0}

    body = decision_body("adjust", " ana ", "", hours, PROPOSAL)

    assert body == {"action": "adjust", "reviewer": "ana", "comment": None, "component_hours": {"Driver Mobile App": 120.0}}
    assert decision_body("approve", "ana", "ok", hours, PROPOSAL) == {"action": "approve", "reviewer": "ana", "comment": "ok"}


def test_hours_input_max_is_the_api_cap_unless_the_proposal_is_above_it():
    assert hours_input_max(207.0) == 5000.0
    # The proposal adds a 15% contingency, so it can exceed the cap; the input must still show it.
    assert hours_input_max(5750.0) == 5750.0


def test_delivered_trace_id_skips_the_violate_run(tmp_path):
    def report(name, content, mtime):
        path = tmp_path / f"s14_multiagent_trace_{name}.json"
        path.write_text(content, encoding="utf-8")
        os.utime(path, (mtime, mtime))
        return path

    real = report("edge_case_claude-sonnet-5-5", json.dumps({"stored": {"estimation_id": "in-postgres"}}), 1)
    violate = report("edge_case_violate", json.dumps({"stored": {"estimation_id": "in-memory"}}), 3)
    broken = report("broken_x", "{", 2)

    assert delivered_trace_id([real, violate, broken]) == "in-postgres"  # newest readable non-violate
    assert delivered_trace_id([violate]) == ""


def test_path_dot_numbers_each_step():
    dot = path_dot({**PAUSED, "routing_trail": TRAIL})

    assert dot.startswith("digraph") and dot.rstrip().endswith("}")
    assert 'label="1"' in dot and 'label="5"' in dot
    assert "supervisor -> human_review_gate" in dot and "human_review_gate -> finalize" in dot
