"""Session 13: what the Streamlit tab derives from a graph result (pure functions, no UI)."""

from app.graph.view import IDLE_EDGE, PENDING, REVIEW, TAKEN_EDGE, component_rows, es_number, graph_dot, run_path

FIVE = [
    "extract_requirements",
    "classify_components",
    "search_budgets",
    "generate_estimate",
    "validate_and_consolidate",
]


def result(**fields):
    return {"estimation_id": "abc", "status": None, "pending_nodes": [], **fields}


def edge(dot, source, target):
    return next(line for line in dot.splitlines() if line.strip().startswith(f"{source} -> {target} "))


def test_a_validated_run_went_through_the_five_nodes_and_ended():
    assert run_path(result(status="validated")) == (FIVE, None)


def test_a_run_that_needs_review_also_went_through_the_review_node():
    assert run_path(result(status="needs_review")) == ([*FIVE, "flag_for_review"], None)


def test_an_interrupted_run_stops_before_its_pending_node():
    assert run_path(result(pending_nodes=["classify_components"])) == (["extract_requirements"], "classify_components")


def test_the_diagram_highlights_the_branch_the_run_took():
    dot = graph_dot(result(status="needs_review"))

    assert TAKEN_EDGE in edge(dot, "validate_and_consolidate", "flag_for_review")
    assert IDLE_EDGE in edge(dot, "validate_and_consolidate", "END")
    assert all(part in dot for part in REVIEW)
    validated = graph_dot(result(status="validated"))
    assert TAKEN_EDGE in edge(validated, "validate_and_consolidate", "END")
    assert IDLE_EDGE in edge(validated, "validate_and_consolidate", "flag_for_review")


def test_the_diagram_marks_where_an_interrupted_run_stopped():
    dot = graph_dot(result(pending_nodes=["search_budgets"]))

    line = next(line for line in dot.splitlines() if line.strip().startswith("search_budgets ["))
    assert all(part in line for part in PENDING)
    assert IDLE_EDGE in edge(dot, "search_budgets", "generate_estimate")


def test_component_rows_join_the_classification_with_the_estimate():
    rows = component_rows(
        result(
            components=[
                {"name": "Backend", "category": "backend", "search_query": "orders backend"},
                {"name": "SAP", "category": "integration", "search_query": "SAP ERP integration"},
            ],
            estimate={
                "components": [
                    {"name": "Backend", "estimated_hours": 207.0, "estimated_eur": 10350, "unbudgeted": False, "references": ["B-1::C-1", "B-2::C-2"]},
                    {"name": "SAP", "estimated_hours": 0.0, "estimated_eur": 0, "unbudgeted": True, "references": []},
                ]
            },
        )
    )

    assert rows[0]["Horas"] == 207.0 and rows[0]["Referencias"] == 2 and rows[0]["Histórico"] == "con histórico"
    assert rows[0]["IDs de referencia"] == "B-1::C-1, B-2::C-2"
    assert rows[1]["Histórico"] == "sin histórico" and rows[1]["Categoría"] == "integration"


def test_component_rows_before_the_estimate_exists():
    rows = component_rows(result(components=[{"name": "Backend", "category": "backend", "search_query": "q"}]))

    assert rows[0]["Horas"] is None and rows[0]["Histórico"] == "sin calcular"


def test_spanish_number_format():
    assert es_number(15525) == "15.525"
    assert es_number(310.5, 1) == "310,5"
    assert es_number(0.014362, 4) == "0,0144"
