"""Cliente Streamlit del estimador de software.

Cuatro modos:

- **Formulario** (sesión 04): formulario tipado que construye un ``EstimationRequest``
  y hace ``POST /estimate`` contra el servicio IA. El prompt se renderiza en el
  servidor desde una plantilla Jinja2 versionada.
- **Estimación conversacional** (sesión 05): sesión con ``session_id`` contra el servicio IA.
  Varios turnos sobre el mismo proyecto, adjuntos PDF/Word, y un panel lateral
  con el ``project_metadata`` (memoria) separado del historial.
- **Chat** (sesión 03): chat conversacional con streaming, que llama al LLM
  directamente con el system prompt CAG. Se conserva para no perder la entrega anterior.
- **Grafo LangGraph** (sesión 13): ``POST /estimate/graph`` para una estimación nueva o
  ``GET /estimate/graph/{estimation_id}`` para leer una ejecución guardada en Postgres;
  muestra el estado, el camino que siguió el grafo y el desglose por componente.

Ejecutar desde la raíz del proyecto:

    uv run streamlit run streamlit_app.py
"""

import json
import time
from pathlib import Path

import requests
import streamlit as st
from anthropic import Anthropic

from app.config import get_settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.graph.view import component_rows, es_number, graph_dot
from app.multiagent import view as multiagent_view
from app.prompts.loader import available_versions
from app.schemas import DetailLevel, OutputFormat, ProjectType
from app.service_token import service_headers
from app.services.llm_service import build_cag_system_prompt

MAX_TOKENS = 4000
REQUEST_TIMEOUT = 180
GRAPH_TIMEOUT = 300  # two model calls plus one search per component

ROOT = Path(__file__).resolve().parent
GRAPH_SAMPLE_TRANSCRIPT = ROOT / "data" / "course" / "session-12" / "sample_transcript_complex.txt"
GRAPH_TRACE_REPORT = ROOT / "reports" / "s13_graph_trace_sample_transcript_complex_claude-sonnet-5-5.json"

PROJECT_TYPE_LABELS = {
    ProjectType.WEB_SAAS: "SaaS web",
    ProjectType.MOBILE_APP: "App móvil",
    ProjectType.INTERNAL_TOOL: "Herramienta interna",
    ProjectType.DATA_PIPELINE: "Pipeline de datos",
}

DETAIL_LEVEL_LABELS = {
    DetailLevel.SUMMARY: "Resumen",
    DetailLevel.MEDIUM: "Medio",
    DetailLevel.DETAILED: "Detallado",
}

OUTPUT_FORMAT_LABELS = {
    OutputFormat.PHASES_TABLE: "Tabla por fases",
    OutputFormat.LINE_ITEMS: "Partidas por categoría",
    OutputFormat.NARRATIVE: "Narrativa",
}

st.set_page_config(page_title="Estimador de Software", page_icon="🧮", layout="wide")

settings = get_settings()

# Every call to the AI service carries X-Service-Token when one is configured (S15).
ai_service = requests.Session()
ai_service.headers.update(service_headers())

# No global stop without ANTHROPIC_API_KEY (S15): in Docker the interface is the
# public container and does not hold the LLM key. Only the free chat tab calls the
# model directly, and it shows its own notice.

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = None
if "last_estimation" not in st.session_state:
    st.session_state.last_estimation = None
if "last_fallback" not in st.session_state:
    st.session_state.last_fallback = None
if "conv_session_id" not in st.session_state:
    st.session_state.conv_session_id = None
if "conv_turns" not in st.session_state:
    st.session_state.conv_turns = []
if "conv_notice" not in st.session_state:
    st.session_state.conv_notice = None
# Cambiar este número da claves nuevas al texto y a los adjuntos, que así se
# vacían; los selectores conservan su valor entre turnos.
if "conv_form_nonce" not in st.session_state:
    st.session_state.conv_form_nonce = 0
if "graph_result" not in st.session_state:
    st.session_state.graph_result = None
if "multiagent_result" not in st.session_state:
    st.session_state.multiagent_result = None


def create_session(base_url: str) -> str | None:
    """POST /sessions. ``None`` si el servicio no responde."""
    try:
        response = ai_service.post(f"{base_url}/sessions", timeout=10)
        response.raise_for_status()
        return response.json()["session_id"]
    except requests.exceptions.RequestException:
        return None


def reset_conversation(base_url: str, notice: str | None = None) -> None:
    st.session_state.conv_session_id = create_session(base_url)
    st.session_state.conv_turns = []
    st.session_state.conv_notice = notice


def fetch_session_state(base_url: str, session_id: str, retry: bool = True) -> dict | None:
    """GET /sessions/{id}. Si la sesión ya no existe (backend reiniciado),
    crea una nueva, avisa y devuelve su estado. ``None`` si no hay servicio.
    """
    try:
        response = ai_service.get(f"{base_url}/sessions/{session_id}", timeout=10)
    except requests.exceptions.RequestException:
        return None
    if response.status_code == 404 and retry:
        reset_conversation(
            base_url,
            notice="La sesión anterior expiró (el servicio se reinició). Se ha creado una nueva.",
        )
        new_id = st.session_state.conv_session_id
        return fetch_session_state(base_url, new_id, retry=False) if new_id else None
    if not response.ok:
        return None
    return response.json()


def show_http_error(exc: requests.exceptions.HTTPError) -> None:
    """Un 400 de guardrail se explica como aviso; el resto, como error técnico."""
    try:
        detail = exc.response.json().get("detail", "")
    except Exception:  # noqa: BLE001
        detail = exc.response.text
    if exc.response.status_code == 400 and isinstance(detail, dict) and "message" in detail:
        st.warning(f"🛡️ {detail['message']}")
    else:
        st.error(f"El servicio devolvió {exc.response.status_code}: {detail}")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("Configuración")
    st.caption(f"Proveedor: `anthropic` · Modelo: `{settings.ANTHROPIC_MODEL}`")

    try:
        versions = available_versions()
    except Exception:  # noqa: BLE001
        versions = [settings.PROMPT_VERSION]

    prompt_version = st.selectbox(
        "Versión del prompt",
        versions,
        index=versions.index(settings.PROMPT_VERSION) if settings.PROMPT_VERSION in versions else 0,
        help="Selecciona la plantilla Jinja2 que renderizará el servicio.",
    )

    api_base_url = st.text_input("URL del servicio IA", settings.API_BASE_URL)

    conv_base_url = api_base_url.rstrip("/")
    if st.session_state.conv_session_id is None:
        st.session_state.conv_session_id = create_session(conv_base_url)

    st.divider()
    st.subheader("Memoria de la conversación")
    conv_state = (
        fetch_session_state(conv_base_url, st.session_state.conv_session_id)
        if st.session_state.conv_session_id
        else None
    )
    if conv_state is None:
        st.caption("Servicio no disponible: no se pudo crear la sesión.")
    else:
        st.caption(
            f"Sesión `{conv_state['session_id'][:8]}` · {conv_state['turn_count']} turnos en total"
        )
        st.metric(
            "Turnos en la ventana (historial)",
            f"{conv_state['history_turns']}/{conv_state['max_turns']}",
        )
        md = conv_state["project_metadata"]
        st.markdown("**project_metadata** (memoria, va en el system prompt)")
        st.table(
            {
                "Campo": ["Proyecto", "Equipo asumido", "Tecnologías", "Alcance acordado"],
                "Valor": [
                    md["project_name"] or "—",
                    f"{md['assumed_team_size']} personas" if md["assumed_team_size"] else "—",
                    ", ".join(md["mentioned_technologies"]) or "—",
                    md["agreed_scope"] or "—",
                ],
            }
        )
        st.caption(
            f"Tier: **{conv_state.get('last_resolved_tier', 'default')}** "
            f"({conv_state.get('last_tier_rule', 'default')})"
        )
        st.markdown(f"**Anclas** ({conv_state.get('anchors_count', 0)}) · nunca se olvidan")
        for anchor in conv_state.get("anchors", []):
            st.caption(f"`{anchor['rule']}` {anchor['user'][:120]}")
        with st.expander(f"Resumen acumulado ({conv_state.get('summary_chars', 0)} caracteres)"):
            st.write(conv_state.get("summary") or "Aún no hay resumen (empieza en el turno 7).")
    if st.button("Nueva conversación", use_container_width=True):
        reset_conversation(conv_base_url)
        st.rerun()

    st.divider()
    st.subheader("Última llamada")
    metrics = st.session_state.last_metrics
    if metrics:
        for label, value in metrics.items():
            st.metric(label, value)
    else:
        st.caption("Todavía no se ha realizado ninguna llamada.")

    st.divider()
    with st.expander("Contexto CAG del modo chat"):
        st.caption(f"{len(ESTIMATION_EXAMPLES)} ejemplos estáticos inyectados.")
        for i, example in enumerate(ESTIMATION_EXAMPLES, start=1):
            st.markdown(f"**Ejemplo {i}**")
            st.caption(example["meeting_summary"])

    if st.button("Limpiar conversación", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_metrics = None
        st.session_state.last_estimation = None
        st.session_state.last_fallback = None
        st.rerun()


st.title("🧮 Estimador de Software")

tab_form, tab_conv, tab_chat, tab_graph, tab_multiagent = st.tabs(
    [
        "Formulario tipado",
        "Estimación conversacional (sesión 06)",
        "Chat libre (sesión 03)",
        "Grafo LangGraph (sesión 13)",
        "Multi-agente (sesión 14)",
    ]
)


# --------------------------------------------------------------------------- #
# Modo formulario: contrato tipado contra el servicio IA
# --------------------------------------------------------------------------- #

with tab_form:
    st.caption(
        "Describe el proyecto y elige las opciones. El cliente envía un "
        "`EstimationRequest` al servicio, que renderiza el prompt versionado."
    )

    with st.form("estimation_form"):
        description = st.text_area(
            "Descripción del proyecto",
            height=200,
            placeholder=(
                "Plataforma web para que una red de gimnasios gestione altas de socios, "
                "reservas de clases y cobros mensuales…"
            ),
            help="Entre 20 y 20.000 caracteres.",
        )

        col1, col2, col3 = st.columns(3)
        project_type = col1.selectbox(
            "Tipo de proyecto",
            list(ProjectType),
            format_func=lambda x: PROJECT_TYPE_LABELS[x],
        )
        detail_level = col2.selectbox(
            "Nivel de detalle",
            list(DetailLevel),
            index=1,
            format_func=lambda x: DETAIL_LEVEL_LABELS[x],
        )
        output_format = col3.selectbox(
            "Formato de salida",
            list(OutputFormat),
            format_func=lambda x: OUTPUT_FORMAT_LABELS[x],
        )

        submitted = st.form_submit_button("Generar estimación", type="primary")

    if submitted:
        if len(description.strip()) < 20:
            st.error("La descripción debe tener al menos 20 caracteres.")
        else:
            payload = {
                "description": description.strip(),
                "project_type": project_type.value,
                "detail_level": detail_level.value,
                "output_format": output_format.value,
            }

            started = time.time()
            try:
                response = ai_service.post(
                    f"{api_base_url.rstrip('/')}/estimate",
                    json=payload,
                    params={"prompt_version": prompt_version},
                    timeout=REQUEST_TIMEOUT,
                )
                response.raise_for_status()
                data = response.json()
            except requests.exceptions.ConnectionError:
                st.error(
                    f"No se pudo conectar con el servicio en {api_base_url}. "
                    "Levántalo con `uv run uvicorn app.main:app --reload`."
                )
                data = None
            except requests.exceptions.HTTPError as exc:
                show_http_error(exc)
                data = None
            except Exception as exc:  # noqa: BLE001
                st.error(f"Error inesperado: {exc}")
                data = None

            if data:
                elapsed = time.time() - started
                st.session_state.last_estimation = data["text"]
                st.session_state.last_metrics = {
                    "Modelo": data["model"],
                    "Versión prompt": data["prompt_version"],
                    "Caché": "hit" if data["cached"] else "miss",
                    "Tiempo": f"{elapsed:.2f} s",
                }
                st.session_state.last_fallback = (
                    data["model"] if data.get("fallback_used") else None
                )
                st.rerun()

    if st.session_state.last_estimation:
        st.divider()
        if st.session_state.last_fallback:
            st.warning(
                f"El proveedor principal falló: esta respuesta la generó el "
                f"modelo de respaldo (`{st.session_state.last_fallback}`)."
            )
        st.markdown(st.session_state.last_estimation)


# --------------------------------------------------------------------------- #
# Modo conversación (sesión 05): memoria + adjuntos contra el servicio IA
# --------------------------------------------------------------------------- #

with tab_conv:
    st.caption(
        "Conversación de varios turnos sobre el mismo proyecto. El servicio guarda el "
        "historial (ventana deslizante) y extrae los hechos del proyecto al panel lateral."
    )
    if st.session_state.conv_notice:
        st.info(st.session_state.conv_notice)
        st.session_state.conv_notice = None

    for turn in st.session_state.conv_turns:
        with st.chat_message("user"):
            st.markdown(turn["transcript"])
            if turn["files"]:
                st.caption("📎 " + ", ".join(turn["files"]))
        with st.chat_message("assistant"):
            for warning in turn["warnings"]:
                st.warning(warning)
            if turn["fallback_used"]:
                st.warning(f"Respuesta generada por el modelo de respaldo (`{turn['model']}`).")
            result = turn.get("result")
            if result:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Horas", f"{result['total_hours_min']}–{result['total_hours_max']}")
                m2.metric(
                    "Coste (€)",
                    f"{turn['cost_min_eur']:,}–{turn['cost_max_eur']:,}".replace(",", "."),
                )
                m3.metric("Semanas", result["total_duration_weeks"])
                m4.metric("Confianza", f"{result['confidence_pct']}%")
            st.markdown(turn["text"])
            acb = turn.get("acb")
            if acb:
                decision = {"aceptar": "✅ aceptada", "sintetizar": "⚠️ con fallos pendientes",
                            "rehacer": "🔁 rehecha"}.get(acb["final_decision"], acb["final_decision"])
                with st.expander(f"Revisión del crítico — {decision} en {acb['iterations_run']} ronda(s)"):
                    st.table([
                        {
                            "Ronda": it["iteration"],
                            "Veredicto": it["critic_verdict"],
                            "Confianza del crítico": f"{it['critic_confidence']}%",
                            "Fallos": "\n".join(it["issues"]) or "—",
                            "Decisión del jefe": it["decision"],
                        }
                        for it in acb["iterations"]
                    ])
            st.caption(
                f"Turno {turn['turn']} · {turn['provider']} · `{turn['model']}` · "
                f"{turn['history_turns']} pares de historial enviados · {turn['elapsed']:.1f} s"
                f" · tier {turn.get('tier', '—')} ({turn.get('tier_rule', '—')})"
                f" · caché {turn.get('cache_hit_kind', 'none')}"
            )

    nonce = st.session_state.conv_form_nonce
    with st.form("conversation_form"):
        conv_transcript = st.text_area(
            "Mensaje / transcripción",
            height=150,
            placeholder="Proyecto Hotelia: portal de reservas para hoteles pequeños…",
            help="Entre 20 y 20.000 caracteres.",
            key=f"conv_transcript_{nonce}",
        )
        c1, c2, c3 = st.columns(3)
        conv_project_type = c1.selectbox(
            "Tipo de proyecto",
            list(ProjectType),
            format_func=lambda x: PROJECT_TYPE_LABELS[x],
            key="conv_project_type",
        )
        conv_detail_level = c2.selectbox(
            "Nivel de detalle",
            list(DetailLevel),
            index=1,
            format_func=lambda x: DETAIL_LEVEL_LABELS[x],
            key="conv_detail_level",
        )
        conv_output_format = c3.selectbox(
            "Formato de salida",
            list(OutputFormat),
            format_func=lambda x: OUTPUT_FORMAT_LABELS[x],
            key="conv_output_format",
        )
        conv_tier = st.selectbox(
            "Audiencia (tier)",
            ["auto", "executive", "pm", "developer", "default"],
            help="«auto» deja que el servicio la deduzca de la conversación.",
            key="conv_tier",
        )
        conv_files = st.file_uploader(
            "Adjuntos (PDF o Word, máx. 3 MB cada uno)",
            type=["pdf", "docx"],
            accept_multiple_files=True,
            key=f"conv_files_{nonce}",
        )
        conv_acb = st.checkbox(
            "Revisar con crítico (Actor-Critic-Boss)",
            key="conv_acb",
            help=(
                "Un segundo modelo audita la estimación y, si encuentra fallos graves, se "
                "rehace (máx. 2 rondas). Cuesta entre 1,5 y 3 veces más por turno."
            ),
        )
        conv_submitted = st.form_submit_button("Enviar turno", type="primary")

    if conv_submitted:
        sid = st.session_state.conv_session_id
        if not sid:
            st.error("No hay sesión: comprueba que el servicio IA está levantado.")
        elif len(conv_transcript.strip()) < 20:
            st.error("El mensaje debe tener al menos 20 caracteres.")
        else:
            files = [
                ("attachments", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                for f in conv_files or []
            ]
            started = time.time()
            data = None
            try:
                endpoint = "estimate-acb" if conv_acb else "estimate"
                spinner = (
                    "Estimando y revisando con el crítico (puede tardar el doble)…"
                    if conv_acb
                    else "Estimando (2 llamadas: estimación + extracción de memoria)…"
                )
                with st.spinner(spinner):
                    response = ai_service.post(
                        f"{conv_base_url}/sessions/{sid}/{endpoint}",
                        data={
                            "transcript": conv_transcript.strip(),
                            "project_type": conv_project_type.value,
                            "detail_level": conv_detail_level.value,
                            "output_format": conv_output_format.value,
                            "tier": conv_tier,
                        },
                        files=files or None,
                        timeout=REQUEST_TIMEOUT,
                    )
                if response.status_code == 404:
                    reset_conversation(
                        conv_base_url,
                        notice=(
                            "La sesión expiró (el servicio se reinició). "
                            "Se ha creado una nueva: pulsa «Enviar turno» de nuevo."
                        ),
                    )
                    st.rerun()
                response.raise_for_status()
                data = response.json()
            except requests.exceptions.HTTPError as exc:
                show_http_error(exc)
            except requests.exceptions.ConnectionError:
                st.error(f"No se pudo conectar con el servicio en {conv_base_url}.")
            except requests.exceptions.Timeout:
                st.error("El servicio tardó demasiado en responder.")

            if data:
                st.session_state.conv_turns.append(
                    {
                        "transcript": conv_transcript.strip(),
                        "files": [f.name for f in conv_files or []],
                        "elapsed": time.time() - started,
                        **data,
                    }
                )
                st.session_state.conv_form_nonce += 1
                st.rerun()


# --------------------------------------------------------------------------- #
# Modo chat: entrega de la sesión 03, con streaming
# --------------------------------------------------------------------------- #

with tab_chat:
    st.caption(
        "Chat conversacional con streaming. Llama al LLM directamente con el system "
        "prompt CAG, sin pasar por el servicio ni por el contrato tipado."
    )

    if not settings.ANTHROPIC_API_KEY:
        st.info("El modo chat requiere una ANTHROPIC_API_KEY.")
    else:
        client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        system_prompt = build_cag_system_prompt()

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        prompt = st.chat_input("Pega aquí la transcripción de la reunión...")

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                usage_holder = {}
                started = time.time()

                def stream_deltas():
                    with client.messages.stream(
                        model=settings.ANTHROPIC_MODEL,
                        max_tokens=MAX_TOKENS,
                        system=system_prompt,
                        messages=[
                            {
                                "role": "user",
                                "content": f"Transcripción de la reunión:\n\n{prompt}",
                            }
                        ],
                    ) as stream:
                        for text in stream.text_stream:
                            yield text
                        usage_holder["usage"] = stream.get_final_message().usage

                try:
                    full_response = st.write_stream(stream_deltas())
                except Exception as exc:  # noqa: BLE001
                    full_response = f"⚠️ Error al generar la estimación: {exc}"
                    st.error(full_response)

                elapsed = time.time() - started

            st.session_state.messages.append(
                {"role": "assistant", "content": full_response}
            )

            usage = usage_holder.get("usage")
            st.session_state.last_metrics = {
                "Modelo": settings.ANTHROPIC_MODEL,
                "Tokens entrada": usage.input_tokens if usage else "—",
                "Tokens salida": usage.output_tokens if usage else "—",
                "Tiempo": f"{elapsed:.2f} s",
            }
            st.rerun()


# --------------------------------------------------------------------------- #
# Grafo LangGraph (sesión 13): ejecución nueva o lectura desde el checkpointer
# --------------------------------------------------------------------------- #


def delivered_run_id() -> str:
    """estimation_id de la ejecución de la traza entregada, si el informe está en reports/."""
    try:
        return json.loads(GRAPH_TRACE_REPORT.read_text(encoding="utf-8"))["result"]["estimation_id"]
    except (OSError, ValueError, KeyError):
        return ""


def call_graph_api(method: str, url: str, **kwargs) -> dict | None:
    try:
        response = ai_service.request(method, url, timeout=GRAPH_TIMEOUT, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(
            f"No se pudo conectar con el servicio en {api_base_url}. Levántalo con "
            "`.venv\\Scripts\\python -m uvicorn app.main:app --reload`."
        )
    except requests.exceptions.HTTPError as exc:
        show_http_error(exc)
        if exc.response.status_code == 404:
            st.caption(
                "El servicio busca la ejecución en la base de datos de su DATABASE_URL: "
                "tiene que ser la misma en la que se guardó (estimator_s10 para la traza entregada)."
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Error inesperado: {exc}")
    return None


def render_graph_result(result: dict) -> None:
    status = result.get("status")
    estimate = result.get("estimate") or {}
    usage = result.get("usage") or {}

    head, ident = st.columns([1, 3], vertical_alignment="center")
    with head:
        if status == "validated":
            st.badge("validated", icon=":material/check_circle:", color="green")
        elif status == "needs_review":
            st.badge("needs_review", icon=":material/warning:", color="orange")
        else:
            st.badge("sin terminar", icon=":material/pending:", color="gray")
    ident.caption(f"estimation_id (= thread_id del checkpointer): `{result['estimation_id']}`")

    if result.get("review_note"):
        st.warning(result["review_note"], icon=":material/rate_review:")
    for error in result.get("errors", []):
        st.error(error)
    if result.get("pending_nodes"):
        st.info(
            f"La ejecución se detuvo antes de `{result['pending_nodes'][0]}`: "
            "el estado de los nodos terminados está guardado en Postgres."
        )

    components = estimate.get("components", [])
    budgeted = sum(not item["unbudgeted"] for item in components)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Horas", es_number(estimate["total_hours"], 1) if estimate else "—", border=True)
    m2.metric("Euros", f"{es_number(estimate['total_eur'])} €" if estimate else "—", border=True)
    m3.metric(
        "Componentes con histórico",
        f"{budgeted} / {len(result.get('components', []))}",
        help=f"Referencias a distancia ≤ {estimate.get('match_distance_max', '—')} cuentan; el resto no.",
        border=True,
    )
    m4.metric(
        "Coste del modelo",
        f"{es_number(usage.get('cost_usd', 0), 4)} $",
        help=(
            f"{usage.get('llm_calls', 0)} llamadas · {es_number(usage.get('input_tokens', 0))} tokens de entrada · "
            f"{es_number(usage.get('output_tokens', 0))} de salida"
        ),
        border=True,
    )

    st.markdown("**Camino del grafo en esta ejecución**")
    st.graphviz_chart(graph_dot(result), width="stretch")
    st.caption(
        "Azul: nodos ejecutados · naranja: revisión humana pendiente · rojo: nodo en el que se detuvo · "
        "discontinuo: arista condicional del Nivel 3."
    )

    st.markdown("**Desglose por componente**")
    rows = [
        {
            **row,
            "Horas": "—" if row["Horas"] is None else es_number(row["Horas"], 1),
            "Euros": "—" if row["Euros"] is None else f"{es_number(row['Euros'])} €",
        }
        for row in component_rows(result)
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "IDs de referencia": st.column_config.TextColumn(width="large"),
            "Consulta de búsqueda": st.column_config.TextColumn(width="large"),
        },
    )

    with st.expander(f"Requisitos extraídos ({len(result.get('requirements', []))})"):
        for number, requirement in enumerate(result.get("requirements", []), start=1):
            st.markdown(f"{number}. {requirement}")
    with st.expander("Llamadas al modelo"):
        st.dataframe(result.get("llm_calls", []), hide_index=True)
    with st.expander("Respuesta completa del servicio (JSON)"):
        st.json(result, expanded=False)
    st.caption(
        "La latencia por nodo y el árbol de spans están en la traza Logfire "
        "(`scripts/run_graph_s13.py` → `reports/s13_graph_trace_*.txt`)."
    )


with tab_graph:
    st.caption(
        "El flujo de estimación como grafo LangGraph: extracción de requisitos, componentes, "
        "búsqueda de presupuestos, estimación y validación. El estado se guarda en Postgres "
        "tras cada nodo, bajo el `estimation_id` de la ejecución."
    )
    graph_url = f"{api_base_url.rstrip('/')}/estimate/graph"
    source = st.radio(
        "Origen",
        ["Cargar una ejecución guardada", "Nueva estimación"],
        horizontal=True,
        label_visibility="collapsed",
        key="graph_source",
    )

    if source == "Cargar una ejecución guardada":
        with st.form("graph_load"):
            estimation_id = st.text_input(
                "estimation_id",
                value=delivered_run_id(),
                help="Por defecto, la ejecución de la traza entregada en reports/.",
            )
            load = st.form_submit_button("Cargar desde Postgres (sin coste)")
        if load and estimation_id.strip():
            with st.spinner("Leyendo el checkpoint..."):
                st.session_state.graph_result = call_graph_api("GET", f"{graph_url}/{estimation_id.strip()}")
    else:
        with st.form("graph_new"):
            sample = GRAPH_SAMPLE_TRANSCRIPT.read_text(encoding="utf-8") if GRAPH_SAMPLE_TRANSCRIPT.exists() else ""
            transcript = st.text_area("Transcripción de la reunión", value=sample, height=260)
            run = st.form_submit_button(
                "Estimar con el grafo", type="primary", help="Dos llamadas al modelo: unos céntimos por ejecución."
            )
        if run:
            if len(transcript.strip()) < 20:
                st.error("La transcripción debe tener al menos 20 caracteres.")
            else:
                with st.spinner("Ejecutando el grafo (dos llamadas al modelo y una búsqueda por componente)..."):
                    st.session_state.graph_result = call_graph_api("POST", graph_url, json={"transcript": transcript})

    if st.session_state.graph_result:
        st.divider()
        render_graph_result(st.session_state.graph_result)


# --------------------------------------------------------------------------- #
# Multi-agente (sesión 14): supervisor, agentes especialistas y revisión humana
# --------------------------------------------------------------------------- #

MULTIAGENT_SAMPLES = {
    "Caso límite del curso": ROOT / "data" / "course" / "session-14" / "sample_transcript_edge_case.txt",
    "Caso normal del curso": ROOT / "data" / "course" / "session-14" / "sample_transcript_happy_path.txt",
    "Texto libre": None,
}
MULTIAGENT_BADGES = {
    "validated": (":material/check_circle:", "green"),
    "awaiting_human_review": (":material/rate_review:", "orange"),
    "approved": (":material/verified:", "green"),
    "adjusted": (":material/edit:", "blue"),
    "rejected": (":material/block:", "red"),
    "failed": (":material/error:", "red"),
}
REVIEW_ACTIONS = {"approve": "Aprobar", "adjust": "Ajustar horas", "reject": "Rechazar"}


def delivered_multiagent_id() -> str:
    """estimation_id de la traza S14 más reciente en reports/ (sin la de --violate), si hay alguna."""
    return multiagent_view.delivered_trace_id((ROOT / "reports").glob("s14_multiagent_trace_*.json"))


def call_multiagent_api(method: str, url: str, *, conflict: str, **kwargs) -> dict | None:
    """Como call_graph_api, pero un 409 se explica con `conflict` en lugar de como un error."""
    try:
        response = ai_service.request(method, url, timeout=GRAPH_TIMEOUT, **kwargs)
        if response.status_code == 409:
            st.info(conflict, icon=":material/info:")
            return None
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(
            f"No se pudo conectar con el servicio en {api_base_url}. Levántalo con "
            "`.venv\\Scripts\\python -m uvicorn app.main:app --reload`."
        )
    except requests.exceptions.HTTPError as exc:
        show_http_error(exc)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Error inesperado: {exc}")
    return None


def render_review_form(result: dict, url: str) -> None:
    """Formulario del revisor de una estimación en pausa: llama a resume y guarda el resultado final."""
    estimation_id = result["estimation_id"]
    proposal = (result.get("review_payload") or {}).get("estimate") or {}
    st.markdown("**Revisión humana**")
    st.caption(
        "La ejecución está en pausa en `human_review_gate`, guardada en Postgres. Tu decisión la reanuda en el "
        "mismo `estimation_id`. Con «Ajustar horas» solo se envían los componentes cuyas horas cambies."
    )
    with st.form(f"multiagent_review_{estimation_id}"):
        reviewer = st.text_input("Revisor", max_chars=100)
        action = st.radio("Decisión", list(REVIEW_ACTIONS), format_func=REVIEW_ACTIONS.get, horizontal=True)
        comment = st.text_area("Comentario (opcional)", max_chars=2000, height=80)
        hours = {}
        columns = st.columns(2)
        for index, line in enumerate(proposal.get("components", [])):
            with columns[index % 2]:
                hours[line["name"]] = st.number_input(
                    line["name"] + ("  · sin precedente" if line["unbudgeted"] else ""),
                    min_value=0.0,
                    max_value=multiagent_view.hours_input_max(line["estimated_hours"]),
                    value=float(line["estimated_hours"]),
                    step=1.0,
                    key=f"multiagent_hours_{estimation_id}_{index}",
                )
        send = st.form_submit_button("Enviar la decisión y reanudar", type="primary")
    if not send:
        return
    body = multiagent_view.decision_body(action, reviewer, comment, hours, proposal)
    if not body["reviewer"]:
        st.error("Indica el nombre de quien revisa.")
        return
    if action == "adjust" and not body["component_hours"]:
        st.error("Con «Ajustar horas» cambia las horas de al menos un componente.")
        return
    with st.spinner("Reanudando la ejecución (finalize no llama al modelo)..."):
        resumed = call_multiagent_api(
            "POST",
            f"{url}/{estimation_id}/resume",
            json=body,
            conflict="Esta estimación ya estaba resuelta: se muestra su estado actual.",
        )
        if resumed is None:
            resumed = call_multiagent_api("GET", f"{url}/{estimation_id}", conflict="")
    if resumed:
        st.session_state.multiagent_result = resumed
        st.rerun()


def render_multiagent_result(result: dict, url: str) -> None:
    status = result.get("status")
    awaiting = status == "awaiting_human_review"
    validation = result.get("validation") or {}
    estimate = multiagent_view.shown_estimate(result)
    usage = result.get("usage") or {}

    head, ident = st.columns([1, 3], vertical_alignment="center")
    with head:
        icon, color = MULTIAGENT_BADGES.get(status, (":material/pending:", "gray"))
        st.badge(status or "sin terminar", icon=icon, color=color)
    ident.caption(f"estimation_id (= thread_id del checkpointer): `{result['estimation_id']}`")
    for error in result.get("errors", []):
        st.error(error)
    if result.get("pending_nodes") and not awaiting:
        st.info(
            f"La ejecución se detuvo antes de `{result['pending_nodes'][0]}`: "
            "el estado de los agentes terminados está guardado en Postgres."
        )

    confidence, threshold = validation.get("confidence"), validation.get("threshold")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Horas propuestas" if awaiting else "Horas",
        es_number(estimate["total_hours"], 1) if estimate else "—",
        border=True,
    )
    m2.metric("Euros", f"{es_number(estimate['total_eur'])} €" if estimate else "—", border=True)
    m3.metric(
        "Confianza",
        "—" if confidence is None else es_number(confidence, 2),
        delta=None if threshold is None else f"umbral {es_number(threshold, 2)}",
        delta_color="off",
        help="Parte de los componentes con una referencia histórica a distancia ≤ 0,36.",
        border=True,
    )
    m4.metric(
        "Coste del modelo",
        f"{es_number(usage.get('cost_usd', 0), 4)} $",
        help=(
            f"{usage.get('llm_calls', 0)} llamadas · {es_number(usage.get('input_tokens', 0))} tokens de entrada · "
            f"{es_number(usage.get('output_tokens', 0))} de salida"
        ),
        border=True,
    )
    proposed = result.get("proposed_estimate")
    decision = result.get("human_decision") or {}
    if decision:
        action = REVIEW_ACTIONS.get(decision.get("action"), decision.get("action"))
        text = f"Decisión de **{decision.get('reviewer')}**: {action}"
        if proposed:
            text += (
                f" · propuesta {es_number(proposed['total_hours'], 1)} h → "
                f"final {es_number(estimate['total_hours'], 1)} h"
            )
        if decision.get("comment"):
            text += f" · «{decision['comment']}»"
        st.success(text, icon=":material/how_to_reg:")

    st.markdown("**Señales de la validación**")
    st.dataframe(multiagent_view.signal_rows(result), hide_index=True)

    st.markdown("**Recorrido del supervisor**")
    st.dataframe(
        multiagent_view.routing_rows(result),
        hide_index=True,
        column_config={"Motivo": st.column_config.TextColumn(width="large")},
    )
    st.graphviz_chart(multiagent_view.path_dot(result), width="stretch")
    st.caption(
        "Cada arista numerada es una decisión del supervisor (azul: regla, naranja: el modelo) · "
        "naranja en la caja: revisión humana pendiente."
    )

    st.markdown("**Componentes**" + (" (propuesta en revisión)" if awaiting else ""))
    rows = [
        {
            **row,
            "Horas": es_number(row["Horas"], 1),
            "€": f"{es_number(row['€'])} €",
            "Mejor distancia": "—" if row["Mejor distancia"] is None else f"{row['Mejor distancia']:.3f}",
        }
        for row in multiagent_view.component_rows(result)
    ]
    st.dataframe(rows, hide_index=True)

    if awaiting:
        render_review_form(result, url)

    with st.expander(f"Requisitos extraídos ({len(result.get('requirements', []))})"):
        for number, requirement in enumerate(result.get("requirements", []), start=1):
            st.markdown(f"{number}. {requirement}")
    with st.expander("Llamadas al modelo"):
        st.dataframe(result.get("llm_calls", []), hide_index=True)
    with st.expander("Respuesta completa del servicio (JSON)"):
        st.json(result, expanded=False)
    st.caption(
        "La latencia por agente, la auditoría de la guardia y el árbol de spans están en la traza "
        "(`scripts/run_multiagent_s14.py` → `reports/s14_multiagent_trace_*.txt`)."
    )


with tab_multiagent:
    st.caption(
        "Un supervisor reparte el trabajo entre cuatro agentes especialistas, cada uno con su única tool. "
        "Si la validación levanta alguna señal (confianza baja, total fuera del rango histórico o "
        "componentes sin precedente), la estimación queda en pausa hasta que una persona la apruebe, "
        "la ajuste o la rechace."
    )
    multiagent_url = f"{api_base_url.rstrip('/')}/estimate/multiagent"
    multiagent_source = st.radio(
        "Origen",
        ["Cargar una ejecución guardada", "Nueva estimación"],
        horizontal=True,
        label_visibility="collapsed",
        key="multiagent_source",
    )

    if multiagent_source == "Cargar una ejecución guardada":
        with st.form("multiagent_load"):
            load_id = st.text_input(
                "estimation_id",
                value=delivered_multiagent_id(),
                help="Por defecto, la ejecución de la traza S14 más reciente en reports/.",
            )
            load = st.form_submit_button("Cargar desde Postgres (sin coste)")
        if load and load_id.strip():
            with st.spinner("Leyendo el checkpoint..."):
                st.session_state.multiagent_result = call_multiagent_api(
                    "GET", f"{multiagent_url}/{load_id.strip()}", conflict=""
                )
    else:
        sample_name = st.selectbox("Transcripción", list(MULTIAGENT_SAMPLES), key="multiagent_sample")
        sample_path = MULTIAGENT_SAMPLES[sample_name]
        with st.form("multiagent_new"):
            transcript = st.text_area(
                "Transcripción de la reunión",
                value=sample_path.read_text(encoding="utf-8") if sample_path and sample_path.exists() else "",
                height=260,
                key=f"multiagent_text_{sample_name}",
            )
            new_id = st.text_input(
                "estimation_id (opcional)",
                help="Letras, números, guion y guion bajo, hasta 64. Si se deja vacío, lo genera el servicio.",
            )
            run_agents = st.form_submit_button(
                "Estimar con el equipo de agentes",
                type="primary",
                help="Dos o tres llamadas al modelo: unos céntimos por ejecución.",
            )
        if run_agents:
            if len(transcript.strip()) < 20:
                st.error("La transcripción debe tener al menos 20 caracteres.")
            else:
                body = {"transcript": transcript}
                if new_id.strip():
                    body["estimation_id"] = new_id.strip()
                with st.spinner("El supervisor reparte el trabajo entre los agentes..."):
                    st.session_state.multiagent_result = call_multiagent_api(
                        "POST",
                        multiagent_url,
                        json=body,
                        conflict="Ese estimation_id ya tiene una ejecución: cárgala con «Cargar una ejecución guardada».",
                    )

    if st.session_state.multiagent_result:
        st.divider()
        render_multiagent_result(st.session_state.multiagent_result, multiagent_url)
