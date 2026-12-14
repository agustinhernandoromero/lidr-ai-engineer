# Estimador de Software: servicio IA + cliente

Servicio FastAPI que convierte una descripción de proyecto en una estimación técnica,
con prompts versionados en Jinja2 y un contrato tipado con el cliente.

> **Esta rama es la entrega del ejercicio previo a la sesión 15**: el sistema entero en Docker
> Compose, con la interfaz como único punto de entrada, el servicio IA fuera del alcance del host
> y un token de servicio entre ambos. Lo nuevo está justo debajo; el sistema multi-agente de la
> sesión 14, la instalación, la ejecución, los tests y lo construido en sesiones anteriores, a
> continuación.

## Sesión 15: dockerización y frontera de seguridad

```bash
cp .env.example .env      # claves del LLM y AI_SERVICE_TOKEN
docker compose up -d --build
```

Interfaz en <http://localhost:3000>. Arranque, las 5 comprobaciones y limitaciones en
[`docs/deployment-local.md`](docs/deployment-local.md); traza real de las comprobaciones en
[`reports/s15_compose_run.txt`](reports/s15_compose_run.txt).

| Pieza | Qué hace |
|---|---|
| `docker-compose.yml` | `web` (Streamlit), `ai-service`, `postgres` (pgvector) y `redis`. Solo `web` publica puerto (3000); `depends_on` espera a que cada dependencia esté sana |
| `docker-compose.dev.yml` | Override local: vuelve a publicar el 8000 y el 5432 para Swagger, uvicorn y pytest desde el host |
| `app/service_token.py` | Middleware `X-Service-Token` para toda la app salvo `/health` y `/docs`; `compare_digest`; apagado si `AI_SERVICE_TOKEN` está vacío |
| `docker-entrypoint.sh` | Aplica `alembic upgrade head` antes de arrancar y hace `exec` del comando (PID 1, `docker stop` limpio) |
| `Dockerfile` | La misma imagen sirve el servicio IA y la interfaz; esta no recibe las claves del LLM |

Streamlit hace de backend de negocio: este proyecto no tiene capa Rails. La pestaña "Chat libre
(sesión 03)" llamaba a Anthropic directamente desde la interfaz, así que en Docker queda
desactivada: la clave del LLM vive solo en el servicio IA.

## Sesión 14: sistema multi-agente con supervisor y revisión humana

El grafo de la sesión 13 sigue siempre el mismo camino y, si la estimación tiene huecos, solo
puede marcarla `needs_review` y terminar. Aquí el trabajo se reparte entre cuatro agentes con una
responsabilidad y unas herramientas cada uno, y un supervisor decide en cada paso quién actúa.
Cuando la estimación no es fiable, la ejecución se detiene con `interrupt()` hasta que una persona
la aprueba, la ajusta o la rechaza. La pausa queda en el checkpointer de Postgres, así que la
reanudación puede llegar en otra petición o después de reiniciar el servicio.

```
START → supervisor ──▶ requirements_extractor ──┐
          ▲   ├──────▶ budget_searcher ─────────┤   cada especialista devuelve
          │   ├──────▶ estimate_generator ──────┤   Command(goto="supervisor")
          │   └──────▶ coherence_validator ─────┤
          └─────────────────────────────────────┘
supervisor ──▶ human_review_gate ── sin señales ─────────────────────────▶ finalize → END  (validated)
                                 └─ con señales: interrupt() ··· resume ──▶ finalize → END  (approved | adjusted | rejected)
```

**Por qué un supervisor híbrido.** Casi todo el recorrido son precondiciones: sin requisitos no
se busca, sin búsqueda no se estima, sin estimación no se valida. Eso lo deciden reglas, sin coste
y con tests. El modelo solo entra en el único punto con juicio: hay señales y aún cabe una segunda
búsqueda, ¿merece la pena repetirla con otra redacción o se pasa ya a revisión? Que el modelo
decidiera cada salto costaría unos 0,02 $ y 10-15 s más por ejecución para elegir lo que ya fijan
las reglas; con solo reglas, el sistema sería el grafo de la sesión 13 escrito con `Command`.

| Agente | Qué hace | Herramienta concedida | Llamadas al LLM |
|---|---|---|---|
| `supervisor` | Elige el siguiente agente (reglas y, en un punto, el modelo) | ninguna | 0 o 1 |
| `requirements_extractor` | Requisitos y componentes (prompts de la sesión 13 más una `alternative_query` por componente) | ninguna | 2 |
| `budget_searcher` | 1.ª ronda: la consulta de cada componente. 2.ª ronda: la `alternative_query`, solo para los componentes sin referencia a 0,36 o menos | `search_budgets` (lectura) | 0 |
| `estimate_generator` | `calculate_estimate` con las referencias a 0,36 o menos de todas las rondas, sin repetir id | `calculate_estimate` (cálculo puro) | 0 |
| `coherence_validator` | `validate_estimate`: confianza, señales y motivos | `validate_estimate` (lectura) | 0 |
| `human_review_gate` | Pausa con `interrupt()` si hay alguna señal; al reanudar, guarda la decisión (la ruta `resume` la valida antes de reanudar) | ninguna | 0 |
| `finalize` | Aplica la decisión y fija el estado final | ninguna | 0 |

Las concesiones están en `AGENT_TOOL_GRANTS` (`app/multiagent/security.py`). Al compilar el grafo y
al arrancar el servicio, `verify_tool_grants` comprueba que ningún agente está cableado a una
herramienta que no tiene concedida; si lo está, el servicio no arranca.

**Reglas del supervisor**, en este orden; manda la primera que se cumple:

1. 12 decisiones de enrutado: `finalize` con estado `failed`.
2. Un especialista ha fallado: `finalize`.
3. No hay requisitos: `requirements_extractor`.
4. No se ha buscado: `budget_searcher`.
5. La estimación falta o es anterior a la última búsqueda: `estimate_generator`.
6. La validación falta o es anterior a la última búsqueda: `coherence_validator`.
7. La validación no levanta ninguna señal: `human_review_gate`, que no pausa.
8. Hay señales y no cabe otra búsqueda (ya van 2 rondas, o ningún componente sin referencia tiene
   una alternativa sin probar): `human_review_gate`.

Si no se cumple ninguna, decide el modelo (Sonnet 5.5, salida JSON por esquema) entre
`budget_searcher` y `human_review_gate`. Ve un resumen del estado con recuentos, distancias,
señales y motivos, sin la transcripción ni los requisitos. Si la llamada falla o la respuesta no
cumple el esquema, la ejecución va a revisión humana (`rule_fallback`). Cada decisión queda en
`routing_trail` (paso, agente, motivo y quién decidió) y es un span `supervisor.route`.

**Señales.** `validate_estimate` (`app/agent/tools.py`) es determinista:

| Señal | Cuándo salta |
|---|---|
| `low_confidence` | La confianza (fracción de componentes con alguna referencia a 0,36 o menos) es menor que 0,6 (`HITL_CONFIDENCE_THRESHOLD`) |
| `out_of_range` | El total cae fuera del rango histórico ampliado un 50 % (`HITL_BAND_TOLERANCE`). Los 17 presupuestos del corpus suman entre 140 y 720 h, así que el rango es 70-1080 h |
| `no_precedent` | Algún componente no tiene ninguna referencia a 0,36 o menos |

Con cualquier señal, la ejecución pausa. La calibración se hizo antes de escribir el código, con
el grafo de la sesión 13 sobre las dos transcripciones del curso (0,0299 $). Con una primera
fórmula que daba 0,6 a una referencia de la banda 0,30-0,36, pausaban los dos casos: el normal se
quedaba en 0,48 con 4 de 5 componentes cubiertos. Con la cobertura, el caso límite da 0,40 (4 de
10) y el normal 0,80. El normal sigue pausando, pero solo por `no_precedent`: la integración con
SAP no tiene precedente en el corpus (mejor distancia 0,383, y ninguna de tres redacciones
alternativas baja de 0,372).

**Contrato.** Misma petición y misma respuesta que `/estimate/agent` y `/estimate/graph`, con estos
campos más: `confidence`, `validation`, `review_payload`, `routing_trail`, `human_decision` y
`proposed_estimate`.

| Ruta | Qué hace | Respuestas |
|---|---|---|
| `POST /api/v1/estimate/multiagent` | Lanza una ejecución (`transcript` y, opcional, `estimation_id`) | 200; 409 si el `estimation_id` ya tiene ejecución; 502 si falla una herramienta o el modelo (nombra el agente y la herramienta); 503 sin checkpointer |
| `POST /api/v1/estimate/multiagent/{id}/resume` | Decisión del revisor | 200; 404; 409 si la ejecución no está en pausa; 422 si la decisión no es válida |
| `GET /api/v1/estimate/multiagent/{id}` | Lee la ejecución desde el checkpointer | 200; 404 |

| `status` | Significado |
|---|---|
| `validated` | Sin señales: no hizo falta revisión |
| `awaiting_human_review` | En pausa. `review_payload` lleva la estimación propuesta, los motivos, cada componente con su banda y sus referencias, y el rango histórico |
| `approved` · `adjusted` · `rejected` | Decisión del revisor. Con `adjust`, `component_hours` cambia las horas de los componentes que se nombran (entre 0 y 5000 h cada uno; fuera de ese rango, 422) |
| `failed` | Acción denegada por la guardia o límite de 12 decisiones |

```bash
curl -X POST localhost:8000/api/v1/estimate/multiagent \
     -H "Content-Type: application/json" -d '{"transcript": "..."}'
# {"estimation_id": "...", "status": "awaiting_human_review", "review_payload": {...}, ...}
curl -X POST localhost:8000/api/v1/estimate/multiagent/<estimation_id>/resume \
     -H "Content-Type: application/json" \
     -d '{"action": "adjust", "reviewer": "ana", "component_hours": {"HSM key management": 140}}'
# {"status": "adjusted", "estimate": {...}, "proposed_estimate": {...}, "human_decision": {...}, ...}
curl localhost:8000/api/v1/estimate/multiagent/<estimation_id>   # la misma, desde Postgres
```

**Nivel 3: guardia y auditoría.** Cada agente recibe un `ScopedTools` que solo ejecuta sus
herramientas. Antes de cada llamada, `guard_action` comprueba, por este orden, el privilegio del
agente sobre la herramienta, que el `estimation_id` de la acción es el de la ejecución en curso
(una `ContextVar` que fija cada petición) y los argumentos: consulta de 1 a 500 caracteres, al
menos un componente, horas de referencia entre 0 y 5000 y total no negativo. Una acción denegada
no se ejecuta y deja la ejecución en `failed` con el motivo. Cada acción, permitida o no, emite un
evento `agent_action` de structlog (logger `app.multiagent.audit`) con el agente, la herramienta,
su riesgo, los argumentos y el resultado resumidos, `estimation_id` y `duration_ms`; las
denegadas, además, `action_denied`. La decisión del revisor va al mismo log: `finalize` emite
`human_decision` con el revisor, la acción, el estado final, las horas cambiadas, el comentario y
el total antes y después.

Para ver una denegación dentro de una ejecución completa, `--violate` ejecuta el script con los
dobles de los tests (modelo guionizado, búsquedas enlatadas y checkpointer en memoria, sin llamadas
a APIs ni base de datos) detrás de los mismos endpoints. El clasificador guionizado escribe una
consulta de 551 caracteres para el segundo componente: la primera búsqueda se ejecuta, la guardia
deniega la segunda antes de llegar a la herramienta y la ejecución termina en `failed` con el
motivo. Traza en
[`reports/s14_multiagent_trace_sample_transcript_edge_case_violate.txt`](reports/s14_multiagent_trace_sample_transcript_edge_case_violate.txt).

**Cómo ejecutarlo.** Con Postgres publicado en el 5432 (`docker-compose.dev.yml`, ver [Con Docker](#con-docker)) y el corpus del curso cargado (en Windows,
psycopg necesita el bucle Selector):

```bash
DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_s10 \
    uv run uvicorn app.main:app --loop asyncio:SelectorEventLoop
DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_s10 \
    python scripts/run_multiagent_s14.py data/course/session-14/sample_transcript_edge_case.txt \
    --decision adjust --unbudgeted-hours 140 --reviewer s14-script                  # traza en reports/
python scripts/run_multiagent_s14.py data/course/session-14/sample_transcript_edge_case.txt \
    --violate                                                    # denegación de la guardia, $0
```

En el cliente Streamlit, la pestaña **Multi-agente (sesión 14)** lanza una estimación (caso
límite, caso normal o texto libre) o carga una guardada por su `estimation_id`. Muestra el
estado, la confianza frente al umbral, las señales, el recorrido del supervisor con quién decidió
cada paso, los componentes y el camino. Con la ejecución en pausa, muestra el formulario del
revisor: nombre, acción, comentario y horas por componente.

| Pieza | Qué hace |
|---|---|
| `app/multiagent/state.py` | `MultiAgentState` (amplía el estado de la sesión 13) y `MultiAgentContext` |
| `app/multiagent/agents.py` | Los cuatro especialistas y sus prompts (`multiagent-v1`) |
| `app/multiagent/supervisor.py` | Reglas, resumen del estado para el modelo y la llamada con su fallback |
| `app/multiagent/review.py` | Cuándo pausar, `review_payload`, `interrupt()`, validación de la decisión y `finalize` |
| `app/multiagent/security.py` | Concesiones por agente, `guard_action`, `ScopedTools` y eventos de auditoría |
| `app/multiagent/build.py` | Siete nodos y dos aristas fijas (`START → supervisor`, `finalize → END`); el resto, con `Command` |
| `app/multiagent/trace.py` · `view.py` | Traza legible y lo que enseña la pestaña de Streamlit |
| `app/agent/tools.py` | `validate_estimate`, la herramienta nueva |
| `app/db/repository.py` | `historical_project_totals()`: horas totales de cada presupuesto del corpus |
| `app/graph/checkpointer.py` | Un solo saver de Postgres para el grafo de la sesión 13 y el multi-agente |
| `app/routers/multiagent.py` | Las tres rutas |
| `scripts/run_multiagent_s14.py` | Ejecución, revisión y traza en `reports/` (`.txt`, `.json` y auditoría en `.jsonl`); con `--violate`, la denegación |
| `data/course/session-14/` | Transcripciones del curso: caso límite y caso normal |

**Resultado** con `sample_transcript_edge_case.txt` (Sonnet 5.5, effort medium). La ejecución
pausa con confianza 0,455 (5 de 11 componentes con referencia) y las señales `low_confidence` y
`no_precedent`. El revisor ajusta los 6 componentes sin precedente a 140 h cada uno, la mediana de
los 60 componentes del corpus, y la estimación pasa de 810,6 a 1650,6 h (`adjusted`). Son 3
llamadas, con 4440 tokens de entrada y 1419 de salida: 0,0231 $. La reanudación no llama al modelo,
y la lectura desde Postgres devuelve el mismo resultado. Traza completa en
[`reports/s14_multiagent_trace_sample_transcript_edge_case_claude-sonnet-5-5.txt`](reports/s14_multiagent_trace_sample_transcript_edge_case_claude-sonnet-5-5.txt)
y auditoría (21 acciones de los agentes, todas permitidas, y la decisión del revisor) en
[`reports/s14_audit_sample_transcript_edge_case_claude-sonnet-5-5.jsonl`](reports/s14_audit_sample_transcript_edge_case_claude-sonnet-5-5.jsonl).

| Paso | Decide | Agente | Motivo |
|---|---|---|---|
| 1-4 | regla | extractor, buscador, generador, validador | Precondiciones |
| 5 | modelo | `budget_searcher` | La interfaz multilingüe, la gestión de usuarios y SOC2 son trabajo habitual de consultoría que otra redacción podría encontrar (distancias 0,367-0,40) |
| 6-7 | regla | generador, validador | La estimación y la validación son anteriores a la segunda búsqueda |
| 8 | regla | `human_review_gate` | Hay señales y no cabe otra búsqueda |

La segunda ronda (6 búsquedas con la `alternative_query`) no encuentra nada a 0,36 o menos: lo más
cerca es SOC2, a 0,367. La confianza sigue en 0,455 y la propuesta en 810,6 h. Los seis componentes
sin precedente (enlace QKD, interfaz multilingüe, login por iris, HSM, gestión de usuarios y SOC2)
llegan al revisor a 0 h.

| Pieza | ms | % de la ejecución |
|---|---|---|
| `requirements_extractor` (2 llamadas) | 11.190 | 55,6 |
| `budget_searcher` (11 + 6 búsquedas en serie) | 6.031 | 30,0 |
| Supervisor (8 decisiones, 1 llamada al modelo) | 2.488 | 12,4 |
| `estimate_generator`, `coherence_validator` y `human_review_gate` | 41 | 0,2 |
| Checkpointer entre agentes (52 consultas) | 32 | 0,2 |
| **Ejecución hasta la pausa** | **20.111** | **100** |

Frente al grafo de la sesión 13 (2 llamadas), el multi-agente añade una llamada del supervisor de
unos 0,003 $, solo cuando hay que decidir si repetir la búsqueda. La segunda ronda no llama al
LLM: cuesta 6 embeddings de consulta y unos 2 s. La reanudación tarda 122 ms.

**Diferencias con la solución del curso.** En el esqueleto del curso, el modelo decide cada salto
y unos frenos deterministas filtran sus decisiones; aquí solo decide donde hay juicio (ver "Por qué
un supervisor híbrido"). La confianza es la cobertura, sin la confianza que se autoinforma el
modelo, y `no_precedent` salta con un solo componente sin referencia: por eso el caso normal
pausa por SAP. Como en las sesiones 12 y 13, los agentes llaman a la Messages API de Anthropic en
lugar de la Responses API de OpenAI.

**Límites.**

- El 409 por `estimation_id` repetido no es atómico: se comprueba en el checkpointer antes de
  lanzar la ejecución, y dos peticiones simultáneas con el mismo id pasarían las dos.
- Una ejecución en pausa espera sin límite de tiempo. Qué hacer con las que nadie reanuda
  (caducarlas, recordarlas, reasignarlas) es una política de negocio que no está implementada.
- `finalize` no vuelve a validar el total que fija el revisor: su decisión es la última palabra.
  En la traza, las 1650,6 h superan el máximo del rango histórico (1080 h).
- Los componentes que ajusta el revisor conservan la marca `unbudgeted`, porque siguen sin
  referencia histórica. La traza los muestra como `UNBUDGETED` junto a las horas del revisor.
- Los dos grafos comparten el checkpointer y el `estimation_id` es el `thread_id`, sin prefijo por
  grafo. No chocan al escribir: la sesión 13 genera sus propios uuid y la ruta multi-agente
  responde 409 a un id ya usado. Pero `GET /api/v1/estimate/graph/{id}` no distingue el id de una
  ejecución multi-agente: si está en pausa responde 200 con `status` vacío, y si ha terminado da 500,
  porque `approved`, `adjusted`, `rejected` y `failed` no están en el contrato de la sesión 13.

## Sesión 13: el flujo de estimación como grafo de LangGraph

El agente de la sesión 12 decide en cada vuelta qué herramienta llamar. Aquí el mismo flujo pasa
a ser un grafo explícito (`StateGraph`): cinco nodos con una responsabilidad cada uno, un estado
tipado que todos leen y actualizan, y aristas que dicen qué va después de qué. El contrato no
cambia: el servicio recibe una transcripción y devuelve una estimación estructurada con su
`status`.

```
START → extract_requirements → classify_components → search_budgets → generate_estimate
      → validate_and_consolidate ── validated ─────────────────────────▶ END
                                 └─ needs_review → flag_for_review ────▶ END
```

| Nodo | Qué hace |
|---|---|
| `extract_requirements` | Una llamada al LLM con salida JSON por esquema: los requisitos de la transcripción, una frase en inglés cada uno |
| `classify_components` | Una llamada al LLM: agrupa los requisitos en componentes con categoría y una consulta en inglés para la búsqueda |
| `search_budgets` | Una búsqueda por componente, una detrás de otra, con la herramienta `search_budgets` de la sesión 12. Una búsqueda que falla queda anotada en `errors` y el flujo sigue |
| `generate_estimate` | `calculate_estimate` de la sesión 12 (mediana más un 15 %) con las referencias a distancia coseno de 0,36 o menos |
| `validate_and_consolidate` | Determinista: `validated` si todos los componentes tienen referencias, el total es mayor que 0 y no hubo errores; si no, `needs_review` con los motivos |
| `flag_for_review` | Final de la rama `needs_review` (arista condicional): la nota para quien revisa la estimación |

**Estado.** `EstimationState` es un `TypedDict`. `budget_matches`, `errors` y `llm_calls` son
acumuladores (`Annotated[list, operator.add]`); el resto se sobrescribe. Guarda datos ya
destilados (ids, horas, distancias), porque se serializa en cada checkpoint. El cliente de
Anthropic y la búsqueda llegan a los nodos como `context` de LangGraph, fuera del estado.

**Persistencia.** `AsyncPostgresSaver` sobre el mismo Postgres de pgvector, en su propio esquema
`langgraph` (fuera de las tablas que compara Alembic). El `estimation_id` de cada ejecución es su
`thread_id`, y `GET /api/v1/estimate/graph/{estimation_id}` lee la ejecución desde el checkpoint.
Si un nodo falla, el estado de los nodos terminados queda guardado. En Windows, psycopg no funciona
con el bucle Proactor: uvicorn con `--reload` (que ya usa el Selector) o con
`--loop asyncio:SelectorEventLoop`.

**Observabilidad.** Logfire sobre OpenTelemetry con `send_to_logfire=False`: no sale nada del
proceso. Instrumenta FastAPI, asyncpg (búsqueda), psycopg (checkpointer), httpx (embeddings de
Gemini) y Anthropic. El span `graph run {thread_id}` lleva `status` y `llm_cost_usd`, y debajo hay
un span por nodo.

Con Postgres publicado en el 5432 (`docker-compose.dev.yml`, ver [Con Docker](#con-docker)) y el corpus del curso cargado:

```bash
DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_s10 \
    python scripts/run_graph_s13.py data/course/session-12/sample_transcript_complex.txt   # traza en reports/
curl -X POST localhost:8000/api/v1/estimate/graph \
     -H "Content-Type: application/json" -d '{"transcript": "..."}'                    # estimación + status
curl localhost:8000/api/v1/estimate/graph/<estimation_id>                              # la misma, desde Postgres
```

En el cliente Streamlit, la pestaña **Grafo LangGraph (sesión 13)** lanza una estimación o carga
una guardada por su `estimation_id`, y muestra el estado, el camino que siguió el grafo y el
desglose por componente.

| Pieza | Qué hace |
|---|---|
| `app/graph/state.py` | `EstimationState` con sus reductores y `GraphContext` (dependencias de la ejecución) |
| `app/graph/nodes.py` | Los nodos, la función de enrutado y los prompts (`graph-v1`) |
| `app/graph/build.py` | Nodos, aristas y arista condicional; compila con el checkpointer |
| `app/graph/checkpointer.py` | Pool de psycopg, esquema `langgraph` y `setup()`; se abre en la primera petición |
| `app/graph/trace.py` | Recoge los spans en memoria y los escribe como traza legible |
| `app/graph/view.py` | Lo que enseña la pestaña de Streamlit: camino recorrido, diagrama y filas |
| `app/routers/graph.py` | `POST /api/v1/estimate/graph` y `GET /api/v1/estimate/graph/{estimation_id}` |
| `app/observability.py` | `configure_tracing`: Logfire y las instrumentaciones |
| `scripts/run_graph_s13.py` | Petición dentro del proceso, lectura desde Postgres y traza en `reports/` (`.txt` y `.json`) |

**Resultado** con `sample_transcript_complex.txt` (Sonnet 5.5, effort medium): `needs_review`,
2 llamadas, 2.966 tokens de entrada y 843 de salida, 0,0144 $. La lectura desde Postgres devuelve
el mismo resultado. Traza completa en
[`reports/s13_graph_trace_sample_transcript_complex_claude-sonnet-5-5.txt`](reports/s13_graph_trace_sample_transcript_complex_claude-sonnet-5-5.txt).

| Componente | Referencias | Horas | Euros |
|---|---|---|---|
| Backend de negocio y API | 5 | 207,0 | 10.350 |
| Integración con SAP | 2 | 103,5 | 5.175 |
| App móvil de repartidores | 0 | sin presupuesto | sin presupuesto |
| Panel de analítica | 0 | sin presupuesto | sin presupuesto |
| **Total (parcial)** | | **310,5** | **15.525** |

| Nodo | ms | % de la ejecución |
|---|---|---|
| `extract_requirements` | 5.248 | 50,7 |
| `classify_components` | 3.293 | 31,8 |
| `search_budgets` (4 búsquedas en serie) | 1.570 | 15,2 |
| `generate_estimate`, `validate_and_consolidate`, `flag_for_review` | 3 | 0,0 |
| Checkpointer entre nodos (22 consultas) | 31 | 0,3 |
| **Ejecución completa** | **10.344** | **100** |

Las dos llamadas al LLM son el 82,5 % del tiempo. `search_budgets` hace cuatro búsquedas
independientes en serie (unos 0,3 s de embedding y 50 ms de SQL cada una). Escribir los
checkpoints cuesta 31 ms en total, porque el estado es pequeño. Frente al agente de la sesión 12
(4 llamadas, 0,078 $), el grafo hace 2 llamadas y cuesta un 82 % menos, pero pierde el criterio
del modelo sobre las referencias. El umbral fijo de 0,36 acepta para SAP dos componentes a 0,346 y
0,356, y deja el panel de analítica sin presupuesto porque su mejor referencia (`DASH-004`) está a
0,362. La validación lo marca `needs_review` con el motivo.

El esqueleto del curso usa la Responses API de OpenAI y `instrument_httpx`. Como en la sesión 12,
los nodos llaman a la Messages API de Anthropic. `anthropic` 1.x va sobre `httpx2`, así que las
llamadas a Claude se trazan con `instrument_anthropic` en lugar de `instrument_httpx`.

## Sesiones anteriores

### Sesión 12: agente de estimación construido a mano

El pipeline fijo (reformular, recuperar, generar) hace una sola búsqueda. Una transcripción con
varios componentes que no tienen nada que ver entre sí necesita una búsqueda por componente, y
cuántas hacen falta depende de lo que diga la transcripción. El agente decide eso en tiempo de
ejecución: es un bucle escrito a mano (sin framework ni el tool runner del SDK) sobre la Messages
API de Anthropic, con dos herramientas.

| Herramienta | Qué hace |
|---|---|
| `search_budgets(query, filters)` | Envuelve `retrieve()` de la sesión 10 (híbrida, sin reranking). Devuelve hasta 5 componentes históricos con `estimated_hours`, sector, año, stack y distancia coseno. Filtros opcionales por sector, años y tecnología sobre los metadatos |
| `calculate_estimate(components)` | Python determinista, sin LLM: mediana de las horas de referencia más un 15 % de contingencia por componente, con horas y euros por componente y total (`HOURLY_RATE_EUR`). Un componente sin referencias vale 0 h y sale marcado `unbudgeted` |

En cada vuelta, `app/agent/loop.py` llama al modelo con razonamiento adaptativo (resúmenes
visibles, `display: "summarized"`) y el `effort` configurado. Si el modelo devuelve `tool_use`, el
bucle valida cada entrada con pydantic, ejecuta la herramienta y devuelve el resultado como
`tool_result` con el mismo `tool_use_id` (los fallos, con `is_error`). El turno del asistente se
reenvía sin tocar. El bucle termina cuando el modelo responde sin pedir herramientas (`end_turn`),
cuando rechaza o corta la respuesta, o al llegar a `AGENT_MAX_STEPS` llamadas. La traza guarda en
cada paso el razonamiento, cada acción con sus argumentos y la observación.

Con Postgres publicado en el 5432 (`docker-compose.dev.yml`, ver [Con Docker](#con-docker)) y el corpus del curso cargado:

```bash
python scripts/run_agent_s12.py data/course/session-12/sample_transcript_complex.txt   # traza en reports/
curl -X POST localhost:8000/api/v1/estimate/agent \
     -H "Content-Type: application/json" -d '{"transcript": "..."}'                  # estimación + traza
```

| Pieza | Qué hace |
|---|---|
| `app/agent/tools.py` | Esquemas JSON de las herramientas (`strict: true`), validación de entradas y ejecución |
| `app/agent/loop.py` | Bucle manual, prompt de sistema (`agent-v3`), tope de pasos, tokens y coste por llamada |
| `app/agent/trace.py` | Traza en texto: `STEP n` con `reasoning`, `action` y `observation` |
| `app/routers/agent.py` | `POST /api/v1/estimate/agent`: recibe la transcripción y devuelve la estimación, la traza y el uso |
| `scripts/run_agent_s12.py` | Ejecuta el agente sobre un fichero y guarda en `reports/` la traza (`.txt`) y el resultado completo (`.json`) |
| `data/course/session-12/` | Transcripciones de prueba del curso (simple y compleja) |

Ajustes en `.env`: `AGENT_MODEL` (`claude-sonnet-5-5`), `AGENT_EFFORT` (`medium`) y
`AGENT_MAX_STEPS` (10).

**Resultado** con `sample_transcript_complex.txt` (Sonnet 5.5, effort medium): 4 llamadas, 28.972
tokens de entrada y 2.002 de salida, 0,078 $. Traza completa en
[`reports/s12_agent_trace_sample_transcript_complex_claude-sonnet-5-5.txt`](reports/s12_agent_trace_sample_transcript_complex_claude-sonnet-5-5.txt).

| Paso | Qué decide el agente |
|---|---|
| 1 | Cuatro componentes; lanza las cuatro búsquedas a la vez porque no dependen entre sí |
| 2 | Para SAP y la app móvil solo aparecen componentes de otro tipo: repite esas dos búsquedas con otra redacción, y una tercera para el backend centrada en pedidos y seguimiento de envíos |
| 3 | Sigue sin nada comparable para SAP ni para la app; calcula con 2 referencias para el backend y 1 para el panel |
| 4 | Responde sin más herramientas |

| Componente | Referencias | Horas | Euros |
|---|---|---|---|
| Backend de negocio y API | 2 (mediana 175 h) | 201,2 | 10.060 |
| Integración con SAP | 0 | sin presupuesto | sin presupuesto |
| App móvil de repartidores | 0 | sin presupuesto | sin presupuesto |
| Panel de analítica | 1 (150 h) | 172,5 | 8.625 |
| **Total (parcial)** | | **373,7** | **18.685** |

El corpus del curso (17 presupuestos, 60 componentes) no tiene ninguna integración con un ERP ni
ninguna app móvil. Para SAP, lo más cercano son sincronizaciones genéricas (inventario, anuncios)
y la capa FHIR, todas a distancia 0,358 o más. El agente lo dice,
deja esos dos componentes a 0 h marcados en vez de inventar una cifra y avisa de que el total se
queda corto.

El enunciado pide la Responses API de OpenAI con `gpt-5`. Sin saldo en OpenAI, el bucle usa la
Messages API de Anthropic: `tool_use` y `tool_result` en lugar de `function_call` y
`function_call_output`, y el razonamiento sale de los bloques `thinking` resumidos.

### Sesión 11: generación - calidad - evaluación con RAGAS

Conecta la recuperación de la sesión 10 (híbrida, sin reranking) con el LLM. El estimador recibe
los 5 chunks recuperados, cada uno con su id (`<presupuesto>::<componente>`), y devuelve un JSON en
el que cada línea lleva sus fuentes y el fragmento literal del que sale la cifra. Después,
`verify_citations` comprueba que ninguna línea cite un chunk que el LLM no vio. Si una cita falla,
se reintenta enseñando al modelo qué ids o qué evidencias fallan; si sigue fallando en el último
intento, esa línea queda rechazada y no cuenta en el total. RAGAS puntúa el resultado sobre el
golden set del curso, que ahora incluye `ground_truth`.

Con Postgres publicado en el 5432 (`docker-compose.dev.yml`, ver [Con Docker](#con-docker)) y el corpus del curso cargado:

```bash
python scripts/estimate_grounded.py --query-id q01   # una estimación real y su informe de citas
python scripts/evaluate_ragas.py                     # genera las 5 consultas y las puntúa
python scripts/evaluate_ragas.py --skip-generation --metrics context_precision \
    --queries q02 --judge-model gemini-3.5-flash    # vuelve a puntuar un subconjunto
```

| Pieza | Qué hace |
|---|---|
| `app/generation/schemas.py` | Cada línea lleva `chunk_id`, `document_id` y `evidence` literal, o se marca como insuficiente |
| `app/generation/generator.py` | Recupera, etiqueta las fuentes, fuerza el JSON y verifica las citas; los errores de esquema y de citas comparten los reintentos (`STRUCTURED_MAX_RETRIES`). Para RAGAS, escribe el nombre del proyecto donde el modelo puso un id de chunk |
| `app/generation/citations.py` | `verify_citations`: `grounded`, `dangling`, `evidence_mismatch` o `insufficient` por línea |
| `app/prompts/grounded_estimation/v1/` | Prompt del estimador con fuentes |
| `scripts/estimate_grounded.py` | Una estimación real; después planta una cita a un chunk no recuperado y comprueba que se detecta (sin llamada extra) |
| `scripts/evaluate_ragas.py` | Cuatro métricas con juez Gemini; guarda el juez de cada celda y puntúa por métricas y consultas (cuota gratuita: 20 peticiones/día) |
| `reports/s11_citations_q01.md`, `reports/s11_ragas.md` | Informes |

**Resultado** (dataset del curso, 5 consultas, generación con Haiku 4.5, unos 0,02 $):

| Consulta | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|
| q01 | 0.80 | 0.72 | 1.00 | 0.80 |
| q02 | 0.47 | 0.67 | 0.87 | 0.80 |
| q03 | 0.50 | 0.76 | 1.00 | 0.75 |
| q04 | 0.92 | 0.73 | 1.00 | 1.00 |
| q05 | 0.56 | 0.68 | 1.00 | 0.40 |
| **Media** | **0.65** | **0.71** | **0.97** | **0.75** |

Juez `gemini-3.5-flash-lite`, salvo context precision (`gemini-3.5-flash`). El enunciado propone
OpenAI (Responses API y `text-embedding-3-small`); sin saldo en OpenAI, la generación usa el
wrapper de Anthropic del servicio y RAGAS usa Gemini como juez y para los embeddings.

Las 5 estimaciones pasan el control de citas, que solo prueba que cada id se recuperó: q02 lo pasa
con faithfulness 0,47 (9 de 19 afirmaciones) porque ajusta cifras sin fuente, como 90 h "a middle
ground" entre 40 y 140; con los ids de chunk escritos en el texto, que ningún contexto contiene,
bajaba a 0,06 (1 de 17). En q05 el chunk de
los AGV no entra en el top 5 (lo desplazan tres de la app de reparto), el modelo marca esa línea
como insuficiente y el recall cae a 0,40. Context precision depende del juez (`gemini-3.5-flash-lite`
y Haiku dan 0 a chunks que cubren un solo componente; `gemini-3.5-flash`, 1) y mide el orden, no
la proporción: q05 saca 1,00 con 3 de sus 5 chunks irrelevantes.

### Sesión 10: búsqueda híbrida y reranking

Añade una rama léxica (PostgreSQL full-text) que se fusiona con la búsqueda vectorial mediante
Reciprocal Rank Fusion, y un cross-encoder que reordena los candidatos (recuperación amplia de 50
y reordenación a 5). Ambas piezas se activan por configuración; con los valores por defecto el
comportamiento es el de la sesión 08. El informe completo está en
[`reports/s10_medicion.md`](reports/s10_medicion.md).

```bash
uv run alembic upgrade head                      # migración 0002: columna tsvector + índice GIN
python -m app.retrieval.verify_reranker          # comprueba que el modelo carga y puntúa
python scripts/measure_retrieval.py              # configuraciones A a D sobre el golden set
```

| Pieza | Qué hace |
|---|---|
| `alembic/versions/0002_chunks_fulltext_search.py` | Columna `content_tsv` generada e índice GIN en `chunks`. Configuración de texto `english`, porque los presupuestos están en inglés |
| `app/retrieval/` | `candidates.py` (ramas vectorial y léxica), `fusion.py` (RRF), `reranker.py` (cross-encoder), `pipeline.py` (`retrieve()` con las cuatro configuraciones) |
| `scripts/measure_retrieval.py` | Mide precision@5, recall@5, MRR y latencia de A a D; admite `--golden` y `--output` |
| `scripts/golden_set_course.json` | Golden set de 5 consultas sobre el dataset del curso (`data/course/`, 17 presupuestos) |
| `scripts/golden_set.json` | Golden set de la primera medición, sobre el corpus propio de 15 presupuestos |

Ajustes en `.env`: `SEARCH_MODE` (`vector` o `hybrid`), `RERANKING_ENABLED`,
`RETRIEVAL_CANDIDATE_POOL` (50), `RETRIEVAL_TOP_K` (5), `RRF_K` (60) y `RERANKER_MODEL`.

**Resultado** (dataset del curso, 5 consultas, k=5, mediana de 3 ejecuciones):

| Config | Búsqueda | Reranking | precision@5 | recall@5 | MRR | Latencia |
|---|---|---|---|---|---|---|
| A | vectorial | no | 0.24 | 1.00 | 0.90 | 49 ms |
| B | híbrida | no | 0.24 | 1.00 | 1.00 | 48 ms |
| C | vectorial | sí | 0.24 | 1.00 | 0.90 | 3873 ms |
| D | híbrida | sí | 0.24 | 1.00 | 0.90 | 3939 ms |

0.24 es la precisión máxima posible en este golden set. Las cuatro configuraciones la alcanzan,
así que solo cambia el orden. El reranking añade unos 3,9 s por consulta sin mejorar ninguna
métrica; la híbrida mejora el MRR en una sola consulta. Conclusiones y salvedades en el informe.

### Sesión 09: diagnóstico arquitectónico del flujo RAG

[`arquitectura-actual.md`](arquitectura-actual.md) describe el servicio tal como quedó en la
sesión 08, pasa por él la transcripción ambigua `02_ambiguous.txt`, identifica cinco fallos a
partir de lo observado y propone cómo evolucionar hasta una estimación generada a partir de
presupuestos recuperados.

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d   # con el 8000 publicado
uv run python scripts/ingest_budgets.py                                 # seed (409 si ya está)
uv run python scripts/trace_s09.py examples/transcripts/02_ambiguous.txt
```

| Pieza | Qué hace |
|---|---|
| `arquitectura-actual.md` | Diagrama actual, traza anotada, cinco fallos y diagrama propuesto (Mermaid) |
| `scripts/trace_s09.py` | Cliente de la traza: embebe la transcripción con el embedder del servicio, busca el top-5 con `DocumentRepository.nearest_chunks` y llama a `POST /search` sin modificarlo |
| `examples/transcripts/` | Las tres transcripciones del ejercicio: clara, ambigua y difícil |
| `examples/trace/` | Salida real de la traza para las tres |

**Lo más relevante de la traza** (Gemini, coste 0 $):

- `POST /search` rechaza la transcripción entera con 422: tiene 2854 caracteres y el límite es
  2000. Cortada a 2000, se pierden requisitos sin aviso.
- Con la transcripción ambigua, los cinco primeros chunks caben en 0,0086 de distancia. Con la
  clara, la diferencia es 5 veces mayor y el mejor resultado está más cerca (0,215 frente a 0,314).
- De las cinco necesidades del cliente, dos tienen evidencia clara; la fidelización y el correo
  de confirmación no tienen ninguna, y el sistema no lo indica.
- `/search` y el estimador no están conectados: la generación sigue usando los ejemplos fijos de
  `app/context/examples.py`.

### Sesión 08: pgvector y búsqueda semántica

Cada presupuesto ingestado se guarda como un `document` con sus `chunks` y embeddings, y
`POST /search` devuelve los k chunks más cercanos a una query por distancia coseno.

```
POST /embeddings/ingest  →  chunker  →  embedder (un lote)  →  documents + chunks (una transacción)
POST /search             →  embedder (query)  →  ORDER BY embedding <=> :query LIMIT k
```

```bash
docker compose up -d --build                                         # migraciones al arrancar (S15)
docker compose run --rm ai-service python scripts/ingest_budgets.py  # 15 presupuestos → 58 chunks
docker compose run --rm ai-service python query_examples.py          # 5 queries (salida: output_examples.txt)
```

| Pieza | Qué hace |
|---|---|
| `docker-compose.yml` | Servicio `postgres` (`pgvector/pgvector:pg16`, volumen y healthcheck); la API espera a que esté sano |
| `alembic/versions/0001_initial_schema.py` | `CREATE EXTENSION vector`, `documents`, `chunks` (`vector(1536)`), índices B-tree y GIN. Sin índice vectorial |
| `app/db/models.py` · `app/db/session.py` | Modelos ORM (`alembic check` los compara con la base de datos) y una sesión async por petición |
| `app/embedding_pipeline/router.py` | `POST /embeddings/ingest`: un presupuesto por petición → 200 con `document_id`, `chunks_created`, `embedding_dimension`, `ingestion_time_ms`; 409 si el `source_path` ya existe |
| `app/embedding_pipeline/search.py` | `POST /search`: `{query, k}` → resultados con `distance`; el log separa `embed_ms` (Gemini) de `db_ms` (Postgres) |
| `scripts/ingest_budgets.py` · `data/budgets/` | Un JSON por presupuesto y el script que los envía; relanzarlo no duplica (409) |
| `query_examples.py` · `output_examples.txt` | Cinco queries (directa, reformulada, otro dominio, ambigua, específica) y su salida real |

#### Decisiones de esquema

- **(a) Dos tablas, no una.** Un presupuesto produce N chunks. En una sola tabla su metadata
  (sector, cliente, año) se repetiría N veces y habría que mantenerla coherente a mano. Con
  `documents` 1:N `chunks` y `ON DELETE CASCADE`, borrar un presupuesto borra sus chunks
  sin código de aplicación.
- **(b) Metadata en JSONB.** Lo estable y que se consulta siempre va en columnas tipadas
  (`document_type`, `chunk_type`, fechas). Lo que el chunker puede enriquecer (tecnologías,
  complejidad, horas) va en `metadata JSONB`. Así, añadir un campo no exige una migración, y
  el índice GIN permite filtrar por cualquier clave.
- **(c) `cosine_distance` (`<=>`).** Con vectores de norma 1, coseno e inner product ordenan
  igual. Coseno no depende de esa normalización: sigue siendo correcto si mañana se cambia a
  un modelo que no normaliza. Además es la convención en RAG. El índice HNSW que llegará se
  creará con `vector_cosine_ops`, que encaja con este operador. Si la query y el índice no
  coinciden, Postgres ignora el índice sin avisar. L2 se descarta porque mide también la
  magnitud, que en embeddings de texto no aporta significado.
- **(d) Sin índice vectorial, a propósito.** Con 58 chunks, Postgres hace un sequential scan
  (`EXPLAIN ANALYZE`: 0,3 ms dentro de la base de datos). Es la línea base contra la que se
  medirá el impacto de HNSW.
- **(e) `source_path` con índice UNIQUE.** Es el único cambio respecto al esquema del
  enunciado, que pide un índice normal. El 409 se comprueba primero con un `SELECT`, pero
  dos ingestas simultáneas del mismo fichero pasarían ambas ese `SELECT` y lo duplicarían.
  Con UNIQUE, la base de datos rechaza la segunda (`IntegrityError` → 409). **Para volver al
  índice normal:** quitar `unique=True` en `ix_documents_source_path` (migración 0001) y en
  `Document.source_path` (`app/db/models.py`). Si la base de datos ya está creada, hace falta
  una migración nueva que borre el índice y lo cree sin `unique`. El endpoint sigue igual:
  el `SELECT` previo cubre el caso normal.

#### Adaptaciones al repositorio

- **Embeddings con Gemini a 1536 dimensiones.** Se usa `gemini-embedding-001` con
  `output_dimensionality=1536`, no `text-embedding-3-small`. Gemini solo entrega norma 1 a su
  dimensión nativa (3072), así que cada vector se renormaliza: en la base de datos todos
  tienen norma 1,000000. A 3072 dimensiones tampoco se podría crear el índice HNSW sobre
  `vector`, que admite como máximo 2000. Además se pasa `task_type`: `RETRIEVAL_DOCUMENT` al
  ingerir y `RETRIEVAL_QUERY` al buscar. Anthropic no ofrece modelo de embeddings.
- **El servicio de compose se llama `api`**, no `ai_service`.
- **`Chunk.metadata_` en Python**, porque `metadata` está reservado en los modelos de
  SQLAlchemy. La columna se sigue llamando `metadata`.
- **`sqlalchemy[asyncio]`**: SQLAlchemy 2.1 ya no instala `greenlet`, y sin él el motor async
  falla en el contenedor.
- **Embeddings fuera de la transacción.** Orden: comprobación del 409, chunking, embeddings y,
  al final, una transacción corta con el documento y todos sus chunks. Si Gemini falla, no se
  escribe nada, y la llamada a la API no retiene una conexión a Postgres. Comprobado con una
  clave inválida: 500 y ningún documento huérfano.

**Lectura de `output_examples.txt`.**

- La reformulación ("token-based access control for banking") recupera el mismo top-1 que
  la query directa (OAuth de banca, 0,297 → 0,306): el modelo captura significado, no solo
  palabras.
- El corpus no tiene restaurantes ni Kubernetes. Esas dos queries no bajan de 0,35 y 0,38, y
  la específica cae en "migration" de bases de datos.
- La distancia mínima solo pasa de ~0,30 a ~0,35–0,38, porque la escala de Gemini está
  comprimida. Un umbral absoluto de relevancia habría que calibrarlo sobre el corpus.
- Casi toda la latencia es la llamada a Gemini (~270 ms; ~800 ms en la primera llamada),
  frente a ~5 ms en Postgres.

### Sesión 07: embeddings y chunking estructural

Los presupuestos históricos en JSON se parten en chunks y se vectorizan. En la sesión 07 los
vectores se devolvían por HTTP; desde la sesión 08 se persisten (contrato en la sección de la sesión 08).

```
JSONStructuralChunker  →  embedder (lotes de 100)  →  chunks + vectores
```

| Pieza | Qué hace |
|---|---|
| `app/embedding_pipeline/schemas.py` | `Budget`, `BudgetComponent`, `Chunk`, `EmbeddedChunk`. `sector` y `complexity` son `Literal` cerrados; `component_id` único por presupuesto (forma el `chunk_id`) |
| `app/embedding_pipeline/chunker.py` | `JSONStructuralChunker`: **un componente = un chunk**, con la cabecera del presupuesto padre (proyecto, sector, año, tecnología) delante del texto. Metadata filtrable fuera del texto; `chunk_id = {budget_id}::{component_id}`; `token_count` con `tiktoken`. Avisa en el log (`embedding_chunk_large`) por encima de 200 tokens, sin partir el chunk |
| `app/embedding_pipeline/embedder.py` | `OpenAIEmbedder` y `GeminiEmbedder` con la misma interfaz (`embed_one`, `embed_many`): lotes de 100, reintentos 1 s · 2 s · 4 s ante límite de peticiones, log `embedding_batch` por lote (chunks, tokens, latencia) y coste estimado |
| `data/budgets_sample.json` | 15 presupuestos (finance, ecommerce, healthcare, industrial) con 58 componentes |
| `app/embedding_pipeline/SANITY_CHECK.md` | Las tres parejas de validación, su lectura y una calibración sobre el corpus |

> ⚠️ **Modelo de embeddings.** El enunciado fija `text-embedding-3-small` de OpenAI. Esta
> entrega usa por defecto **`gemini-embedding-001`** (nivel gratuito, con la
> `GEMINI_API_KEY` que el proyecto ya tenía), elegido con `EMBEDDING_PROVIDER=gemini`.
> `OpenAIEmbedder` está implementado y se activa con `EMBEDDING_PROVIDER=openai` y
> `OPENAI_API_KEY`, pero **no se ha probado contra la API real de OpenAI** (solo con un
> cliente simulado). En la sesión 07 Gemini daba 3072 dimensiones (desde la 08, 1536); el `token_count` usa
> el tokenizador de OpenAI, así que con Gemini es aproximado. La justificación con los cinco
> criterios de selección está en el SANITY_CHECK.

`scripts/compare.py` (similitud coseno entre dos textos) lo sustituye en la sesión 08
`query_examples.py`.

**Resultado del sanity check** ([detalle](app/embedding_pipeline/SANITY_CHECK.md)):
cercanos 0,7673 · no relacionados 0,5588 · genéricos 0,6569. El orden es el esperado, pero
la escala de Gemini es más alta que los umbrales orientativos del enunciado (pensados para
OpenAI). Sobre el corpus, la cabecera del presupuesto pesa casi tanto como el componente:
los vecinos más cercanos de un componente suelen ser sus hermanos del mismo presupuesto.

### Sesión 06: estrés del CAG

Antes de pasar a RAG, se mide dónde empieza a romperse este CAG. Resultado y lectura en
[`evals/stress/REPORT.md`](evals/stress/REPORT.md); datos en `evals/stress/results.csv`.

**Observación por turno.** Cada `POST /sessions/{id}/estimate` emite un único evento
`turn_observed` (y lo devuelve en el campo `observation`; `GET /sessions/{id}` lo expone
como `last_turn_observed`) con los 13 campos del enunciado: turno, sesión, tamaño del
mensaje y de los adjuntos, mensajes en ventana, anclas, longitud del resumen, tokens de
entrada y salida, coste, latencia, tipo de acierto de caché y tier; más `llm_calls`,
`structured_attempts` y `tier_rule`. Tokens y coste suman **todas** las llamadas del turno
(estimador con reintentos, extractor y resumidor) gracias a un `UsageMeter` que envuelve
al LLM.

**Qué se ejecuta** (`evals/stress/`):

| Pieza | Qué hace |
|---|---|
| `scenarios.py` | 3 conversaciones de 10 turnos: un proyecto que **crece** (Nimbus), uno que **pivota** de React a Flutter (Orbit) y uno que **se contradice** en el presupuesto, 30.000 → 80.000 € (Atlas). Cada turno declara el hecho que debe recordarse |
| `fixtures/build_pdfs.py` | PDFs deterministas de 5, 20, 50 y 100 mil caracteres con marcadores al 10, 50 y 90 % del texto (no se versionan) |
| `metrics.py` | `LatencyBudgetMetric(20.000 ms)`, `CostBudgetMetric($0,02/turno)` y `MemoryDriftMetric` (coincidencia exacta en resumen, anclas y metadata) |
| `run.py` | Recorre escenarios y adjuntos y escribe una fila por turno en el CSV |
| `report.py` | Genera el REPORT (tabla resumen y tres curvas) e incrusta la lectura de `reading.md` |

> ⚠️ **Alcance reducido por coste.** El enunciado pide 20 turnos por escenario, 3
> repeticiones y el adjunto en todos los turnos. Aquí se hacen **10 turnos, 1 repetición y
> el adjunto solo en el turno 1**, a propósito, para no gastar de más: la ejecución
> reducida costó $1,11, y la completa costaría entre $7,5 y $10 solo con 20 turnos y
> 3 repeticiones (≈ $45–70 con el adjunto en todos los turnos). El detalle, junto con los
> presupuestos de 20 s y de 20.000 caracteres, está en la primera sección del REPORT.

**Cómo ejecutarlo:**

```bash
# Ensayo completo con el LLM falso: coste $0, unos segundos
uv run python -m evals.stress.run --in-process --fake-llm --output /tmp/fake.csv

# Ejecución real (medido: ~$1,1 y ~17 min con Haiku; freno por defecto: $1,5)
uv run python -m evals.stress.run --http http://localhost:8000 --max-cost 1.5
uv run python -m evals.stress.report
```

El runner **vacía la caché del turno 1 antes de una ejecución real** (claves
`session_turn1:*` en `REDIS_URL`, vía `SessionTurnCache.flush()`): con su TTL de 24 h,
una ejecución anterior haría que los turnos 1 acertaran en caché y falsearía coste y
latencia. Si Redis no responde, se para antes de hacer ninguna petición (código 3).
`--keep-turn1-cache` lo desactiva, y si aun así un turno 1 de escenario sale de caché,
la fila lo marca en `error` y el runner avisa.

### Sesión 05

Hasta la sesión 04 el estimador era transaccional: una transcripción entra, una
estimación sale. Esta rama lo convierte en **conversacional**:

| Antes | Ahora |
|---|---|
| Cada petición es independiente | Sesiones con `session_id` (`POST /sessions`) |
| Solo texto | Adjuntos PDF y Word en `multipart/form-data` |
| Sin memoria | Historial con ventana deslizante + `project_metadata` en el system prompt |
| Formulario de una sola estimación | Pestaña "Estimación conversacional" con panel de memoria |

Detalle en [Sesión 05](#sesión-05-conversación-con-memoria-y-adjuntos). Lo que
cambió en sesiones anteriores sigue debajo.

#### Sesión 04

La sesión 03 dejaba un chat libre y un prompt construido como f-string dentro del
wrapper. Esta rama sustituye ambas cosas:

| Antes | Ahora |
|---|---|
| `transcription: str` como única entrada | `EstimationRequest` con enums de tipo, detalle y formato |
| Prompt f-string en `llm_service.py` | Plantillas `.j2` versionadas + `loader.py` |
| Un solo mensaje concatenado al LLM | `system` y `user` como mensajes separados |
| Sin tests de prompt | Suite de template que corre en milisegundos, sin red |
| Cualquier texto llega al LLM | Guardrails de entrada (inyección, datos personales, moderación → 400) y de salida |

El chat libre **no se elimina**: convive con el formulario en una segunda pestaña del
cliente, para que la entrega de la sesión 03 siga siendo verificable.

## Estructura

```
app/
├── main.py                  # FastAPI + structlog + middleware de request_id
├── config.py                # Settings (pydantic-settings, .env)
├── schemas.py               # Contrato tipado cliente ↔ servicio
├── observability.py         # structlog y trazas de Logfire (sesión 13)
├── dependencies.py          # Singletons: caché, LLM, sesiones y caché del turno 1
├── routers/
│   ├── estimations.py       # POST /estimate, POST /estimate/stream, GET /prompt-versions
│   ├── agent.py             # POST /estimate/agent (sesión 12)
│   ├── graph.py             # POST /estimate/graph, GET /estimate/graph/{id} (sesión 13)
│   ├── multiagent.py        # POST /estimate/multiagent, .../{id}/resume, GET .../{id} (sesión 14)
│   └── sessions.py          # POST /sessions, GET /sessions/{id}, POST /sessions/{id}/estimate(-acb)
├── agent/                   # Sesión 12: tools · loop · trace · schemas
├── graph/                   # Sesión 13: state · nodes · build · checkpointer · trace · view
├── multiagent/              # Sesión 14: state · agents · supervisor · review · security · build · trace · view
├── guardrails/
│   ├── input.py             # inyección, datos personales y moderación → 400
│   └── output.py            # "Fuera de alcance:" sin gastar un reintento
├── services/
│   ├── llm_service.py       # Wrapper de Anthropic (+ fallback a Gemini), recibe messages
│   ├── cache.py             # Caché de coincidencia exacta (Redis)
│   ├── sessions.py          # ConversationHistory, ProjectMetadata, Session, SessionStore
│   ├── attachments.py       # Extracción de texto de PDF y Word
│   ├── metadata_extractor.py # 2ª llamada al LLM: hechos del proyecto en JSON
│   ├── structured_estimator.py # JSON validado + reintento + render a Markdown
│   ├── compression/         # anchors.py · summarizer.py · policy.py
│   ├── tier_resolver.py     # para quién se redacta (reglas explicables)
│   ├── session_cache.py     # caché exacta + semántica del turno 1
│   ├── usage_meter.py       # tokens, coste y llamadas agregados por turno (sesión 06)
│   ├── critic.py            # Actor-Critic-Boss: auditoría del borrador (JSON validado)
│   ├── boss.py              # Actor-Critic-Boss: aceptar, rehacer o sintetizar (sin LLM)
│   └── conversation.py      # run_turn: orquesta un turno de la conversación
├── prompts/
│   ├── loader.py            # render_estimation_prompt / render_session_prompt / render_extraction_prompt
│   ├── estimation/
│   │   ├── v1/              # system.j2 · user.j2 · examples.j2
│   │   └── v2/              # variación deliberada: tono y ejemplos distintos
│   ├── session5/v1/         # prompt conversacional con bloque <project_metadata>
│   ├── session5/v2/         # + anclas, resumen, tier y respuesta JSON en horas
│   ├── conversation_summary/v1/ # prompt del resumen acumulativo
│   ├── extraction/v1/       # prompt del extractor de metadata
│   └── critic/v1/           # prompt del crítico del Actor-Critic-Boss
├── context/
│   └── examples.py          # Ejemplos CAG del chat libre (sesión 02)
├── db/                      # Sesión 08: Postgres + pgvector
│   ├── models.py            # Document y Chunk (ORM), vector(1536)
│   ├── repository.py        # DocumentRepository: duplicados, guardado, k-NN por coseno
│   └── session.py           # engine async + sesión por petición
└── embedding_pipeline/      # Sesión 07: presupuestos JSON → chunks → vectores
    ├── schemas.py           # Budget, Chunk, contratos de ingest y search
    ├── chunker.py           # Chunker (interfaz) + JSONStructuralChunker
    ├── embedder.py          # OpenAIEmbedder · GeminiEmbedder · get_embedder()
    ├── router.py            # POST /embeddings/ingest (persiste; sesión 08)
    ├── search.py            # POST /search (sesión 08)
    └── SANITY_CHECK.md      # tres parejas de validación + calibración
alembic/                     # Sesión 08: migraciones (0001: extensión + documents + chunks)
scripts/
├── ingest_budgets.py        # carga data/budgets/ vía POST /embeddings/ingest (sesión 08)
└── trace_s09.py             # traza de una transcripción por el sistema (sesión 09)
query_examples.py            # cinco queries contra POST /search (sesión 08)
output_examples.txt          # su salida contra el corpus
arquitectura-actual.md       # diagnóstico arquitectónico (sesión 09)
examples/
├── transcripts/             # 01_clear · 02_ambiguous · 03_hard (sesión 09)
└── trace/                   # salida real de trace_s09.py
data/
├── budgets/                 # un JSON por presupuesto (sesión 08)
└── budgets_sample.json      # los mismos 15 presupuestos en un fichero (sesión 07)
evals/
├── metrics.py               # MetricResult, SchemaAdherence y métricas del golden
├── dataset.py               # GoldenCase + load_dataset
├── golden_dataset.json      # 16 casos con lo esperado
├── run.py                   # runner: actor frente a ACB → results.json
├── report.py                # results.json + reading.md → REPORT.md
├── REPORT.md · results.json # resultado del golden
└── stress/                  # Sesión 06: estrés del CAG
    ├── scenarios.py         # 3 escenarios de 10 turnos con hechos a recordar
    ├── metrics.py           # LatencyBudget, CostBudget, MemoryDrift
    ├── run.py               # runner → results.csv (vacía la caché y frena por coste)
    ├── report.py            # results.csv + reading.md → REPORT.md
    ├── fixtures/build_pdfs.py # PDFs sintéticos con marcadores (no se versionan)
    └── REPORT.md · results.csv · reading.md   # entregables
streamlit_app.py             # Cliente: formulario · conversación (sesión 05) · chat · grafo (sesión 13) · multi-agente (sesión 14)
tests/                       # Tests de template, sesiones, adjuntos, memoria y servicio
Dockerfile · docker-compose.yml # Servicio IA + Redis + Postgres en contenedores
```

## Instalación

```bash
uv sync --extra dev
```

`.env` en la raíz (ignorado por Git):

```env
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-haiku-4-5-20251001
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-flash-latest
API_BASE_URL=http://localhost:8000/api/v1
PROMPT_VERSION=v1
EMBEDDING_PROVIDER=gemini      # sesión 07: gemini (por defecto) u openai
OPENAI_API_KEY=sk-...          # solo si EMBEDDING_PROVIDER=openai
```

`DATABASE_URL` no hace falta en el `.env`: por defecto apunta a `localhost:5432` y el compose
la fija al contenedor `postgres`.

Sin comillas ni espacios alrededor del `=`: `python-dotenv` no parsea la línea y la
variable queda a `None`.

## Ejecución

El cliente llama al servicio por HTTP, así que hacen falta dos procesos:

```bash
# Terminal 1: servicio IA
uv run uvicorn app.main:app --reload

# Terminal 2: cliente
uv run streamlit run streamlit_app.py
```

Servicio en `http://localhost:8000/docs`, cliente en `http://localhost:8501`.

### Con Docker

```bash
docker compose up -d --build     # interfaz en :3000; servicio IA, Postgres y Redis sin puertos
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d   # + 8000 y 5432 en el host
```

`Dockerfile` en dos etapas con uv (dependencias exactas de `uv.lock`, sin root y con
healthcheck en `/health`); la misma imagen sirve el servicio IA y la interfaz. El servicio IA lee
tu `.env`, apunta `REDIS_URL` y `DATABASE_URL` a sus contenedores y pone `APP_ENV=production`
(logs en JSON); la interfaz solo recibe `API_BASE_URL` y `AI_SERVICE_TOKEN`. El `.env` no entra en
la imagen. Los datos de Postgres viven en el volumen `postgres_data` (`docker compose down -v`
los borra). Detalle en [`docs/deployment-local.md`](docs/deployment-local.md).

## Tests

```bash
uv run pytest -v                       # suite completa, sin red (LLM falso)
uv run pytest tests/test_sessions.py -v  # tests de la sesión 05
```

Prueba real contra Anthropic: 8 turnos con compresión (gasta unos céntimos, opcional):

```bash
RUN_LIVE_TESTS=1 uv run pytest -m live -v -s -p no:logging
```

(En Windows con Control de aplicaciones, `uv run python -m pytest` en lugar de
`uv run pytest`.)

### Tests de la sesión 14

130 tests. Todos corren sin red ni coste (LLM y herramientas falsos, `InMemorySaver`) salvo dos,
que necesitan el Postgres de `docker compose`.

| Fichero | Qué comprueba |
|---|---|
| `test_multiagent_tools.py` (11) | `validate_estimate`: cobertura, bandas de distancia, rango histórico y señales |
| `test_multiagent_security.py` (17) | Concesiones, orden de las comprobaciones de la guardia, `ScopedTools` y eventos de auditoría |
| `test_multiagent_agents.py` (10) | Los cuatro especialistas; la segunda ronda solo busca lo que no tiene referencia |
| `test_multiagent_supervisor.py` (23) | Las ocho reglas, el modelo solo en el punto de juicio y su fallback |
| `test_multiagent_review.py` (29) | Cuándo pausar, `review_payload`, validación de la decisión (con el tope de horas), `finalize` y la auditoría de la decisión |
| `test_multiagent_graph.py` (10) | Ejecuciones completas: sin pausa, pausa y reanudación, acción denegada, ejecuciones concurrentes |
| `test_multiagent_api.py` (14) | El contrato: 200, 404, 409, 422, 502 y 503, y un solo saver para los dos grafos |
| `test_multiagent_trace.py` (5) · `test_multiagent_view.py` (8) | La traza, la decisión del revisor en la auditoría y la pestaña de Streamlit (con la traza por defecto) |
| `test_run_multiagent_s14.py` (1) | `--violate`: la denegación dentro de una ejecución completa, a $0 |
| `test_multiagent_checkpointer_db.py` (1, Postgres) | La pausa sobrevive a un reinicio y se reanuda desde Postgres |
| `test_pgvector_db.py` (1 de la sesión 14, Postgres) | `historical_project_totals()` suma los componentes de cada presupuesto |

```bash
uv run pytest tests/test_multiagent_*.py tests/test_run_multiagent_s14.py -v
RUN_DB_TESTS=1 uv run pytest -m db -v     # incluye los dos de Postgres
```

### Tests de la sesión 08

Sin red ni Postgres (corren siempre, también en CI): embedder falso que hereda de
`BaseEmbedder` y repositorio en memoria vía `dependency_overrides`.

| Fichero | Qué comprueba |
|---|---|
| `test_embeddings_ingest.py` | 200 con un chunk por componente; un solo lote como `document`; metadata de documento y chunk; 409 sin llamar al embedder; 409 al perder la carrera contra el `UNIQUE`; 500 genérico (sin detalle interno) si falla o falta el embedder o la dimensión no es 1536; 422 con payload inválido |
| `test_search_endpoint.py` | Contrato de respuesta y orden; la query se embebe como `query`; `k` por defecto 5; corpus vacío → 200 sin resultados; 422 con `k` fuera de 1–50 o query vacía/larga; 500 sin consultar la base de datos |
| `test_pgvector_repository.py` | `save()` convierte la violación del `UNIQUE` en `DuplicateSourcePath` con el id ganador (y relanza otros `IntegrityError`); la búsqueda ordena por `<=>` con `LIMIT k`; modelos y migración alineados |

Contra Postgres + pgvector reales (embedder falso, $0). Crea y migra una base de
datos aparte, `estimator_test`; no toca el corpus de desarrollo:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d postgres   # 5432 publicado
RUN_DB_TESTS=1 uv run pytest -m db -v
```

Prueba la migración (`upgrade` → `downgrade` → `upgrade`, sin borrar la extensión),
el esquema real (`vector(1536)`, `UNIQUE`, GIN, sin índice vectorial), ingesta + 409,
la carrera resuelta por el `UNIQUE` sin chunks huérfanos, el ranking por distancia
coseno real y el borrado en cascada.

### Tests de la sesión 05

`tests/test_sessions.py` usa un LLM falso (`FakeLLM`): verifica el cableado, no la
calidad del modelo.

1. **Metadata entre turnos**: dos peticiones en la misma sesión; el
   `project_metadata` acumula nombre, equipo y tecnologías, y el nombre del proyecto
   llega al system prompt del turno 2.
2. **Un PDF influye en la estimación**: la misma transcripción con y sin un PDF que
   menciona Kubernetes; solo con el adjunto aparece en la respuesta y en la metadata.
3. **Ventana deslizante**: 8 turnos; ninguna llamada al LLM lleva más de
   `1 system + 6 pares + 1 user`, y el turno 1 ya no viaja en el turno 8.

Más casos de error: sesión inexistente (404), formato no soportado (415), PDF
escaneado (aviso, no error), fallo del LLM (la sesión no queda a medias) y versión
de prompt desconocida (400).

### Tests de template (sesión 04)

```bash
uv run pytest tests/prompts -v
```

Son tests **del template, no del modelo**: no hacen red y corren en milisegundos.
Cubren tres cosas:

1. Que `description` llega literal dentro del bloque `<project_description>`.
2. Que el bloque condicional de `output_format` inyecta `phases_table` y
   `confidence_pct` solo cuando toca, y no los inyecta en `narrative`.
3. Que `detail_level=detailed` añade la instrucción de listar asunciones por fase,
   y que `summary` no la incluye.

Lo que **no** cubren: si el modelo obedece esas instrucciones. Eso es evaluación del
modelo, no del template, y requiere otra clase de suite.

## Versionado de prompts

Cada versión es un directorio completo bajo `app/prompts/estimation/`. Cambiar de
versión no toca código:

```python
system, user = render_estimation_prompt(request, version="v2")
```

O desde la API:

```bash
curl -X POST "http://localhost:8000/api/v1/estimate?prompt_version=v2" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "Plataforma web para gestionar altas de socios y reservas de clases en una red de gimnasios.",
    "project_type": "web_saas",
    "detail_level": "detailed",
    "output_format": "phases_table"
  }'
```

`v2` mantiene el mismo contrato de formato pero cambia el tono (de consultor a
principal engineer hablando con un CTO) y sustituye los ejemplos por dos referencias
de calibración con su desviación real frente a lo estimado.

`GET /prompt-versions` lista las disponibles. El `Environment` usa `StrictUndefined`,
así que una variable ausente rompe en el render y la recoge el test, no producción.

## Observabilidad

`structlog` emite consola legible en `development` y JSON en cualquier otro entorno.
Cada petición HTTP lleva un `request_id` en contextvars y en la cabecera
`X-Request-ID`. Eventos relevantes: `prompt_rendered` (con versión y hash del
contenido renderizado), `llm_call_completed`, `cache_hit` / `cache_miss`.

El hash del prompt renderizado es lo que permite responder a "¿qué texto exacto vio
el modelo en esta petición?" sin guardar el prompt entero en los logs.

## Caché y fallback

Coincidencia exacta sobre `sha256(provider + model + system + user)`, respaldada por
Redis (`REDIS_URL`, `CACHE_TTL`). Sobrevive a reinicios y se comparte entre workers; si
Redis no está disponible, degrada a "siempre cache miss" sin romper la petición.

Si Anthropic falla, `LLMWrapper` reintenta automáticamente con Gemini (gratuito) como
red de seguridad. Esa respuesta de fallback **no se cachea**, para no seguir sirviendo
una respuesta vieja de Gemini durante el TTL una vez que Anthropic se recupera.

El endpoint de streaming no cachea ni hace fallback: el cuerpo se consume una sola vez
y no hay forma limpia de reintentar a mitad de una respuesta sin mezclar texto de dos
modelos.

## Sesión 04: guardrails

**Entrada** (`app/guardrails/input.py`). Antes de llamar al LLM y antes de la caché se
revisan la transcripción **y el texto de los adjuntos**, de lo gratis a lo de pago:

| Capa | Cómo | Si no pasa |
|---|---|---|
| Inyección de prompt | Reglas fijas en español e inglés: pedir que se olviden o ignoren las instrucciones, imponer un rol ("ahora eres un…", "you are now a…"), etiquetas `<system>`. Una corrección normal ("olvida lo anterior: el presupuesto es 80.000") pasa | 400 `prompt_injection` |
| Datos personales | Reglas fijas: email, IBAN y teléfono (con prefijo internacional o español de 9 cifras en sus formatos habituales; rangos como "8.000-12.000 horas" no saltan) | 400 `pii` |
| Moderación | Una llamada corta a Haiku (≈ $0,0004 por turno sin adjuntos). Si falla, deja pasar el texto; se apaga con `GUARDRAILS_MODERATION_ENABLED=false` | 400 `moderation` |

El cuerpo del 400 es `{"detail": {"reason": ..., "message": ...}}` en las cuatro rutas
de estimación, y Streamlit lo muestra como aviso. Como van antes de la caché, un
acierto de caché también paga la moderación.

**Salida** (`app/guardrails/output.py`). Si la confianza es < 30 y el resumen no empieza
por "Fuera de alcance:", se añade el prefijo antes de validar en vez de gastar un
reintento, que reenviaría todo el contexto. La regla del esquema sigue como última
defensa.

## Sesión 05: conversación con memoria y adjuntos

| Endpoint | Qué hace |
|---|---|
| `POST /api/v1/sessions` | Crea una sesión vacía → `{"session_id": "..."}` |
| `GET /api/v1/sessions/{id}` | `project_metadata`, historial y contadores |
| `POST /api/v1/sessions/{id}/estimate` | `multipart/form-data`: `transcript`, `project_type`, `detail_level`, `output_format` y `attachments` (opcional, varios) |

**Historial ≠ memoria.**
- *Historial* (`ConversationHistory`): los pares user/assistant que viajan a la API.
  Ventana deslizante de `MAX_TURNS=6` pares; el system prompt no se guarda, se
  regenera en cada turno.
- *Memoria* (`ProjectMetadata`): nombre del proyecto, equipo asumido, tecnologías y
  alcance acordado. Se inyecta en el system prompt dentro de `<project_metadata>`, así
  que sobrevive aunque el turno que la originó haya salido de la ventana.

Todo vive en un diccionario en memoria del proceso: reiniciar el servicio borra las
sesiones (el cliente crea una nueva y avisa). Es aceptable en esta fase.

**Adjuntos: camino B (extracción local).** `pypdf` para PDF y `python-docx` para Word
(párrafos y tablas). El texto se concatena al mensaje con `--- attachment: nombre ---`.
Elegido frente a enviar el PDF al LLM multimodal porque:

1. mantiene el fallback a Gemini sin un segundo camino de subida;
2. Word no se acepta como documento nativo y habría que extraerlo igualmente;
3. se testea sin red;
4. deja el texto listo para el chunking de RAG.

Coste: se pierden imágenes y diagramas, y un PDF escaneado no aporta texto (se avisa en
`warnings`). Límites: 3 MB por archivo y 20.000 caracteres extraídos (se trunca con
aviso); otros formatos → 415. En el historial solo queda una marca
`[adjuntos: x.pdf (N caracteres)]`: el texto completo se envía en el turno en que se sube.

**Extracción de `project_metadata` con un extractor LLM.** Tras cada respuesta, una segunda
llamada (`max_tokens=500`, prompt en `app/prompts/extraction/v1/`) devuelve un JSON
validado con Pydantic y fusionado con lo anterior: un dato no mencionado no se borra y
las tecnologías se acumulan. Elegido frente a regex porque los hechos llegan en prosa
libre ("seremos cuatro", "los pagos van a la fase 2"), a cambio de una llamada extra
por turno. Si la extracción falla, se conserva la metadata anterior y el turno responde
igual.

Los prompts conversacionales viven en `app/prompts/session5/v1/`, separados de
`estimation/`, para no aparecer en el selector de versiones de `/estimate`. El endpoint
de sesiones no usa la caché de Redis: con historial, la clave no se repetiría nunca
(salvo el turno 1, ver abajo).

## Sesión 05 (directo): estructura, memoria comprimida, tier y caché

Sobre la conversación anterior, `POST /api/v1/sessions/{id}/estimate` (prompt
`session5/v2`, por defecto) añade cuatro piezas, y `POST /api/v1/sessions/{id}/estimate-acb`
una quinta, el Actor-Critic-Boss. `/estimate` no cambia.

**Salida estructurada.** El modelo devuelve un `EstimationResult` en **horas**: fases
(cada una con mínimo, máximo y confianza) **antes** que los totales, supuestos y
exclusiones. Las fases van primero a propósito: el modelo genera de izquierda a derecha,
se compromete con cada fase y luego solo suma. Reglas de negocio (validadores Pydantic):
las fases suman los totales, mínimo ≤ máximo y, con confianza < 30 %, el resumen empieza
por `Fuera de alcance:`. Los **euros los calcula el código** (horas × `HOURLY_RATE_EUR`,
50 €/h por defecto): los LLM calculan mal y la tarifa es una decisión de negocio.

La forma del JSON la fuerza la API (`output_config` con esquema JSON en Anthropic,
`response_json_schema` en Gemini). Si una regla falla, se reenvía al modelo su propio
JSON con el error ("las fases suman 420 h pero total_hours_min dice 400") y se reintenta
hasta `STRUCTURED_MAX_RETRIES` (2) veces; agotado, 502 y la sesión no cambia. No se usa
`messages.parse()` porque valida dentro del SDK y no devuelve el texto que el reintento
necesita. El Markdown que ve el usuario (`output_format`) se genera en código desde el JSON.

**Memoria comprimida.** Cuando la ventana supera `MAX_TURNS` (6), los turnos que salen
no se pierden:

| Destino | Cuándo | Coste |
|---|---|---|
| **Ancla** (literal, nunca se expulsa) | El mensaje del cliente contiene un compromiso: NDA, contrato firmado, alcance o presupuesto cerrado, RGPD/ISO 27001/ENS…, fecha inamovible, "el cliente se compromete" (regex ES + EN) | 0 llamadas |
| **Resumen acumulativo** | El resto: se funde con el resumen anterior en uno nuevo | 1 llamada por turno desde el 7 |

Anclas y resumen se inyectan en el system prompt (`<anchors>`, `<conversation_summary>`)
junto a `<project_metadata>`. Si el resumidor falla, se conserva el resumen anterior.

**Tier dinámico.** Para quién se redacta, sin llamadas al LLM; gana la primera regla:

| Regla | Tier | Cuándo |
|---|---|---|
| `explicit_override` | el elegido | El cliente lo fija (campo `tier`) |
| `nda_detected` | executive | NDA / confidencial / bajo embargo |
| `regulatory_context` | executive | RGPD, HIPAA, ISO 27001, ENS, PCI-DSS… |
| `technical_audience` | developer | ≥ 2 términos técnicos distintos (Kubernetes, Kafka…) |
| `small_team_pm` | pm | Equipo asumido ≤ 2 |
| `default` | default | Ninguna |

**Caché del turno 1.** Solo el turno 1 es cacheable: sin historial, su respuesta depende
del formulario, el tier, el mensaje y los adjuntos, igual que `/estimate`. Desde el
turno 2 depende de toda la conversación. Primero caché **exacta** (Redis) y después
**semántica**: embedding del mensaje con Gemini (`gemini-embedding-001`, tier gratuito) y
similitud coseno ≥ 0,92 contra entradas del mismo formulario, tier y adjuntos, calculada
en Python sobre el Redis normal. Un acierto no llama a ningún LLM. Las respuestas del
fallback no se cachean; si Redis o los embeddings fallan, el turno sigue sin caché.
`SEMANTIC_CACHE_LOG_ONLY=true` mide similitudes sin servir aciertos (calibración).

**Actor-Critic-Boss.** `POST /api/v1/sessions/{id}/estimate-acb` recibe el mismo
formulario que `/estimate` (en Streamlit, la casilla "Revisar con crítico"). El estimador
hace un borrador (**actor**); un segundo modelo lo audita y devuelve fallos estructurados
con categoría, gravedad y campo afectado (**crítico**, `app/services/critic.py`, prompt
`critic/v1`); un código sin LLM decide (**jefe**, `app/services/boss.py`):

| Veredicto del crítico | Decisión del jefe |
|---|---|
| Aceptar | Devuelve el borrador |
| Rehacer, y quedan rondas (`ACB_MAX_ITERATIONS`, 2) | El actor lo rehace con los fallos |
| Rechazar, o sin rondas | Último borrador con los fallos pendientes delante y la confianza a la mitad (nunca por debajo de 30 ni por encima de la original) |

El crítico ve lo mismo que el actor (mensaje, adjuntos, turnos recientes, memoria y
tier) y tiene una categoría propia, `dato_superado`, para cuando la estimación usa un
dato que la conversación ya corrigió, como un presupuesto anterior. Si el crítico falla,
pasa el borrador; si falla una ronda de rehacer, se devuelve el borrador anterior. La
respuesta añade `acb` con el rastro de cada ronda. Cuesta entre 1,5 y 3 veces un turno
normal y no usa la caché del turno 1.

**Evals.** `evals/metrics.py` define `MetricResult(name, score, passed, details)`,
`run_all_metrics` y `SchemaAdherenceMetric`, que vuelve a comprobar las reglas de negocio
para detectar si un cambio futuro las relaja. Encima va un **golden dataset**
(`evals/golden_dataset.json`): 16 casos en español con lo que se espera de un buen
estimador (palabras clave, alguna tecnología, rangos anchos de fases, horas y semanas, y
el tier). Cuatro métricas deterministas (`schema_adherence`, `hours_bounds`,
`content_recall`, `tier`) puntúan cada respuesta, y el runner pasa los casos por el
estimador normal y por el Actor-Critic-Boss para compararlos:

```bash
uv run python -m evals.run --in-process --fake-llm --mode ambos   # ensayo, $0
uv run python -m evals.run --http http://localhost:8000 --mode ambos
uv run python -m evals.report                                      # evals/REPORT.md
```

Un bloqueo del guardrail cuenta como acierto solo si el caso esperaba quedar fuera de
alcance. Resultado y lectura en [`evals/REPORT.md`](evals/REPORT.md).

La respuesta del endpoint añade `result`, `cost_min_eur`/`cost_max_eur`, `tier`/`tier_rule`,
`anchors_count`, `summary_chars`, `structured_attempts` y `cache_hit_kind`; y
`GET /sessions/{id}` expone resumen, anclas y último tier.

## Notas

- El SDK de `anthropic` fijado en este proyecto no acepta `temperature` en
  `messages.stream()`. Ninguna llamada a Anthropic (bloqueante ni streaming) lo usa
  por eso; Gemini (el fallback) sí fija `temperature=0.3`.
- La respuesta sigue siendo **texto libre**. Salida JSON estructurada, guardarraíles y
  cacheo semántico quedan para el directo.
