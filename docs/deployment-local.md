# Despliegue local con Docker Compose (sesión 15)

El sistema entero arranca con un comando, sin depender de lo que haya instalado en la máquina ni
de recordar el orden de arranque.

| Pieza del enunciado | Servicio de compose | Stack | Puerto en el host |
|---|---|---|---|
| backend de negocio (interfaz) | `web` | Streamlit | **3000** (único) |
| servicio IA | `ai-service` | FastAPI | ninguno |
| BBDD relacional y vectorial | `postgres` | PostgreSQL 16 + pgvector | ninguno |
| caché CAG | `redis` | Redis 7 | ninguno |

Este proyecto no tiene una capa de negocio en Rails: la interfaz Streamlit hace ese papel y solo
habla con el servicio IA por HTTP. Usa la misma imagen que el servicio IA con otro `command`, y
**no recibe las claves del LLM**: viven solo en el servicio IA. Por eso la pestaña "Chat libre
(sesión 03)", que llamaba al modelo directamente, queda desactivada en Docker.

pgvector es una extensión de Postgres, así que la base relacional y la vectorial son el mismo
contenedor (el enunciado lo admite).

## Arranque

```bash
cp .env.example .env
# Rellena ANTHROPIC_API_KEY y GEMINI_API_KEY (embeddings), y genera el token de servicio:
#   python -c "import secrets; print(secrets.token_hex(32))"
# y ponlo en AI_SERVICE_TOKEN.

docker compose build
docker compose up -d
```

Interfaz en <http://localhost:3000>. Las migraciones de Alembic se aplican solas al arrancar el
servicio IA (`docker-entrypoint.sh`).

El `.env` no se versiona y no entra en la imagen (`.dockerignore`); se inyecta al arrancar.

## Las 5 comprobaciones

Traza real de las cinco sobre este stack: [`reports/s15_compose_run.txt`](../reports/s15_compose_run.txt).

### 1. Servicios arriba y sanos

```bash
docker compose ps
```

Los cuatro en `running (healthy)`. `web` no arranca hasta que `ai-service` está sano, y este
espera a `postgres` y `redis` (`depends_on` con `condition: service_healthy`). El healthcheck del
servicio IA llama a `/health`, que no toca el LLM ni la base de datos.

### 2. La interfaz responde desde el host

```bash
curl -I http://localhost:3000
```

`HTTP/1.1 200 OK`. Es el único servicio con `ports:`.

### 3. El servicio IA no es accesible desde el host

```bash
curl --max-time 3 http://localhost:8000/health
# curl: (7) Failed to connect to localhost port 8000 ... Couldn't connect to server
```

Ese fallo es el resultado correcto: `ai-service` no declara `ports:`. Desde dentro de la red sí
responde, por nombre de servicio (no por `localhost`):

```bash
docker compose exec web python -c "import requests; print(requests.get('http://ai-service:8000/health').json())"
```

Y todo lo demás exige `X-Service-Token`. Estar en la red interna no basta:

```bash
# Sin token: 401
docker compose exec web python -c "import requests; print(requests.post('http://ai-service:8000/api/v1/estimate', json={}).status_code)"
# Con token: 422 (el cuerpo vacío no es válido, pero ya pasó la autenticación)
docker compose exec web python -c "import os, requests; print(requests.post('http://ai-service:8000/api/v1/estimate', json={}, headers={'X-Service-Token': os.environ['AI_SERVICE_TOKEN']}).status_code)"
```

`/health`, `/docs`, `/redoc` y `/openapi.json` van sin token: el healthcheck de Docker no puede
enviar cabeceras.

### 4. Una estimación de punta a punta

En <http://localhost:3000>, pestaña **Grafo LangGraph (sesión 13)**: pega una transcripción y
lanza la estimación. El recorrido:

```
navegador -> web (Streamlit)
               -> ai-service (FastAPI)       [X-Service-Token]
                    -> postgres (pgvector)   [presupuestos históricos por componente]
                    -> LLM
             <- estimación con sus fuentes
```

Para seguirlo en los logs: `docker compose logs -f ai-service`.

### 5. Los datos sobreviven a un reinicio

```bash
docker compose exec postgres psql -U estimator -d estimator_s10 -c "select count(*) from chunks"
docker compose down
docker compose up -d
docker compose exec postgres psql -U estimator -d estimator_s10 -c "select count(*) from chunks"
```

El mismo número antes y después, sin pasos manuales: Postgres escribe en el volumen con nombre
`postgres_data`, que `down` no borra. `docker compose down -v` sí lo borra, y con él el corpus
vectorial (habría que volver a pagar los embeddings).

## Modo desarrollo

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

Publica el 8000 (Swagger en <http://localhost:8000/docs>) y el 5432 (uvicorn y pytest con
`RUN_DB_TESTS=1` desde el host). No es la referencia de producción: expone justo lo que allí sería
un agujero.

Con `AI_SERVICE_TOKEN` en el `.env`, el uvicorn local también lo exige; Streamlit y los scripts lo
envían solos porque leen el mismo `.env`. Los tests lo desactivan (fixture en `tests/conftest.py`).

## Limitaciones conocidas

- **Volumen nuevo, base vacía.** `POSTGRES_DB` (por defecto `estimator_s10`) solo se crea en el
  primer arranque y las migraciones crean las tablas, pero el corpus no se carga solo.
- **Imagen grande.** El entorno virtual ocupa 6,6 GB, de los que 5,3 GB son `torch` con CUDA
  (`nvidia`, `torch`, `triton`), que solo usa el reranker de la sesión 10, apagado por defecto. La
  primera construcción tardó unos 17 minutos. Para desplegar en cloud convendría `torch` para CPU
  o sacar el reranker a un grupo de dependencias opcional: menos tiempo de despliegue y de
  arranque en frío.
- **Sin TLS** entre contenedores: el tráfico interno va en claro.
- **Secretos en `.env`**: suficiente en local; en cloud irían al gestor de secretos.
- **CORS abierto** (`allow_origins=["*"]`) en el servicio IA: aceptable mientras solo lo llame la
  interfaz desde el servidor.
