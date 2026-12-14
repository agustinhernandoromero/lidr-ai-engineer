#!/bin/sh
# Entrypoint de la imagen (sesión 15): aplica las migraciones y arranca el CMD.
#
# Las migraciones van aquí y no a mano (docker compose run ... alembic upgrade head)
# para que la imagen se baste sola: compose, un docker run suelto o una plataforma
# cloud llegan al mismo esquema sin pasos manuales.
#
# La interfaz (Streamlit) usa la misma imagen con RUN_MIGRATIONS=false: no toca la base.
#
# exec "$@" sustituye el shell por el proceso del CMD, que pasa a ser el PID 1 y recibe
# el SIGTERM de docker stop. Sin exec, la señal llega al shell y el contenedor tarda
# 10 s en morir a la fuerza.
set -e

if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
    echo "[entrypoint] alembic upgrade head"
    alembic upgrade head
fi

exec "$@"
