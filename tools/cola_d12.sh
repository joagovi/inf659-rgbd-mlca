#!/usr/bin/env bash
# Cola de D-12 (DECISIONES.md; E11d con la última etapa de DeFM también ajustada, después del cierre), desde la raíz
# del repositorio:
#     bash tools/cola_d12.sh            # todo, en orden
#     bash tools/cola_d12.sh 2          # desde el paso 2
# Como las de D-06 a D-09: se detiene en el primer error, una corrida cortada se reanuda al relanzar (estado.pt cada
# 500 pasos) y nada se repite (las corridas terminadas se reconocen por su huella). Se puede apagar la máquina en
# cualquier momento: se pierde a lo sumo lo entrenado desde el último estado.pt.
# Tiempos aproximados en una RTX 4060 Laptop (8 GB).
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-1}
paso() { [ "$1" -ge "$DESDE" ]; }
log() { echo "== $(date '+%F %T') · $*"; }

if paso 1; then   # barrido de lr (3, o 4 si la mejor queda en un extremo) + 3 semillas (unas 2-2.5 h)
  log "1. E11du (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E11du
fi
if paso 2; then   # tablas y criterio (sin GPU, minutos)
  log "2. tablas y criterio"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E11du-E11d \
    --condiciones completa cruda aleatoria_50 regiones sin | tee runs/rgbd/criterio_d12.txt
fi
log "fin"
