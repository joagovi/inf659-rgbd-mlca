#!/usr/bin/env bash
# Cola de D-09 (DECISIONES.md; solo profundidad, después del cierre), desde la raíz del repositorio:
#     bash tools/cola_d09.sh            # todo, en orden
#     bash tools/cola_d09.sh 2          # desde el paso 2
# Como las de D-06 a D-08: se detiene en el primer error, una corrida cortada se reanuda al relanzar (estado.pt cada
# 500 pasos) y nada se repite (las corridas terminadas se reconocen por su huella). Se puede apagar la máquina en
# cualquier momento: se pierde a lo sumo lo entrenado desde el último estado.pt.
# Tiempos aproximados en una RTX 4060 Laptop (8 GB).
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-1}
paso() { [ "$1" -ge "$DESDE" ]; }
log() { echo "== $(date '+%F %T') · $*"; }

if paso 1; then   # solo profundidad, DeFM congelado (unas 1.8 h)
  log "1. E0d (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E0d
fi
if paso 2; then   # entrenado con la cruda (unas 1.8 h)
  log "2. E0dr (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E0dr
fi
if paso 3; then   # con la última etapa de DeFM ajustada (unas 1.9 h)
  log "3. E0du (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E0du
fi
if paso 4; then   # tablas y criterio (sin GPU, minutos)
  log "4. tablas y criterio"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E0dr-E0d E0du-E0d \
    --condiciones completa cruda aleatoria_50 regiones | tee runs/rgbd/criterio_d09.txt
fi
log "fin"
