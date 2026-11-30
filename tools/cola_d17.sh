#!/usr/bin/env bash
# Cola de D-17 (DECISIONES.md; E11d y E1u con el color degradado, solo evaluación, después del cierre), desde la raíz
# del repositorio:
#     bash tools/cola_d17.sh            # todo, en orden
#     bash tools/cola_d17.sh 2          # desde el paso 2
# Se detiene en el primer error. Nada se repite: cada (corrida, condición del color) deja su .npz, y al relanzar se
# salta lo hecho. Se puede apagar la máquina en cualquier momento.
# Tiempos aproximados en una RTX 4060 Laptop (8 GB).
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-1}
log() { echo "== $(date '+%F %T') · $*"; }
paso() { [ "$1" -ge "$DESDE" ]; }

if paso 1; then   # 22 condiciones del color × 6 corridas; con el color limpio comprueba que reproduce lo guardado
  log "1. evaluación con el color degradado"
  python tools/evaluar_color_d17.py
fi
if paso 2; then   # sin GPU, ~1 min
  log "2. análisis y criterio"
  python tools/evaluar_color_d17.py --analizar | tee runs/rgbd/criterio_d17.txt
fi
log "fin"
