#!/usr/bin/env bash
# Cola de D-22 (DECISIONES.md; después del cierre): cribado en la validación por escenas de siete cambios de receta
# sobre E11daS. No toca el test. Desde la raíz del repositorio:
#     bash tools/cola_d22.sh            # todo, en orden
#     bash tools/cola_d22.sh 2          # solo el análisis
# Como las de D-06 a D-21: se detiene en el primer error; una corrida cortada se reanuda al relanzar (estado.pt cada
# 500 pasos) y nada se repite (las corridas se reconocen por su huella). El paso 0 es la compuerta de la conversión
# de los pesos de timm, como en D-19. Necesita el barrido de E11daS (D-19), que fija la lr y da la corrida base.
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-0}
HASTA=${2:-2}
paso() { [ "$1" -ge "$DESDE" ] && [ "$1" -le "$HASTA" ]; }
log() { echo "== $(date '+%F %T') · $*"; }

if paso 0; then   # sin GPU, ~1 min
  log "0. compuerta de la conversión (timm → transformers)"
  python tools/compuerta_dinov3_timm.py
fi
if paso 1; then   # 9 corridas de validación, cada una en su proceso (la GPU queda limpia entre una y otra)
  for corrida in E11daSe E11daSp E11daSw E11daSv E11daSm E11daSh E11daSl E11daS:1 E11daS:2; do
    log "1. cribado: $corrida"
    python tools/cribado_d22.py --solo "$corrida"
  done
fi
if paso 2; then   # sin GPU, segundos
  log "2. tabla y regla"
  python tools/cribado_d22.py --analizar | tee runs/rgbd/cribado_d22.txt
fi
log "fin"
