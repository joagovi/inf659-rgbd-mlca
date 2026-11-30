#!/usr/bin/env bash
# Cola de D-25 (DECISIONES.md; después del cierre): ¿ayuda la profundidad al ViT-B cuando el color falla? E11daB con
# la cruda y sin profundidad con el color degradado (P1), y E1aB, solo color con el ViT-B (P2). Desde la raíz del
# repositorio:
#     bash tools/cola_d25.sh            # todo, en orden (unas 5 h 10 min, estimadas)
#     bash tools/cola_d25.sh 0 2        # P1 y su análisis (~1 h)
#     bash tools/cola_d25.sh 3 6        # E1aB, su criterio y su color degradado (~4 h 10 min)
# Como las de D-06 a D-24: se detiene en el primer error; una corrida cortada se reanuda al relanzar (estado.pt cada
# 500 pasos) y nada se repite (las corridas se reconocen por su huella; las evaluaciones del color, por su archivo).
# El paso 0 es la compuerta de la conversión de los pesos del ViT-B: si no coincide con timm, no se evalúa ni se
# entrena nada. Necesita lo de D-19 y D-24: las 3 corridas de E11daS, E11daB y E11daBer, con su color degradado.
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-0}
HASTA=${2:-6}
paso() { [ "$1" -ge "$DESDE" ] && [ "$1" -le "$HASTA" ]; }
log() { echo "== $(date '+%F %T') · $*"; }

if paso 0; then   # sin GPU, ~2 min
  log "0. compuerta de la conversión del ViT-B (timm → transformers)"
  python tools/compuerta_dinov3_timm.py --variante dinov3_vitb16_timm
fi
if paso 1; then   # las 22 condiciones del color, con la cruda y sin profundidad, en las 3 corridas de E11daB (~1 h)
  log "1. P1: E11daB con el color degradado, con la cruda y sin profundidad"
  python tools/evaluar_color_d25.py E11daB
fi
if paso 2; then   # sin GPU, minutos
  log "2. P1: A21 y DD21 de E11daB"
  python tools/evaluar_color_d25.py E11daB --analizar | tee runs/rgbd/criterio_d25_p1.txt
fi
if paso 3; then   # barrido de lr de E1aB (3 corridas, más una por cada vez que la mejor quede en un extremo) + 3 semillas
  log "3. P2: E1aB (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E1aB
fi
if paso 4; then   # sin GPU, minutos
  log "4. P2: tablas, criterio con la profundidad y frente a GeminiFusion"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E11daB-E1aB E11daBer-E1aB \
    --condiciones completa cruda sin | tee runs/rgbd/criterio_d25_profundidad.txt
  python tools/criterio_d25.py | tee runs/rgbd/criterio_d25.txt
fi
if paso 5; then   # las 22 condiciones del color en las 3 corridas de E1aB (~25 min)
  log "5. P2: E1aB con el color degradado"
  python tools/evaluar_color_d25.py E1aB
fi
if paso 6; then   # sin GPU, minutos
  log "6. P2: Δ21 frente a E1aB"
  python tools/evaluar_color_d25.py E1aB --analizar | tee runs/rgbd/criterio_d25_color.txt
fi
log "fin"
