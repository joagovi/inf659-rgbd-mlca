#!/usr/bin/env bash
# Cola de D-21 (DECISIONES.md; después del cierre): dos diagnósticos de solo evaluación sobre E11da, E11daS y E11daSr
# (dónde ayuda la profundidad; resolución y volteo) y E1aS, solo color con DINOv3 ViT-S/16. Desde la raíz:
#     bash tools/cola_d21.sh            # todo, en orden
#     bash tools/cola_d21.sh 3          # desde el paso 3
#     bash tools/cola_d21.sh 1 2        # solo los dos diagnósticos y se detiene
# Como las de D-06 a D-20: se detiene en el primer error; una corrida cortada se reanuda al relanzar y nada se repite
# (las corridas se reconocen por su huella; las evaluaciones, por su archivo). El paso 0 es la compuerta de la
# conversión de los pesos de timm, como en D-19. Necesita las corridas de E11da, E11daS y E11daSr y sus evaluaciones
# con el color degradado (D-18, D-19 y D-20).
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-0}
HASTA=${2:-6}
paso() { [ "$1" -ge "$DESDE" ] && [ "$1" -le "$HASTA" ]; }
log() { echo "== $(date '+%F %T') · $*"; }

if paso 0; then   # sin GPU, ~1 min
  log "0. compuerta de la conversión (timm → transformers)"
  python tools/compuerta_dinov3_timm.py
fi
if paso 1; then   # solo evaluación: 9 corridas × 3 condiciones de la profundidad
  log "1. diagnóstico: borde o interior, medida o hueco"
  python tools/diagnostico_d21.py --bordes
fi
if paso 2; then   # solo evaluación: 6 corridas × 2 condiciones × 4 pasadas
  log "2. diagnóstico: resolución, volteo y 3 escalas"
  python tools/diagnostico_d21.py --resolucion
fi
if paso 3; then   # barrido de lr (3, o 4 si la mejor queda en un extremo) + 3 semillas en el test
  log "3. E1aS (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E1aS
fi
if paso 4; then   # sin GPU, minutos
  log "4. tablas y criterio con la profundidad"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E11daS-E1aS E11daSr-E1aS \
    --condiciones completa cruda sin | tee runs/rgbd/criterio_d21_profundidad.txt
fi
if paso 5; then   # las 22 condiciones del color de D-17 en las 3 corridas de E1aS
  log "5. E1aS con el color degradado"
  python tools/evaluar_color_d21.py
fi
if paso 6; then   # sin GPU, minutos
  log "6. análisis"
  python tools/diagnostico_d21.py --analizar | tee runs/rgbd/diagnostico_d21.txt
  python tools/evaluar_color_d21.py --analizar | tee runs/rgbd/criterio_d21_color.txt
fi
log "fin"
