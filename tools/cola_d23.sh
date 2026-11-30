#!/usr/bin/env bash
# Cola de D-23 (DECISIONES.md; después del cierre): la escala amplia y el drop path juntos sobre E11daS, elegidos en
# la validación y confirmados en el test. Desde la raíz del repositorio:
#     bash tools/cola_d23.sh            # todo, en orden (unas 6 h)
#     bash tools/cola_d23.sh 0 5        # hasta el criterio de G y se detiene (unas 3 h 35 min)
#     bash tools/cola_d23.sh 6          # desde la versión entrenada con la cruda
# Como las de D-06 a D-22: se detiene en el primer error; una corrida cortada se reanuda al relanzar (estado.pt cada
# 500 pasos) y nada se repite (las corridas se reconocen por su huella; las evaluaciones del color, por su archivo).
# Se puede apagar la máquina en cualquier momento: se pierde a lo sumo lo entrenado desde el último estado.pt.
# El paso 0 es la compuerta de la conversión de los pesos de timm, como en D-19. Necesita lo de D-19, D-20 y D-22:
# las 3 corridas de E11daS y de E11daSr con su color degradado, y la validación de E11daS y de E11daSe.
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-0}
HASTA=${2:-8}
paso() { [ "$1" -ge "$DESDE" ] && [ "$1" -le "$HASTA" ]; }
log() { echo "== $(date '+%F %T') · $*"; }
# la ganadora del paso 1 (--ganadora) o su versión entrenada con la cruda (--cruda); sin el \r de Windows
eleccion() { python tools/cribado_d23.py "$1" | tr -d '\r'; }

if paso 0; then   # sin GPU, ~1 min
  log "0. compuerta de la conversión (timm → transformers)"
  python tools/compuerta_dinov3_timm.py
fi
if paso 1; then   # 3 corridas de validación, cada una en su proceso (~23 min cada una)
  for corrida in E11daSep:0 E11daSep:1 E11daSe:1; do
    log "1. validación: $corrida"
    python tools/cribado_d23.py --solo "$corrida"
  done
fi
if paso 2; then   # sin GPU, segundos
  log "2. elección entre E11daSep y E11daSe"
  python tools/cribado_d23.py --elegir | tee runs/rgbd/eleccion_d23.txt
fi
if paso 3; then   # la ganadora, 3 semillas en el test con la lr de E11daS (~31 min cada una con su evaluación)
  G=$(eleccion --ganadora)
  log "3. test: $G (3 semillas)"
  python src/entrenar_rgbd.py --completo "$G"
fi
if paso 4; then   # «sin color» y las 22 condiciones del color (~50 min)
  log "4. color degradado y sin color: G"
  python tools/evaluar_color_d23.py G
fi
if paso 5; then   # sin GPU, minutos
  G=$(eleccion --ganadora)
  log "5. tablas, guarda y Δ21: $G − E11daS"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes "$G-E11daS" \
    --condiciones completa cruda aleatoria_50 regiones sin | tee runs/rgbd/criterio_d23_profundidad.txt
  python tools/evaluar_color_d23.py G --analizar | tee runs/rgbd/criterio_d23.txt
fi
if paso 6; then   # la versión entrenada con la cruda, 3 semillas (~31 min cada una)
  GR=$(eleccion --cruda)
  log "6. test: $GR (3 semillas)"
  python src/entrenar_rgbd.py --completo "$GR"
fi
if paso 7; then   # ~50 min
  log "7. color degradado y sin color: Gr"
  python tools/evaluar_color_d23.py Gr
fi
if paso 8; then   # sin GPU, minutos
  GR=$(eleccion --cruda)
  log "8. tablas, guarda y Δ21 con la cruda: $GR − E11daSr"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes "$GR-E11daSr" \
    --condiciones completa cruda aleatoria_50 regiones sin | tee runs/rgbd/criterio_d23r_profundidad.txt
  python tools/evaluar_color_d23.py Gr --analizar | tee runs/rgbd/criterio_d23r.txt
fi
log "fin"
