#!/usr/bin/env bash
# Cola de D-24 (DECISIONES.md; después del cierre): DINOv3 ViT-B/16 de timm en lugar del ViT-S, sobre E11daS (E11daB) y
# sobre E11daSer (E11daBer). El techo de la receta, para el artículo; no es un modelo para el robot. Desde la raíz del
# repositorio:
#     bash tools/cola_d24.sh            # todo, en orden (unas 12 h 20 min, estimadas)
#     bash tools/cola_d24.sh 0 3        # el barrido y E11daB en el test, con su criterio (unas 6 h 50 min)
#     bash tools/cola_d24.sh 4 5        # el color degradado de E11daB y su Δ21 (unos 50 min)
#     bash tools/cola_d24.sh 6          # E11daBer, su color y su criterio (unas 4 h 40 min)
# Como las de D-06 a D-23: se detiene en el primer error; una corrida cortada se reanuda al relanzar (estado.pt cada
# 500 pasos) y nada se repite (las corridas se reconocen por su huella; las evaluaciones del color, por su archivo).
# Se puede apagar la máquina en cualquier momento: se pierde a lo sumo lo entrenado desde el último estado.pt.
# El paso 0 es la compuerta de la conversión de los pesos del ViT-B: si la salida del modelo convertido no coincide con
# la de timm, la cola se detiene ahí y no se entrena nada. La misma comprobación se repite en cada carga del modelo.
# Necesita los pesos del ViT-B de timm (third_party/dinov3_timm_pesos/ o RGBD_DINOV3_VITB_TIMM_PESOS) y lo de D-19,
# D-20 y D-23: las 3 corridas de E11daS y de E11daSer, con su color degradado.
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-0}
HASTA=${2:-8}
paso() { [ "$1" -ge "$DESDE" ] && [ "$1" -le "$HASTA" ]; }
log() { echo "== $(date '+%F %T') · $*"; }

if paso 0; then   # sin GPU, ~1 min
  log "0. compuerta de la conversión del ViT-B (timm → transformers)"
  python tools/compuerta_dinov3_timm.py --variante dinov3_vitb16_timm
fi
if paso 1; then   # barrido de lr de E11daB: 3 corridas de validación, 4 si la mejor queda en un extremo (~58 min cada una)
  log "1. E11daB: barrido de la lr en la validación"
  python src/entrenar_rgbd.py --completo E11daB --semillas 0
fi
if paso 2; then   # E11daB con la lr elegida, 3 semillas en el test (~77 min cada una con su evaluación)
  log "2. E11daB en el test (3 semillas)"
  python src/entrenar_rgbd.py --completo E11daB
fi
if paso 3; then   # sin GPU, minutos
  log "3. tablas, guarda y aporte de la profundidad: E11daB − E11daS"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E11daB-E11daS \
    --condiciones completa cruda aleatoria_50 regiones sin | tee runs/rgbd/criterio_d24_profundidad.txt
  python tools/criterio_d24.py | tee runs/rgbd/criterio_d24.txt
fi
if paso 4; then   # las 22 condiciones del color con la completa (~50 min)
  log "4. color degradado de E11daB (completa)"
  python tools/evaluar_color_d24.py E11daB
fi
if paso 5; then   # sin GPU, minutos
  log "5. Δ21 de E11daB y criterio con el color"
  python tools/evaluar_color_d24.py E11daB --analizar | tee runs/rgbd/criterio_d24_color.txt
  python tools/criterio_d24.py | tee runs/rgbd/criterio_d24.txt
fi
if paso 6; then   # E11daBer con la lr de E11daB, 3 semillas en el test (~77 min cada una)
  log "6. E11daBer en el test (3 semillas)"
  python src/entrenar_rgbd.py --completo E11daBer
fi
if paso 7; then   # las 22 condiciones del color con la cruda (~50 min)
  log "7. color degradado de E11daBer (cruda)"
  python tools/evaluar_color_d24.py E11daBer
fi
if paso 8; then   # sin GPU, minutos
  log "8. tablas, guarda y Δ21 con la cruda: E11daBer − E11daSer"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E11daBer-E11daSer \
    --condiciones completa cruda aleatoria_50 regiones sin | tee runs/rgbd/criterio_d24r_profundidad.txt
  python tools/evaluar_color_d24.py E11daBer --analizar | tee runs/rgbd/criterio_d24r_color.txt
  python tools/criterio_d24.py --cruda | tee runs/rgbd/criterio_d24r.txt
fi
log "fin"
