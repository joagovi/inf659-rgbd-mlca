#!/usr/bin/env bash
# Cola de D-19 (DECISIONES.md; E11da con DINOv3 ViT-S/16, E11daS, y con el control EfficientViT-B2, E11daB2; después
# del cierre), desde la raíz del repositorio:
#     bash tools/cola_d19.sh            # todo, en orden
#     bash tools/cola_d19.sh 2          # desde el paso 2
#     bash tools/cola_d19.sh 1 1        # solo el paso 1 y se detiene (pasos 6 y 7: la ampliación)
# Como las de D-06 a D-18: se detiene en el primer error; una corrida cortada se reanuda al relanzar (estado.pt cada
# 500 pasos) y nada se repite (las corridas se reconocen por su huella; las evaluaciones del color, por su archivo).
# Se puede apagar la máquina en cualquier momento: se pierde a lo sumo lo entrenado desde el último estado.pt.
# El paso 0 es la compuerta de la conversión de los pesos de timm: si la salida del modelo convertido no coincide con
# la de timm, la cola se detiene ahí y no se entrena nada. La misma comprobación, contra la referencia guardada, se
# repite en cada carga del modelo.
# Necesita los pesos de DINOv3 ViT-S/16 de timm (third_party/dinov3_timm_pesos/ o RGBD_DINOV3_TIMM_PESOS) y los de
# EfficientViT-B2 (caché de Hugging Face o RGBD_EVIT_B2_PESOS). Tiempos medidos: DECISIONES.md, D-19, costo.
# Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
set -euo pipefail
export PYTHONIOENCODING=utf-8
DESDE=${1:-0}
HASTA=${2:-7}
paso() { [ "$1" -ge "$DESDE" ] && [ "$1" -le "$HASTA" ]; }
log() { echo "== $(date '+%F %T') · $*"; }

if paso 0; then   # sin GPU, ~1 min
  log "0. compuerta de la conversión (timm → transformers)"
  python tools/compuerta_dinov3_timm.py
fi
if paso 1; then   # barrido de lr (3, o 4 si la mejor queda en un extremo) + 3 semillas en el test
  log "1. E11daS (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E11daS
fi
if paso 2; then   # ídem, el control
  log "2. E11daB2 (barrido + 3 semillas)"
  python src/entrenar_rgbd.py --completo E11daB2
fi
if paso 3; then   # tablas y guarda con las condiciones de la profundidad (sin GPU, minutos)
  log "3. tablas y guarda con la profundidad degradada"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E11daS-E11da E11daB2-E11da E11daS-E11daB2 \
    --condiciones completa cruda aleatoria_50 regiones sin | tee runs/rgbd/criterio_d19_profundidad.txt
fi
if paso 4; then   # las 22 condiciones del color de D-17 en las 6 corridas (las de E11da ya están, de D-18)
  log "4. evaluación con el color degradado"
  python tools/evaluar_color_d19.py
fi
if paso 5; then   # sin GPU, minutos
  log "5. análisis y criterio"
  python tools/evaluar_color_d19.py --analizar | tee runs/rgbd/criterio_d19_color.txt
  python tools/criterio_d19.py | tee runs/rgbd/criterio_d19.txt
fi
if paso 6; then   # ampliación: qué se ajusta dentro de E11daS (3 semillas cada uno, con la lr de E11daS, sin barrido)
  log "6. E11daSc (DINOv3 congelado) y E11daSu (DeFM ajustado)"
  python src/entrenar_rgbd.py --completo E11daSc E11daSu
fi
if paso 7; then   # sin GPU, minutos
  log "7. tablas y criterio de la ampliación"
  python src/estadistica.py
  python tools/criterio_d06.py --contrastes E11daSc-E11daS E11daSu-E11daS E11daSc-E11da E11daSu-E11da \
    --condiciones completa cruda aleatoria_50 regiones sin | tee runs/rgbd/criterio_d19_ajuste.txt
fi
log "fin"
