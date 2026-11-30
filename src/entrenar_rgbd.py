# -*- coding: utf-8 -*-
"""Entrena los experimentos de la propuesta RGB-D en NYUv2 (40 clases) y los evalúa en cada condición de la
profundidad (`rgbd.CONDICIONES`).

    python src/entrenar_rgbd.py --humo [E2u E9]              # unos pasos y 20 imágenes: que todo corre
    python src/entrenar_rgbd.py --barrido E1                 # lr en la validación por escenas, semilla 0
    python src/entrenar_rgbd.py --exp E1 --lr 1e-3 --semilla 0   # con las 795, evaluación en el test
    python src/entrenar_rgbd.py --completo E8                # barrido, elección y 3 semillas
    python src/entrenar_rgbd.py --derivar E4c E3c            # E3c a partir de los modelos de E4c, sin entrenar (D-06)
    python src/entrenar_rgbd.py --reevaluar                  # condiciones nuevas en modelos ya entrenados
    python src/entrenar_rgbd.py --listar                     # los experimentos y su configuración

Protocolo, igual para todos los experimentos:
- Encoders congelados; se entrenan la fusión y la cabeza de EfficientViT (`rgbd.RGBD`). En E1u, E7, E2u, E9,
  E10 y E11 también la última etapa del codificador de color, con una lr 10 veces menor (D-03, D-04, D-05). En E9
  el experto de color es el E1u ya entrenado de la misma semilla (en la validación, el de la validación),
  congelado (D-04). E10 es E2u con rasgos de profundidad que dependen de la entrada en las tres escalas, y E11,
  E10 con la profundidad también a la entrada de la última etapa del color (D-05).
- Familia corregida (D-06, sufijo «c»): rasgos de DeFM que dependen de la entrada en las tres escalas
  (`c3p4c5`) y el codificador de color congelado, como E1-E5. E2c (suma 1×1), y el factorial 2×2 de E5:
  E3c (sin máscara), E3cd (sin máscara + dropout 0.3), E4c (máscara binaria) y E4cd (máscara binaria + dropout
  0.3); E4cf y E4cfd, con máscara fraccional, son la ablación del tipo de máscara. Dentro de cada par solo cambia
  la máscara. El dropout y los huecos usan un generador propio, así que el orden de los datos y el aumento son
  los mismos con y sin dropout.
- Solo profundidad (D-09, después del cierre): E0d (DeFM congelado; la cabeza lee W·f_prof en las tres escalas y el
  color no entra), E0dr (E0d entrenado con la cruda, como E11r) y E0du (E0d con la última etapa del ResNet de DeFM
  ajustada, con la lr 10 veces menor, como E1u).
- D-12 (después del cierre): E11du, E11d con la última etapa del ResNet de DeFM también ajustada, con la misma lr
  reducida que la del color.
- D-13 (después del cierre): E11dino, E11d con DINOv3 ViT-L/16 como codificador de color en lugar de EfficientViT-B1
  (`rgbd.RGBD`, `color`): se ajusta el último cuarto de sus capas con la lr reducida, y lo demás es igual. E1dino es
  su solo color (referencia opcional). Por espacio en disco, sus corridas borran estado.pt al terminar y las de la
  validación no guardan cabeza.pt (el estado de E11dino ocupa ~0.9 GB).
- D-16 (después del cierre): E11dm, E11d destilado de M2H-MX-L (`maestros`). La pérdida es
  (1 − α)·CE + α·T²·KL(maestro ‖ alumno), con los logits del maestro sobre las imágenes de entrenamiento (su entrada
  limpia) llevados al cuadro aumentado (`aumentar`, `extra`). α va en `aux` y se barre con la lr elegida para E11d,
  con la regla del extremo sobre `ESCALA_ALFA`; T está fijo. Los mismos lotes, aumento y dropout que E11d por
  semilla; con α = 0, E11d exacto. E11dg (rama opcional): el maestro es GeminiFusion con la cruda.
- D-18 (después del cierre): E11d entrenado para el color degradado, en un factorial 2×2 con E11d. E11da: aumento
  fotométrico del color (`aumento_color`, el de MMSegmentation), con su propio generador. E11dd: dropout del color,
  el 30 % de las muestras sin color (entrada normalizada a 0), nunca a la vez que sin profundidad: sale del mismo
  número al azar que el dropout de la profundidad (sin profundidad si u < 0.3; sin color si 0.3 ≤ u < 0.6), así que
  la profundidad que se quita es la de E11d. E11dda: las dos cosas. Sin barrido: la lr elegida para E11d (`lr_de`).
  Los mismos lotes, aumento geométrico y dropout de la profundidad que E11d por semilla.
- D-19 (después del cierre): E11da con otro codificador de color, pensando en el robot. E11daS: DINOv3 ViT-S/16 con
  los pesos convertidos por timm (`dinov3_timm`, con su compuerta); la cabeza del B1 lee sus capas 6, 9 y 12 y se
  ajustan las capas 10 a 12 con la lr reducida. E11daB2: el control de tamaño, EfficientViT-B2 de ADE20K con su
  cabeza. Lo demás, como E11da (el aumento del color incluido), pero la lr se barre, porque la red cambia. Como en
  D-13, sus corridas borran estado.pt al terminar y las de la validación no guardan cabeza.pt.
- D-20 (después del cierre): E11daS para el sensor y el color que fallan, en un factorial 2×2 con E11daS. E11daSr:
  entrenado con la profundidad cruda, como E11r (D-08). E11daSd: dropout del color, como E11dda (D-18). E11daSrd: las
  dos cosas. Sin barrido: la lr elegida para E11daS (`lr_de`).
- D-21 (después del cierre): E1aS, solo color con DINOv3 ViT-S/16: E11daS sin DeFM ni sumas, con las capas 10 a 12
  ajustadas y el aumento del color. Con su propio barrido de lr, para no perjudicar a la referencia.
- D-22 (después del cierre): siete cambios de receta sobre E11daS, uno por variante, para cribar en la validación:
  escala del aumento U(0.5, 2.0) con relleno (E11daSe), drop path en las capas 10 a 12 (E11daSp), media móvil de los
  pesos (E11daSm), pesos por clase en la entropía cruzada (E11daSw), término de Lovász-softmax (E11daSv), LoRA en las
  capas 1 a 9 (E11daSl) y cabeza de 192 canales (E11daSh). Con la lr de E11daS (`lr_de`). Todos desactivados por
  omisión: los experimentos anteriores conservan su huella y su trayectoria.
- D-23 (después del cierre): los dos cambios que pasaron el cribado de D-22, juntos: E11daSep (escala y drop path,
  frente a E11daSe en la validación) y sus versiones entrenadas con la cruda sobre E11daSr (E11daSer, E11daSepr). Con
  la lr de E11daS (`lr_de`), sin código nuevo de entrenamiento: solo combinan campos de D-20 y D-22.
- D-24 (después del cierre): DINOv3 ViT-B/16 con los pesos de timm («dinov3_vitb16_timm», con la conversión y la
  compuerta de D-19) en lugar del ViT-S, sobre los dos modelos adoptados: E11daB (E11daS con el ViT-B; barre la lr,
  porque la red cambia) y E11daBer (E11daSer con el ViT-B, con la lr de E11daB). Lo demás, como su referencia.
- D-25 (después del cierre): E1aB, solo color con DINOv3 ViT-B/16: E11daB sin DeFM ni sumas, con su propio barrido
  de lr. Es la referencia de solo color del ViT-B, como E1aS (D-21) lo fue del ViT-S.
- D-26 (después del cierre): E11daS14, E11daS con DeFM ViT-S/14 congelado en lugar de DeFM ResNet-18 (`rasgos` =
  «vits14», `rgbd.rasgos_defm_vit`). Sin barrido, con la lr de E11daS: pareado con él por semilla.
- Entrenamiento con la profundidad rellenada (`depths`); en E5, E3cd, E4cd y E4cfd, el 30 % de las muestras sin
  profundidad; en E8, E2h y E9, huecos por muestra (`rgbd.huecos_entrenamiento`). En E11r, E3er y E4er (D-08),
  la profundidad cruda del sensor (`rawDepths`), con sus huecos reales: la máscara actúa al entrenar. La
  validación y el test se evalúan igual en todos. Aumento en la GPU: escala U(1, 1.5) con recorte aleatorio de
  480×640 y volteo horizontal (la profundidad, con el vecino más cercano: los huecos siguen siendo ceros).
- AdamW (decaimiento 0.01), lote 8, 100 pasos de calentamiento y caída polinómica (0.9); bf16 en la GPU.
- Sin selección de época: se evalúa el modelo final. La lr se elige en una validación del 15 % de las escenas de
  entrenamiento (`nyuv2.validacion_por_escenas`), nunca en el test. En E7 se usa la lr elegida para E1u y se
  elige así el peso de la pérdida auxiliar. En E2u, E10, E11 y en toda la familia «c», si la mejor lr queda en un
  extremo del barrido, se prueba la siguiente de `ESCALA_LR` hacia ese lado, hasta que la mejor quede dentro.
- mIoU sobre las 40 clases a 480×640, ignorando «sin etiqueta».

Cada corrida deja en runs/rgbd/<nombre>/ resultado.json (con la huella de su configuración, el entorno y el
SHA-256 de los pesos), cabeza.pt (solo lo entrenado), estado.pt (para reanudar; nunca se borra) y, en el test,
por_imagen.npz (intersección y unión por imagen y clase, para los intervalos por remuestreo de imágenes).
Una corrida interrumpida se reanuda sola al relanzar el mismo comando. Si la carpeta tiene una corrida de otra
configuración, se detiene con ConfigConflict y no toca nada.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aumento_color  # noqa: E402
import maestros  # noqa: E402
import nyuv2  # noqa: E402
import procedencia  # noqa: E402
import rgbd  # noqa: E402
import efficientvit_seg as sg  # noqa: E402

PROTOCOLO = "v4-2026-10-29"     # cambia si cambia algo que afecte a los resultados de una configuración dada


@dataclasses.dataclass(frozen=True)
class Exp:
    """Configuración de un experimento. Lo que no está aquí es común a todos (ver la cabecera)."""
    fusion: str
    entrenable: tuple = ()
    aux: tuple = ()                 # pesos que se barren: de la pérdida auxiliar (E7) o α de la destilación (D-16)
    fijo: str = None                # experto de color ya entrenado (E9)
    rasgos: str = "p3p4p5"
    codificador: bool | str = False     # True: suma W'·P4 a la entrada de la última etapa (E11); «mlca»: MLCA (D-07)
    dropout: float = 0.0            # modality dropout: proporción de muestras sin ninguna profundidad
    huecos: bool | str = False      # True: rgbd.huecos_entrenamiento (D-03); «cruda»: la del sensor (D-08)
    mascara: str = "fraccional"     # solo «mlca»
    umbral: float = 0.5             # máscara binaria: celda válida si su fracción válida supera el umbral
    gen_fallos: bool = False        # dropout y huecos con un generador propio (D-06)
    borde: bool = False             # la mejor lr no puede quedar en un extremo del barrido
    historico: bool = False         # entrenado antes de D-06: sus resultados no tienen huella
    color: str = "evit_b1"          # codificador de color: EfficientViT-B1, o DINOv3 (D-13)
    maestro: str = None             # D-16: destilación, con las etiquetas de este maestro (`maestros`); α en `aux`
    temperatura: float = None       # D-16: temperatura de la destilación
    lr_de: str = None               # D-16: al barrer `aux`, la lr es la elegida para este experimento (E7: E1u);
                                    # D-18: sin `aux`, no hay barrido y se usa esa lr
    aumento_color: bool = False     # D-18: aumento fotométrico del color al entrenar (`aumento_color`)
    dropout_color: float = 0.0      # D-18: proporción de muestras sin color (nunca a la vez que sin profundidad)
    escala: tuple = None            # D-22: escala del aumento, U(a, b); None: U(1, 1.5), sin relleno
    drop_path: float = 0.0          # D-22: probabilidad de saltarse cada capa ajustada de DINOv3, por muestra
    ema: float = 0.0                # D-22: media móvil de los pesos; se evalúa y se guarda el modelo promediado
    pesos_clase: float = 0.0        # D-22: exponente de (mediana de frecuencias / frecuencia) en la entropía cruzada
    lovasz: float = 0.0             # D-22: peso del término de Lovász-softmax
    lora: int = 0                   # D-22: rango de LoRA en las capas congeladas de DINOv3
    cabeza_ancho: int = 0           # D-22: anchura de la cabeza (0: la de EfficientViT-B1, 64, preentrenada)
    familia: str = ""
    que: str = ""


_C = dict(rasgos="c3p4c5", gen_fallos=True, borde=True)          # familia corregida (D-06)
_CE = dict(_C, codificador="mlca")                                 # MLCA en el codificador (D-07)
_S = dict(_C, codificador=True, dropout=0.3, lr_de="E11daS", aumento_color=True, color="dinov3_vits16",
          familia="receta D-22")                                   # E11daS con su lr, para las variantes de D-22
_S23 = dict(_S, familia="receta D-23")                             # lo mismo, para las de D-23
_B24 = dict(_S, lr_de="E11daB", color="dinov3_vitb16_timm", familia="ViT-B D-24")   # D-24: con el ViT-B y su lr
EXPERIMENTOS = {
    # Diseño principal de la v3 (rasgos P3-P5 de la BiFPN: en 1/8 y 1/32 son constantes, D-05)
    "E1": Exp("rgb", historico=True, familia="principal v3", que="solo color"),
    "E2": Exp("concat", historico=True, familia="principal v3", que="f + W·f_prof (1×1, W=0 al inicio)"),
    "E4": Exp("mlca", historico=True, familia="principal v3", que="MLCA, máscara fraccional"),
    "E5": Exp("mlca", dropout=0.3, historico=True, familia="principal v3", que="E4 + dropout 0.3"),
    # Familia con la última etapa del color ajustada y experimentos complementarios (D-03 a D-05)
    "E1u": Exp("rgb", ("stage4",), historico=True, familia="ajuste u", que="E1 + última etapa ajustada"),
    "E7": Exp("rgb", ("stage4",), aux=(1.0, 3.0, 10.0), historico=True, familia="complementario",
              que="E1u + profundidad como maestra"),
    "E8": Exp("respaldo", huecos=True, historico=True, familia="complementario", que="dos expertos + compuerta"),
    "E2h": Exp("concat", huecos=True, historico=True, familia="complementario", que="E2 + huecos al entrenar"),
    "E2u": Exp("concat", ("stage4",), borde=True, historico=True, familia="ajuste u", que="E2 + última etapa"),
    "E9": Exp("respaldo", ("stage4",), fijo="E1u", huecos=True, historico=True, familia="complementario",
              que="E8 con el experto de color = E1u"),
    "E10": Exp("concat", ("stage4",), rasgos="c3p4c5", borde=True, historico=True, familia="ajuste u",
               que="E2u con C3/P4/C5"),
    "E11": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, borde=True, historico=True,
               familia="ajuste u", que="E10 + profundidad en el codificador"),
    # Familia corregida D-06: rasgos que dependen de la entrada en las tres escalas, color congelado
    "E2c": Exp("concat", **_C, familia="principal c", que="E2 con C3/P4/C5"),
    "E3c": Exp("mlca", mascara="ninguna", **_C, familia="principal c", que="atención lineal sin máscara"),
    "E3cd": Exp("mlca", mascara="ninguna", dropout=0.3, **_C, familia="principal c", que="E3c + dropout 0.3"),
    "E4c": Exp("mlca", mascara="binaria", **_C, familia="principal c", que="MLCA, máscara binaria (resumen)"),
    "E4cd": Exp("mlca", mascara="binaria", dropout=0.3, **_C, familia="principal c", que="E4c + dropout 0.3"),
    "E4cf": Exp("mlca", mascara="fraccional", **_C, familia="ablación c", que="MLCA, máscara fraccional"),
    "E4cfd": Exp("mlca", mascara="fraccional", dropout=0.3, **_C, familia="ablación c",
                 que="E4cf + dropout 0.3"),
    # D-07: la suma con el mismo entrenamiento robusto que E4cd (cierra «MLCA + dropout frente a suma»)
    "E2cd": Exp("concat", dropout=0.3, **_C, familia="robusto D-07", que="E2c + dropout 0.3"),
    # D-07: E11 robusto en un solo modelo (generador propio de fallos: mismo orden de datos que E11 por semilla)
    "E11d": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                familia="robusto D-07", que="E11 + dropout 0.3"),
    # D-07: MLCA a la entrada de la última etapa del color, donde E11 suma W'·P4; las sumas de la cabeza, como E11
    "E3e": Exp("concat", ("stage4",), mascara="ninguna", **_CE, familia="MLCA en el codificador D-07",
               que="E11 con atención lineal sin máscara en el codificador"),
    "E4e": Exp("concat", ("stage4",), mascara="binaria", **_CE, familia="MLCA en el codificador D-07",
               que="E11 con MLCA (máscara binaria) en el codificador"),
    "E3ed": Exp("concat", ("stage4",), mascara="ninguna", dropout=0.3, **_CE, familia="MLCA en el codificador D-07",
                que="E3e + dropout 0.3"),
    "E4ed": Exp("concat", ("stage4",), mascara="binaria", dropout=0.3, **_CE, familia="MLCA en el codificador D-07",
                que="E4e + dropout 0.3"),
    # D-08: E11d, E3ed y E4ed entrenados con la profundidad cruda del sensor, con sus huecos reales (la máscara
    # actúa al entrenar, así que E3er ya no se deriva de E4er); el orden de los datos y el dropout no cambian
    "E11r": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, huecos="cruda",
                gen_fallos=True, borde=True, familia="huecos reales D-08", que="E11d entrenado con la cruda"),
    "E3er": Exp("concat", ("stage4",), mascara="ninguna", dropout=0.3, huecos="cruda", **_CE,
                familia="huecos reales D-08", que="E3ed entrenado con la cruda"),
    "E4er": Exp("concat", ("stage4",), mascara="binaria", dropout=0.3, huecos="cruda", **_CE,
                familia="huecos reales D-08", que="E4ed entrenado con la cruda"),
    # D-09 (después del cierre): solo profundidad, el simétrico de E1 y E1u. Rasgos C3/P4/C5 de DeFM; la cabeza de
    # EfficientViT lee W·f_prof y el color no entra
    "E0d": Exp("prof", **_C, familia="solo profundidad D-09", que="DeFM congelado + cabeza, sin color"),
    "E0dr": Exp("prof", huecos="cruda", **_C, familia="solo profundidad D-09", que="E0d entrenado con la cruda"),
    "E0du": Exp("prof", ("defm_layer4",), **_C, familia="solo profundidad D-09",
                que="E0d + última etapa de DeFM ajustada"),
    # D-12 (después del cierre): E11d con la última etapa de DeFM también ajustada, como en E0du
    "E11du": Exp("concat", ("stage4", "defm_layer4"), rasgos="c3p4c5", codificador=True, dropout=0.3,
                 gen_fallos=True, borde=True, familia="DeFM ajustado D-12", que="E11d + última etapa de DeFM ajustada"),
    # D-13 (después del cierre): DINOv3 ViT-L/16 en lugar de EfficientViT-B1; su último cuarto hace de última etapa
    # (se ajusta y lee W'·P4). Lo demás, como E11d: la cabeza, las sumas, el dropout y el entrenamiento
    "E11dino": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                   color="dinov3_vitl16", familia="DINOv3 D-13", que="E11d con DINOv3 ViT-L/16 como codificador de color"),
    "E1dino": Exp("rgb", ("stage4",), gen_fallos=True, borde=True, color="dinov3_vitl16", familia="DINOv3 D-13",
                  que="solo color con DINOv3 ViT-L/16 (referencia opcional)"),
    # D-16 (después del cierre): E11d destilado de un maestro; en `aux`, el peso α del maestro, que se barre con la lr
    # elegida para E11d. Lo demás, como E11d: los mismos lotes, el mismo aumento y el mismo dropout por semilla
    "E11dm": Exp("concat", ("stage4",), aux=(0.25, 0.5, 0.75), rasgos="c3p4c5", codificador=True, dropout=0.3,
                 gen_fallos=True, borde=True, maestro="m2hmx", temperatura=2.0, lr_de="E11d",
                 familia="destilación D-16", que="E11d destilado de M2H-MX-L (solo color)"),
    "E11dg": Exp("concat", ("stage4",), aux=(0.25, 0.5, 0.75), rasgos="c3p4c5", codificador=True, dropout=0.3,
                 gen_fallos=True, borde=True, maestro="gf", temperatura=2.0, lr_de="E11d",
                 familia="destilación D-16", que="E11d destilado de GeminiFusion con la cruda (rama opcional)"),
    # D-18 (después del cierre): factorial 2×2 con E11d, aumento del color × dropout del color, con la lr de E11d.
    # Lo demás, como E11d: los mismos lotes, el mismo aumento geométrico y el mismo dropout de la profundidad
    "E11da": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                 lr_de="E11d", aumento_color=True, familia="color D-18", que="E11d + aumento fotométrico del color"),
    "E11dd": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                 lr_de="E11d", dropout_color=0.3, familia="color D-18", que="E11d + dropout del color 0.3"),
    "E11dda": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                  lr_de="E11d", aumento_color=True, dropout_color=0.3, familia="color D-18",
                  que="E11d + aumento y dropout del color"),
    # D-19 (después del cierre): E11da con otro codificador de color. La lr se barre (la red cambia); lo demás, como
    # E11da: los mismos lotes, el mismo aumento geométrico y del color y el mismo dropout de la profundidad
    "E11daS": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                  aumento_color=True, color="dinov3_vits16", familia="codificador D-19",
                  que="E11da con DINOv3 ViT-S/16 (pesos de timm) como codificador de color"),
    "E11daB2": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                   aumento_color=True, color="evit_b2", familia="codificador D-19",
                   que="E11da con EfficientViT-B2 y su cabeza (control de tamaño)"),
    # D-19, ampliación: qué se ajusta dentro de E11daS. Sin barrido, con la lr elegida para E11daS: pareados con él
    # por semilla (los mismos lotes, aumento y dropout). E11daSc: DINOv3 entero congelado. E11daSu: además del último
    # cuarto de DINOv3, la última etapa de DeFM, como E11du (D-12)
    "E11daSc": Exp("concat", (), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                   lr_de="E11daS", aumento_color=True, color="dinov3_vits16", familia="codificador D-19",
                   que="E11daS con DINOv3 entero congelado"),
    "E11daSu": Exp("concat", ("stage4", "defm_layer4"), rasgos="c3p4c5", codificador=True, dropout=0.3,
                   gen_fallos=True, borde=True, lr_de="E11daS", aumento_color=True, color="dinov3_vits16",
                   familia="codificador D-19", que="E11daS + última etapa de DeFM ajustada"),
    # D-20 (después del cierre): factorial 2×2 con E11daS, entrenar con la cruda × dropout del color, con la lr de
    # E11daS. Lo demás, como E11daS: los mismos lotes, aumento y dropout de la profundidad por semilla
    "E11daSr": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, huecos="cruda",
                   gen_fallos=True, borde=True, lr_de="E11daS", aumento_color=True, color="dinov3_vits16",
                   familia="robustez D-20", que="E11daS entrenado con la cruda"),
    "E11daSd": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                   lr_de="E11daS", aumento_color=True, dropout_color=0.3, color="dinov3_vits16",
                   familia="robustez D-20", que="E11daS + dropout del color 0.3"),
    "E11daSrd": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, huecos="cruda",
                    gen_fallos=True, borde=True, lr_de="E11daS", aumento_color=True, dropout_color=0.3,
                    color="dinov3_vits16", familia="robustez D-20",
                    que="E11daS entrenado con la cruda + dropout del color 0.3"),
    # D-21 (después del cierre): la referencia de solo color de E11daS, como E1u lo fue de E11d. Con su barrido de lr
    "E1aS": Exp("rgb", ("stage4",), gen_fallos=True, borde=True, color="dinov3_vits16", aumento_color=True,
                familia="solo color D-21", que="solo color con DINOv3 ViT-S/16 (E11daS sin la rama de profundidad)"),
    # D-22 (después del cierre): siete cambios de receta sobre E11daS, uno por variante, con su lr
    "E11daSe": Exp("concat", ("stage4",), escala=(0.5, 2.0), que="E11daS con escala U(0.5, 2.0) en el aumento", **_S),
    "E11daSp": Exp("concat", ("stage4",), drop_path=0.1, que="E11daS con drop path 0.1 en las capas 10 a 12", **_S),
    "E11daSm": Exp("concat", ("stage4",), ema=0.999, que="E11daS con media móvil de los pesos (0.999)", **_S),
    "E11daSw": Exp("concat", ("stage4",), pesos_clase=0.5, que="E11daS con pesos por clase en la pérdida", **_S),
    "E11daSv": Exp("concat", ("stage4",), lovasz=1.0, que="E11daS con término de Lovász-softmax", **_S),
    "E11daSl": Exp("concat", ("stage4",), lora=8, que="E11daS con LoRA (rango 8) en las capas 1 a 9", **_S),
    "E11daSh": Exp("concat", ("stage4",), cabeza_ancho=192, que="E11daS con cabeza de 192 canales", **_S),
    # D-23 (después del cierre): la escala y el drop path juntos; sobre E11daS y sobre E11daSr (entrenado con la cruda)
    "E11daSep": Exp("concat", ("stage4",), escala=(0.5, 2.0), drop_path=0.1,
                    que="E11daS con escala U(0.5, 2.0) y drop path 0.1", **_S23),
    "E11daSer": Exp("concat", ("stage4",), escala=(0.5, 2.0), huecos="cruda",
                    que="E11daSr (entrenado con la cruda) con escala U(0.5, 2.0)", **_S23),
    "E11daSepr": Exp("concat", ("stage4",), escala=(0.5, 2.0), drop_path=0.1, huecos="cruda",
                     que="E11daSr (entrenado con la cruda) con escala U(0.5, 2.0) y drop path 0.1", **_S23),
    # D-24 (después del cierre): DINOv3 ViT-B/16 (pesos de timm) en lugar del ViT-S, sobre E11daS y sobre E11daSer.
    # E11daB barre la lr, como E11daS en D-19 (la red cambia); E11daBer usa la elegida para E11daB. Lo demás, como su
    # referencia: los mismos lotes, aumento y dropout de la profundidad por semilla
    "E11daB": Exp("concat", ("stage4",), rasgos="c3p4c5", codificador=True, dropout=0.3, gen_fallos=True, borde=True,
                  aumento_color=True, color="dinov3_vitb16_timm", familia="ViT-B D-24",
                  que="E11daS con DINOv3 ViT-B/16 (pesos de timm) en lugar del ViT-S"),
    "E11daBer": Exp("concat", ("stage4",), escala=(0.5, 2.0), huecos="cruda",
                    que="E11daSer con DINOv3 ViT-B/16: entrenado con la cruda y con escala U(0.5, 2.0)", **_B24),
    # D-25 (después del cierre): la referencia de solo color de E11daB, como E1aS lo fue de E11daS. Con su barrido de lr
    "E1aB": Exp("rgb", ("stage4",), gen_fallos=True, borde=True, color="dinov3_vitb16_timm", aumento_color=True,
                familia="solo color D-25", que="solo color con DINOv3 ViT-B/16 (E11daB sin la rama de profundidad)"),
    # D-26 (después del cierre): un extractor de profundidad mejor, DeFM ViT-S/14, en lugar de DeFM ResNet-18 sobre
    # E11daS. Sin barrido, con la lr de E11daS: pareado con él por semilla (los mismos lotes, aumento y dropout)
    "E11daS14": Exp("concat", ("stage4",), rasgos="vits14", codificador=True, dropout=0.3, gen_fallos=True,
                    borde=True, lr_de="E11daS", aumento_color=True, color="dinov3_vits16", familia="profundidad D-26",
                    que="E11daS con DeFM ViT-S/14 (congelado) en lugar de DeFM ResNet-18"),
}
# Diccionarios de la v3, derivados del registro (los usan los demás scripts)
FUSION = {e: c.fusion for e, c in EXPERIMENTOS.items()}
DROPOUT = {e: c.dropout for e, c in EXPERIMENTOS.items() if c.dropout}
HUECOS = {e for e, c in EXPERIMENTOS.items() if c.huecos}
ENTRENABLE = {e: c.entrenable for e, c in EXPERIMENTOS.items() if c.entrenable}
FIJO = {e: c.fijo for e, c in EXPERIMENTOS.items() if c.fijo}
RASGOS = {e: c.rasgos for e, c in EXPERIMENTOS.items() if c.rasgos != "p3p4p5"}
CODIFICADOR = {e for e, c in EXPERIMENTOS.items() if c.codificador}
AUX = {e: c.aux for e, c in EXPERIMENTOS.items() if c.aux}
BORDE = {e for e, c in EXPERIMENTOS.items() if c.borde}
FACTOR_COD = 0.1            # lr de esas etapas = 0.1 × la de la cabeza
LRS = (3e-4, 1e-3, 3e-3)
ESCALA_LR = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
ESCALA_ALFA = (0.1, 0.25, 0.5, 0.75, 0.9)       # D-16: la regla del extremo, aplicada a α
DEV = os.environ.get("RGBD_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
AMP = os.environ.get("RGBD_AMP", "1" if DEV.startswith("cuda") else "0") not in ("", "0")   # bf16
IGNORAR = 255
_PRUEBA = nyuv2.sinteticos_activos() or procedencia.sin_pesos()
RUNS = Path(os.environ["RGBD_RUNS"]) if os.environ.get("RGBD_RUNS") else (
    sg.RAIZ / "runs" / ("_prueba" if _PRUEBA else "") / "rgbd")


class ConfigConflict(RuntimeError):
    """La carpeta de una corrida ya tiene resultados o un estado de otra configuración."""


def autocast():
    return torch.autocast(DEV.split(":")[0], dtype=torch.bfloat16, enabled=AMP)


def lote_a_gpu(datos, idx):
    """Arrays del memmap -> tensores en el dispositivo: rgb (B,3,H,W) uint8, prof en mm, etiqueta 0..39 / 255."""
    idx = np.sort(idx)
    rgb = torch.from_numpy(np.ascontiguousarray(datos["rgb"][idx])).to(DEV).permute(0, 3, 1, 2)
    prof = torch.from_numpy(datos["prof"][idx].astype(np.float32)).to(DEV)[:, None]
    et = torch.from_numpy(datos["etiqueta"][idx].astype(np.int64)).to(DEV)
    et = torch.where(et == 0, torch.full_like(et, IGNORAR), et - 1)
    return rgb, prof, et


def aumentar(rgb, prof, et, gen, extra=None, escala=None):
    """Escala U(1, 1.5), recorte aleatorio del tamaño original y volteo horizontal. `extra` (D-16): los logits del
    maestro a menor resolución (B,C,h/r,w/r); se llevan al mismo cuadro (ampliados con la misma escala, el mismo
    recorte y el mismo volteo) y vuelven a h/r × w/r con el promedio de bloques de r×r. No consume el generador: con
    y sin `extra`, lo demás sale idéntico.

    `escala` (D-22): U(a, b) en lugar de U(1, 1.5). Con una escala menor que 1 la imagen no llena el cuadro: se pega
    en una posición al azar y lo demás es relleno (color medio, profundidad 0, etiqueta ignorada). Devuelve entonces un
    cuarto tensor, la máscara del relleno (B,1,h,w). Consume el generador igual que sin `escala`."""
    b, _, h, w = rgb.shape
    u = torch.rand(1, generator=gen).item()
    s = 1 + 0.5 * u if escala is None else escala[0] + (escala[1] - escala[0]) * u
    H, W = round(h * s), round(w * s)
    rgb = F.interpolate(rgb.float(), (H, W), mode="bilinear", align_corners=False)
    prof = F.interpolate(prof, (H, W), mode="nearest")
    et = F.interpolate(et[:, None].float(), (H, W), mode="nearest")[:, 0].long()
    if escala is not None and extra is not None:
        raise ValueError("`escala` no admite las etiquetas de un maestro")
    sal = tuple([] for _ in range(3 if extra is None and escala is None else 4))
    for i in range(b):
        y = torch.randint(0, abs(H - h) + 1, (1,), generator=gen).item()
        x = torch.randint(0, abs(W - w) + 1, (1,), generator=gen).item()
        if H >= h and W >= w:
            t = [rgb[i, :, y:y + h, x:x + w], prof[i, :, y:y + h, x:x + w], et[i, y:y + h, x:x + w]]
            if escala is not None:
                t.append(torch.zeros(1, h, w, dtype=torch.bool, device=rgb.device))
        else:                                       # D-22: escala < 1; la imagen, pegada en (y, x) de un cuadro de relleno
            t = [(255 * sg.MEAN.to(rgb.device))[0].expand(3, h, w).clone(),
                 torch.zeros(1, h, w, dtype=prof.dtype, device=prof.device),
                 torch.full((h, w), IGNORAR, dtype=et.dtype, device=et.device),
                 torch.ones(1, h, w, dtype=torch.bool, device=rgb.device)]
            t[0][:, y:y + H, x:x + W] = rgb[i]
            t[1][:, y:y + H, x:x + W] = prof[i]
            t[2][y:y + H, x:x + W] = et[i]
            t[3][:, y:y + H, x:x + W] = False
        if extra is not None:                       # una muestra a la vez: el cuadro ampliado de 40 canales es grande
            r = h // extra.shape[-2]
            e = F.interpolate(extra[i:i + 1].float(), (H, W), mode="bilinear", align_corners=False)
            t.append(F.avg_pool2d(e[:, :, y:y + h, x:x + w], r)[0])
        if torch.rand(1, generator=gen).item() < 0.5:
            t = [z.flip(-1) for z in t]
        for lista, z in zip(sal, t):
            lista.append(z)
    return [torch.stack(z) for z in sal]


def normalizar_rgb(rgb):
    return (rgb.float() / 255 - sg.MEAN.to(rgb.device)) / sg.STD.to(rgb.device)


def ce(lg, et, peso=None):
    """Entropía cruzada a la resolución de la etiqueta; 0 si el lote no tiene ningún píxel etiquetado. `peso` (D-22):
    un peso por clase."""
    if not (et != IGNORAR).any():
        return lg.sum() * 0
    lg = F.interpolate(lg.float(), et.shape[-2:], mode="bilinear", align_corners=False)
    return F.cross_entropy(lg, et, weight=peso, ignore_index=IGNORAR)


def pesos_de_clase(datos, posiciones, exponente):
    """D-22: (mediana de las frecuencias / frecuencia de la clase)^exponente para las 40 clases, con los píxeles
    etiquetados de las imágenes de `posiciones`. Una clase que no aparece queda con peso 1."""
    n = np.zeros(41, np.int64)
    for i in posiciones:
        n += np.bincount(np.asarray(datos["etiqueta"][int(i)]).ravel(), minlength=41)[:41]
    f = n[1:] / max(n[1:].sum(), 1)
    return np.where(f > 0, (np.median(f[f > 0]) / np.maximum(f, 1e-12)) ** exponente, 1.0).astype(np.float32)


def lovasz_softmax(lg, et):
    """D-22: Lovász-softmax (Berman, Triki y Blaschko, CVPR 2018) sobre las clases presentes en el lote, a la
    resolución de los logits: la etiqueta de cada celda es la de su píxel central. 0 si no hay ninguno etiquetado."""
    r = et.shape[-1] // lg.shape[-1]
    e = et[:, r // 2::r, r // 2::r].reshape(-1)
    p = lg.float().softmax(1).permute(0, 2, 3, 1).reshape(-1, lg.shape[1])
    ok = e != IGNORAR
    if not ok.any():
        return lg.sum() * 0
    p, e = p[ok], e[ok]
    perdidas = []
    for c in e.unique():
        fg = (e == c).float()
        error, orden = torch.sort((fg - p[:, c]).abs(), descending=True)
        fg = fg[orden]
        inter = fg.sum() - fg.cumsum(0)
        union = fg.sum() + (1 - fg).cumsum(0)
        jac = 1 - inter / union
        jac = torch.cat([jac[:1], jac[1:] - jac[:-1]])          # gradiente de la extensión de Lovász
        perdidas.append(torch.dot(error, jac))
    return torch.stack(perdidas).mean()


def perdida_prof(pred, prof):
    """Error cuadrático del log de la profundidad, invariante a la escala de cada imagen (Eigen et al., 2014):
    var(log p̂ − log p) en las celdas de 1/8 con más de la mitad de los píxeles medidos. Invariante a la escala
    porque el aumento amplía la imagen sin cambiar la profundidad. pred (B,1,h,w); prof (B,1,H,W) en mm."""
    tam = pred.shape[-2:]
    v = (prof > 0).float()
    num, den = F.adaptive_avg_pool2d(prof * v, tam), F.adaptive_avg_pool2d(v, tam)
    ok = den > 0.5
    obj = torch.log((num / den.clamp_min(1e-6)).clamp_min(1.0) / 1e3)
    g = torch.where(ok, pred.float() - obj, torch.zeros_like(obj))
    n = ok.sum((1, 2, 3)).clamp_min(1)
    m1, m2 = g.sum((1, 2, 3)) / n, (g ** 2).sum((1, 2, 3)) / n
    return (m2 - m1 ** 2).mean()


def construir(exp):
    c = EXPERIMENTOS[exp]
    return rgbd.RGBD(c.fusion, entrenable=c.entrenable, aux_prof=bool(c.aux) and not c.maestro,
                     experto_fijo=c.fijo is not None,
                     rasgos_prof=c.rasgos, codificador=c.codificador, mascara=c.mascara,
                     umbral=c.umbral, color=c.color, drop_path=c.drop_path, lora=c.lora,
                     cabeza_ancho=c.cabeza_ancho).to(DEV)


def huella(exp, lr, semilla, epocas, lote, validacion, humo, aux, derivado_de=None):
    """Identifica todo lo que determina el resultado de una corrida (salvo el no determinismo de la GPU)."""
    c = dataclasses.asdict(EXPERIMENTOS[exp])
    for k in ("familia", "que", "historico", "borde"):
        c.pop(k)
    if c["color"] == "evit_b1":         # D-13: los experimentos anteriores conservan su huella
        c.pop("color")
    for k in ("maestro", "temperatura", "lr_de"):      # D-16: lo mismo
        if c[k] is None:
            c.pop(k)
    for k, defecto in (("aumento_color", False), ("dropout_color", 0.0)):     # D-18: lo mismo
        if c[k] == defecto:
            c.pop(k)
    for k, defecto in (("escala", None), ("drop_path", 0.0), ("ema", 0.0), ("pesos_clase", 0.0), ("lovasz", 0.0),
                       ("lora", 0), ("cabeza_ancho", 0)):                     # D-22: lo mismo
        if c[k] == defecto:
            c.pop(k)
    clave = {"exp": exp, "config": c, "lr": lr, "semilla": semilla, "epocas": epocas, "lote": lote,
             "validacion": validacion, "humo": humo, "aux": aux, "protocolo": PROTOCOLO,
             "datos": "sinteticos" if nyuv2.sinteticos_activos() else "nyuv2", "sin_pesos": procedencia.sin_pesos(),
             "derivado_de": derivado_de}
    if EXPERIMENTOS[exp].maestro:       # D-16: si se regeneran las etiquetas del maestro, la corrida es otra
        clave["maestro_sha256"] = maestros.info(EXPERIMENTOS[exp].maestro)["sha256"]
    return hashlib.sha256(json.dumps(clave, sort_keys=True).encode()).hexdigest()[:16]


def resultado_valido(carpeta, exp, h):
    """True si la carpeta ya tiene el resultado de esta configuración; ConfigConflict si tiene el de otra. Los
    resultados de los experimentos históricos no tienen huella y se aceptan tal como están."""
    ruta = carpeta / "resultado.json"
    if not ruta.exists():
        return False
    out = json.loads(ruta.read_text(encoding="utf-8"))
    if "huella" not in out:
        if EXPERIMENTOS[exp].historico:
            return True
        raise ConfigConflict(f"{ruta}: resultado sin huella para un experimento de D-06")
    if out["huella"] != h:
        raise ConfigConflict(f"{ruta}: huella {out['huella']} distinta de la esperada {h}")
    return True


def experto_de(exp, semilla, validacion):
    """Carpeta del modelo que hace de experto de color fijo (E9): el de `FIJO[exp]` con su lr elegida y la misma
    semilla; en la validación, su corrida de validación, que no vio esas escenas."""
    base = FIJO[exp]
    (lr, _), _ = elegida(base)
    return RUNS / nombre_corrida(base, lr, 0 if validacion else semilla, validacion)


def nombre_corrida(exp, lr, semilla, validacion=False, aux=None, humo=False):
    return (f"{'val_' if validacion else ''}{exp}_lr{lr:g}{'' if aux is None else f'_aux{aux:g}'}"
            f"_s{semilla}{'_humo' if humo else ''}")


def cargar(carpeta, exp=None):
    """Modelo final de una corrida (runs/rgbd/<nombre>/): se construye según su resultado.json y carga cabeza.pt."""
    out = json.loads((carpeta / "resultado.json").read_text(encoding="utf-8"))
    modelo = construir(exp or out["exp"])
    origen = carpeta / "cabeza.pt" if (carpeta / "cabeza.pt").exists() else RUNS / out["derivado_de"] / "cabeza.pt"
    info = modelo.load_state_dict(torch.load(origen, map_location=DEV, weights_only=True), strict=False)
    assert not info.unexpected_keys and all(k.startswith(CONGELADOS) for k in info.missing_keys)
    return modelo, out


CONGELADOS = ("evit.backbone", "defm", "dino.")     # codificadores: de ellos solo se guarda lo que se ajusta


def _guardables(modelo, nombres):
    return {k: v for k, v in modelo.state_dict().items() if not k.startswith(CONGELADOS) or k in nombres}


def evaluar(modelo, datos, posiciones, condiciones, lote=4, por_imagen=None, sin_color=False):
    """mIoU por condición. Las condiciones son deterministas por imagen (semilla = índice en el split). Con
    `por_imagen` (un dict), guarda ahí la intersección y la unión por imagen y clase de cada condición. Con
    `sin_color` (D-18), la entrada de color normalizada es 0, como en el dropout del color."""
    modelo.eval()
    res = {}
    for cond in condiciones:
        conf = torch.zeros(40, 40, dtype=torch.long, device=DEV)
        inter, union = [], []
        for k in range(0, len(posiciones), lote):
            idx = np.sort(posiciones[k:k + lote])
            rgb, _, et = lote_a_gpu(datos, idx)
            pv = [rgbd.condicion(cond, datos["prof"][i], datos["cruda"][i], semilla=int(i)) for i in idx]
            prof = torch.from_numpy(np.stack([p for p, _ in pv])).to(DEV)[:, None]
            valida = torch.from_numpy(np.stack([v for _, v in pv])).to(DEV)[:, None]
            with torch.no_grad(), autocast():
                x = normalizar_rgb(rgb)
                lg = modelo(torch.zeros_like(x) if sin_color else x, prof, valida)
            pred = F.interpolate(lg.float(), et.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
            for j in range(len(idx)):
                m = et[j] != IGNORAR
                c = torch.bincount(40 * et[j][m] + pred[j][m], minlength=1600).view(40, 40)
                conf += c
                if por_imagen is not None:
                    d = c.diag()
                    inter.append(d.cpu().numpy())
                    union.append((c.sum(0) + c.sum(1) - d).cpu().numpy())
        conf = conf.double()
        iou = (conf.diag() / (conf.sum(0) + conf.sum(1) - conf.diag()).clamp(min=1)).cpu().numpy()
        res[cond] = {"miou": float(100 * iou.mean()), "acc_pixel": float(100 * conf.diag().sum() / conf.sum()),
                     "iou_clase": [round(float(100 * x), 2) for x in iou]}
        if por_imagen is not None:
            por_imagen[f"{cond}_inter"] = np.stack(inter).astype(np.int32)
            por_imagen[f"{cond}_union"] = np.stack(union).astype(np.int32)
        if modelo.fusion == "rgb":                       # sin profundidad, todas las condiciones dan lo mismo
            res = {c: res[cond] for c in condiciones}
            if por_imagen is not None:
                por_imagen["nota"] = np.array("modelo sin profundidad: una sola condición, igual en todas")
            break
    return res


def _escribir(ruta, datos):
    """Escritura atómica: un corte no deja un archivo a medias."""
    tmp = ruta.with_suffix(ruta.suffix + ".tmp")
    if isinstance(datos, (dict, list)) and ruta.suffix == ".json":
        tmp.write_text(json.dumps(datos, indent=1, ensure_ascii=False), encoding="utf-8")
    else:
        torch.save(datos, tmp)
    os.replace(tmp, ruta)


def entrenar(exp, lr, semilla, epocas=60, lote=8, validacion=False, humo=False, nombre=None, aux=None,
             guardar_cada=500, pasos_max=None, cortar_en=None):
    """Entrena y evalúa una corrida. `pasos_max` acorta el entrenamiento (pruebas); `cortar_en` simula un corte
    después de ese paso (pruebas de reanudación)."""
    cfg = EXPERIMENTOS[exp]
    if cfg.aux and aux is None:
        aux = cfg.aux[0]
    nombre = nombre or nombre_corrida(exp, lr, semilla, validacion, aux, humo)
    salida = RUNS / nombre
    h = huella(exp, lr, semilla, epocas, lote, validacion, humo, aux)
    if resultado_valido(salida, exp, h):
        print(f"{nombre}: ya está (huella {h})", flush=True)
        return json.loads((salida / "resultado.json").read_text(encoding="utf-8"))
    salida.mkdir(parents=True, exist_ok=True)
    try:
        return _entrenar(exp, cfg, lr, semilla, epocas, lote, validacion, humo, aux, nombre, salida, h,
                         guardar_cada, pasos_max, cortar_en)
    except Exception:
        (salida / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def _entrenar(exp, cfg, lr, semilla, epocas, lote, validacion, humo, aux, nombre, salida, h, guardar_cada,
              pasos_max, cortar_en):
    random.seed(semilla); np.random.seed(semilla); torch.manual_seed(semilla)
    gen = torch.Generator().manual_seed(semilla)
    # D-06: dropout y huecos con su propio generador, para que no cambien el orden de los datos ni el aumento
    gen_f = torch.Generator().manual_seed(semilla + 1_000_003) if cfg.gen_fallos else gen
    # D-18: el aumento del color, con el suyo: no cambia nada de lo que consumen `gen` y `gen_f`
    gen_c = torch.Generator().manual_seed(semilla + 2_000_003) if cfg.aumento_color else None
    if cfg.dropout_color and not (cfg.gen_fallos and cfg.dropout and cfg.dropout + cfg.dropout_color <= 1):
        raise ValueError("el dropout del color sale del número al azar del dropout de la profundidad")
    # D-22: el drop path, con su generador: no cambia nada de lo que consumen los otros
    gen_dp = torch.Generator().manual_seed(semilla + 3_000_003) if cfg.drop_path else None
    if cfg.escala is not None and cfg.maestro:
        raise ValueError("la escala de D-22 no admite un maestro")
    tr_datos = nyuv2.cache("entrenamiento")
    # D-08: con «cruda», los lotes de entrenamiento traen la profundidad del sensor; la evaluación no cambia
    datos_ent = dict(tr_datos, prof=tr_datos["cruda"]) if cfg.huecos == "cruda" else tr_datos
    # D-16: los logits del maestro sobre las imágenes de entrenamiento (memmap, en el orden del split)
    maestro = maestros.logits(cfg.maestro) if cfg.maestro else None
    if validacion:
        pos_tr, pos_ev = nyuv2.validacion_por_escenas()
        ev_datos, condiciones = tr_datos, ["completa"]
    else:
        pos_tr, ev_datos = np.arange(len(tr_datos["rgb"])), nyuv2.cache("test")
        pos_ev = np.arange(len(ev_datos["rgb"]))
        condiciones = rgbd.CONDICIONES + ([] if cfg.historico else rgbd.CONDICIONES_EXTRA)
    if humo:
        epocas, pos_ev = 1, pos_ev[:20]

    modelo = construir(exp)
    modelo.gen_dp = gen_dp
    # D-22: pesos por clase, con las imágenes con las que se entrena
    pesos = (torch.from_numpy(pesos_de_clase(tr_datos, pos_tr, cfg.pesos_clase)).to(DEV)
             if cfg.pesos_clase else None)
    experto = None
    if exp in FIJO:
        experto = experto_de(exp, semilla, validacion)
        modelo.fijar_experto(torch.load(experto / "cabeza.pt", map_location=DEV, weights_only=True))
    nombres = [n for n, p in modelo.named_parameters() if p.requires_grad]
    # D-09, D-12: la etapa de DeFM de E0du y E11du, misma lr reducida; D-13: el último cuarto de DINOv3, también
    codificadores = ("evit.backbone", "defm.", "dino.")
    cod = [p for n, p in modelo.named_parameters() if p.requires_grad and n.startswith(codificadores)]
    resto = [p for n, p in modelo.named_parameters() if p.requires_grad and not n.startswith(codificadores)]
    grupos = [{"params": resto}] + ([{"params": cod, "lr": lr * FACTOR_COD}] if cod else [])
    opt = torch.optim.AdamW(grupos, lr=lr, weight_decay=0.01)
    pasos_ep = len(pos_tr) // lote
    total = 5 if humo else epocas * pasos_ep
    if pasos_max:
        total = min(total, pasos_max)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / 100) * (1 - min(t, total - 1) / total) ** 0.9)
    print(f"{nombre}: {sum(p.numel() for p in modelo.entrenables()) / 1e6:.2f} M entrenables "
          f"({sum(p.numel() for p in cod) / 1e6:.2f} M del codificador), {total} pasos, huella {h}", flush=True)
    if DEV.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    # D-22: media móvil de los pesos que se entrenan; al final se evalúa y se guarda el modelo promediado
    ema = {n: p.detach().clone() for n, p in modelo.named_parameters() if p.requires_grad} if cfg.ema else None
    paso, historial, orden, k0, t_previo = 0, [], None, 0, 0.0
    ruta_estado = salida / "estado.pt"
    if ruta_estado.exists():                                # reanudar (D-06)
        e = torch.load(ruta_estado, map_location="cpu", weights_only=False)
        if e["huella"] != h:
            raise ConfigConflict(f"{ruta_estado}: huella {e['huella']} distinta de {h}")
        info = modelo.load_state_dict({k: v.to(DEV) for k, v in e["modelo"].items()}, strict=False)
        assert not info.unexpected_keys
        opt.load_state_dict(e["opt"]); sched.load_state_dict(e["sched"])
        paso, historial, orden, k0, t_previo = e["paso"], e["historial"], e["orden"], e["k"], e["segundos"]
        gen.set_state(e["gen"]); gen_f.set_state(e["gen_f"])
        if gen_c is not None:
            gen_c.set_state(e["gen_c"])
        if gen_dp is not None:                      # D-22
            gen_dp.set_state(e["gen_dp"])
        if ema is not None:
            ema = {k: v.to(DEV) for k, v in e["ema"].items()}
        torch.set_rng_state(e["torch"]); np.random.set_state(e["numpy"]); random.setstate(e["random"])
        if torch.cuda.is_available() and e.get("cuda") is not None:
            torch.cuda.set_rng_state_all(e["cuda"])
        print(f"  reanudada en el paso {paso}/{total}", flush=True)

    def guardar_estado():
        e = {"huella": h, "modelo": {k: v.cpu() for k, v in _guardables(modelo, nombres).items()},
             "opt": opt.state_dict(), "sched": sched.state_dict(), "paso": paso, "historial": historial,
             "orden": orden, "k": k_sig, "segundos": t_previo + time.time() - t0, "gen": gen.get_state(),
             "gen_f": gen_f.get_state(), "torch": torch.get_rng_state(), "numpy": np.random.get_state(),
             "random": random.getstate(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        if gen_c is not None:                       # D-18
            e["gen_c"] = gen_c.get_state()
        if gen_dp is not None:                      # D-22
            e["gen_dp"] = gen_dp.get_state()
        if ema is not None:
            e["ema"] = {k: v.cpu() for k, v in ema.items()}
        _escribir(ruta_estado, e)

    t0 = time.time()
    modelo.train()
    while paso < total:
        if orden is None:
            orden, k0 = pos_tr[torch.randperm(len(pos_tr), generator=gen).numpy()], 0
        for k in range(k0, len(orden) - lote + 1, lote):
            idx = orden[k:k + lote]
            relleno = None
            if maestro is None and cfg.escala is not None:      # D-22: con la máscara de lo que queda fuera
                rgb, prof, et, relleno = aumentar(*lote_a_gpu(datos_ent, idx), gen, escala=cfg.escala)
            elif maestro is None:
                rgb, prof, et = aumentar(*lote_a_gpu(datos_ent, idx), gen)
            else:       # D-16: los logits del maestro en el orden del lote (lote_a_gpu ordena los índices)
                tl = torch.from_numpy(np.asarray(maestro[np.sort(idx)], dtype=np.float32)).to(DEV)
                rgb, prof, et, tl = aumentar(*lote_a_gpu(datos_ent, idx), gen, extra=tl)
            if cfg.aumento_color:                   # D-18: antes de normalizar; no toca la profundidad ni la etiqueta
                rgb = aumento_color.distorsion_fotometrica(rgb, gen_c)
            if relleno is not None:                 # D-22: el relleno, del color medio también después del aumento
                rgb = torch.where(relleno, (255 * sg.MEAN).to(rgb), rgb)
            sin_color = None
            if cfg.dropout:                         # la muestra pierde toda la profundidad, como «sin»
                u = torch.rand(len(prof), generator=gen_f)
                quita = u < cfg.dropout
                prof = torch.where(quita.to(DEV)[:, None, None, None], torch.zeros_like(prof), prof)
                if cfg.dropout_color:               # D-18: del mismo u; nunca sin color y sin profundidad a la vez
                    sin_color = (u >= cfg.dropout) & (u < cfg.dropout + cfg.dropout_color)
            if cfg.huecos is True:
                prof = rgbd.huecos_entrenamiento(prof, gen_f)
            with autocast():
                x_rgb = normalizar_rgb(rgb)
                if sin_color is not None:
                    x_rgb = torch.where(sin_color.to(DEV)[:, None, None, None], torch.zeros_like(x_rgb), x_rgb)
                sal = modelo(x_rgb, prof / 1e3, prof > 0, todo=True)
            perdida = ce(sal["seg"], et, pesos)
            if cfg.lovasz:              # D-22
                perdida = perdida + cfg.lovasz * lovasz_softmax(sal["seg"], et)
            if maestro is not None:     # D-16: destilación; con α = 0, exactamente la pérdida de E11d
                perdida = (1 - aux) * perdida + aux * maestros.perdida(sal["seg"], tl, cfg.temperatura)
            if "rgb" in sal:      # E8: cada experto con su pérdida; el de profundidad, solo donde hay medida
                et_fus = torch.where(prof[:, 0] > 0, et, torch.full_like(et, IGNORAR))
                if exp in FIJO:   # E9: el experto de color no se entrena
                    perdida = perdida + ce(sal["fus"], et_fus)
                else:
                    perdida = perdida + ce(sal["rgb"], et) + ce(sal["fus"], et_fus)
            if "prof" in sal:     # E7: la profundidad solo enseña
                perdida = perdida + aux * perdida_prof(sal["prof"], prof)
            if not torch.isfinite(perdida):
                raise FloatingPointError(f"pérdida no finita en el paso {paso}")
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            opt.step(); sched.step(); paso += 1
            if ema is not None:         # D-22: al principio pesa más el modelo actual
                d = min(cfg.ema, paso / (paso + 10))
                with torch.no_grad():
                    for n_, p_ in modelo.named_parameters():
                        if n_ in ema:
                            ema[n_].lerp_(p_.detach(), 1 - d)
            historial.append(float(perdida))
            k_sig = k + lote
            if paso % pasos_ep == 0 or paso == total:
                print(f"  paso {paso}/{total}  pérdida {np.mean(historial[-pasos_ep:]):.3f}  "
                      f"{(t_previo + time.time() - t0) / 60:.1f} min", flush=True)
            if guardar_cada and (paso % guardar_cada == 0 or paso == cortar_en) and paso < total:
                guardar_estado()
            if cortar_en is not None and paso == cortar_en:
                raise KeyboardInterrupt(f"corte simulado en el paso {paso}")
            if paso == total:
                break
        orden, k0 = None, 0

    t_ent = t_previo + time.time() - t0
    sin_ema = None
    if ema is not None:                 # D-22: el modelo sin promediar, solo como referencia; después, el promediado
        r0 = evaluar(modelo, ev_datos, pos_ev, ["completa"])["completa"]
        sin_ema = {"completa": {"miou": r0["miou"], "acc_pixel": r0["acc_pixel"]}}
        with torch.no_grad():
            for n_, p_ in modelo.named_parameters():
                if n_ in ema:
                    p_.copy_(ema[n_])
    por_imagen = None if validacion else {}
    res = evaluar(modelo, ev_datos, pos_ev, condiciones, por_imagen=por_imagen)
    out = {"exp": exp, "fusion": cfg.fusion, "lr": lr, "semilla": semilla, "epocas": epocas, "lote": lote,
           "pasos": total, "validacion": validacion, "humo": humo, "minutos_entrenamiento": t_ent / 60,
           "perdida_final": float(np.mean(historial[-pasos_ep:])), "clases": nyuv2.clases40()[1:],
           "evaluado_en": "validación por escenas" if validacion else "test oficial (654)", "resultados": res,
           "huella": h, "config": dataclasses.asdict(cfg), "protocolo": PROTOCOLO, "dispositivo": DEV, "bf16": AMP,
           "memoria_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.startswith("cuda") else None,
           "entorno": procedencia.entorno()}
    if aux is not None:
        out["aux"] = aux
    if sin_ema is not None:             # D-22
        out["sin_media_movil"] = sin_ema
    if cfg.maestro:                     # D-16: qué etiquetas se usaron (α es `aux`)
        im = maestros.info(cfg.maestro)
        out["maestro"] = {"nombre": cfg.maestro, "sha256": im["sha256"], "temperatura": cfg.temperatura,
                          "modelo": im.get("modelo"), "miou_entrenamiento": im.get("miou_entrenamiento")}
    if cfg.entrenable:
        out["entrenable"] = list(cfg.entrenable)
    if experto is not None:
        out["experto"] = experto.name
    # D-13: por espacio en disco (estado.pt de E11dino ~0.9 GB, cabeza.pt ~0.3 GB); D-19: también E11daS y E11daB2
    pesado = cfg.color != "evit_b1"
    if not (validacion and pesado):
        torch.save(_guardables(modelo, nombres), salida / "cabeza.pt")
    if por_imagen:
        np.savez_compressed(salida / "por_imagen.npz", indices=np.asarray(pos_ev), **por_imagen)
    _escribir(salida / "resultado.json", out)       # el último: su presencia marca la corrida como terminada
    if pesado:
        ruta_estado.unlink(missing_ok=True)
    print("  " + "  ".join(f"{c} {r['miou']:.2f}" for c, r in res.items()), flush=True)
    return out


def elegida(exp):
    """(lr, aux) con mayor mIoU en la validación por escenas (profundidad completa), y todas las cifras."""
    val = {}
    for ruta in RUNS.glob(f"val_{exp}_lr*_s0/resultado.json"):
        out = json.loads(ruta.read_text(encoding="utf-8"))
        if out["exp"] != exp:
            continue
        if not EXPERIMENTOS[exp].historico and "huella" not in out:
            raise ConfigConflict(f"{ruta}: validación sin huella")
        val[(out["lr"], out.get("aux"))] = out["resultados"]["completa"]["miou"]
    if not val:
        raise FileNotFoundError(f"no hay barrido de {exp} en {RUNS}")
    # D-06: con empates, la menor lr (antes decidía el orden en que el sistema de archivos lista las carpetas)
    claves = sorted(val, key=lambda k: (k[0], -1 if k[1] is None else k[1]))
    return max(claves, key=val.get), val


def completo(exp, semillas=3, **kw):
    """Barrido en la validación por escenas, elección y 3 semillas en el test. En E7 la lr es la elegida para E1u
    y lo que se barre es el peso de la pérdida auxiliar; en los destilados de D-16, la lr es la elegida para
    `lr_de` (E11d) y lo que se barre es α. Con `semillas` < 3 se detiene antes (D-13: la cola de E11dino para
    después de la semilla 0; al relanzar sin el límite, completa las que faltan)."""
    cfg = EXPERIMENTOS[exp]
    if cfg.lr_de and exp not in AUX:    # D-18: sin barrido, con la lr elegida para `lr_de`
        (lr, _), _ = elegida(cfg.lr_de)
        print(f"{exp}: sin barrido, lr {lr:g} (la elegida para {cfg.lr_de})", flush=True)
        for s in range(semillas):
            entrenar(exp, lr, s, **kw)
        return
    if exp in AUX:
        (lr, _), _ = elegida(cfg.lr_de or "E1u")
        opciones = [(lr, a) for a in AUX[exp]]
    else:
        opciones = [(lr, None) for lr in LRS]
    for lr, a in opciones:
        entrenar(exp, lr, 0, validacion=True, aux=a, **kw)
    while exp in BORDE:                 # D-05: la mejor lr no puede quedar en un extremo del barrido (D-16: α)
        (lr, a), val = elegida(exp)
        if cfg.maestro:
            escala, x, probadas = ESCALA_ALFA, a, sorted(v for _, v in val)
        else:
            escala, x, probadas = ESCALA_LR, lr, sorted(l for l, _ in val)
        i = escala.index(x)
        if x == probadas[-1] and i + 1 < len(escala):
            sig = escala[i + 1]
        elif x == probadas[0] and i > 0:
            sig = escala[i - 1]
        else:
            break
        if cfg.maestro:
            entrenar(exp, lr, 0, validacion=True, aux=sig, **kw)
        else:
            entrenar(exp, sig, 0, validacion=True, **kw)
    (lr, a), val = elegida(exp)
    print(f"{exp}: validación " + ", ".join(f"lr {l:g}{'' if x is None else f' aux {x:g}'}: {v:.2f}"
                                            for (l, x), v in sorted(val.items(), key=str)), flush=True)
    print(f"{exp}: elegida lr {lr:g}" + ("" if a is None else f", aux {a:g}"), flush=True)
    for s in range(semillas):
        entrenar(exp, lr, s, aux=a, **kw)


# ------------------------------------------------------------------------- derivar sin entrenar (D-06)
def equivalentes_en_entrenamiento(origen, destino):
    """¿Dan la misma trayectoria de entrenamiento? Solo si difieren únicamente en la máscara y la máscara no
    puede actuar al entrenar: sin dropout ni huecos todas las celdas valen 1 (profundidad rellenada sin ceros)
    con cualquier modo; con dropout, las muestras completas valen 1 y las quitadas 0 en «binaria» y en
    «fraccional», pero no en «ninguna». Vale igual para la MLCA del codificador (D-07). Con huecos al entrenar,
    simulados o los del sensor (D-08), nunca."""
    a, b = EXPERIMENTOS[origen], EXPERIMENTOS[destino]
    if "mlca" not in (a.fusion, a.codificador) or dataclasses.replace(a, mascara=b.mascara, familia=b.familia,
                                                                      que=b.que) != b:
        return False
    if a.huecos:
        return False
    if a.dropout:
        return {a.mascara, b.mascara} <= {"binaria", "fraccional"}
    return True


def ceros_en_entrenamiento(datos=None):
    """Fracción de píxeles sin profundidad en la profundidad rellenada del entrenamiento. Debe ser 0 para que la
    máscara no actúe al entrenar."""
    datos = datos or nyuv2.cache("entrenamiento")
    n = sum(int((datos["prof"][i] == 0).sum()) for i in range(len(datos["prof"])))
    return n / datos["prof"].size


def derivar(origen, destino):
    """Evalúa los modelos ya entrenados de `origen` con la máscara de `destino` (mismas lr y semillas, también en
    la validación) y guarda los resultados como corridas de `destino` con «derivado_de». Solo si las dos
    configuraciones tienen la misma trayectoria de entrenamiento."""
    if not equivalentes_en_entrenamiento(origen, destino):
        raise ValueError(f"{origen} y {destino} no se entrenan igual: hay que entrenar {destino}")
    ceros = ceros_en_entrenamiento()
    if ceros > 0:
        raise ValueError(f"la profundidad rellenada tiene {100 * ceros:.4f} % de ceros: la máscara actúa al entrenar")
    cfg = EXPERIMENTOS[destino]
    (lr, _), _ = elegida(origen)
    tr, te = nyuv2.cache("entrenamiento"), nyuv2.cache("test")
    _, pos_val = nyuv2.validacion_por_escenas()
    corridas = [(l, 0, True) for (l, _) in sorted(elegida(origen)[1])] + [(lr, s, False) for s in range(3)]
    for l, s, val in corridas:
        src = nombre_corrida(origen, l, s, val)
        dst = RUNS / nombre_corrida(destino, l, s, val)
        base = json.loads((RUNS / src / "resultado.json").read_text(encoding="utf-8"))
        h = huella(destino, l, s, base["epocas"], base["lote"], val, base["humo"], None, derivado_de=src)
        if resultado_valido(dst, destino, h):
            continue
        modelo, _ = cargar(RUNS / src, exp=destino)
        assert modelo.mascara == cfg.mascara
        por_imagen = None if val else {}
        res = evaluar(modelo, tr if val else te, pos_val if val else np.arange(len(te["rgb"])),
                      ["completa"] if val else rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA, por_imagen=por_imagen)
        out = {**{k: base[k] for k in ("lr", "semilla", "epocas", "lote", "pasos", "validacion", "humo",
                                         "minutos_entrenamiento", "perdida_final", "clases", "evaluado_en")},
               "exp": destino, "fusion": cfg.fusion, "resultados": res, "huella": h, "derivado_de": src,
               "nota": f"pesos de {src}, evaluados con la máscara «{cfg.mascara}» (D-06)",
               "ceros_en_entrenamiento": ceros, "config": dataclasses.asdict(cfg), "protocolo": PROTOCOLO,
               "dispositivo": DEV, "bf16": AMP, "entorno": procedencia.entorno()}
        dst.mkdir(parents=True, exist_ok=True)
        if por_imagen:
            np.savez_compressed(dst / "por_imagen.npz", indices=np.arange(len(te["rgb"])), **por_imagen)
        _escribir(dst / "resultado.json", out)
        print(f"{dst.name} (de {src}): " + "  ".join(f"{c} {r['miou']:.2f}" for c, r in res.items()), flush=True)


def reevaluar():
    """Evalúa los modelos finales ya entrenados (runs/rgbd/E*_s*) en las condiciones que les falten, sin
    reentrenar: carga cabeza.pt y añade los resultados a su resultado.json. No cambia las cifras existentes."""
    for ruta in sorted(RUNS.glob("E*_lr*_s[0-9]/resultado.json")):
        out = json.loads(ruta.read_text(encoding="utf-8"))
        conds = rgbd.CONDICIONES + ([] if EXPERIMENTOS[out["exp"]].historico else rgbd.CONDICIONES_EXTRA)
        faltan = [c for c in conds if c not in out["resultados"]]
        if not faltan:
            continue
        modelo, _ = cargar(ruta.parent)
        datos = nyuv2.cache("test")
        nuevos = evaluar(modelo, datos, np.arange(len(datos["rgb"])), faltan)
        out["resultados"].update({c: nuevos[c] for c in faltan})
        _escribir(ruta, out)
        print(ruta.parent.name, "  ".join(f"{c} {nuevos[c]['miou']:.2f}" for c in faltan), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(FUSION))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--aux", type=float, default=None)
    ap.add_argument("--barrido", choices=list(FUSION))
    ap.add_argument("--completo", choices=list(FUSION), nargs="+")
    ap.add_argument("--derivar", nargs=2, metavar=("ORIGEN", "DESTINO"))
    ap.add_argument("--humo", choices=list(FUSION), nargs="*", help="sin nombres, todos los experimentos")
    ap.add_argument("--reevaluar", action="store_true")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--guardar-cada", type=int, default=500)
    ap.add_argument("--semillas", type=int, default=3, choices=(0, 1, 2, 3),
                    help="con --completo (D-13); 0: solo el barrido de la lr (D-24)")
    a = ap.parse_args(argv)
    kw = {"guardar_cada": a.guardar_cada}
    if a.listar:
        for e, c in EXPERIMENTOS.items():
            print(f"{e:6s} {c.familia:14s} {c.que}")
    elif a.reevaluar:
        reevaluar()
    elif a.derivar:
        derivar(*a.derivar)
    elif a.humo is not None:
        # sin nombres, todos menos E9, los de DINOv3 (D-13: sus pesos se descargan con una cuenta autorizada) y los
        # destilados (D-16: necesitan antes las etiquetas del maestro)
        for exp in a.humo or [e for e in FUSION if e not in FIJO and EXPERIMENTOS[e].color == "evit_b1"
                              and not EXPERIMENTOS[e].maestro]:
            entrenar(exp, 1e-3, 0, humo=True, **kw)
    elif a.completo:
        for exp in a.completo:
            completo(exp, semillas=a.semillas, **kw)
    elif a.barrido:
        for lr in LRS:
            entrenar(a.barrido, lr, 0, epocas=a.epocas, validacion=True, **kw)
    elif a.exp:
        entrenar(a.exp, a.lr, a.semilla, epocas=a.epocas, aux=a.aux, **kw)
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
