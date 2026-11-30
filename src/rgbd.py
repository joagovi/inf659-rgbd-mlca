# -*- coding: utf-8 -*-
"""Segmentador RGB-D de la propuesta: EfficientViT-B1 (color) y DeFM ResNet-18 (profundidad), congelados.

Se entrenan solo la fusión y la cabeza de EfficientViT (preentrenada en ADE20K, con el clasificador cambiado a
40 clases). La fusión actúa en las tres escalas que lee la cabeza (1/8, 1/16, 1/32), emparejadas con P3-P5 de
DeFM (`09_mlca_bloque` §2.2):

- `rgb` (E1): sin profundidad.
- `concat` (E2): f_color + W·f_prof, con W (1×1, sin sesgo) iniciada en cero. Equivale a concatenar y proyectar
  con la parte de color fija en la identidad, así que E1 es el caso W = 0. Sin máscara: los huecos entran.
- `mlca` (E3, E4, E5): f_color + MLCA(f_color, f_prof, m) (`mlca.py`). Lo único que cambia entre E3 y E4 es m
  (`preparar_mascara`, D-06): «ninguna» (E3), «binaria» (E4c, como el resumen) o «fraccional» (E4 y E5 de la
  v3; ablación E4cf).
- `respaldo` (E8): dos expertos, la cabeza de E1 sobre el color y la de E2 sobre la fusión, mezclados por píxel
  con una compuerta que solo mira la validez de la profundidad (`Compuerta`). Donde no hay ninguna medida
  cerca, la compuerta vale 0 y la salida es exactamente la del experto de color (D-03). Con `experto_fijo`
  (E9), el experto de color es un E1u ya entrenado, con su última etapa y su cabeza congeladas (D-04).
- `prof` (E0d, E0dr, E0du; D-09): sin color, el simétrico de E1. La cabeza lee solo W·f_prof en cada escala, con W
  (1×1, sin sesgo) iniciada como cualquier capa nueva: no hay una ruta de color que conservar. El codificador de
  color no se ejecuta.

Qué rasgos de profundidad (D-05): en los pesos publicados de DeFM ResNet-18, P3 y P5 no dependen de la entrada
(las convoluciones de salida de la BiFPN para esos niveles tienen pesos de ~1e-9, y en P5 también los pesos de
fusión son 0): hasta E9, solo P4 (1/16) lleva información de la profundidad, y en 1/8 y 1/32 la fusión suma una
constante. Con `rasgos_prof="c3p4c5"` (E10, E11), en 1/8 y 1/32 se usan las etapas del ResNet de DeFM (C3, C5),
normalizadas por posición sin parámetros, como DeFM hace con sus salidas densas; en 1/16 sigue P4.

Dónde entra la profundidad (D-05): en todas, en los rasgos que lee la cabeza, después del codificador de color
(que nunca la ve). Con `codificador` (E11, solo `concat`), la última etapa del color lee además f_1/16 + W'·P4,
con W' propia (1×1, iniciada en cero), como la rectificación de CMX antes de la etapa siguiente; con W' = 0 es la
misma red que sin ella. Con `codificador="mlca"` (D-07: E3e, E4e, E3ed, E4ed), la última etapa lee en su lugar
MLCA(f_1/16, P4, m), con la máscara de `preparar_mascara` en la rejilla de 1/16; la proyección de salida del bloque
empieza en cero, así que al inicio también es la misma red. Las sumas de la cabeza siguen como en E11: respecto de
E11 solo cambia cómo entra la profundidad al codificador.

Qué codificador de color (D-13, después del cierre): con `color="dinov3_vitl16"` (o «dinov3_vitb16»), DINOv3
(Siméoni et al., 2025, arXiv 2508.10104) reemplaza a EfficientViT-B1, del que queda solo la cabeza (ADE20K). La cabeza
sigue leyendo tres escalas: 1/8 de la salida de la capa n/2, 1/16 de la 3n/4 y 1/32 de la última, cada una con la
LayerNorm final de DINOv3 y un adaptador nuevo (1×1 a 64, 128 y 256 canales, y ×2 con una convolución traspuesta, ×1 o
×½ con una 3×3 de paso 2), como el reensamblado de DPT. El último cuarto de las capas hace de «stage4»: se ajusta con
`entrenable=("stage4",)` y, con `codificador`, sus tokens de imagen (no el de clase ni los registros) reciben además
W'·P4 (1×1, de 128 canales a la anchura de DINOv3, iniciada en cero). DINOv3 queda siempre en evaluación: en modo de
entrenamiento sus RoPE desplazan y reescalan las coordenadas al azar.

Otros codificadores de color (D-19, después del cierre), en las mismas configuraciones que D-13 (las de E1 y E11). Con
`color="dinov3_vits16"`, DINOv3 ViT-S/16 con los pesos convertidos por timm (`dinov3_timm`: conversión de los nombres
y compuerta contra timm) y la regla de D-13: la cabeza de EfficientViT-B1 lee las capas 6, 9 y 12, y las capas 10 a 12
hacen de «stage4». Con `color="evit_b2"`, EfficientViT-B2 de ADE20K entero, con su propia cabeza (96 canales): el
control de tamaño. La fusión toma sus anchuras (96, 192 y 384 canales; W' de 128 a 192).

D-24 (después del cierre): con `color="dinov3_vitb16_timm"`, DINOv3 ViT-B/16 con los pesos de timm, por el mismo camino
que el ViT-S (`dinov3_timm`) y con la misma regla: capas 6, 9 y 12 para la cabeza y 10 a 12 como «stage4»; W' va de
128 a 768 canales. `color="dinov3_vitb16"` sigue siendo el ViT-B de D-13, con los pesos de Meta.

Cambios de receta sobre DINOv3 (D-22, después del cierre), los tres desactivados por omisión y sin efecto en los modelos
anteriores. `drop_path`: al entrenar, cada capa del último cuarto se salta entera con esa probabilidad, por muestra
(Huang et al., 2016), con el generador `gen_dp`. `lora`: adaptadores de ese rango (Hu et al., 2021; α = 2·rango) sobre
las proyecciones q y v de las capas congeladas, con B iniciada en cero, así que al inicio es la misma red; el gradiente
pasa entonces por todas las capas. `cabeza_ancho`: la cabeza de EfficientViT-Seg con esa anchura en lugar de 64, sin
preentrenar. LoRA y la cabeza ancha se crean al final, para no cambiar la inicialización de los demás módulos.

Opciones que no dependen de la fusión (D-03): `entrenable` deja ajustar etapas del codificador de color (E1u,
E7, E2u, E9, E10, E11) o, con «defm_layer4», la última etapa del ResNet de DeFM (E0du, D-09, y E11du, D-12; sus
normalizaciones son GroupNorm, sin estadísticas que se muevan), y `aux_prof` añade una cabeza que predice la profundidad solo para
entrenar (E7).

También las condiciones de evaluación de la profundidad (propuesta §7; D-01). Uso de IA: escrito con asistencia
de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import copy
import math
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import dinov3_timm
import efficientvit_seg as S
from mlca import MLCA, validez_a_rasgos

DEFM_MEAN = torch.tensor([0.248880, 0.495620, 0.492858]).view(1, 3, 1, 1)   # defm/utils/utils.py
DEFM_STD = torch.tensor([0.139357, 0.271314, 0.297177]).view(1, 3, 1, 1)
PARES = [("stage2", "P3"), ("stage3", "P4"), ("stage4", "P5")]           # color y profundidad a la misma escala
RASGOS_PROF = {"p3p4p5": PARES, "c3p4c5": [("stage2", "C3"), ("stage3", "P4"), ("stage4", "C5")]}   # D-05
CANALES_PROF = {"P3": 128, "P4": 128, "P5": 128, "C3": 128, "C5": 512}
# D-26: DeFM ViT-S/14 en lugar del ResNet-18 («vits14»). Las salidas de las capas 6, 9 y 12, con la LayerNorm final,
# ocupan el lugar de C3, P4 y C5 (1/8, 1/16 y 1/32), con 384 canales
RASGOS_PROF["vits14"] = RASGOS_PROF["c3p4c5"]
CANALES_VIT = {"C3": 384, "P4": 384, "C5": 384}
CAPAS_VIT = (5, 8, 11)


def entrada_defm(prof_m, valida):
    """Profundidad métrica (B,1,H,W) en metros y validez (B,1,H,W) bool -> entrada normalizada de DeFM (B,3,H,W).

    Es `convert_to_3channel_metric` del código oficial, en torch, con una diferencia declarada (D-01 en `DECISIONES.md`): el mínimo
    y el máximo del tercer canal se toman solo sobre los píxeles válidos. Los huecos valen 0 en los tres canales,
    como en el oficial.
    """
    d = torch.where(valida, prof_m.clamp(0, 100), torch.zeros_like(prof_m))
    lg = torch.log1p(d)
    c1 = lg / math.log1p(100.0)
    c2 = (lg / math.log1p(9.0)).clamp(0, 1)                  # 9 m y no 10: lo explica el código oficial
    inf = torch.full_like(lg, float("inf"))
    lmin = torch.where(valida, lg, inf).amin(dim=(2, 3), keepdim=True)
    lmax = torch.where(valida, lg, -inf).amax(dim=(2, 3), keepdim=True)
    rango = lmax - lmin
    ok = torch.isfinite(rango) & (rango > 0)
    c3 = torch.where(ok & valida, (lg - lmin) / torch.where(ok, rango, torch.ones_like(rango)), torch.zeros_like(lg))
    x = torch.cat([c1, c2, c3], 1)
    return (x - DEFM_MEAN.to(x.device)) / DEFM_STD.to(x.device)


def cargar_defm(pesos=None):
    """DeFM ResNet-18 con el código de un commit fijo y el checkpoint registrado (D-06, `procedencia.py`).

    Hasta la v3 se cargaba `leggedrobotics/defm:main`, sin fijar. El código del modelo es el mismo en todos los
    commits desde abril de 2026, así que la red construida no cambia; lo que cambia es que ahora queda constancia
    del commit y del SHA-256 de los pesos. La construcción consume el generador global igual que antes (la red
    se crea con inicialización aleatoria y después se cargan los pesos), así que las semillas de los
    experimentos históricos dan la misma inicialización de los módulos entrenables.
    """
    import procedencia as P
    if pesos is None:
        pesos = not P.sin_pesos()
    kw = {"pretrained": bool(pesos)}
    if pesos:
        ruta = P.ruta_pesos("defm_resnet18.pth", "RGBD_DEFM_PESOS", P.DEFM_HF_REPO, P.DEFM_HF_REVISION)
        P.registrar("defm_resnet18.pth", ruta)
        kw["pretrained_path"] = ruta
    local = os.environ.get("RGBD_DEFM_REPO")

    def construir(**k):
        if local:
            return torch.hub.load(local, "defm_resnet18", source="local", verbose=False, **k)
        return torch.hub.load(f"leggedrobotics/defm:{P.DEFM_COMMIT}", "defm_resnet18", trust_repo=True,
                              skip_validation=True, verbose=False, **k)
    m = construir(**kw)
    return m if pesos else P.pesos_aleatorios_fijos(m, lambda: construir(**kw), semilla=2)


def cargar_defm_vit(pesos=None):
    """D-26: DeFM ViT-S/14, con el código del mismo commit fijo que el ResNet-18 y el checkpoint registrado.

    Se construye con la configuración empaquetada en el commit (`pretrained=False`: no se lee nada de la red) y los
    pesos se cargan aquí con `strict=True`: el cargador oficial usa `strict=False` y solo imprime lo que no carga.
    La compuerta (`tools/compuerta_defm_vit.py`) comprueba que el resultado es el del cargador oficial."""
    import procedencia as P
    if pesos is None:
        pesos = not P.sin_pesos()
    local = os.environ.get("RGBD_DEFM_REPO")

    def construir():
        if local:
            return torch.hub.load(local, "defm_vit_s14", source="local", verbose=False, pretrained=False)
        return torch.hub.load(f"leggedrobotics/defm:{P.DEFM_COMMIT}", "defm_vit_s14", trust_repo=True,
                              skip_validation=True, verbose=False, pretrained=False)
    m = construir()
    if not pesos:
        return P.pesos_aleatorios_fijos(m, construir, semilla=2)
    ruta = P.ruta_pesos("defm_vit_s14.pth", "RGBD_DEFM_VIT_PESOS", P.DEFM_HF_REPO, P.DEFM_HF_REVISION)
    P.registrar("defm_vit_s14.pth", ruta)
    estado = torch.load(ruta, map_location="cpu", weights_only=True)
    m.load_state_dict(estado.get("model", estado), strict=True)
    return m


def rasgos_defm_vit(defm, prof_m, valida):
    """D-26: rasgos de DeFM ViT-S/14 con los nombres de C3, P4 y C5. La entrada de DeFM (la de siempre) pasa de H×W a
    (H/16·14)×(W/16·14) con el vecino más cercano: los huecos no se mezclan con lo medido, y las fichas caen en la
    rejilla de 1/16. Las capas 6, 9 y 12, sin la ficha de clase y con la LayerNorm final (como
    `get_intermediate_layers(norm=True)` del código oficial), pasan a 1/8 (bilineal ×2), 1/16 y 1/32 (promedio de
    2×2), sin parámetros."""
    x = entrada_defm(prof_m, valida)
    h, w = x.shape[-2:]
    p = defm.patch_size
    x = F.interpolate(x, size=(h // 16 * p, w // 16 * p), mode="nearest")
    c3, p4, c5 = defm.get_intermediate_layers(x, n=CAPAS_VIT, reshape=True, norm=True)
    return {"C3": F.interpolate(c3, scale_factor=2, mode="bilinear", align_corners=False), "P4": p4,
            "C5": F.avg_pool2d(c5, 2)}


def preparar_mascara(m, modo, umbral=0.5):
    """Fracción válida por celda (B,1,h,w) -> pesos m_j de MLCA según el modo (D-06):

    - «fraccional» (E4 y E5 de la v3, y la ablación E4cf): m_j = fracción de píxeles con medida en la celda.
    - «binaria» (el resumen de WAIMLAp): m_j = 1 si la fracción supera `umbral`, 0 si no.
    - «ninguna» (E3): m_j = 1 en todas las celdas; los huecos entran a la atención con lo que DeFM haga de ellos.

    Con profundidad completa las tres dan m = 1 en todas las celdas, y E3 y E4 calculan lo mismo.
    """
    if modo == "fraccional":
        return m
    if modo == "binaria":
        return (m > umbral).to(m.dtype)
    if modo == "ninguna":
        return torch.ones_like(m)
    raise ValueError(modo)


def rasgos_defm(defm, prof_m, valida, cuales="p3p4p5"):
    """Rasgos densos de DeFM para la fusión. «p3p4p5»: las salidas de su BiFPN (`dense_bifpn`), como hasta D-04.
    «c3p4c5» (D-05): C3 y C5 del ResNet, con LayerNorm por posición sin parámetros, y P4 de la BiFPN, calculados
    en una sola pasada como en `ResNetBiFPN.forward` del código oficial. «vits14» (D-26): los de DeFM ViT-S/14
    (`rasgos_defm_vit`)."""
    if cuales == "vits14":
        return rasgos_defm_vit(defm, prof_m, valida)
    x = entrada_defm(prof_m, valida)
    if cuales == "p3p4p5":
        return defm(x)["dense_bifpn"]
    c = OrderedDict(defm.backbone(x).items())
    por_posicion = lambda t, ln: ln(t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)   # noqa: E731
    sin_param = lambda t: F.layer_norm(t, t.shape[-1:])                          # noqa: E731
    return {"C3": por_posicion(c["c3"], sin_param), "P4": por_posicion(defm.fpn(c)["c4"], defm.norm_patch),
            "C5": por_posicion(c["c5"], sin_param)}


# D-13: arquitectura de las variantes de DINOv3 (la de sus config.json). Sin pesos (pruebas, medidas de costo) se
# construyen con ella; con RGBD_DINOV3_PEQUENO, con una diminuta de la misma estructura, para las pruebas en CPU.
DINOV3_ARQ = {
    "dinov3_vitl16": dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16),
    "dinov3_vitb16": dict(hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12)}
DINOV3_PEQUENO = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2)
# D-19: EfficientViT-Seg de ADE20K como codificador de color y cabeza: variante y anchura de sus etapas 2 a 4. Los
# DINOv3 de timm (ViT-S/16, D-19, y ViT-B/16, D-24) están en `dinov3_timm.ARQ`.
EVIT = {"evit_b1": ("b1", (64, 128, 256)), "evit_b2": ("b2", (96, 192, 384))}


def cargar_dinov3(variante, pesos=None):
    """DINOv3 congelado y en evaluación (D-13). La red es `DINOv3ViTModel` de `transformers` (no se ejecuta código
    descargado); los pesos, model.safetensors de Hugging Face en la revisión fijada, con su SHA-256 comprobado
    (`procedencia`). Sin pesos, la misma arquitectura con una inicialización aleatoria fija."""
    import procedencia as P
    if variante in dinov3_timm.ARQ:         # D-19: pesos de timm, convertidos y con la compuerta pasada
        return dinov3_timm.cargar(variante, pesos).eval().requires_grad_(False)
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    if pesos is None:
        pesos = not P.sin_pesos()
    if pesos:
        carpeta = Path(P.ruta_dinov3(variante))
        P.registrar(f"{variante}.safetensors", carpeta / "model.safetensors")
        m = DINOv3ViTModel.from_pretrained(carpeta, attn_implementation="sdpa")
    else:
        pequeno = os.environ.get("RGBD_DINOV3_PEQUENO", "") not in ("", "0")
        cfg = DINOv3ViTConfig(**(DINOV3_PEQUENO if pequeno else DINOV3_ARQ[variante]), patch_size=16,
                              num_register_tokens=4, key_bias=False, layerscale_value=1e-5)
        cfg._attn_implementation = "sdpa"
        m = P.pesos_aleatorios_fijos(DINOv3ViTModel(cfg), lambda: DINOv3ViTModel(cfg), semilla=3)
    return m.eval().requires_grad_(False)


def nueva_cabeza(cabeza, n):
    """Copia de la cabeza de EfficientViT-Seg (ADE20K) con el clasificador 64 -> 150 cambiado a n salidas."""
    c = copy.deepcopy(cabeza)
    capa = c.output_ops[0].op_list[-1]
    assert capa.conv.out_channels == 150
    capa.conv = nn.Conv2d(capa.conv.in_channels, n, 1, bias=True)
    return c


class LoRA(nn.Module):
    """D-22: ΔW = (α/r)·B·A sobre una proyección lineal congelada (Hu et al., 2021). A al azar y B en cero: al inicio
    no cambia nada."""

    def __init__(self, d, r, alfa):
        super().__init__()
        self.A = nn.Linear(d, r, bias=False)
        self.B = nn.Linear(r, d, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.escala = alfa / r

    def forward(self, x):
        return self.B(self.A(x)) * self.escala


def cabeza_ancha(cabeza, n, ancho, canales):
    """D-22: cabeza de EfficientViT-Seg con la estructura de la del B1 de ADE20K (3 bloques MBConv, salida en 1/8) y
    `ancho` canales en lugar de 64, con la inicialización por omisión. `canales`: los de 1/32, 1/16 y 1/8."""
    c = type(cabeza)(fid_list=["stage4", "stage3", "stage2"], in_channel_list=list(canales), stride_list=[32, 16, 8],
                     head_stride=8, head_width=ancho, head_depth=3, expand_ratio=4, middle_op="mbconv",
                     final_expand=None, n_classes=n)
    for m in c.modules():                       # como `set_norm_eps` al cargar EfficientViT
        if isinstance(m, nn.BatchNorm2d):
            m.eps = 1e-5
    return c


def salida(cabeza, f):
    """La cabeza de EfficientViT escribe «segout» en el diccionario que recibe: se le pasa una copia."""
    return cabeza(dict(f))["segout"]


class Compuerta(nn.Module):
    """α ∈ [0, 1] por píxel (a la resolución de la cabeza, 1/8) a partir de la validez de la profundidad:

        α = σ(w · [m_1, m_5, m_15] + b) · m_15

    m_k es la fracción de píxeles con medida en una ventana de k×k celdas (8, 40 y 120 píxeles de imagen). Las
    ventanas grandes avisan de que los rasgos de DeFM ya vienen alterados por un hueco cercano. Sin ninguna
    medida en la ventana grande, α = 0 exacto. Al inicio w = b = 0, así que α = m_15 / 2 (D-03)."""
    VENTANAS = (1, 5, 15)

    def __init__(self):
        super().__init__()
        self.lin = nn.Conv2d(len(self.VENTANAS), 1, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, valida, tam):
        m = F.adaptive_avg_pool2d(valida.float(), tam)
        ms = [m if k == 1 else F.avg_pool2d(m, k, 1, k // 2, count_include_pad=False) for k in self.VENTANAS]
        return torch.sigmoid(self.lin(torch.cat(ms, 1))) * ms[-1]


class RGBD(nn.Module):
    def __init__(self, fusion="rgb", n_clases=40, entrenable=(), aux_prof=False, experto_fijo=False,
                 rasgos_prof="p3p4p5", codificador=False, mascara="fraccional", umbral=0.5, color="evit_b1",
                 drop_path=0.0, lora=0, cabeza_ancho=0):
        super().__init__()
        if (drop_path or lora or cabeza_ancho) and color not in list(DINOV3_ARQ) + list(dinov3_timm.ARQ):
            raise ValueError("drop_path, lora y cabeza_ancho (D-22) solo con DINOv3 como codificador de color")
        if not 0 <= drop_path < 1:
            raise ValueError(f"drop_path={drop_path!r}")
        self.drop_path, self.gen_dp, self.lora = drop_path, None, None
        if color != "evit_b1":              # D-13 y D-19: otros codificadores, solo en las configuraciones de E1 y E11
            otros = list(DINOV3_ARQ) + list(dinov3_timm.ARQ) + [c for c in EVIT if c != "evit_b1"]
            if color not in otros:
                raise ValueError(f"color={color!r}: «evit_b1» o uno de {otros}")
            if fusion not in ("rgb", "concat") or codificador not in (False, True) or aux_prof or experto_fijo:
                raise ValueError(f"{color} (D-13, D-19) solo con las fusiones «rgb» y «concat» y la suma W'·P4 en el "
                                 "codificador")
            if any(e not in ("stage4", "defm_layer4") for e in entrenable):
                raise ValueError(f"con {color} solo se ajusta la última etapa del color («stage4»)")
        self.fusion, self.entrenable, self.codificador = fusion, tuple(entrenable), codificador
        if mascara not in ("fraccional", "binaria", "ninguna"):
            raise ValueError(mascara)
        if codificador not in (False, True, "mlca"):
            raise ValueError(f"codificador={codificador!r}: False, True (suma, E11) o «mlca» (D-07)")
        if fusion != "mlca" and codificador != "mlca" and mascara != "fraccional":
            raise ValueError("la máscara solo se aplica a la fusión «mlca»")
        self.mascara, self.umbral = mascara, umbral     # D-06: E3 «ninguna», E4c «binaria», E4/E5/E4cf «fraccional»
        self.rasgos_prof, self.pares = rasgos_prof, RASGOS_PROF[rasgos_prof]
        canales = CANALES_VIT if rasgos_prof == "vits14" else CANALES_PROF          # D-26
        if rasgos_prof == "vits14" and (fusion != "concat" or codificador == "mlca" or "defm_layer4" in entrenable):
            raise ValueError("«vits14» (D-26) solo con la fusión «concat», la suma W'·P4 y DeFM congelado")
        self.etapa4_rgb = None
        if codificador and fusion != "concat":
            raise ValueError("codificador solo con la fusión «concat»")
        if "defm_layer4" in self.entrenable and fusion == "rgb":
            raise ValueError("defm_layer4 sin profundidad")
        variante_evit, anchos = EVIT.get(color, EVIT["evit_b1"])        # D-19; con DINOv3, la cabeza es la del B1
        self.evit = S.cargar_efficientvit(variante_evit, "ade20k")
        cabeza_ade = self.evit.head                                      # clasificador 64 -> 150 de ADE20K (B2: 96)
        self.evit.head = nueva_cabeza(cabeza_ade, n_clases)
        c_rgb = dict(zip(("stage2", "stage3", "stage4"), anchos))
        self.dino = None
        if color in EVIT:
            self.evit.backbone.requires_grad_(False)
            for e in self.entrenable:                                   # E1u, E7: «stage4» = stages[3]
                if e != "defm_layer4":
                    self.evit.backbone.stages[int(e.removeprefix("stage")) - 1].requires_grad_(True)
        else:                               # D-13: el color lo da DINOv3; de EfficientViT queda la cabeza
            self.evit.backbone = nn.Identity()
            self.dino = cargar_dinov3(color)
            n, d = self.dino.config.num_hidden_layers, self.dino.config.hidden_size
            self.capas_dino = (n // 2 - 1, 3 * n // 4 - 1)          # salidas para 1/8 y 1/16; 1/32, la última
            if "stage4" in self.entrenable:
                self.dino.layer[3 * n // 4:].requires_grad_(True)
            self.adapt = nn.ModuleDict({
                "stage2": nn.Sequential(nn.Conv2d(d, c_rgb["stage2"], 1),
                                        nn.ConvTranspose2d(c_rgb["stage2"], c_rgb["stage2"], 2, stride=2)),
                "stage3": nn.Conv2d(d, c_rgb["stage3"], 1),
                "stage4": nn.Sequential(nn.Conv2d(d, c_rgb["stage4"], 1),
                                        nn.Conv2d(c_rgb["stage4"], c_rgb["stage4"], 3, stride=2, padding=1))})
        self.cabeza_prof = None
        if aux_prof:                    # E7: arranca prediciendo 0 (la pérdida es la varianza del log de la prof.)
            self.cabeza_prof = nueva_cabeza(cabeza_ade, 1)
            capa = self.cabeza_prof.output_ops[0].op_list[-1].conv
            nn.init.zeros_(capa.weight)
            nn.init.zeros_(capa.bias)
        if fusion == "rgb":
            self.defm = None
        else:
            self.defm = (cargar_defm_vit() if rasgos_prof == "vits14" else cargar_defm()).requires_grad_(False)
            if "defm_layer4" in self.entrenable:                       # E0du (D-09)
                self.defm.backbone.layer4.requires_grad_(True)
            if fusion in ("concat", "respaldo"):
                self.fus = nn.ModuleDict({c: nn.Conv2d(canales[d], c_rgb[c], 1, bias=False)
                                          for c, d in self.pares})
                for m in self.fus.values():
                    nn.init.zeros_(m.weight)
                if codificador == "mlca":   # D-07: MLCA en lugar de W', con la salida iniciada en cero
                    self.fus_cod = MLCA(c_rgb["stage3"], CANALES_PROF["P4"], cabezas=4)
                elif codificador:           # E11: W' de la profundidad de 1/16 a la entrada de la última etapa
                    sal_cod = c_rgb["stage3"] if self.dino is None else self.dino.config.hidden_size   # D-13
                    self.fus_cod = nn.Conv2d(canales["P4"], sal_cod, 1, bias=False)
                    nn.init.zeros_(self.fus_cod.weight)
                if fusion == "respaldo":                                # experto de color y compuerta
                    self.cabeza_rgb = nueva_cabeza(cabeza_ade, n_clases)
                    self.compuerta = Compuerta()
                    if experto_fijo:        # E9: copia propia de la última etapa; los pesos, de `fijar_experto`
                        self.etapa4_rgb = copy.deepcopy(self.evit.backbone.stages[3]).requires_grad_(False)
                        self.cabeza_rgb.requires_grad_(False)
            elif fusion == "mlca":
                self.fus = nn.ModuleDict({c: MLCA(c_rgb[c], CANALES_PROF[d], cabezas=4) for c, d in self.pares})
            elif fusion == "prof":          # D-09: W con la inicialización por defecto de Conv2d
                self.fus = nn.ModuleDict({c: nn.Conv2d(CANALES_PROF[d], c_rgb[c], 1, bias=False)
                                          for c, d in self.pares})
            else:
                raise ValueError(fusion)
        if experto_fijo and self.etapa4_rgb is None:
            raise ValueError("experto_fijo solo con la fusión «respaldo»")
        if lora:                            # D-22: al final, para no cambiar la inicialización de lo anterior
            n, d = self.dino.config.num_hidden_layers, self.dino.config.hidden_size
            self.lora = nn.ModuleDict()
            for i in range(3 * n // 4):     # las capas congeladas; el último cuarto se ajusta entero
                for p in ("q", "v"):
                    self.lora[f"{p}{i}"] = LoRA(d, lora, 2 * lora)
                    getattr(self.dino.layer[i].attention, f"{p}_proj").register_forward_hook(
                        lambda mod, ent, sal, l=self.lora[f"{p}{i}"]: sal + l(ent[0]))
        if cabeza_ancho:
            self.evit.head = cabeza_ancha(cabeza_ade, n_clases, cabeza_ancho,
                                          [c_rgb["stage4"], c_rgb["stage3"], c_rgb["stage2"]])

    def train(self, modo=True):
        super().train(modo)
        self.evit.backbone.eval()                # congelado o no, BN con sus estadísticas de ADE20K
        if self.dino is not None:                # D-13: sin el aumento al azar de las coordenadas de sus RoPE
            self.dino.eval()
        if self.defm is not None:
            self.defm.eval()
        if self.etapa4_rgb is not None:          # E9: el experto de color no cambia, tampoco sus BN
            self.etapa4_rgb.eval()
            self.cabeza_rgb.eval()
        return self

    def entrenables(self):
        return [p for p in self.parameters() if p.requires_grad]

    def fijar_experto(self, estado):
        """E9: carga como experto de color la última etapa y la cabeza de un E1u ya entrenado (su cabeza.pt). Las
        estadísticas de BN de esa etapa no se guardan en cabeza.pt; son las de ADE20K, las de la copia."""
        nuevo = {}
        for k, v in estado.items():
            if k.startswith("evit.backbone.stages.3."):
                nuevo["etapa4_rgb." + k.removeprefix("evit.backbone.stages.3.")] = v
            elif k.startswith("evit.head."):
                nuevo["cabeza_rgb." + k.removeprefix("evit.head.")] = v
            else:
                raise KeyError(f"{k}: no es de un E1u")
        info = self.load_state_dict(nuevo, strict=False)
        faltan = [k for k in info.missing_keys if k.startswith(("etapa4_rgb.", "cabeza_rgb."))]
        assert not info.unexpected_keys
        assert all(k.startswith("etapa4_rgb.") and k.endswith(("running_mean", "running_var", "num_batches_tracked"))
                   for k in faltan), faltan

    def etapa(self, i, x):
        """Etapa i (1-4) del codificador de color; solo las de `entrenable` llevan gradiente."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and f"stage{i}" in self.entrenable):
            return self.evit.backbone.stages[i - 1](x)

    def color(self, rgb_norm, etapas=4):
        """Rasgos de EfficientViT por etapas, como `backbone.forward`, hasta la etapa `etapas`."""
        if self.dino is not None:
            return self.color_dino(rgb_norm, etapas)
        bb = self.evit.backbone
        with torch.no_grad():
            f = {"input": rgb_norm, "stage0": bb.input_stem(rgb_norm)}
        x = f["stage0"]
        for i in range(1, etapas + 1):
            f[f"stage{i}"] = x = self.etapa(i, x)
        f["stage_final"] = x
        return f

    def color_dino(self, x, etapas=4):
        """D-13: rasgos de DINOv3 con los nombres que lee la cabeza. Hasta la capa 3n/4 no hay gradiente; sus tokens
        («tokens3») y las RoPE quedan para la «etapa 4», el último cuarto de las capas."""
        m = self.dino
        with torch.no_grad():
            t = m.embeddings(x)
            rope = m.rope_embeddings(x)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.lora is not None):       # D-22: con LoRA, sí
            for i in range(self.capas_dino[1] + 1):
                t = m.layer[i](t, position_embeddings=rope)
                if i == self.capas_dino[0]:
                    t2 = t
        f = {"input": x, "stage2": self.adapt["stage2"](self.mapa_dino(t2, x)),
             "stage3": self.adapt["stage3"](self.mapa_dino(t, x)), "tokens3": t, "rope": rope}
        if etapas == 4:
            f["stage4"] = f["stage_final"] = self.etapa_dino(f)
        return f

    def mapa_dino(self, t, x, norma=True):
        """Tokens de imagen de DINOv3 (sin el de clase ni los registros), con su LayerNorm final -> (B, d, H/16, W/16)."""
        m = self.dino
        t = t[:, 1 + m.config.num_register_tokens:]
        t = m.norm(t) if norma else t
        p = m.config.patch_size
        return t.transpose(1, 2).reshape(len(t), -1, x.shape[-2] // p, x.shape[-1] // p)

    def etapa_dino(self, f, extra=None):
        """D-13: el último cuarto de DINOv3 («stage4») -> rasgos de 1/32. `extra` (B, d, H/16, W/16), W'·P4, se suma a
        los tokens de imagen a su entrada. Con gradiente si se ajusta o si hay que llevarlo hasta W'."""
        m, t = self.dino, f["tokens3"]
        if extra is not None:
            k = 1 + m.config.num_register_tokens
            t = torch.cat([t[:, :k], t[:, k:] + extra.flatten(2).transpose(1, 2)], 1)
        with torch.set_grad_enabled(torch.is_grad_enabled() and ("stage4" in self.entrenable or extra is not None)):
            for capa in m.layer[self.capas_dino[1] + 1:]:
                nuevo = capa(t, position_embeddings=f["rope"])
                if self.training and self.drop_path:        # D-22: la capa entera se salta, por muestra
                    queda = torch.rand(len(t), generator=self.gen_dp) >= self.drop_path
                    nuevo = t + (nuevo - t) * (queda.to(t.device, nuevo.dtype) / (1 - self.drop_path))[:, None, None]
                t = nuevo
        return self.adapt["stage4"](self.mapa_dino(t, f["input"]))

    def forward(self, rgb_norm, prof_m=None, valida=None, todo=False, rasgos=False):
        """Logits (B, 40, H/8, W/8). Con `todo`, un diccionario con «seg» y, según el modelo, «rgb», «fus»,
        «alfa» (E8) o «prof» (E7). En E8 «seg» es el logaritmo de la mezcla de probabilidades. Con `rasgos`
        (diagnósticos, D-06), además «f_color» y «f_fusion» (lo que lee la cabeza en cada escala) y «m» (los
        pesos de la máscara de MLCA en cada escala)."""
        if self.fusion == "prof":           # D-09: el color no entra; con «defm_layer4», gradiente en esa etapa
            with torch.set_grad_enabled(torch.is_grad_enabled() and "defm_layer4" in self.entrenable):
                fd = rasgos_defm(self.defm, prof_m, valida, self.rasgos_prof)
            g = {c: self.fus[c](fd[d]) for c, d in self.pares}
            lg = salida(self.evit.head, g)
            sal = {"seg": lg, "f_fusion": g} if rasgos else {"seg": lg}
            return sal if (todo or rasgos) else lg
        f = self.color(rgb_norm, 3 if self.codificador else 4)
        g = f
        if self.defm is not None:           # D-12: con «defm_layer4» (E11du), gradiente en esa etapa, como en E0du
            with torch.set_grad_enabled(torch.is_grad_enabled() and "defm_layer4" in self.entrenable):
                fd = rasgos_defm(self.defm, prof_m, valida, self.rasgos_prof)
            if self.codificador:            # E11 y D-07: la última etapa del color también lee la profundidad
                p4 = fd["P4"].to(f["stage3"].dtype)
                if self.dino is not None:   # D-13: W'·P4 a los tokens de imagen del último cuarto de DINOv3
                    f["stage4"] = f["stage_final"] = self.etapa_dino(f, self.fus_cod(p4))
                else:
                    if self.codificador == "mlca":
                        m = preparar_mascara(validez_a_rasgos(valida, f["stage3"].shape[-2:]), self.mascara,
                                             self.umbral)
                        x = self.fus_cod(f["stage3"], p4, m)
                    else:
                        x = f["stage3"] + self.fus_cod(p4)
                    f["stage4"] = f["stage_final"] = self.etapa(4, x)
            g, ms = dict(f), {}
            for c, d in self.pares:
                if self.fusion == "mlca":
                    m = preparar_mascara(validez_a_rasgos(valida, f[c].shape[-2:]), self.mascara, self.umbral)
                    ms[c] = m
                    g[c] = self.fus[c](f[c], fd[d].to(f[c].dtype), m)
                else:
                    g[c] = f[c] + self.fus[c](fd[d].to(f[c].dtype))
        lg = salida(self.evit.head, g)
        sal = {}
        if rasgos:
            sal["f_color"], sal["f_fusion"] = {c: f[c] for c, _ in self.pares}, {c: g[c] for c, _ in self.pares}
            if self.defm is not None and self.fusion == "mlca":
                sal["m"] = ms
        if self.fusion == "respaldo":
            fr = f
            if self.etapa4_rgb is not None:                         # E9: la última etapa de E1u
                with torch.no_grad():
                    x = self.etapa4_rgb(f["stage3"])
                fr = {**f, "stage4": x, "stage_final": x}
            sal["rgb"], sal["fus"] = salida(self.cabeza_rgb, fr), lg
            sal["alfa"] = alfa = self.compuerta(valida, lg.shape[-2:])
            p = (1 - alfa) * sal["rgb"].float().softmax(1) + alfa * lg.float().softmax(1)
            lg = p.clamp_min(1e-12).log()
        sal["seg"] = lg
        if self.cabeza_prof is not None:
            sal["prof"] = salida(self.cabeza_prof, f)
        return sal if (todo or rasgos) else lg


# --------------------------------------------------------------------------------- condiciones de la profundidad
CONDICIONES = ["completa", "cruda", "aleatoria_10", "aleatoria_30", "aleatoria_50", "regiones", "sin",
               "ruido_10cm", "ruido_20cm", "ruido_50cm"]
# D-06: severidades de «regiones» (la de arriba es 0.5), solo para las corridas nuevas. Con huecos aleatorios de
# píxeles sueltos casi ninguna celda de los rasgos queda vacía, así que la máscara fraccional no quita ninguna
# (`tools/huecos_efectivos.py`); los rectángulos y la cruda son las condiciones donde la máscara actúa.
CONDICIONES_EXTRA = ["regiones_025", "regiones_075", "regiones_100"]


def huecos_regiones(h, w, s, rng):
    """Corrupción *hole* de GeomPrompt (`geomprompt/corruptions.py`): max(1, round(2+18s)) rectángulos a cero, de
    alto en [max(4, 0.02h), max(5, (0.06+0.22s)h)) y ancho análogo. Devuelve la máscara de huecos (h,w) bool."""
    m = np.zeros((h, w), bool)
    for _ in range(max(1, round(2 + 18 * s))):
        rh = rng.integers(max(4, int(0.02 * h)), max(5, int((0.06 + 0.22 * s) * h)))
        rw = rng.integers(max(4, int(0.02 * w)), max(5, int((0.06 + 0.22 * s) * w)))
        y, x = rng.integers(0, h - rh + 1), rng.integers(0, w - rw + 1)
        m[y:y + rh, x:x + rw] = True
    return m


def huecos_entrenamiento(prof, gen, p_sin=0.15, p_regiones=0.35):
    """Corrupción de la profundidad al entrenar (E8, D-03), por muestra: sin profundidad con prob. `p_sin`,
    rectángulos de `huecos_regiones` con severidad U(0, 1) con prob. `p_regiones`, completa en el resto.
    prof (B,1,H,W) en mm; devuelve una copia con los huecos a 0."""
    sal = prof.clone()
    for i in range(len(prof)):
        u = torch.rand(1, generator=gen).item()
        if u < p_sin:
            sal[i] = 0
        elif u < p_sin + p_regiones:
            rng = np.random.default_rng(int(torch.randint(2**31 - 1, (1,), generator=gen)))
            m = huecos_regiones(*prof.shape[-2:], float(rng.random()), rng)
            sal[i][:, torch.from_numpy(m).to(prof.device)] = 0
    return sal


def condicion(nombre, prof_mm, cruda_mm, semilla):
    """Profundidad (H,W) en metros y validez para una condición de evaluación, a partir de la rellenada y la cruda
    en mm. Determinista para una semilla dada (la de la imagen)."""
    rng = np.random.default_rng(semilla)
    prof = prof_mm.astype(np.float32) / 1e3
    if nombre == "completa":
        valida = prof > 0
    elif nombre == "cruda":
        prof = cruda_mm.astype(np.float32) / 1e3
        valida = prof > 0
    elif nombre.startswith("aleatoria_"):                      # Liao et al.: proporción r de píxeles a cero
        valida = (prof > 0) & (rng.random(prof.shape) >= int(nombre.split("_")[1]) / 100)
    elif nombre == "regiones":                                 # severidad media de GeomPrompt
        valida = (prof > 0) & ~huecos_regiones(*prof.shape, 0.5, rng)
    elif nombre.startswith("regiones_"):                       # D-06: otras severidades (025 -> 0.25)
        valida = (prof > 0) & ~huecos_regiones(*prof.shape, int(nombre.split("_")[1]) / 100, rng)
    elif nombre == "sin":
        valida = np.zeros(prof.shape, bool)
    elif nombre.startswith("ruido_"):                          # gaussiano aditivo de σ cm (D-02, provisional)
        sigma = int(nombre.split("_")[1].removesuffix("cm")) / 100
        valida = prof > 0                                      # el ruido conserva valores: la máscara no lo ve
        prof = np.clip(prof + rng.normal(0, sigma, prof.shape), 0.1, None).astype(np.float32)
    else:
        raise ValueError(nombre)
    return np.where(valida, prof, 0).astype(np.float32), valida
