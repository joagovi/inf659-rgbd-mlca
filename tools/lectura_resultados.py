# -*- coding: utf-8 -*-
"""Lectura de `runs/` para los cuadernos 14 y 15: medias por condición, conteos por imagen, modelos publicados y las salidas
guardadas de los criterios registrados. Solo lee; no entrena ni usa la GPU.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import json
import re
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
RUNS, EXT = RAIZ / "runs" / "rgbd", RAIZ / "runs" / "externos"
# lr elegida en la validación por escenas de cada experimento que se usa en el artículo
LR = {"E1u": "0.001", "E10": "0.001", "E11": "0.003", "E11d": "0.001", "E3e": "0.001", "E4e": "0.001", "E4ed": "0.001", "E11r": "0.001",
      "E3er": "0.001", "E4er": "0.003", "E1": "0.001", "E2c": "0.003", "E2cd": "0.0003", "E4c": "0.003", "E4cd": "0.0003", "E3c": "0.003",
      "E3cd": "0.001", "E11da": "0.001", "E11daB2": "0.0003", "E11daS": "0.001", "E11daSe": "0.001", "E1aS": "0.01", "E11daB": "0.001",
      "E1aB": "0.001"}


def carpeta(exp, s):
    return RUNS / f"{exp}_lr{LR[exp]}_s{s}"


def resultados(exp):
    return [json.loads((carpeta(exp, s) / "resultado.json").read_text(encoding="utf-8"))["resultados"] for s in range(3)]


def valores(exp, cond="completa"):
    """mIoU de las 3 semillas (nan si el experimento no tiene esa condición)."""
    return np.array([r[cond]["miou"] if cond in r else np.nan for r in resultados(exp)])


def media(exp, cond="completa"):
    return float(valores(exp, cond).mean())


def mde(exp, cond="completa"):
    v = valores(exp, cond)
    return "—" if np.isnan(v).any() else f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


def iou_clase(exp, cond="completa"):
    return np.mean([r[cond]["iou_clase"] for r in resultados(exp)], axis=0)


def clases():
    return json.loads((carpeta("E11daB", 0) / "resultado.json").read_text(encoding="utf-8"))["clases"]


def externo(nombre):
    return json.loads((EXT / nombre / "resultado.json").read_text(encoding="utf-8"))["resultados"]


def miou(inter, union):
    i, u = inter.sum(0), union.sum(0)
    return 100 * float(np.mean(i / np.maximum(u, 1)))


def conteos(exp, cond):
    """[(inter, union)] de las 3 semillas, o None si esa corrida no guardó los conteos por imagen (E11, E1u)."""
    out = []
    for s in range(3):
        p = carpeta(exp, s) / "por_imagen.npz"
        if not p.exists():
            return None
        z = np.load(p)
        k = cond if f"{cond}_inter" in z.files else "completa"           # los de solo color guardan una condición
        if f"{k}_inter" not in z.files:
            return None
        out.append((z[f"{k}_inter"].astype(np.int64), z[f"{k}_union"].astype(np.int64)))
    return out


def conteos_externo(nombre, cond):
    z = np.load(EXT / nombre / "por_imagen.npz")
    k = cond if f"{cond}_inter" in z.files else "completa"
    return [(z[f"{k}_inter"].astype(np.int64), z[f"{k}_union"].astype(np.int64))]


def bootstrap(A, B, n=2000, semilla=0):
    """mIoU(A) − mIoU(B) (medias de semillas) y su IC 95 % por remuestreo pareado de imágenes, como `estadistica`."""
    rng, N, d = np.random.default_rng(semilla), len(A[0][0]), []
    for _ in range(n):
        i = rng.integers(0, N, N)
        d.append(np.mean([miou(x[i], y[i]) for x, y in A]) - np.mean([miou(x[i], y[i]) for x, y in B]))
    return np.mean([miou(*x) for x in A]) - np.mean([miou(*x) for x in B]), np.percentile(d, 2.5), np.percentile(d, 97.5)


PATRON = re.compile(r"^\s+(\S+)\s+([+-]\d+\.\d+)\s+IC \(Holm\) \[\s*([+-]\d+\.\d+),\s*([+-]\d+\.\d+)\]\s+semillas\s+(.+?)\s+p Holm\s+(\S+)\s+→\s+(.+)$")


def leer_criterio(nombre):
    """Las filas «condición, diferencia, IC ajustado, semillas, p, veredicto» de una salida guardada en runs/rgbd/."""
    filas, contraste = [], None
    for linea in (RUNS / nombre).read_text(encoding="utf-8").splitlines():
        if " − " in linea and not linea.startswith(" "):
            contraste = linea.strip()
        elif (m := PATRON.match(linea)) and contraste:
            cond, dif, lo, hi, semillas, p, veredicto = m.groups()
            filas.append({"contraste": contraste, "cond": cond, "dif": float(dif), "lo": float(lo), "hi": float(hi),
                          "semillas": semillas.split(), "p": p, "veredicto": veredicto.strip()})
    return filas


def criterio(nombre, contraste, cond):
    return next(f for f in leer_criterio(nombre) if f["contraste"].startswith(contraste) and f["cond"] == cond)


NOMBRE_COND = {"completa": "completa", "cruda": "cruda (sensor)", "aleatoria_10": "10 % de huecos", "aleatoria_30": "30 % de huecos",
               "aleatoria_50": "50 % de huecos", "regiones_025": "regiones 0.25", "regiones": "regiones 0.5", "regiones_075": "regiones 0.75",
               "regiones_100": "regiones 1.0", "ruido_10cm": "ruido 10 cm", "ruido_20cm": "ruido 20 cm", "ruido_50cm": "ruido 50 cm",
               "sin": "sin profundidad"}
