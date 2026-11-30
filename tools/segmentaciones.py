# -*- coding: utf-8 -*-
"""Qué predicen la base, el intermedio y el final: las segmentaciones que muestra `notebooks/16_segmentaciones.ipynb` y las
matrices de confusión del análisis de fallos (`notebooks/15_fase_c_estres.ipynb`). Escribe en `runs/segmentaciones/`.

    python tools/segmentaciones.py evaluar      # matrices de confusión y conteos por imagen (test completo, semilla 0)
    python tools/segmentaciones.py predecir     # mapas de etiquetas de las imágenes elegidas
    python tools/segmentaciones.py              # las dos cosas

Modelos (semilla 0): la base (E11), el intermedio (E11daS) y el final (E11daB), los de la tabla 1 y la tabla 2 del
artículo; y E1aB, el control de solo color del final. Para comparar otros, cambiar `MODELOS`.

Elección de las imágenes, fija y anterior a mirarlas: las tres del cuaderno 12 (32, 231 y 619); las de los percentiles 10, 50
y 90 del IoU por imagen del modelo final con la profundidad completa; y las dos en que más cambia el IoU entre la base y el
final, para bien y para mal. Son ejemplos, no el promedio: las cifras que valen son las de las tablas.

Necesita NYUv2 (`datos/nyuv2`), los pesos preentrenados y los `cabeza.pt` de `runs/rgbd/`. Solo evalúa.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import color_adverso as CA  # noqa: E402
import entrenar_rgbd as E  # noqa: E402
import nyuv2  # noqa: E402
import procedencia as P  # noqa: E402
import rgbd  # noqa: E402

SALIDA = RAIZ / "runs" / "segmentaciones"
MODELOS = {"E11": ("base", 0.003), "E11daS": ("intermedio", 0.001), "E11daB": ("final", 0.001),
           "E1aB": ("final, solo color", 0.001)}
CONDICIONES = ("completa", "cruda", "sin")
COLOR = ("ruido", "movimiento", "poca_luz")                # severidad «fuerte»
DEL_PARCIAL = (32, 231, 619)


def cargar(exp):
    m, out = E.cargar(E.RUNS / f"{exp}_lr{MODELOS[exp][1]:g}_s0")
    return m.to(E.DEV).eval(), out


def condiciones(exp):
    return ("completa",) if exp == "E1aB" else CONDICIONES


@torch.no_grad()
def inferir(m, rgb, datos, idx, cond):
    pv = [rgbd.condicion(cond, datos["prof"][i], datos["cruda"][i], semilla=int(i)) for i in idx]
    prof = torch.from_numpy(np.stack([p for p, _ in pv])).to(E.DEV)[:, None]
    valida = torch.from_numpy(np.stack([v for _, v in pv])).to(E.DEV)[:, None]
    with E.autocast():
        lg = m(E.normalizar_rgb(rgb), prof, valida)
    return F.interpolate(lg.float(), (480, 640), mode="bilinear", align_corners=False).argmax(1)


def evaluar(lote=4):
    datos = nyuv2.cache("test")
    N = len(datos["rgb"])
    S, resumen = {}, {}
    for exp in MODELOS:
        m, out = cargar(exp)
        for cond in condiciones(exp):
            t0 = time.time()
            conf = torch.zeros(40, 40, dtype=torch.long, device=E.DEV)
            inter, union = np.zeros((N, 40), np.int32), np.zeros((N, 40), np.int32)
            for k in range(0, N, lote):
                idx = np.arange(k, min(N, k + lote))
                rgb, _, et = E.lote_a_gpu(datos, idx)
                pred = inferir(m, rgb, datos, idx, cond)
                for j, i in enumerate(idx):
                    ok = et[j] != E.IGNORAR
                    c = torch.bincount(40 * et[j][ok] + pred[j][ok], minlength=1600).view(40, 40)
                    conf += c
                    d = c.diag()
                    inter[i], union[i] = d.cpu().numpy(), (c.sum(0) + c.sum(1) - d).cpu().numpy()
            c = conf.double()
            miou = float(100 * (c.diag() / (c.sum(0) + c.sum(1) - c.diag()).clamp(min=1)).mean())
            guardado = out["resultados"][cond]["miou"]
            print(f"  {exp:7s} {cond:9s} mIoU {miou:.2f} (guardado {guardado:.2f})   {time.time() - t0:.0f} s", flush=True)
            assert abs(miou - guardado) < 0.05, (exp, cond, miou, guardado)
            S[f"{exp}|{cond}|conf"], S[f"{exp}|{cond}|inter"], S[f"{exp}|{cond}|union"] = conf.cpu().numpy(), inter, union
            resumen[f"{exp}|{cond}"] = {"miou": miou, "guardado": guardado}
        del m
        torch.cuda.empty_cache()
    SALIDA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA / "evaluacion.npz", **S)
    (SALIDA / "evaluacion.json").write_text(json.dumps({"semilla": 0, "resultados": resumen, "entorno": P.entorno()}, indent=1,
                                                       ensure_ascii=False), encoding="utf-8")


def iou_por_imagen(z, exp, cond):
    return z[f"{exp}|{cond}|inter"].sum(1) / np.maximum(z[f"{exp}|{cond}|union"].sum(1), 1)


def elegir():
    z = np.load(SALIDA / "evaluacion.npz")
    final, base = iou_por_imagen(z, "E11daB", "completa"), iou_por_imagen(z, "E11", "completa")
    orden = np.argsort(final, kind="stable")
    el = [(i, "la misma del cuaderno 12") for i in DEL_PARCIAL]
    for p, que in ((90, "fácil: percentil 90 del IoU por imagen del final"), (50, "típica: percentil 50"), (10, "difícil: percentil 10")):
        el.append((int(orden[min(len(orden) - 1, int(p / 100 * len(orden)))]), que))
    d = final - base
    el.append((int(np.argmax(d)), "la que más mejora de la base al final"))
    el.append((int(np.argmin(d)), "la que más empeora de la base al final"))
    return el


def predecir():
    datos = nyuv2.cache("test")
    el = elegir()
    S, filas = {}, []
    for exp in MODELOS:
        m, _ = cargar(exp)
        for i, _ in el:
            idx = np.array([i])
            rgb, _, et = E.lote_a_gpu(datos, idx)
            for cond in condiciones(exp):
                S[f"{exp}|{i}|{cond}"] = inferir(m, rgb, datos, idx, cond)[0].cpu().numpy().astype(np.uint8)
            for c in COLOR:                                         # los RGB-D, con la profundidad cruda
                deg = CA.degradar(datos["rgb"][i], c, "fuerte", int(i))
                x = torch.from_numpy(np.ascontiguousarray(deg)).to(E.DEV).permute(2, 0, 1)[None]
                S[f"{exp}|{i}|color_{c}"] = inferir(m, x, datos, idx, "completa" if exp == "E1aB" else "cruda")[0].cpu().numpy().astype(np.uint8)
            et = et[0].cpu().numpy()
            for k in [k for k in S if k.startswith(f"{exp}|{i}|")]:
                ok = et != E.IGNORAR
                filas.append({"exp": exp, "imagen": int(i), "caso": k.split("|")[2], "acierto_pixel": float(100 * (S[k][ok] == et[ok]).mean())})
        del m
        torch.cuda.empty_cache()
    np.savez_compressed(SALIDA / "predicciones.npz", **S)
    (SALIDA / "predicciones.json").write_text(json.dumps(
        {"semilla": 0, "modelos": {k: v[0] for k, v in MODELOS.items()}, "imagenes": [{"imagen": i, "por_que": q} for i, q in el],
         "color": {"severidad": "fuerte", "degradaciones": list(COLOR), "profundidad": "cruda (E1aB no la usa)"}, "acierto": filas,
         "entorno": P.entorno()}, indent=1, ensure_ascii=False), encoding="utf-8")
    for i, q in el:
        print(f"  imagen {i}: {q}")


def main():
    for p in sys.argv[1:] or ("evaluar", "predecir"):
        t0 = time.time()
        print(f"== {p}", flush=True)
        {"evaluar": evaluar, "predecir": predecir}[p]()
        print(f"   {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
