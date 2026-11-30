# -*- coding: utf-8 -*-
"""D-21 (DECISIONES.md): E1aS (solo color con DINOv3 ViT-S/16) con el color degradado de D-17, frente a E11daS y
E11daSr. Después del cierre.

    python tools/evaluar_color_d21.py              # las 22 condiciones del color; retoma lo que falte
    python tools/evaluar_color_d21.py --analizar   # tablas y criterio (sin GPU)

- E1aS no usa la profundidad: cada condición del color se evalúa una vez, y esa cifra vale con la completa, con la
  cruda y sin profundidad (en el archivo se repite en las tres, para leerlo como los de D-19 y D-20).
- Con el color limpio tiene que reproducir el por_imagen.npz de la corrida; si no, se detiene.
- Las 22 condiciones de E11daS se leen de runs/rgbd/d19 y las de E11daSr de runs/rgbd/d20.
- Salida: runs/rgbd/d21/<corrida>/<clave>.npz y .json, y runs/rgbd/d21/analisis_color_d21.json.

Criterio (registrado en DECISIONES.md antes de entrenar), con la estadística de D-18: Δ21 = media de las 21 condiciones
degradadas, modelo con profundidad − E1aS, media de 3 semillas, remuestreo pareado de imágenes (B = 4000), Holm sobre
3: E11daS con la completa, E11daS con la cruda y E11daSr con la cruda. Descriptivo, IC al 95 %: cada condición, y
E11daS sin profundidad − E1aS.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tools"))
import evaluar_color_d17 as D17  # noqa: E402
import evaluar_color_d18 as D18  # noqa: E402  (Cifras, diferencia y veredicto)

COLOR = "E1aS"
CON_PROF = (("E11daS", "completa", "d19"), ("E11daS", "cruda", "d19"), ("E11daSr", "cruda", "d20"))
CONDS = D18.CONDS
LIMPIO = D17.LIMPIO
B = 4000


def corridas(exp):
    import entrenar_rgbd as E
    import estadistica
    c = estadistica.cargar(E.RUNS, exp)
    if c is None or len(c["carpetas"]) != 3:
        raise SystemExit(f"faltan las 3 corridas de {exp} en {E.RUNS}")
    return c["carpetas"]


def evaluar_todo():
    import torch
    import entrenar_rgbd as E
    import nyuv2
    salida = E.RUNS / "d21"
    datos = nyuv2.cache("test")
    n = len(datos["rgb"])
    posiciones = np.arange(n)
    ruta_rgb = nyuv2.DIR / "cache" / "test_rgb.npy"
    modelos = {c.name: (c, E.cargar(c)[0]) for c in corridas(COLOR)}
    print(f"D-21, color degradado de {COLOR}: {n} imágenes; salida {salida}", flush=True)
    with D17._EnSerie() as pool:
        for k in D17.claves():
            pendientes = [m for m in modelos if not (salida / m / f"{k}.npz").exists()]
            if not pendientes:
                continue
            t0 = time.time()
            if k == LIMPIO:
                d = datos
            else:
                nombre, sev = k.rsplit("_", 1)
                d = dict(datos, rgb=D17.RGBDegradado(n, D17.degradadas(ruta_rgb, posiciones, nombre, sev, pool)))
            t1 = time.time()
            for m in pendientes:
                carpeta, modelo = modelos[m]
                por_imagen = {}
                res = E.evaluar(modelo, d, posiciones, ["completa"], por_imagen=por_imagen)
                if k == LIMPIO:
                    z = np.load(carpeta / "por_imagen.npz")
                    if not (np.array_equal(z["completa_inter"], por_imagen["completa_inter"])
                            and np.array_equal(z["completa_union"], por_imagen["completa_union"])):
                        raise SystemExit(f"{m}: con el color limpio no reproduce su por_imagen.npz; no se sigue")
                por_imagen = {f"{c}_{x}": por_imagen[f"completa_{x}"] for c in CONDS for x in ("inter", "union")}
                una = {"miou": res["completa"]["miou"], "acc_pixel": res["completa"]["acc_pixel"]}
                D17._guardar(salida / m, k, por_imagen, {"corrida": m, "exp": COLOR, "color": k, "n_imagenes": n,
                                                         "resultados": {c: una for c in CONDS}})
            print(f"{k:20s} degradar {t1 - t0:5.1f} s · evaluar {time.time() - t1:6.1f} s · " + "  ".join(
                f"{m[-2:]} " + f"{json.loads((salida / m / f'{k}.json').read_text(encoding='utf-8'))['resultados']['completa']['miou']:.1f}"
                for m in modelos), flush=True)
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ análisis (sin GPU)
def analizar_cifras(C):
    """Tablas y criterio a partir de un `D18.Cifras` con E1aS, E11daS y E11daSr: (líneas, resultado)."""
    ks = D18.degradadas_claves()
    L, res = [], {"tablas": {}, "delta21": [], "por condición": {}}

    def ic95(boot):
        return [float(x) for x in np.percentile(boot, [2.5, 97.5])]

    L.append(f"{'color':20s} {COLOR:>8s} " + " ".join(f"{e + ' ' + c[:5]:>14s}" for e, c, _ in CON_PROF))
    for k in D17.claves():
        fila = {COLOR: C.media(COLOR, [k], "completa"), **{f"{e} {c}": C.media(e, [k], c) for e, c, _ in CON_PROF}}
        res["tablas"][k] = fila
        L.append(f"{k:20s} {fila[COLOR]:8.2f} " + " ".join(f"{fila[f'{e} {c}']:14.2f}" for e, c, _ in CON_PROF))
    res["media21"] = {COLOR: C.media(COLOR, ks, "completa"), **{f"{e} {c}": C.media(e, ks, c) for e, c, _ in CON_PROF}}
    L.append(f"{'media de las 21':20s} {res['media21'][COLOR]:8.2f} "
             + " ".join(f"{res['media21'][f'{e} {c}']:14.2f}" for e, c, _ in CON_PROF))
    L.append(f"{'peor de las 21':20s} {min(res['tablas'][k][COLOR] for k in ks):8.2f} "
             + " ".join(f"{min(res['tablas'][k][f'{e} {c}'] for k in ks):14.2f}" for e, c, _ in CON_PROF))

    filas = [D18.diferencia(C, [(+1, e), (-1, COLOR)], ks, c) for e, c, _ in CON_PROF]
    ajust, alfas = D17.holm([f[3] for f in filas])
    L.append(f"\nΔ21 = media de las 21 condiciones degradadas, modelo con profundidad − {COLOR}; Holm sobre 3")
    for (e, c, _), (d, sem, boot, p), ph, al in zip(CON_PROF, filas, ajust, alfas):
        lo, hi = np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)])
        ver = D18.veredicto(d, lo, hi, sem, ph)
        res["delta21"].append({"modelo": e, "cond": c, "delta21": d, "ic_holm": [lo, hi], "semillas": sem,
                               "p_holm": ph, "veredicto": ver})
        L.append(f"  {e:8s} {c:9s} Δ21 {d:+6.2f}  IC (Holm) [{lo:+6.2f}, {hi:+6.2f}]  semillas "
                 + " ".join(f"{x:+.2f}" for x in sem) + f"  p Holm {ph:.4f}  → {ver}")

    L.append(f"\nModelo con profundidad − {COLOR} en cada condición del color, IC 95 %")
    extra = CON_PROF + (("E11daS", "sin", "d19"),)
    L.append(f"{'color':20s} " + " ".join(f"{e + ' ' + c:>26s}" for e, c, _ in extra))
    for k in D17.claves():
        celdas = []
        for e, c, _ in extra:
            d, sem, boot, p = D18.diferencia(C, [(+1, e), (-1, COLOR)], [k], c)
            lo, hi = ic95(boot)
            res["por condición"].setdefault(k, {})[f"{e} {c}"] = {"dif": d, "ic95": [lo, hi], "semillas": sem}
            celdas.append(f"{d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
        L.append(f"{k:20s} " + " ".join(f"{x:>26s}" for x in celdas))
    d, sem, boot, p = D18.diferencia(C, [(+1, "E11daS"), (-1, COLOR)], ks, "sin")
    lo, hi = ic95(boot)
    res["sin profundidad"] = {"delta21": d, "ic95": [lo, hi], "semillas": sem}
    L.append(f"\nE11daS sin profundidad − {COLOR}, media de las 21: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    return L, res


def analizar():
    import entrenar_rgbd as E
    R = {}
    for exp, base in ((COLOR, "d21"), ("E11daS", "d19"), ("E11daSr", "d20")):
        for s, c in enumerate(corridas(exp)):
            for k in D17.claves():
                z = np.load(E.RUNS / base / c.name / f"{k}.npz")
                for cond in CONDS:
                    R[(exp, s, k, cond)] = (z[f"{cond}_inter"].astype(np.float64), z[f"{cond}_union"].astype(np.float64))
    n = next(iter(R.values()))[0].shape[0]
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    C = D18.Cifras(R, W, {e: [0, 1, 2] for e in (COLOR, "E11daS", "E11daSr")})
    L, res = analizar_cifras(C)
    res.update({"n_imagenes": n, "B": B})
    print("\n".join(L))
    (E.RUNS / "d21" / "analisis_color_d21.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analizar", action="store_true")
    a = ap.parse_args(argv)
    if a.analizar:
        analizar()
    else:
        evaluar_todo()


if __name__ == "__main__":
    main()
