# -*- coding: utf-8 -*-
"""D-19 (DECISIONES.md): E11daS (DINOv3 ViT-S/16) y E11daB2 (EfficientViT-B2) con el color degradado de D-17. Después
del cierre.

    python tools/evaluar_color_d19.py              # las 22 condiciones del color; retoma lo que falte
    python tools/evaluar_color_d19.py --humo       # 8 imágenes, con las corridas de humo: que todo corre
    python tools/evaluar_color_d19.py --analizar   # tablas y criterio (sin GPU)

- Las 22 condiciones del color son las de D-17 (`tools/evaluar_color_d17.py`, `src/color_adverso.py`), con la
  profundidad completa, la cruda y sin ella. Las de E11da, la línea base, no se repiten: se leen de runs/rgbd/d18.
- Con el color limpio, cada corrida tiene que reproducir su por_imagen.npz; si no, se detiene.
- «Sin color» no se evalúa: ninguna variante entrena con dropout del color.
- Salida: runs/rgbd/d19/<corrida>/<clave>.npz y .json, como en D-17 y D-18.

Criterio (registrado en DECISIONES.md antes de entrenar):
- Guarda: Δ21 = media de las 21 condiciones degradadas del mIoU con la completa, variante − E11da, media de 3
  semillas, remuestreo pareado de imágenes (B = 4000; las mismas imágenes para todas las cifras), Holm sobre las 2
  variantes, con los veredictos de D-06. Una variante que «perjudica» aquí no queda como candidata.
- Descriptivo, IC al 95 %: E11daS − E11daB2 en Δ21; cada condición; la caída media frente al color limpio; el aporte
  de la profundidad con el color degradado (DD de D-17) en cada modelo, con Holm sobre 7.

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
import color_adverso as CA  # noqa: E402
import evaluar_color_d17 as D17  # noqa: E402
import evaluar_color_d18 as D18  # noqa: E402  (Cifras, diferencia, dd, veredicto y comprobar_limpio)

BASE = "E11da"
VARIANTES = ("E11daS", "E11daB2")
CONDS = D18.CONDS
LIMPIO = D17.LIMPIO
B = 4000


def corridas(humo=False):
    """{exp: [carpetas]}: las 3 semillas de E11da (evaluadas en D-18) y de cada variante; con humo, de las variantes
    solo su corrida de humo (semilla 0)."""
    import entrenar_rgbd as E
    import estadistica
    out = {}
    for exp in (BASE,) + VARIANTES:
        if humo and exp != BASE:
            c = E.RUNS / E.nombre_corrida(exp, 1e-3, 0, humo=True)
            if not (c / "resultado.json").exists():
                raise SystemExit(f"falta la corrida de humo de {exp}: python src/entrenar_rgbd.py --humo {exp}")
            out[exp] = [c]
            continue
        c = estadistica.cargar(E.RUNS, exp)
        if c is None or len(c["carpetas"]) != 3:
            raise SystemExit(f"faltan las 3 corridas de {exp} en {E.RUNS}")
        out[exp] = c["carpetas"]
    return out


def evaluar_todo(humo=False):
    import torch
    import entrenar_rgbd as E
    import nyuv2
    salida = E.RUNS / ("d19_humo" if humo else "d19")
    datos = nyuv2.cache("test")
    n = len(datos["rgb"])
    posiciones = np.arange(8) if humo else np.arange(n)
    ruta_rgb = nyuv2.DIR / "cache" / "test_rgb.npy"
    runs = corridas(humo)
    print(f"D-19 {'humo' if humo else ''}: {len(posiciones)} imágenes; salida {salida}", flush=True)
    modelos = {c.name: (exp, c, E.cargar(c)[0]) for exp in VARIANTES for c in runs[exp]}
    comprobacion = []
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
                exp, carpeta, modelo = modelos[m]
                por_imagen = {}
                res = E.evaluar(modelo, d, posiciones, list(CONDS), por_imagen=por_imagen)
                res = {c: {"miou": v["miou"], "acc_pixel": v["acc_pixel"]} for c, v in res.items()}
                if k == LIMPIO and not humo:
                    comprobacion += D18.comprobar_limpio(carpeta, por_imagen, res)
                D17._guardar(salida / m, k, por_imagen, {"corrida": m, "exp": exp, "color": k,
                                                         "n_imagenes": int(len(posiciones)), "resultados": res})
            print(f"{k:20s} degradar {t1 - t0:5.1f} s · evaluar {time.time() - t1:6.1f} s · "
                  + "  ".join(f"{modelos[m][0]}-{m[-2:]} " + "/".join(
                      f"{json.loads((salida / m / f'{k}.json').read_text(encoding='utf-8'))['resultados'][c]['miou']:.1f}"
                      for c in CONDS) for m in modelos), flush=True)
            if k == LIMPIO and comprobacion:
                (salida / "comprobacion_limpio.json").write_text(json.dumps(comprobacion, indent=1), encoding="utf-8")
                ident = sum(1 for f in comprobacion if f["por_imagen_identico"])
                print(f"   limpio reproduce lo guardado: máx |dif| {max(f['dif'] for f in comprobacion):.4f}; "
                      f"por_imagen idéntico en {ident} de {len(comprobacion)}", flush=True)
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ análisis (sin GPU)
def leer(runs, salida19, salida18):
    """{(exp, s, clave, cond): (inter, union)}. E11da, de D-18; las variantes, de D-19. Las de E11da se recortan a las
    imágenes de las variantes (en el humo son las 8 primeras; las de D-18 están completas y en el mismo orden)."""
    R, n = {}, None
    for exp in sorted(runs, key=lambda e: e == BASE):          # las variantes primero: fijan el número de imágenes
        base = salida18 if exp == BASE else salida19
        for s, c in enumerate(runs[exp]):
            for k in D17.claves():
                z = np.load(base / c.name / f"{k}.npz")
                for cond in CONDS:
                    inter, union = z[f"{cond}_inter"].astype(np.float64), z[f"{cond}_union"].astype(np.float64)
                    n = len(inter) if n is None else n
                    R[(exp, s, k, cond)] = (inter[:n], union[:n])
    return R


def analizar_cifras(C, modelos=(BASE,) + VARIANTES):
    """Tablas y criterio a partir de un `D18.Cifras`: (líneas de texto, resultado). Separado de la lectura de los
    archivos para poder probarlo con cifras sintéticas."""
    variantes = tuple(m for m in modelos if m != BASE)
    ks = D18.degradadas_claves()
    L, res = [], {"tablas": {}, "guarda": [], "descriptivo": {}}

    def ic95(boot):
        return [float(x) for x in np.percentile(boot, [2.5, 97.5])]

    L.append("mIoU con la profundidad completa, media de semillas")
    L.append(f"{'color':20s} " + " ".join(f"{m:>8s}" for m in modelos))
    for k in D17.claves():
        fila = {m: {c: C.media(m, [k], c) for c in CONDS} for m in modelos}
        res["tablas"][k] = fila
        L.append(f"{k:20s} " + " ".join(f"{fila[m]['completa']:8.2f}" for m in modelos))
    L.append(f"{'media de las 21':20s} " + " ".join(f"{C.media(m, ks, 'completa'):8.2f}" for m in modelos))
    L.append(f"{'peor de las 21':20s} " + " ".join(
        f"{min(res['tablas'][k][m]['completa'] for k in ks):8.2f}" for m in modelos))
    L.append(f"{'caída media':20s} " + " ".join(
        f"{C.media(m, [LIMPIO], 'completa') - C.media(m, ks, 'completa'):8.2f}" for m in modelos))
    res["media21"] = {m: {c: C.media(m, ks, c) for c in CONDS} for m in modelos}

    # guarda: Δ21, variante − E11da, Holm sobre las variantes
    filas = [D18.diferencia(C, [(+1, v), (-1, BASE)], ks) for v in variantes]
    ajust, alfas = D17.holm([f[3] for f in filas])
    L.append(f"\nGuarda: Δ21 = media de las 21 condiciones degradadas (completa), variante − {BASE}; "
             f"Holm sobre {len(variantes)}")
    for v, (d, sem, boot, p), ph, al in zip(variantes, filas, ajust, alfas):
        lo, hi = np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)])
        ver = D18.veredicto(d, lo, hi, sem, ph)
        res["guarda"].append({"variante": v, "delta21": d, "ic_holm": [lo, hi], "semillas": sem, "p": p,
                              "p_holm": ph, "veredicto": ver})
        L.append(f"  {v:8s} Δ21 {d:+6.2f}  IC (Holm) [{lo:+6.2f}, {hi:+6.2f}]  semillas "
                 + " ".join(f"{x:+.2f}" for x in sem) + f"  p Holm {ph:.4f}  → {ver}")

    # descriptivo 1: entre las variantes y con la cruda
    L.append("\nDescriptivo, IC 95 %: media de las 21 degradadas")
    res["descriptivo"]["delta21"] = []
    pares = [(v, BASE) for v in variantes] + ([(variantes[0], variantes[1])] if len(variantes) == 2 else [])
    for a, b in pares:
        for cond in CONDS:
            d, sem, boot, p = D18.diferencia(C, [(+1, a), (-1, b)], ks, cond)
            lo, hi = ic95(boot)
            res["descriptivo"]["delta21"].append({"a": a, "b": b, "cond": cond, "dif": d, "ic95": [lo, hi],
                                                  "semillas": sem})
            L.append(f"  {a} − {b:8s} {cond:9s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  semillas "
                     + " ".join(f"{x:+.2f}" for x in sem))

    # descriptivo 2: cada condición, variante − E11da (completa)
    L.append(f"\nVariante − {BASE} en cada condición del color (completa), IC 95 %")
    L.append(f"{'color':20s} " + " ".join(f"{v:>26s}" for v in variantes))
    res["descriptivo"]["por condición"] = {}
    for k in D17.claves():
        celdas = []
        for v in variantes:
            d, sem, boot, p = D18.diferencia(C, [(+1, v), (-1, BASE)], [k])
            lo, hi = ic95(boot)
            res["descriptivo"]["por condición"].setdefault(k, {})[v] = {"dif": d, "ic95": [lo, hi], "semillas": sem}
            celdas.append(f"{d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
        L.append(f"{k:20s} " + " ".join(f"{x:>26s}" for x in celdas))

    # descriptivo 3: ¿sigue aportando más la profundidad con el color degradado? (DD de D-17, severidad media)
    L.append("\nAporte de la profundidad (completa − sin) con el color degradado menos con el limpio (DD de D-17), "
             "severidad media; Holm sobre 7 en cada modelo")
    res["descriptivo"]["DD"] = {}
    medias = [f"{c}_media" for c in CA.CORRUPCIONES]
    for m in modelos:
        filas = [D18.dd(C, m, k) for k in medias]
        ajust, alfas = D17.holm([f[3] for f in filas])
        res["descriptivo"]["DD"][m] = []
        limpio = C.media(m, [LIMPIO], "completa") - C.media(m, [LIMPIO], "sin")
        L.append(f"  {m}: aporte con el color limpio {limpio:.2f}; DD media {np.mean([f[0] for f in filas]):+.2f}")
        for k, (x, sem, boot, p), ph, al in zip(medias, filas, ajust, alfas):
            lo, hi = np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)])
            ver = D17.veredicto(x, lo, hi, sem, ph)
            res["descriptivo"]["DD"][m].append({"color": k, "dd": x, "ic_holm": [lo, hi], "semillas": sem,
                                                "p_holm": ph, "veredicto": ver})
            L.append(f"    {k:18s} DD {x:+6.2f}  IC (Holm) [{lo:+6.2f}, {hi:+6.2f}]  → {ver}")
    return L, res


def analizar(humo=False):
    import entrenar_rgbd as E
    salida19 = E.RUNS / ("d19_humo" if humo else "d19")
    salida18 = E.RUNS / "d18"               # las 3 semillas de E11da, evaluadas en D-18 con las 654 imágenes
    runs = corridas(humo)
    R = leer(runs, salida19, salida18)
    n = next(iter(R.values()))[0].shape[0]
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    C = D18.Cifras(R, W, {e: list(range(len(cs))) for e, cs in runs.items()})
    L, res = analizar_cifras(C)
    res.update({"n_imagenes": n, "B": B, "semillas": {e: len(cs) for e, cs in runs.items()}})
    print("\n".join(L))
    (salida19 / "analisis_d19.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                                encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--humo", action="store_true")
    ap.add_argument("--analizar", action="store_true")
    a = ap.parse_args(argv)
    if a.analizar:
        analizar(a.humo)
    else:
        evaluar_todo(a.humo)


if __name__ == "__main__":
    main()
