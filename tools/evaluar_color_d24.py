# -*- coding: utf-8 -*-
"""D-24 (DECISIONES.md): E11daB y E11daBer (DINOv3 ViT-B/16) con el color degradado de D-17. Después del cierre.

    python tools/evaluar_color_d24.py E11daB               # las 22 condiciones del color; retoma lo que falte
    python tools/evaluar_color_d24.py E11daBer
    python tools/evaluar_color_d24.py E11daB --analizar    # Δ21 y descriptivo (sin GPU)

- Las 22 condiciones son las de D-17 (`tools/evaluar_color_d17.py`), solo con la condición de la profundidad de la regla:
  la completa en E11daB y la cruda en E11daBer. Con las tres, el ViT-B tardaría unas 2 h por variante en lugar de unos
  50 min. «Sin color» no se evalúa: ninguna de las dos entrena con dropout del color (E11daS da 1.73).
- Las de las referencias no se repiten: E11daS, de runs/rgbd/d19; E11daSer, de runs/rgbd/d23.
- Con el color limpio, cada corrida tiene que reproducir su por_imagen.npz en esa condición; si no, se detiene.
- Salida: runs/rgbd/d24/<corrida>/<clave>.npz y .json, como en D-17 a D-23.

Criterio (registrado en DECISIONES.md antes de entrenar), con la estadística de D-18:
- Δ21 = media de las 21 condiciones degradadas, variante − referencia, con la condición de la regla (un solo contraste),
  con los veredictos de D-06.
- Descriptivo, IC al 95 %: el color limpio; cada condición del color; la peor de las 21.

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
import evaluar_color_d18 as D18  # noqa: E402  (Cifras, diferencia, veredicto)

REFERENCIA = {"E11daB": "E11daS", "E11daBer": "E11daSer"}
COND_DE_LA_REGLA = {"E11daB": "completa", "E11daBer": "cruda"}      # la única condición de la profundidad que se evalúa
LIMPIO = D17.LIMPIO
B = 4000


def variante(nombre):
    if nombre not in REFERENCIA:
        raise SystemExit(f"{nombre}: una de {sorted(REFERENCIA)}")
    return nombre


def corridas(exp):
    """{exp: [carpetas]}: las 3 semillas de la variante y de su referencia."""
    import entrenar_rgbd as E
    import estadistica
    out = {}
    for e in (REFERENCIA[exp], exp):
        c = estadistica.cargar(E.RUNS, e)
        if c is None or len(c["carpetas"]) != 3:
            raise SystemExit(f"faltan las 3 corridas de {e} en {E.RUNS}")
        out[e] = c["carpetas"]
    return out


def comprobar_limpio(carpeta, por_imagen, res, conds):
    """Con el color limpio, la corrida reproduce su por_imagen.npz del entrenamiento en las condiciones `conds` (la de
    D-18, que las mira todas, con la lista de condiciones como argumento)."""
    guardado = json.loads((carpeta / "resultado.json").read_text(encoding="utf-8"))["resultados"]
    z = np.load(carpeta / "por_imagen.npz")
    filas = []
    for cond in conds:
        d = abs(res[cond]["miou"] - guardado[cond]["miou"])
        igual = bool(np.array_equal(z[f"{cond}_inter"], por_imagen[f"{cond}_inter"])
                     and np.array_equal(z[f"{cond}_union"], por_imagen[f"{cond}_union"]))
        filas.append({"corrida": carpeta.name, "cond": cond, "guardado": guardado[cond]["miou"],
                      "ahora": res[cond]["miou"], "dif": d, "por_imagen_identico": igual})
        if d > D17.UMBRAL_REPRODUCCION:
            raise SystemExit(f"{carpeta.name} {cond}: con el color limpio da {res[cond]['miou']:.3f} y lo guardado "
                             f"es {guardado[cond]['miou']:.3f}; no se sigue")
    return filas


def evaluar_todo(exp):
    import torch
    import entrenar_rgbd as E
    import nyuv2
    salida = E.RUNS / "d24"
    datos = nyuv2.cache("test")
    n = len(datos["rgb"])
    posiciones = np.arange(n)
    ruta_rgb = nyuv2.DIR / "cache" / "test_rgb.npy"
    conds = [COND_DE_LA_REGLA[exp]]
    cs = corridas(exp)[exp]
    print(f"D-24: {exp}, {n} imágenes, condición {conds[0]}; salida {salida}", flush=True)
    modelos = {c.name: (c, E.cargar(c)[0]) for c in cs}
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
                carpeta, modelo = modelos[m]
                por_imagen = {}
                res = E.evaluar(modelo, d, posiciones, conds, por_imagen=por_imagen)
                res = {c: {"miou": v["miou"], "acc_pixel": v["acc_pixel"]} for c, v in res.items()}
                if k == LIMPIO:
                    comprobacion += comprobar_limpio(carpeta, por_imagen, res, conds)
                D17._guardar(salida / m, k, por_imagen, {"corrida": m, "exp": exp, "color": k, "n_imagenes": n,
                                                         "resultados": res})
            print(f"{k:20s} degradar {t1 - t0:5.1f} s · evaluar {time.time() - t1:6.1f} s · "
                  + "  ".join(f"{m[-2:]} " + "/".join(
                      f"{json.loads((salida / m / f'{k}.json').read_text(encoding='utf-8'))['resultados'][c]['miou']:.1f}"
                      for c in conds) for m in modelos), flush=True)
            if k == LIMPIO and comprobacion:
                (salida / f"comprobacion_limpio_{exp}.json").write_text(json.dumps(comprobacion, indent=1),
                                                                         encoding="utf-8")
                ident = sum(1 for f in comprobacion if f["por_imagen_identico"])
                print(f"   limpio reproduce lo guardado: máx |dif| {max(f['dif'] for f in comprobacion):.4f}; "
                      f"por_imagen idéntico en {ident} de {len(comprobacion)}", flush=True)
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ análisis (sin GPU)
def carpeta_de(exp, runs_dir):
    """De dónde se leen las 22 del color de cada modelo."""
    return runs_dir / {"E11daS": "d19", "E11daSer": "d23"}.get(exp, "d24")


def leer(runs, runs_dir, cond):
    """{(exp, s, clave, cond): (inter, union)}, solo con la condición `cond`."""
    R = {}
    for exp, cs in runs.items():
        for s, c in enumerate(cs):
            for k in D17.claves():
                z = np.load(carpeta_de(exp, runs_dir) / c.name / f"{k}.npz")
                R[(exp, s, k, cond)] = (z[f"{cond}_inter"].astype(np.float64), z[f"{cond}_union"].astype(np.float64))
    return R


def analizar_cifras(C, exp):
    """Δ21 de la regla y descriptivo: (líneas, resultado)."""
    ref, cond = REFERENCIA[exp], COND_DE_LA_REGLA[exp]
    ks = D18.degradadas_claves()
    L, res = [], {"variante": exp, "referencia": ref, "cond_regla": cond, "tablas": {}, "descriptivo": {}}
    L.append(f"mIoU con la profundidad {cond}, media de semillas")
    L.append(f"{'color':20s} {ref:>10s} {exp:>10s}")
    for k in D17.claves():
        fila = {m: C.media(m, [k], cond) for m in (ref, exp)}
        res["tablas"][k] = fila
        L.append(f"{k:20s} {fila[ref]:10.2f} {fila[exp]:10.2f}")
    media = {m: C.media(m, ks, cond) for m in (ref, exp)}
    peor = {m: min(C.media(m, [k], cond) for k in ks) for m in (ref, exp)}
    res["media21"], res["peor21"] = media, peor
    L.append(f"{'media de las 21':20s} {media[ref]:10.2f} {media[exp]:10.2f}")
    L.append(f"{'peor de las 21':20s} {peor[ref]:10.2f} {peor[exp]:10.2f}\n")

    d, sem, boot, p = D18.diferencia(C, [(+1, exp), (-1, ref)], ks, cond)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ver = D18.veredicto(d, lo, hi, sem, p)
    res["delta21"] = {"cond": cond, "delta21": d, "ic": [float(lo), float(hi)], "semillas": sem, "p": p,
                      "veredicto": ver}
    L.append(f"Δ21 (regla) = media de las 21 degradadas ({cond}), {exp} − {ref}: {d:+.2f} "
             f"[{lo:+.2f}, {hi:+.2f}]  semillas " + " ".join(f"{x:+.2f}" for x in sem) + f"  p {p:.4f}  → {ver}")

    L.append(f"\n{exp} − {ref} en cada condición del color ({cond}), IC 95 %")
    res["descriptivo"]["por condición"] = {}
    for k in D17.claves():
        d, sem, boot, p = D18.diferencia(C, [(+1, exp), (-1, ref)], [k], cond)
        lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
        res["descriptivo"]["por condición"][k] = {"dif": d, "ic95": [lo, hi], "semillas": sem}
        L.append(f"  {k:20s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
    limpio = res["descriptivo"]["por condición"][LIMPIO]["dif"]
    L.append(f"\nGanancia con el color degradado (Δ21) {res['delta21']['delta21']:+.2f} frente a la del color limpio "
             f"{limpio:+.2f}")
    return L, res


def analizar(exp):
    import entrenar_rgbd as E
    runs = corridas(exp)
    R = leer(runs, E.RUNS, COND_DE_LA_REGLA[exp])
    n = next(iter(R.values()))[0].shape[0]
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    C = D18.Cifras(R, W, {e: list(range(len(cs))) for e, cs in runs.items()})
    L, res = analizar_cifras(C, exp)
    res.update({"n_imagenes": n, "B": B})
    print("\n".join(L))
    (E.RUNS / "d24").mkdir(parents=True, exist_ok=True)
    (E.RUNS / "d24" / f"analisis_d24_{exp}.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("variante", help="E11daB o E11daBer")
    ap.add_argument("--analizar", action="store_true")
    a = ap.parse_args(argv)
    exp = variante(a.variante)
    if a.analizar:
        analizar(exp)
    else:
        evaluar_todo(exp)


if __name__ == "__main__":
    main()
