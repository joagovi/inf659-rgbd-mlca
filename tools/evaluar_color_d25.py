# -*- coding: utf-8 -*-
"""D-25 (DECISIONES.md): el color degradado de D-17 con E11daB (con la cruda y sin profundidad) y con E1aB (solo
color con el ViT-B). Después del cierre.

    python tools/evaluar_color_d25.py E11daB              # P1: las 22 condiciones del color, cruda y sin; retoma
    python tools/evaluar_color_d25.py E1aB                # P2: las 22, una vez (no usa la profundidad)
    python tools/evaluar_color_d25.py E11daB --analizar   # A21, DD21 y descriptivo (sin GPU)
    python tools/evaluar_color_d25.py E1aB --analizar     # Δ21 frente a E1aB y descriptivo (sin GPU)

- E11daB: la completa es la de D-24 (runs/rgbd/d24) y no se repite. Se evalúan la cruda y sin profundidad.
- E1aB no usa la profundidad: cada condición del color se evalúa una vez, y esa cifra se guarda con la completa, con la
  cruda y sin profundidad, como en D-21.
- Con el color limpio, cada corrida tiene que reproducir su por_imagen.npz en las condiciones evaluadas; si no, se
  detiene.
- Salida: runs/rgbd/d25/<corrida>/<clave>.npz y .json. Nada de runs/rgbd/d24 se escribe.

Criterio (registrado en DECISIONES.md antes de escribir el código), con la estadística de D-17 y D-18 (media de 3
semillas, remuestreo pareado de imágenes, B = 4000):
- P1, Holm sobre 2: A21 = media de las 21 degradadas de [completa − sin] de E11daB, con los veredictos de D-06; y
  DD21 = A21 − [completa − sin] con el color limpio, con los de D-17.
- P2, Holm sobre 3: Δ21 = modelo con profundidad − E1aB, media de las 21: E11daB con la completa, E11daB con la cruda
  y E11daBer con la cruda.
- Descriptivo, IC al 95 %: cada condición del color; A21 con la cruda; A21 de E11daB − A21 de E11daS; la peor de
  las 21; E11daB sin profundidad − E1aB.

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
import evaluar_color_d18 as D18  # noqa: E402  (Cifras y veredicto de D-06)
import evaluar_color_d24 as D24  # noqa: E402  (comprobar_limpio)

CONDS_EVALUADAS = {"E11daB": ["cruda", "sin"], "E1aB": ["completa"]}   # lo que se pasa por la red en cada una
CONDS = D18.CONDS                       # ("completa", "cruda", "sin")
LIMPIO = D17.LIMPIO
COLOR = "E1aB"
CON_PROF = (("E11daB", "completa"), ("E11daB", "cruda"), ("E11daBer", "cruda"))    # P2: modelo con profundidad
B = 4000


def variante(nombre):
    if nombre not in CONDS_EVALUADAS:
        raise SystemExit(f"{nombre}: una de {sorted(CONDS_EVALUADAS)}")
    return nombre


def corridas(exp):
    import entrenar_rgbd as E
    import estadistica
    c = estadistica.cargar(E.RUNS, exp)
    if c is None or len(c["carpetas"]) != 3:
        raise SystemExit(f"faltan las 3 corridas de {exp} en {E.RUNS}")
    return c["carpetas"]


def para_guardar(exp, por_imagen, res):
    """(por_imagen, resultados) tal como se guardan: E1aB repite su cifra en las tres condiciones de la profundidad."""
    if exp != COLOR:
        return por_imagen, res
    pi = {f"{c}_{x}": por_imagen[f"completa_{x}"] for c in CONDS for x in ("inter", "union")}
    return pi, {c: res["completa"] for c in CONDS}


def evaluar_todo(exp):
    import torch
    import entrenar_rgbd as E
    import nyuv2
    salida = E.RUNS / "d25"
    datos = nyuv2.cache("test")
    n = len(datos["rgb"])
    posiciones = np.arange(n)
    ruta_rgb = nyuv2.DIR / "cache" / "test_rgb.npy"
    conds = CONDS_EVALUADAS[exp]
    modelos = {c.name: (c, E.cargar(c)[0]) for c in corridas(exp)}
    print(f"D-25: {exp}, {n} imágenes, condiciones {', '.join(conds)}; salida {salida}", flush=True)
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
                    comprobacion += D24.comprobar_limpio(carpeta, por_imagen, res, conds)
                pi, rs = para_guardar(exp, por_imagen, res)
                D17._guardar(salida / m, k, pi, {"corrida": m, "exp": exp, "color": k, "n_imagenes": n,
                                                 "resultados": rs})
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
# De dónde se lee cada (modelo, condición): las de D-24 y D-19 no se repiten
FUENTES = {("E11daB", "completa"): "d24", ("E11daB", "cruda"): "d25", ("E11daB", "sin"): "d25",
           ("E11daBer", "cruda"): "d24",
           ("E11daS", "completa"): "d19", ("E11daS", "cruda"): "d19", ("E11daS", "sin"): "d19",
           ("E1aB", "completa"): "d25", ("E1aB", "cruda"): "d25", ("E1aB", "sin"): "d25"}
LEE = {"E11daB": ("E11daB", "E11daS"), "E1aB": ("E1aB", "E11daB", "E11daBer")}        # qué modelos usa cada análisis


def leer(runs_dir, exps, carpetas):
    """{(exp, s, clave, cond): (inter, union)} de las fuentes de `FUENTES` para los modelos `exps`."""
    R = {}
    for (exp, cond), base in FUENTES.items():
        if exp not in exps:
            continue
        for s, c in enumerate(carpetas[exp]):
            for k in D17.claves():
                z = np.load(runs_dir / base / c.name / f"{k}.npz")
                R[(exp, s, k, cond)] = (z[f"{cond}_inter"].astype(np.float64), z[f"{cond}_union"].astype(np.float64))
    return R


def dif(C, terminos):
    """Σ signo · media(exp, cond, claves) para `terminos` = [(signo, exp, cond, claves)]: valor, por semilla (las
    comunes), remuestreo y p bilateral. Es `D18.diferencia` con una condición y unas claves por término."""
    obs = sum(g * C.media(e, ks, c) for g, e, c, ks in terminos)
    comunes = sorted(set.intersection(*[set(C.semillas[e]) for _, e, _, _ in terminos]))
    sem = [sum(g * C.media(e, ks, c, s) for g, e, c, ks in terminos) for s in comunes]
    boot = sum(g * C.media_boot(e, ks, c) for g, e, c, ks in terminos)
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return obs, sem, boot, p


def aporte(exp, a, b, ks):
    """[a − b] de `exp` sobre las claves `ks` (A = completa − sin, o cruda − sin)."""
    return [(+1, exp, a, ks), (-1, exp, b, ks)]


def _ic95(boot):
    return [float(x) for x in np.percentile(boot, [2.5, 97.5])]


def _linea(nombre, d, sem, lo, hi, extra=""):
    return (f"  {nombre:34s} {d:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  semillas " + " ".join(f"{x:+.2f}" for x in sem)
            + extra)


def analizar_p1(C):
    """A21 y DD21 de E11daB (Holm sobre 2) y descriptivo: (líneas, resultado)."""
    ks, lim = D18.degradadas_claves(), [LIMPIO]
    L, res = [], {"tablas": {}, "principal": [], "descriptivo": {}}
    L.append("mIoU de E11daB con el color degradado, media de semillas; A = completa − sin")
    L.append(f"{'color':20s} {'completa':>9s} {'cruda':>9s} {'sin':>9s} {'A':>7s} {'A cruda':>8s}")
    for k in D17.claves():
        f = {c: C.media("E11daB", [k], c) for c in CONDS}
        f["A"], f["A cruda"] = f["completa"] - f["sin"], f["cruda"] - f["sin"]
        res["tablas"][k] = f
        L.append(f"{k:20s} {f['completa']:9.2f} {f['cruda']:9.2f} {f['sin']:9.2f} {f['A']:+7.2f} {f['A cruda']:+8.2f}")
    media = {c: C.media("E11daB", ks, c) for c in CONDS}
    peor = {c: min(C.media("E11daB", [k], c) for k in ks) for c in CONDS}
    res["media21"], res["peor21"] = media, peor
    L.append(f"{'media de las 21':20s} {media['completa']:9.2f} {media['cruda']:9.2f} {media['sin']:9.2f} "
             f"{media['completa'] - media['sin']:+7.2f} {media['cruda'] - media['sin']:+8.2f}")
    L.append(f"{'peor de las 21':20s} {peor['completa']:9.2f} {peor['cruda']:9.2f} {peor['sin']:9.2f}\n")

    filas = [("A21", dif(C, aporte("E11daB", "completa", "sin", ks)), D18.veredicto),
             ("DD21", dif(C, aporte("E11daB", "completa", "sin", ks)
                          + [(-g, e, c, lim) for g, e, c, _ in aporte("E11daB", "completa", "sin", lim)]),
              D17.veredicto)]
    ajust, alfas = D17.holm([f[1][3] for f in filas])
    L.append("Principal, Holm sobre 2: A21 = media de las 21 de [completa − sin]; DD21 = A21 − A con el color limpio")
    for (nombre, (d, sem, boot, p), ver), ph, al in zip(filas, ajust, alfas):
        lo, hi = (float(x) for x in np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)]))
        v = ver(d, lo, hi, sem, ph)
        res["principal"].append({"nombre": nombre, "dif": d, "ic_holm": [lo, hi], "semillas": sem, "p_holm": ph,
                                 "veredicto": v})
        L.append(_linea(nombre + " (IC de Holm)", d, sem, lo, hi, f"  p Holm {ph:.4f}  → {v}"))

    L.append("\nDescriptivo, IC 95 %")
    desc = res["descriptivo"]
    d, sem, boot, _ = dif(C, aporte("E11daB", "completa", "sin", lim))
    desc["A limpio"] = {"dif": d, "ic95": _ic95(boot), "semillas": sem}
    L.append(_linea("A con el color limpio", d, sem, *_ic95(boot)))
    d, sem, boot, _ = dif(C, aporte("E11daB", "cruda", "sin", ks))
    desc["A21 cruda"] = {"dif": d, "ic95": _ic95(boot), "semillas": sem}
    L.append(_linea("A21 con la cruda (cruda − sin)", d, sem, *_ic95(boot)))
    for a in ("completa", "cruda"):
        t = aporte("E11daB", a, "sin", ks) + [(-g, e, c, k) for g, e, c, k in aporte("E11daS", a, "sin", ks)]
        d, sem, boot, _ = dif(C, t)
        desc[f"A21 E11daB − E11daS, {a}"] = {"dif": d, "ic95": _ic95(boot), "semillas": sem,
                                             "E11daS": C.media("E11daS", ks, a) - C.media("E11daS", ks, "sin")}
        L.append(_linea(f"A21 de E11daB − de E11daS ({a})", d, sem, *_ic95(boot),
                        f"  (A21 de E11daS {desc[f'A21 E11daB − E11daS, {a}']['E11daS']:+.2f})"))
    desc["A por condición"] = {}
    L.append("\nA = completa − sin de E11daB en cada condición del color, IC 95 %")
    for k in D17.claves():
        d, sem, boot, _ = dif(C, aporte("E11daB", "completa", "sin", [k]))
        desc["A por condición"][k] = {"dif": d, "ic95": _ic95(boot), "semillas": sem}
        L.append(_linea(k, d, sem, *_ic95(boot)))
    mayor = max(ks, key=lambda k: desc["A por condición"][k]["dif"])
    desc["mayor A"] = mayor
    L.append(f"\nMayor A: {mayor} ({desc['A por condición'][mayor]['dif']:+.2f})")
    return L, res


def analizar_p2(C):
    """Δ21 de cada modelo con profundidad − E1aB (Holm sobre 3) y descriptivo: (líneas, resultado). Como D-21."""
    ks = D18.degradadas_claves()
    L, res = [], {"tablas": {}, "delta21": [], "por condición": {}}
    cols = [(COLOR, "completa")] + list(CON_PROF) + [("E11daB", "sin")]
    L.append(f"{'color':20s} " + " ".join(f"{e + ' ' + c:>17s}" for e, c in cols))
    for k in D17.claves():
        fila = {f"{e} {c}": C.media(e, [k], c) for e, c in cols}
        res["tablas"][k] = fila
        L.append(f"{k:20s} " + " ".join(f"{fila[f'{e} {c}']:17.2f}" for e, c in cols))
    res["media21"] = {f"{e} {c}": C.media(e, ks, c) for e, c in cols}
    res["peor21"] = {f"{e} {c}": min(C.media(e, [k], c) for k in ks) for e, c in cols}
    L.append(f"{'media de las 21':20s} " + " ".join(f"{res['media21'][f'{e} {c}']:17.2f}" for e, c in cols))
    L.append(f"{'peor de las 21':20s} " + " ".join(f"{res['peor21'][f'{e} {c}']:17.2f}" for e, c in cols))

    filas = [dif(C, [(+1, e, c, ks), (-1, COLOR, "completa", ks)]) for e, c in CON_PROF]
    ajust, alfas = D17.holm([f[3] for f in filas])
    L.append(f"\nΔ21 = media de las 21 condiciones degradadas, modelo con profundidad − {COLOR}; Holm sobre 3")
    for (e, c), (d, sem, boot, p), ph, al in zip(CON_PROF, filas, ajust, alfas):
        lo, hi = (float(x) for x in np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)]))
        v = D18.veredicto(d, lo, hi, sem, ph)
        res["delta21"].append({"modelo": e, "cond": c, "delta21": d, "ic_holm": [lo, hi], "semillas": sem,
                               "p_holm": ph, "veredicto": v})
        L.append(_linea(f"{e} {c}", d, sem, lo, hi, f"  p Holm {ph:.4f}  → {v}"))

    L.append(f"\nModelo − {COLOR} en cada condición del color, IC 95 %")
    extra = list(CON_PROF) + [("E11daB", "sin")]
    L.append(f"{'color':20s} " + " ".join(f"{e + ' ' + c:>26s}" for e, c in extra))
    for k in D17.claves():
        celdas = []
        for e, c in extra:
            d, sem, boot, _ = dif(C, [(+1, e, c, [k]), (-1, COLOR, "completa", [k])])
            lo, hi = _ic95(boot)
            res["por condición"].setdefault(k, {})[f"{e} {c}"] = {"dif": d, "ic95": [lo, hi], "semillas": sem}
            celdas.append(f"{d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
        L.append(f"{k:20s} " + " ".join(f"{x:>26s}" for x in celdas))
    d, sem, boot, _ = dif(C, [(+1, "E11daB", "sin", ks), (-1, COLOR, "completa", ks)])
    res["sin profundidad"] = {"delta21": d, "ic95": _ic95(boot), "semillas": sem}
    L.append(f"\nE11daB sin profundidad − {COLOR}, media de las 21: {d:+.2f} [{_ic95(boot)[0]:+.2f}, "
             f"{_ic95(boot)[1]:+.2f}]")
    return L, res


def analizar(exp):
    import entrenar_rgbd as E
    exps = LEE[exp]
    carpetas = {e: corridas(e) for e in exps}
    R = leer(E.RUNS, exps, carpetas)
    n = next(iter(R.values()))[0].shape[0]
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    C = D18.Cifras(R, W, {e: [0, 1, 2] for e in exps})
    L, res = (analizar_p1 if exp == "E11daB" else analizar_p2)(C)
    res.update({"n_imagenes": n, "B": B})
    print("\n".join(L))
    (E.RUNS / "d25").mkdir(parents=True, exist_ok=True)
    (E.RUNS / "d25" / f"analisis_d25_{exp}.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("variante", help="E11daB (P1) o E1aB (P2)")
    ap.add_argument("--analizar", action="store_true")
    a = ap.parse_args(argv)
    exp = variante(a.variante)
    if a.analizar:
        analizar(exp)
    else:
        evaluar_todo(exp)


if __name__ == "__main__":
    main()
