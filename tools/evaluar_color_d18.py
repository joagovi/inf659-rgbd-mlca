# -*- coding: utf-8 -*-
"""D-18 (DECISIONES.md): E11da, E11dd y E11dda (E11d entrenado con aumento del color, con dropout del color o con las
dos cosas) con el color degradado de D-17, y en modo «sin color». Después del cierre.

    python tools/evaluar_color_d18.py              # «sin color» y las 22 condiciones del color; retoma lo que falte
    python tools/evaluar_color_d18.py --humo       # 8 imágenes, con las corridas de humo: que todo corre
    python tools/evaluar_color_d18.py --analizar   # tablas y criterio (sin GPU)

- Las 22 condiciones del color son las de D-17 (`tools/evaluar_color_d17.py`, `src/color_adverso.py`), con la
  profundidad completa, la cruda y sin ella. Las de E11d no se repiten: se leen de runs/rgbd/d17.
- «Sin color»: la entrada de color normalizada a 0, como en el dropout del color, con la completa y con la cruda, en
  las 4 variantes del factorial (E11d incluido). No depende de la degradación del color.
- Con el color limpio, cada corrida tiene que reproducir su por_imagen.npz; si no, se detiene.
- Salida: runs/rgbd/d18/<corrida>/<clave>.npz y .json, como en D-17.

Criterio (registrado en DECISIONES.md antes de entrenar):
- Principal: Δ21 = media de las 21 condiciones degradadas del mIoU con la completa, variante − E11d, media de
  3 semillas, remuestreo pareado de imágenes (B = 4000; las mismas imágenes para todas las cifras), Holm sobre las 3
  variantes. «Aporta» si Δ > 0, su IC (al α de Holm) excluye el 0, el signo se repite en las 3 semillas y la p de
  Holm es < 0.05; «perjudica», lo simétrico; «no aporta» si |Δ| < 0.3 y el IC incluye el 0; si no, «no concluyente».
- Descriptivo, IC al 95 %: cada condición; el factorial (efectos simples e interacción); el aporte de la profundidad
  con el color degradado (DD de D-17) en cada variante; «sin color» frente a E0d y E0dr; las condiciones en las que
  cada modelo queda por debajo de E0d; degradaciones vistas en familia (oscuro, brillo, contraste) frente a no vistas
  (ruido, movimiento, sombras).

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

BASE = "E11d"
VARIANTES = ("E11da", "E11dd", "E11dda")
CONDS = ("completa", "cruda", "sin")
SIN_COLOR = "sin_color"
CONDS_SIN_COLOR = ("completa", "cruda")
LIMPIO = D17.LIMPIO
VISTAS = ("oscuro", "brillo", "contraste")          # en familia, por el aumento fotométrico (no para E11dd)
NO_VISTAS = ("ruido", "movimiento", "sombras")
B = 4000


def degradadas_claves():
    return D17.claves()[1:]


def corridas(humo=False):
    """{exp: [carpetas]}: las 3 semillas de E11d (las de D-17) y de cada variante; con humo, de las variantes solo su
    corrida de humo (semilla 0)."""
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


def comprobar_limpio(carpeta, por_imagen, res):
    """Con el color limpio, la corrida reproduce su por_imagen.npz del entrenamiento."""
    guardado = json.loads((carpeta / "resultado.json").read_text(encoding="utf-8"))["resultados"]
    z = np.load(carpeta / "por_imagen.npz")
    filas = []
    for cond in CONDS:
        d = abs(res[cond]["miou"] - guardado[cond]["miou"])
        igual = bool(np.array_equal(z[f"{cond}_inter"], por_imagen[f"{cond}_inter"])
                     and np.array_equal(z[f"{cond}_union"], por_imagen[f"{cond}_union"]))
        filas.append({"corrida": carpeta.name, "cond": cond, "guardado": guardado[cond]["miou"],
                      "ahora": res[cond]["miou"], "dif": d, "por_imagen_identico": igual})
        if d > D17.UMBRAL_REPRODUCCION:
            raise SystemExit(f"{carpeta.name} {cond}: con el color limpio da {res[cond]['miou']:.3f} y lo guardado "
                             f"es {guardado[cond]['miou']:.3f}; no se sigue")
    return filas


def evaluar_todo(humo=False):
    import torch
    import entrenar_rgbd as E
    import nyuv2
    salida = E.RUNS / ("d18_humo" if humo else "d18")
    datos = nyuv2.cache("test")
    n = len(datos["rgb"])
    posiciones = np.arange(8) if humo else np.arange(n)
    ruta_rgb = nyuv2.DIR / "cache" / "test_rgb.npy"
    runs = corridas(humo)
    print(f"D-18 {'humo' if humo else ''}: {len(posiciones)} imágenes; salida {salida}", flush=True)

    # 1. «sin color»: no depende de la degradación; las 4 variantes del factorial, una corrida a la vez
    t0 = time.time()
    for exp, cs in runs.items():
        for c in cs:
            if (salida / c.name / f"{SIN_COLOR}.npz").exists():
                continue
            modelo = E.cargar(c)[0]
            por_imagen = {}
            res = E.evaluar(modelo, datos, posiciones, list(CONDS_SIN_COLOR), por_imagen=por_imagen, sin_color=True)
            res = {k: {"miou": v["miou"], "acc_pixel": v["acc_pixel"]} for k, v in res.items()}
            D17._guardar(salida / c.name, SIN_COLOR, por_imagen, {"corrida": c.name, "exp": exp, "color": SIN_COLOR,
                                                                  "n_imagenes": int(len(posiciones)),
                                                                  "resultados": res})
            print(f"{SIN_COLOR:20s} {c.name}: " + " / ".join(f"{k} {v['miou']:.1f}" for k, v in res.items()),
                  flush=True)
            del modelo
            torch.cuda.empty_cache()
    print(f"«sin color»: {time.time() - t0:.1f} s", flush=True)

    # 2. las 22 condiciones del color, solo las variantes (las de E11d están en runs/rgbd/d17)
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
                    comprobacion += comprobar_limpio(carpeta, por_imagen, res)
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
def leer(runs, salida18, salida17):
    """{(exp, s, clave, cond): (inter, union)}. E11d, de D-17; «sin color» y las variantes, de D-18."""
    R = {}
    for exp, cs in runs.items():
        for s, c in enumerate(cs):
            base = salida17 if exp == BASE else salida18
            for k in D17.claves():
                z = np.load(base / c.name / f"{k}.npz")
                for cond in CONDS:
                    R[(exp, s, k, cond)] = (z[f"{cond}_inter"].astype(np.float64), z[f"{cond}_union"].astype(np.float64))
            z = np.load(salida18 / c.name / f"{SIN_COLOR}.npz")
            for cond in CONDS_SIN_COLOR:
                R[(exp, s, SIN_COLOR, cond)] = (z[f"{cond}_inter"].astype(np.float64),
                                                z[f"{cond}_union"].astype(np.float64))
    return R


class Cifras:
    """mIoU observado y por remuestreo de cada (modelo, semilla, clave, condición), calculados una vez."""

    def __init__(self, R, W, semillas):
        self.R, self.W, self.semillas, self._b = R, W, semillas, {}

    def obs(self, exp, s, k, cond):
        return D17.miou(*self.R[(exp, s, k, cond)])

    def boot(self, exp, s, k, cond):
        clave = (exp, s, k, cond)
        if clave not in self._b:
            self._b[clave] = D17.miou_remuestreo(*self.R[clave], self.W)
        return self._b[clave]

    def media(self, exp, ks, cond, s=None):
        """Media de las claves `ks`: de una semilla, o de todas (con s = None)."""
        ss = self.semillas[exp] if s is None else [s]
        return float(np.mean([np.mean([self.obs(exp, x, k, cond) for k in ks]) for x in ss]))

    def media_boot(self, exp, ks, cond):
        return np.mean([np.mean([self.boot(exp, x, k, cond) for k in ks], axis=0) for x in self.semillas[exp]], axis=0)


def diferencia(C, terminos, ks, cond="completa"):
    """Σ signo · media(exp) sobre las claves `ks`: valor, por semilla (las comunes), remuestreo y p bilateral.
    `terminos`: [(signo, exp)], p. ej. [(+1, "E11da"), (−1, "E11d")]."""
    obs = sum(g * C.media(e, ks, cond) for g, e in terminos)
    comunes = sorted(set.intersection(*[set(C.semillas[e]) for _, e in terminos]))
    sem = [sum(g * C.media(e, ks, cond, s) for g, e in terminos) for s in comunes]
    boot = sum(g * C.media_boot(e, ks, cond) for g, e in terminos)
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return obs, sem, boot, p


def veredicto(d, lo, hi, semillas, p_holm):
    """El de D-06 (`tools/criterio_d06.py`)."""
    if d > 0 and lo > 0 and all(x > 0 for x in semillas) and p_holm < 0.05:
        return "aporta"
    if d < 0 and hi < 0 and all(x < 0 for x in semillas) and p_holm < 0.05:
        return "perjudica"
    if abs(d) < 0.3 and lo <= 0 <= hi:
        return "no aporta"
    return "no concluyente"


def dd(C, exp, k, a="completa", b="sin"):
    """Aporte de la profundidad con el color k menos con el limpio (la DD de D-17), del modelo `exp`."""
    obs = (C.media(exp, [k], a) - C.media(exp, [k], b)) - (C.media(exp, [LIMPIO], a) - C.media(exp, [LIMPIO], b))
    sem = [(C.media(exp, [k], a, s) - C.media(exp, [k], b, s)) - (C.media(exp, [LIMPIO], a, s)
                                                                  - C.media(exp, [LIMPIO], b, s))
           for s in C.semillas[exp]]
    boot = (C.media_boot(exp, [k], a) - C.media_boot(exp, [k], b)) - (C.media_boot(exp, [LIMPIO], a)
                                                                      - C.media_boot(exp, [LIMPIO], b))
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return obs, sem, boot, p


def solo_profundidad(n):
    """Por imagen de E0d (completa) y E0dr (cruda), las 3 semillas, recortados a las primeras n imágenes (humo)."""
    import entrenar_rgbd as E
    import estadistica
    out = {}
    for nombre, cond in (("E0d", "completa"), ("E0dr", "cruda")):
        info = estadistica.cargar(E.RUNS, nombre)
        out[nombre] = []
        for c in info["carpetas"]:
            z = np.load(c / "por_imagen.npz")
            assert np.array_equal(z["indices"][:n], np.arange(n))
            out[nombre].append((z[f"{cond}_inter"][:n].astype(np.float64), z[f"{cond}_union"][:n].astype(np.float64)))
    return out


def analizar(humo=False):
    import entrenar_rgbd as E
    salida18 = E.RUNS / ("d18_humo" if humo else "d18")
    salida17 = E.RUNS / ("d17_humo" if humo else "d17")
    runs = corridas(humo)
    R = leer(runs, salida18, salida17)
    n = next(iter(R.values()))[0].shape[0]
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    C = Cifras(R, W, {e: list(range(len(cs))) for e, cs in runs.items()})
    modelos = (BASE,) + VARIANTES
    ks = degradadas_claves()
    L = []
    res = {"n_imagenes": n, "B": B, "semillas": {e: len(cs) for e, cs in runs.items()}, "tablas": {},
           "principal": [], "descriptivo": {}}

    # tablas: mIoU con la completa (y la cruda y sin), media de semillas
    L.append("mIoU con la profundidad completa, media de semillas")
    L.append(f"{'color':20s} " + " ".join(f"{m:>8s}" for m in modelos))
    for k in D17.claves() + [SIN_COLOR]:
        fila = {m: {c: C.media(m, [k], c) for c in (CONDS if k != SIN_COLOR else CONDS_SIN_COLOR)} for m in modelos}
        res["tablas"][k] = fila
        L.append(f"{k:20s} " + " ".join(f"{fila[m]['completa']:8.2f}" for m in modelos))
    L.append(f"{'media de las 21':20s} " + " ".join(f"{C.media(m, ks, 'completa'):8.2f}" for m in modelos))
    L.append(f"{'peor de las 21':20s} " + " ".join(
        f"{min(res['tablas'][k][m]['completa'] for k in ks):8.2f}" for m in modelos))

    # principal: Δ21, variante − E11d, Holm sobre las 3 variantes
    filas = [diferencia(C, [(+1, v), (-1, BASE)], ks) for v in VARIANTES]
    ajust, alfas = D17.holm([f[3] for f in filas])
    L.append("\nPrincipal: Δ21 = media de las 21 condiciones degradadas (completa), variante − E11d; Holm sobre 3")
    for v, (d, sem, boot, p), ph, al in zip(VARIANTES, filas, ajust, alfas):
        lo, hi = np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)])
        ver = veredicto(d, lo, hi, sem, ph)
        res["principal"].append({"variante": v, "delta21": d, "ic_holm": [lo, hi], "semillas": sem, "p": p,
                                 "p_holm": ph, "veredicto": ver})
        L.append(f"  {v:7s} Δ21 {d:+6.2f}  IC (Holm) [{lo:+6.2f}, {hi:+6.2f}]  semillas "
                 + " ".join(f"{x:+.2f}" for x in sem) + f"  p Holm {ph:.4f}  → {ver}")

    def ic95(boot):
        return [float(x) for x in np.percentile(boot, [2.5, 97.5])]

    # descriptivo 1: el factorial sobre Δ21 (efectos simples e interacción) y el color limpio
    fact = {"aumento sin dropout del color (E11da − E11d)": [(+1, "E11da"), (-1, "E11d")],
            "aumento con dropout del color (E11dda − E11dd)": [(+1, "E11dda"), (-1, "E11dd")],
            "dropout del color sin aumento (E11dd − E11d)": [(+1, "E11dd"), (-1, "E11d")],
            "dropout del color con aumento (E11dda − E11da)": [(+1, "E11dda"), (-1, "E11da")],
            "interacción (E11dda − E11dd − E11da + E11d)": [(+1, "E11dda"), (-1, "E11dd"), (-1, "E11da"),
                                                           (+1, "E11d")]}
    for titulo, ks_, cond in (("media de las 21 degradadas, completa", ks, "completa"),
                              ("color limpio, completa", [LIMPIO], "completa"),
                              ("color limpio, cruda", [LIMPIO], "cruda")):
        L.append(f"\nFactorial ({titulo}), IC 95 %")
        res["descriptivo"][f"factorial: {titulo}"] = []
        for nombre, t in fact.items():
            d, sem, boot, p = diferencia(C, t, ks_, cond)
            res["descriptivo"][f"factorial: {titulo}"].append({"efecto": nombre, "dif": d, "ic95": ic95(boot),
                                                               "semillas": sem})
            lo, hi = ic95(boot)
            L.append(f"  {nombre:50s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  semillas " + " ".join(f"{x:+.2f}" for x in sem))

    # descriptivo 2: cada condición, variante − E11d (completa)
    L.append("\nVariante − E11d en cada condición del color (completa), IC 95 %")
    L.append(f"{'color':20s} " + " ".join(f"{v:>26s}" for v in VARIANTES))
    res["descriptivo"]["por condición"] = {}
    for k in D17.claves():
        celdas = []
        for v in VARIANTES:
            d, sem, boot, p = diferencia(C, [(+1, v), (-1, BASE)], [k])
            lo, hi = ic95(boot)
            res["descriptivo"]["por condición"].setdefault(k, {})[v] = {"dif": d, "ic95": [lo, hi], "semillas": sem}
            celdas.append(f"{d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
        L.append(f"{k:20s} " + " ".join(f"{x:>26s}" for x in celdas))

    # descriptivo 3: vistas en familia frente a no vistas, por severidad (completa)
    L.append("\nAumento del color: degradaciones vistas en familia (oscuro, brillo, contraste) frente a no vistas "
             "(ruido, movimiento, sombras), completa, IC 95 %")
    res["descriptivo"]["vistas y no vistas"] = []
    for nombre, t in (("E11da − E11d", [(+1, "E11da"), (-1, "E11d")]),
                      ("E11dda − E11dd", [(+1, "E11dda"), (-1, "E11dd")]),
                      ("E11dd − E11d", [(+1, "E11dd"), (-1, "E11d")])):
        for sev in CA.SEVERIDADES:
            for grupo, cs in (("vistas", VISTAS), ("no vistas", NO_VISTAS), ("poca_luz", ("poca_luz",))):
                kk = [f"{c}_{sev}" for c in cs]
                d, sem, boot, p = diferencia(C, t, kk)
                lo, hi = ic95(boot)
                res["descriptivo"]["vistas y no vistas"].append({"contraste": nombre, "severidad": sev,
                                                                 "grupo": grupo, "dif": d, "ic95": [lo, hi]})
                L.append(f"  {nombre:15s} {sev:7s} {grupo:10s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")

    # descriptivo 4: ¿sigue aportando más la profundidad con el color degradado? (DD de D-17, severidad media)
    L.append("\nAporte de la profundidad (completa − sin) con el color degradado menos con el limpio (DD de D-17), "
             "severidad media; Holm sobre 7 en cada modelo")
    res["descriptivo"]["DD"] = {}
    medias = [f"{c}_media" for c in CA.CORRUPCIONES]
    for m in modelos:
        filas = [dd(C, m, k) for k in medias]
        ajust, alfas = D17.holm([f[3] for f in filas])
        res["descriptivo"]["DD"][m] = []
        L.append(f"  {m}: aporte con el color limpio {C.media(m, [LIMPIO], 'completa') - C.media(m, [LIMPIO], 'sin'):.2f}")
        for k, (x, sem, boot, p), ph, al in zip(medias, filas, ajust, alfas):
            lo, hi = np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)])
            ver = D17.veredicto(x, lo, hi, sem, ph)
            res["descriptivo"]["DD"][m].append({"color": k, "dd": x, "ic_holm": [lo, hi], "semillas": sem,
                                                "p_holm": ph, "veredicto": ver})
            L.append(f"    {k:18s} DD {x:+6.2f}  IC (Holm) [{lo:+6.2f}, {hi:+6.2f}]  → {ver}")

    # descriptivo 5: «sin color» y frente a solo profundidad (E0d con la completa, E0dr con la cruda)
    sp = solo_profundidad(n)
    ref = {nom: (float(np.mean([D17.miou(*x) for x in v])), np.mean([D17.miou_remuestreo(*x, W) for x in v], axis=0))
           for nom, v in sp.items()}
    res["solo_profundidad"] = {nom: v[0] for nom, v in ref.items()}
    L.append(f"\n«Sin color» (entrada de color a 0) y frente a solo profundidad: E0d {ref['E0d'][0]:.2f} (completa), "
             f"E0dr {ref['E0dr'][0]:.2f} (cruda); IC 95 %")
    res["descriptivo"]["sin color"] = {}
    for m in modelos:
        fila = {}
        for cond, nom in (("completa", "E0d"), ("cruda", "E0dr")):
            x = C.media(m, [SIN_COLOR], cond)
            boot = C.media_boot(m, [SIN_COLOR], cond) - ref[nom][1]
            fila[cond] = {"miou": x, f"menos_{nom}": x - ref[nom][0], "ic95": ic95(boot)}
        res["descriptivo"]["sin color"][m] = fila
        L.append(f"  {m:7s} completa {fila['completa']['miou']:6.2f} (− E0d {fila['completa']['menos_E0d']:+6.2f} "
                 f"[{fila['completa']['ic95'][0]:+6.2f}, {fila['completa']['ic95'][1]:+6.2f}])   cruda "
                 f"{fila['cruda']['miou']:6.2f} (− E0dr {fila['cruda']['menos_E0dr']:+6.2f} "
                 f"[{fila['cruda']['ic95'][0]:+6.2f}, {fila['cruda']['ic95'][1]:+6.2f}])")
    L.append("\nCondiciones del color en las que la completa queda por debajo de E0d (IC 95 % sin el 0) / empata")
    res["descriptivo"]["frente a E0d"] = {}
    for m in modelos:
        abajo, empata = [], []
        for k in ks:
            boot = C.media_boot(m, [k], "completa") - ref["E0d"][1]
            lo, hi = ic95(boot)
            if hi < 0:
                abajo.append(k)
            elif lo <= 0:
                empata.append(k)
        res["descriptivo"]["frente a E0d"][m] = {"debajo": abajo, "empata": empata}
        L.append(f"  {m:7s} debajo en {len(abajo)}: {', '.join(abajo) or '—'}; empata en {len(empata)}: "
                 f"{', '.join(empata) or '—'}")

    texto = "\n".join(L)
    print(texto)
    (salida18 / "analisis_d18.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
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
