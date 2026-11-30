# -*- coding: utf-8 -*-
"""D-17 (DECISIONES.md): E11d y E1u con el color degradado (`src/color_adverso.py`), solo evaluación, después del
cierre. ¿Aporta más la profundidad cuando el color empeora?

    python tools/evaluar_color_d17.py              # las 22 condiciones del color (limpio + 21); retoma lo que falte
    python tools/evaluar_color_d17.py --humo       # 8 imágenes, en runs/rgbd/d17_humo: que todo corre
    python tools/evaluar_color_d17.py --solo-limpio   # solo el color limpio: ¿reproduce lo guardado? (~2 min)
    python tools/evaluar_color_d17.py --analizar   # tablas, diferencia en diferencias y criterio (sin GPU)

- Modelos: las 3 semillas de E11d (con la profundidad completa, la cruda y sin ella) y las 3 de E1u (solo color),
  con la lr elegida en su barrido. No se entrena nada.
- La evaluación es `entrenar_rgbd.evaluar`, sin cambios, con la imagen en color reemplazada por la degradada (la
  profundidad, la etiqueta y las condiciones de la profundidad son las de siempre). Con «limpio» reproduce lo
  guardado: los por_imagen.npz de E11d y el mIoU de E1u; si no, se detiene antes de seguir.
- Cada (corrida, condición del color) deja runs/rgbd/d17/<corrida>/<clave>.npz, con la intersección y la unión por
  imagen y clase de cada condición de la profundidad (como por_imagen.npz), y <clave>.json con el mIoU.
- Criterio (como el de D-06, `tools/criterio_d06.py`), sobre la diferencia en diferencias
  DD(k) = [completa(k) − sin(k)] − [completa(limpio) − sin(limpio)] de E11d, media de 3 semillas, con remuestreo
  pareado de imágenes (las mismas imágenes para todas las cifras y semillas; B = 4000). Familia principal: las 7
  degradaciones con severidad media, con Holm. «Aporta más» si DD > 0, su IC (al α de Holm) excluye el 0, el signo
  se repite en las 3 semillas y p de Holm < 0.05; «aporta menos», lo simétrico; «no cambia» si |DD| < 0.3 y el IC
  incluye el 0; si no, «no concluyente». Lo demás (leve y fuerte, la cruda, E11d − E1u) es descriptivo, con IC al
  95 %.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import color_adverso as CA  # noqa: E402  (liviano: lo importan también los procesos que degradan)

MODELOS = {"E11d": ("completa", "cruda", "sin"), "E1u": ("completa",)}
LIMPIO = "limpio"
UMBRAL_REPRODUCCION = 0.02          # mIoU; en D-16 la evaluación reprodujo E11d exacto
B = 4000


def claves():
    return [LIMPIO] + [k for _, _, k in CA.condiciones_color()]


def _degradar_bloque(args):
    ruta, indices, nombre, severidad = args
    rgb = np.load(ruta, mmap_mode="r")
    return indices, np.stack([CA.degradar(rgb[i], nombre, severidad, int(i)) for i in indices])


class _EnSerie:
    """Sustituto de ProcessPoolExecutor con un solo proceso: la RAM comprometida de la laptop no alcanza para varios
    procesos junto al de la GPU (D-17, prueba de humo del 2026-11-08: MemoryError con 6)."""

    def map(self, f, it):
        return map(f, it)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class RGBDegradado:
    """Sustituye a datos["rgb"] en `entrenar_rgbd.evaluar`: devuelve las imágenes degradadas de las posiciones
    pedidas (solo existen las de `posiciones`)."""

    def __init__(self, n, imagenes):
        self.n, self.imagenes = n, imagenes

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return np.stack([self.imagenes[int(i)] for i in np.atleast_1d(idx)])


def degradadas(ruta, posiciones, nombre, severidad, pool):
    bloques = np.array_split(np.asarray(posiciones), max(1, min(len(posiciones), 48)))
    tareas = [(str(ruta), b, nombre, severidad) for b in bloques if len(b)]
    out = {}
    for idx, ims in pool.map(_degradar_bloque, tareas):
        out.update({int(i): im for i, im in zip(idx, ims)})
    return out


def _guardar(carpeta, clave, por_imagen, res):
    carpeta.mkdir(parents=True, exist_ok=True)
    tmp = carpeta / f"{clave}.tmp.npz"
    np.savez_compressed(tmp, **por_imagen)
    tmp_j = carpeta / f"{clave}.json.tmp"
    tmp_j.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, carpeta / f"{clave}.npz")
    os.replace(tmp_j, carpeta / f"{clave}.json")


def corridas():
    """{exp: [carpetas de las 3 semillas]} con la lr elegida (`estadistica.cargar`)."""
    import entrenar_rgbd as E
    import estadistica
    out = {}
    for exp in MODELOS:
        c = estadistica.cargar(E.RUNS, exp)
        if c is None or len(c["carpetas"]) != 3:
            raise SystemExit(f"faltan las 3 corridas de {exp} en {E.RUNS}")
        out[exp] = c["carpetas"]
    return out


def comprobar_limpio(exp, carpeta, por_imagen, res, humo):
    """Con el color limpio, lo guardado se reproduce: por_imagen.npz (E11d) o el mIoU de resultado.json (E1u)."""
    guardado = json.loads((carpeta / "resultado.json").read_text(encoding="utf-8"))["resultados"]
    filas = []
    for cond in MODELOS[exp]:
        if humo:
            continue
        d = abs(res[cond]["miou"] - guardado[cond]["miou"])
        igual = None
        if (carpeta / "por_imagen.npz").exists():
            z = np.load(carpeta / "por_imagen.npz")
            igual = bool(np.array_equal(z[f"{cond}_inter"], por_imagen[f"{cond}_inter"])
                         and np.array_equal(z[f"{cond}_union"], por_imagen[f"{cond}_union"]))
        filas.append({"cond": cond, "guardado": guardado[cond]["miou"], "ahora": res[cond]["miou"], "dif": d,
                      "por_imagen_identico": igual})
        if d > UMBRAL_REPRODUCCION:
            raise SystemExit(f"{carpeta.name} {cond}: con el color limpio da {res[cond]['miou']:.3f} y lo guardado "
                             f"es {guardado[cond]['miou']:.3f}; no se sigue (la evaluación no es la de siempre)")
    return filas


def evaluar_todo(humo=False, trabajadores=None, solo_limpio=False):
    import torch
    import entrenar_rgbd as E
    import nyuv2
    salida = E.RUNS / ("d17_humo" if humo else "d17")
    datos = nyuv2.cache("test")
    n = len(datos["rgb"])
    posiciones = np.arange(8) if humo else np.arange(n)
    ruta_rgb = nyuv2.DIR / "cache" / "test_rgb.npy"
    runs = corridas()
    modelos = {c.name: (exp, c, E.cargar(c)[0]) for exp, cs in runs.items() for c in cs}
    trabajadores = trabajadores or 1
    print(f"D-17 {'humo' if humo else ''}: {len(posiciones)} imágenes, {len(claves())} condiciones del color, "
          f"{len(modelos)} corridas, {trabajadores} procesos para degradar; salida {salida}", flush=True)
    comprobacion = []
    with (ProcessPoolExecutor(trabajadores) if trabajadores > 1 else _EnSerie()) as pool:
        for k in ([LIMPIO] if solo_limpio else claves()):
            pendientes = [m for m in modelos if not (salida / m / f"{k}.npz").exists()]
            if not pendientes:
                continue
            t0 = time.time()
            if k == LIMPIO:
                d = datos
            else:
                nombre, sev = k.rsplit("_", 1)
                d = dict(datos, rgb=RGBDegradado(n, degradadas(ruta_rgb, posiciones, nombre, sev, pool)))
            t1 = time.time()
            for m in pendientes:
                exp, carpeta, modelo = modelos[m]
                por_imagen = {}
                res = E.evaluar(modelo, d, posiciones, list(MODELOS[exp]), por_imagen=por_imagen)
                res = {c: {"miou": v["miou"], "acc_pixel": v["acc_pixel"]} for c, v in res.items()}
                if k == LIMPIO:
                    comprobacion += [dict(f, corrida=m) for f in comprobar_limpio(exp, carpeta, por_imagen, res, humo)]
                _guardar(salida / m, k, por_imagen,
                         {"corrida": m, "exp": exp, "color": k, "n_imagenes": int(len(posiciones)), "resultados": res})
            print(f"{k:20s} degradar {t1 - t0:5.1f} s · evaluar {time.time() - t1:6.1f} s · "
                  + "  ".join(f"{m.split('_')[0]}-{m[-2:]} " + "/".join(
                      f"{json.loads((salida / m / f'{k}.json').read_text(encoding='utf-8'))['resultados'][c]['miou']:.1f}"
                      for c in MODELOS[modelos[m][0]]) for m in modelos), flush=True)
            if k == LIMPIO and comprobacion:
                (salida / "comprobacion_limpio.json").write_text(json.dumps(comprobacion, indent=1), encoding="utf-8")
                ident = sum(1 for f in comprobacion if f["por_imagen_identico"])
                print(f"   limpio reproduce lo guardado: máx |dif| {max(f['dif'] for f in comprobacion):.4f}; "
                      f"por_imagen idéntico en {ident} de {sum(1 for f in comprobacion if f['por_imagen_identico'] is not None)}",
                      flush=True)
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ análisis (sin GPU)
def miou(inter, union):
    """mIoU de un conjunto de imágenes, como `estadistica.miou_de` (las 40 clases, unión mínima 1)."""
    return 100 * float(np.mean(inter.sum(0) / np.maximum(union.sum(0), 1)))


def miou_remuestreo(inter, union, W):
    """mIoU de cada remuestreo: W (B,N) son los conteos de cada imagen en cada remuestreo."""
    return 100 * np.mean((W @ inter) / np.maximum(W @ union, 1), axis=1)


def leer(salida, runs):
    """{(exp, s, clave, cond): (inter, union)} de las 3 semillas de cada modelo."""
    out = {}
    for exp, cs in runs.items():
        for s, c in enumerate(cs):
            for k in claves():
                z = np.load(salida / c.name / f"{k}.npz")
                for cond in MODELOS[exp]:
                    out[(exp, s, k, cond)] = (z[f"{cond}_inter"].astype(np.float64),
                                              z[f"{cond}_union"].astype(np.float64))
    return out


def veredicto(dd, lo, hi, semillas, p_holm):
    if dd > 0 and lo > 0 and all(x > 0 for x in semillas) and p_holm < 0.05:
        return "aporta más"
    if dd < 0 and hi < 0 and all(x < 0 for x in semillas) and p_holm < 0.05:
        return "aporta menos"
    if abs(dd) < 0.3 and lo <= 0 <= hi:
        return "no cambia"
    return "no concluyente"


def holm(ps):
    orden = sorted(range(len(ps)), key=lambda i: ps[i])
    ajust, acum = [0.0] * len(ps), 0.0
    for r, i in enumerate(orden):
        acum = max(acum, min(1.0, (len(ps) - r) * ps[i]))
        ajust[i] = acum
    alfas = [0.05 / (len(ps) - orden.index(i)) for i in range(len(ps))]
    return ajust, alfas


def contraste_dd(R, W, a, b, k, ref=LIMPIO):
    """DD(k) = [a(k) − b(k)] − [a(ref) − b(ref)], media de semillas: valor, por semilla y por remuestreo.
    a y b son (exp, cond)."""
    obs, sem, boot = 0.0, [], 0.0
    for s in range(3):
        def m(x, kk):
            return miou(*R[(x[0], s, kk, x[1])])

        def mb(x, kk):
            return miou_remuestreo(*R[(x[0], s, kk, x[1])], W)
        v = (m(a, k) - m(b, k)) - (m(a, ref) - m(b, ref))
        sem.append(v)
        obs += v / 3
        boot = boot + ((mb(a, k) - mb(b, k)) - (mb(a, ref) - mb(b, ref))) / 3
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return obs, sem, boot, p


def analizar(humo=False):
    import entrenar_rgbd as E
    salida = E.RUNS / ("d17_humo" if humo else "d17")
    runs = corridas()
    R = leer(salida, runs)
    n = next(iter(R.values()))[0].shape[0]
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    lineas, res = [], {"n_imagenes": n, "B": B, "tablas": {}, "principal": [], "descriptivo": {}}

    def media(exp, k, cond):
        return float(np.mean([miou(*R[(exp, s, k, cond)]) for s in range(3)]))

    lineas.append("mIoU, media de 3 semillas (caída frente a «limpio» entre paréntesis)")
    lineas.append(f"{'color':20s} {'E11d completa':>16s} {'E11d cruda':>16s} {'E11d sin':>16s} {'E1u':>16s} "
                  f"{'completa − sin':>14s}")
    for k in claves():
        fila = {c: media("E11d", k, c) for c in MODELOS["E11d"]}
        fila["E1u"] = media("E1u", k, "completa")
        res["tablas"][k] = fila
        ref = res["tablas"][LIMPIO]
        celdas = [f"{fila[c]:6.2f} ({fila[c] - ref[c]:+6.2f})" for c in ("completa", "cruda", "sin", "E1u")]
        lineas.append(f"{k:20s} " + " ".join(f"{x:>16s}" for x in celdas)
                      + f" {fila['completa'] - fila['sin']:>14.2f}")

    # principal: DD de completa − sin, severidad media, Holm sobre las 7 degradaciones
    medias = [f"{c}_media" for c in CA.CORRUPCIONES]
    filas = [contraste_dd(R, W, ("E11d", "completa"), ("E11d", "sin"), k) for k in medias]
    ajust, alfas = holm([f[3] for f in filas])
    lineas.append("\nPrincipal: aporte de la profundidad (completa − sin, E11d) con el color degradado menos con el "
                  "limpio; severidad media, Holm sobre 7")
    for k, (dd, sem, boot, p), ph, al in zip(medias, filas, ajust, alfas):
        lo, hi = np.percentile(boot, [100 * al / 2, 100 * (1 - al / 2)])
        v = veredicto(dd, lo, hi, sem, ph)
        res["principal"].append({"color": k, "dd": dd, "ic_holm": [lo, hi], "semillas": sem, "p": p, "p_holm": ph,
                                 "veredicto": v})
        lineas.append(f"  {k:18s} DD {dd:+6.2f}  IC (Holm) [{lo:+6.2f}, {hi:+6.2f}]  semillas "
                      + " ".join(f"{x:+.2f}" for x in sem) + f"  p Holm {ph:.4f}  → {v}")

    # descriptivo: todas las severidades, la cruda y E11d − E1u, IC al 95 %
    for nombre, a, b in (("aporte de la completa (completa − sin)", ("E11d", "completa"), ("E11d", "sin")),
                         ("aporte de la cruda (cruda − sin)", ("E11d", "cruda"), ("E11d", "sin")),
                         ("E11d completa − E1u", ("E11d", "completa"), ("E1u", "completa"))):
        lineas.append(f"\nDescriptivo: {nombre}, DD frente al limpio, IC 95 %")
        res["descriptivo"][nombre] = []
        for k in claves()[1:]:
            dd, sem, boot, p = contraste_dd(R, W, a, b, k)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            res["descriptivo"][nombre].append({"color": k, "dd": dd, "ic95": [lo, hi], "semillas": sem, "p": p})
            lineas.append(f"  {k:20s} {dd:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  semillas "
                          + " ".join(f"{x:+.2f}" for x in sem))
    texto = "\n".join(lineas)
    print(texto)
    (salida / "analisis_d17.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                              encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--humo", action="store_true")
    ap.add_argument("--analizar", action="store_true")
    ap.add_argument("--trabajadores", type=int, help="procesos para degradar (por omisión 1: la RAM no alcanza)")
    ap.add_argument("--solo-limpio", action="store_true")
    a = ap.parse_args(argv)
    if a.analizar:
        analizar(a.humo)
    else:
        evaluar_todo(a.humo, a.trabajadores, a.solo_limpio)


if __name__ == "__main__":
    main()
