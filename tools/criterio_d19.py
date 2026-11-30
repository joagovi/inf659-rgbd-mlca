# -*- coding: utf-8 -*-
"""D-19 (DECISIONES.md): criterio sobre los por_imagen.npz de E11da (línea base), E11daS (DINOv3 ViT-S/16) y E11daB2
(EfficientViT-B2, el control). Sin GPU.

    python tools/criterio_d19.py

Registrado en DECISIONES.md antes de entrenar. Media de 3 semillas y remuestreo pareado de imágenes (B = 4000, los
mismos índices para todas las cifras, como `tools/criterio_d06.py`).

- Principal 1, ¿mejora? Con la completa y el color limpio, Holm sobre 3: E11daS − E11da, E11daB2 − E11da y
  E11daS − E11daB2. Veredictos de D-06: «aporta» si la diferencia es > 0, su IC (al α de Holm) excluye el 0, el signo
  se repite en las 3 semillas y la p de Holm es < 0.05; «perjudica», lo simétrico; «no aporta» si |diferencia| < 0.3 y
  el IC incluye el 0; si no, «no concluyente».
- Principal 2, ¿sigue aportando la profundidad? A = completa − sin de cada modelo.
  - A de E11daS y A de E11daB2, Holm sobre 2, con los veredictos de D-06.
  - A de cada variante menos A de E11da, Holm sobre 2, con los veredictos de D-17: «aporta más», «aporta menos», «no
    cambia» o «no concluyente».
- Guarda: variante − E11da en completa, cruda, 50 % aleatoria, regiones y sin, con Holm sobre 5 (lo mismo que imprime
  `tools/criterio_d06.py`); y Δ21 con el color degradado, que se lee de runs/rgbd/d19/analisis_d19.json
  (`tools/evaluar_color_d19.py --analizar`).
- Candidata a reemplazar a E11da: «aporta» con la completa y no «perjudica» ni con la cruda ni en Δ21. Si quedan las
  dos, E11daS solo si «aporta» sobre E11daB2; si no, E11daB2. La decisión para el robot pide además la latencia en la
  Jetson, que D-19 no mide.
- Descriptivo, IC al 95 %: E11daS − E11daB2 con la cruda y sin profundidad; cada condición de la profundidad; la IoU
  por clase; y el costo medido con `src/coste.py`, si está.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tools"))
import estadistica as E  # noqa: E402
import evaluar_color_d17 as D17  # noqa: E402  (holm y los veredictos «aporta más» / «aporta menos»)
import evaluar_color_d18 as D18  # noqa: E402  (el veredicto de D-06)

BASE = "E11da"
VARIANTES = ("E11daS", "E11daB2")
GUARDA = ("completa", "cruda", "aleatoria_50", "regiones", "sin")
B = 4000


def _leer(carpeta, cond):
    z = np.load(carpeta / "por_imagen.npz")
    return z[f"{cond}_inter"].astype(np.int64), z[f"{cond}_union"].astype(np.int64)


def remuestreo(terminos, B=B):
    """Σ signo · (mIoU medio de las semillas) para `terminos` = [(signo, corridas de `estadistica.cargar`, condición)]:
    valor observado, valor por semilla (las comunes), B remuestreos de imágenes y p bilateral. Los índices de cada
    remuestreo son los mismos para todos los términos y los de `criterio_d06.boot`: con dos términos y una condición
    da exactamente sus cifras."""
    datos = [(g, info["semillas"], [_leer(c, cond) for c in info["carpetas"]]) for g, info, cond in terminos]
    n = datos[0][2][0][0].shape[0]
    rng = np.random.default_rng(0)
    d = np.array([sum(g * np.mean([E.miou_de(x[i], y[i]) for x, y in xs]) for g, _, xs in datos)
                  for i in (rng.integers(0, n, n) for _ in range(B))])
    obs = float(sum(g * np.mean([E.miou_de(x, y) for x, y in xs]) for g, _, xs in datos))
    comunes = sorted(set.intersection(*[set(ss) for _, ss, _ in datos]))
    sem = [float(sum(g * E.miou_de(*xs[ss.index(s)]) for g, ss, xs in datos)) for s in comunes]
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return obs, sem, d, p


def familia(filas, veredicto):
    """Holm sobre `filas` = [(nombre, (obs, semillas, remuestreos, p))]; el IC de cada una, al α de su posición."""
    ajust, alfas = D17.holm([f[1][3] for f in filas])
    out = []
    for (nombre, (obs, sem, d, p)), ph, al in zip(filas, ajust, alfas):
        lo, hi = (float(x) for x in np.percentile(d, [100 * al / 2, 100 * (1 - al / 2)]))
        out.append({"contraste": nombre, "dif": obs, "ic_holm": [lo, hi], "semillas": sem, "p": float(p),
                    "p_holm": float(ph), "veredicto": veredicto(obs, lo, hi, sem, ph)})
    return out


def _linea(f, ancho=22):
    lo, hi = f["ic_holm"]
    return (f"  {f['contraste']:{ancho}s} {f['dif']:+6.2f}  IC (Holm) [{lo:+6.2f}, {hi:+6.2f}]  semillas "
            + " ".join(f"{x:+.2f}" for x in f["semillas"]) + f"  p Holm {f['p_holm']:.4f}  → {f['veredicto']}")


def candidata(principal1, guarda, delta21):
    """La regla registrada. `delta21`: {variante: veredicto} o None si falta la evaluación con el color degradado."""
    v1 = {f["contraste"]: f["veredicto"] for f in principal1}
    cumple = {}
    for v in VARIANTES:
        cruda = next(f["veredicto"] for f in guarda[v] if f["contraste"] == "cruda")
        if v1[f"{v} − {BASE}"] != "aporta" or cruda == "perjudica":
            cumple[v] = False
        elif delta21 is None:
            cumple[v] = None                                   # falta Δ21
        else:
            cumple[v] = delta21[v] != "perjudica"
    if any(c is None for c in cumple.values()):
        return cumple, "pendiente: falta Δ21 (tools/evaluar_color_d19.py --analizar)"
    quedan = [v for v in VARIANTES if cumple[v]]
    if not quedan:
        return cumple, f"ninguna: {BASE} sigue"
    if len(quedan) == 1:
        return cumple, quedan[0]
    return cumple, VARIANTES[0] if v1[f"{VARIANTES[0]} − {VARIANTES[1]}"] == "aporta" else VARIANTES[1]


def criterio(runs):
    """(líneas de texto, resultado) con las corridas de `runs`."""
    info = {e: E.cargar(runs, e) for e in (BASE,) + VARIANTES}
    faltan = [e for e, c in info.items() if c is None or len(c["carpetas"]) != 3
              or not all((x / "por_imagen.npz").exists() for x in c["carpetas"])]
    if faltan:
        raise SystemExit(f"faltan las 3 corridas en el test de {', '.join(faltan)} en {runs}")
    L, res = [], {"lr": {e: c["lr"] for e, c in info.items()}, "validacion": {
        e: {f"{lr:g}": v for (lr, _), v in sorted(c["validacion"].items(), key=str)} for e, c in info.items()}}
    conds = [c for c in E.CONDICIONES + E.CONDICIONES_EXTRA if all(c in r for i in info.values() for r in i["res"])]
    L.append("mIoU, media de 3 semillas (lr elegida: " + ", ".join(f"{e} {c['lr']:g}" for e, c in info.items()) + ")")
    L.append(f"{'condición':14s} " + " ".join(f"{e:>9s}" for e in info))
    res["tabla"] = {}
    for c in conds:
        res["tabla"][c] = {e: float(np.mean([r[c]["miou"] for r in i["res"]])) for e, i in info.items()}
        L.append(f"{c:14s} " + " ".join(f"{res['tabla'][c][e]:9.2f}" for e in info))

    pares = [(v, BASE) for v in VARIANTES] + [VARIANTES]
    L.append("\nPrincipal 1, ¿mejora? Completa, color limpio; Holm sobre 3")
    res["principal1"] = familia([(f"{a} − {b}", remuestreo([(+1, info[a], "completa"), (-1, info[b], "completa")]))
                                 for a, b in pares], D18.veredicto)
    L += [_linea(f) for f in res["principal1"]]

    def aporte(e):
        return [(+1, info[e], "completa"), (-1, info[e], "sin")]

    L.append("\nPrincipal 2, ¿sigue aportando la profundidad? A = completa − sin de cada modelo; Holm sobre 2")
    a_base = remuestreo(aporte(BASE))
    res["aporte_base"] = {"modelo": BASE, "dif": a_base[0], "semillas": a_base[1],
                          "ic95": [float(x) for x in np.percentile(a_base[2], [2.5, 97.5])]}
    L.append(f"  A de {BASE:15s} {a_base[0]:+6.2f}  IC 95 % [{res['aporte_base']['ic95'][0]:+6.2f}, "
             f"{res['aporte_base']['ic95'][1]:+6.2f}]  semillas " + " ".join(f"{x:+.2f}" for x in a_base[1]))
    res["principal2_aporte"] = familia([(f"A de {v}", remuestreo(aporte(v))) for v in VARIANTES], D18.veredicto)
    L += [_linea(f) for f in res["principal2_aporte"]]
    L.append(f"  A de la variante menos A de {BASE}; Holm sobre 2, veredictos de D-17")
    res["principal2_diferencia"] = familia(
        [(f"A de {v} − A de {BASE}", remuestreo(aporte(v) + [(-g, i, c) for g, i, c in aporte(BASE)]))
         for v in VARIANTES], D17.veredicto)
    L += [_linea(f, 26) for f in res["principal2_diferencia"]]

    res["guarda"] = {}
    for v in VARIANTES:
        L.append(f"\nGuarda con la profundidad: {v} − {BASE}; Holm sobre {len(GUARDA)}")
        res["guarda"][v] = familia([(c, remuestreo([(+1, info[v], c), (-1, info[BASE], c)])) for c in GUARDA],
                                   D18.veredicto)
        L += [_linea(f, 12) for f in res["guarda"][v]]

    ruta21 = runs / "d19" / "analisis_d19.json"
    delta21 = None
    if ruta21.exists():
        g21 = json.loads(ruta21.read_text(encoding="utf-8"))["guarda"]
        delta21 = {f["variante"]: f["veredicto"] for f in g21}
        res["delta21"] = g21
        L.append(f"\nGuarda con el color degradado (de {ruta21.name}): " + "; ".join(
            f"{f['variante']} Δ21 {f['delta21']:+.2f} → {f['veredicto']}" for f in g21))
    else:
        L.append(f"\nGuarda con el color degradado: falta {ruta21}")
    cumple, cual = candidata(res["principal1"], res["guarda"], delta21)
    res["candidata"] = {"cumple": cumple, "resultado": cual}
    L.append("\nCandidata a reemplazar a E11da (regla registrada): " + "; ".join(
        f"{v} {'cumple' if c else 'falta Δ21' if c is None else 'no cumple'}" for v, c in cumple.items())
        + f" → {cual}")
    L.append("  D-19 no cambia por sí solo el modelo del robot: falta la latencia de la candidata en la Jetson.")

    L.append("\nDescriptivo, IC 95 %")
    res["descriptivo"] = []
    for a, b in pares:
        for c in ("cruda", "sin"):
            obs, sem, d, p = remuestreo([(+1, info[a], c), (-1, info[b], c)])
            lo, hi = (float(x) for x in np.percentile(d, [2.5, 97.5]))
            res["descriptivo"].append({"contraste": f"{a} − {b}", "cond": c, "dif": obs, "ic95": [lo, hi],
                                       "semillas": sem})
            L.append(f"  {a} − {b:8s} {c:6s} {obs:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  semillas "
                     + " ".join(f"{x:+.2f}" for x in sem))

    clases = info[BASE]["clases"]
    iou = {e: np.mean([r["completa"]["iou_clase"] for r in i["res"]], 0) for e, i in info.items()}
    res["iou_clase"] = {e: [float(x) for x in v] for e, v in iou.items()}
    L.append("\nIoU por clase con la completa: las 6 que más suben y las 4 que más bajan frente a " + BASE)
    for v in VARIANTES:
        dif = iou[v] - iou[BASE]
        orden = np.argsort(dif)
        L.append(f"  {v}: " + ", ".join(f"{clases[k]} {dif[k]:+.1f}" for k in orden[::-1][:6]) + " · "
                 + ", ".join(f"{clases[k]} {dif[k]:+.1f}" for k in orden[:4]))

    costes = sorted((runs.parent / "coste").glob("coste_cuda_*d19*.json"))
    if costes:
        c = json.loads(costes[-1].read_text(encoding="utf-8"))["experimentos"]
        if all(e in c for e in info):
            L.append(f"\nPrecisión frente al costo ({costes[-1].name})")
            L.append(f"{'':9s} {'completa':>9s} {'cruda':>7s} {'GFLOPs':>8s} {'ms':>6s} {'puntos por ms de más':>21s}")
            res["costo"] = {}
            for e in info:
                ms, gf = c[e]["latencia_ms"], c[e]["flops"] / 1e9
                extra = ms - c[BASE]["latencia_ms"]
                gana = res["tabla"]["completa"][e] - res["tabla"]["completa"][BASE]
                razon = "—" if e == BASE or extra <= 0 else f"{gana / extra:+.2f}"
                res["costo"][e] = {"gflops": gf, "latencia_ms": ms}
                L.append(f"{e:9s} {res['tabla']['completa'][e]:9.2f} {res['tabla']['cruda'][e]:7.2f} {gf:8.2f} "
                         f"{ms:6.1f} {razon:>21s}")
    return L, res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RAIZ / "runs" / "rgbd"))
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    L, res = criterio(runs)
    print("\n".join(L))
    (runs / "criterio_d19.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
