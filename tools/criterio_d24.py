# -*- coding: utf-8 -*-
"""D-24 (DECISIONES.md): criterio sobre los por_imagen.npz de E11daB (DINOv3 ViT-B/16) frente a E11daS, y de E11daBer
frente a E11daSer. Después del cierre. Sin GPU.

    python tools/criterio_d24.py            # E11daB (pasos 3 y 5 de la cola)
    python tools/criterio_d24.py --cruda    # E11daBer (paso 8)

Registrado en DECISIONES.md antes de entrenar. Media de 3 semillas y remuestreo pareado de imágenes (B = 4000), con los
mismos índices que `tools/criterio_d06.py`: las funciones son las de `tools/criterio_d19.py`.
- La regla, para cada variante: variante − referencia en completa, cruda, 50 % aleatoria, regiones y sin, con Holm sobre
  5. La respuesta es la de la completa en E11daB y la de la cruda en E11daBer.
- Principal 2, solo E11daB, ¿sigue aportando la profundidad? A = completa − sin. A de E11daB (veredictos de D-06) y
  A de E11daB − A de E11daS (los de D-17), con Holm sobre 2.
- Δ21 con el color degradado: se lee de runs/rgbd/d24/analisis_d24_<variante>.json (`tools/evaluar_color_d24.py`).
- Descriptivo, IC al 95 %: la IoU por clase (las que más suben y bajan; las 20 menos y las 20 más frecuentes); la
  distancia a los modelos publicados medidos con el mismo protocolo (runs/externos: M2H-MX-L, GeminiFusion y
  DFormerv2-L); y el costo medido, si está (runs/coste/coste_*d24*.json y runs/coste/cronometro_d24.json).
- E11daB y E11daBer no reemplazan a ningún modelo del robot: son el techo de la receta.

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
import criterio_d19 as C19  # noqa: E402  (remuestreo, familia y _linea: los de D-19, sin cambios)
import estadistica as E  # noqa: E402
import evaluar_color_d17 as D17  # noqa: E402  (veredictos «aporta más» / «aporta menos»)
import evaluar_color_d18 as D18  # noqa: E402  (veredicto de D-06)

VARIANTES = {"E11daB": ("E11daS", "completa"), "E11daBer": ("E11daSer", "cruda")}    # variante: (referencia, regla)
GUARDA = ("completa", "cruda", "aleatoria_50", "regiones", "sin")
# los modelos publicados que se evaluaron con el mismo protocolo (D-10, D-14, D-15): carpeta en runs/externos
EXTERNOS = {"M2H-MX-L": "M2H-MX-L", "GeminiFusion": "GeminiFusion-L384", "DFormerv2-L": "DFormerv2-L_validos"}


def frecuencias():
    """Proporción de píxeles de cada clase (40) en las imágenes de entrenamiento."""
    import nyuv2
    datos = nyuv2.cache("entrenamiento")
    cuenta = np.zeros(41, np.int64)
    for i in range(len(datos["etiqueta"])):
        cuenta += np.bincount(np.asarray(datos["etiqueta"][i]).ravel(), minlength=41)[:41]
    return cuenta[1:] / max(cuenta[1:].sum(), 1)


def externo(runs, nombre):
    """El modelo publicado como unas «corridas» de una sola semilla (para `criterio_d19.remuestreo`), o None."""
    carpeta = runs.parent / "externos" / EXTERNOS[nombre]
    if not (carpeta / "por_imagen.npz").exists():
        return None
    return {"semillas": [0], "carpetas": [carpeta]}


def condicion_de(info, cond):
    """La condición que se lee de un modelo publicado: los de solo color guardan solo la completa (es la misma)."""
    z = np.load(info["carpetas"][0] / "por_imagen.npz")
    return cond if f"{cond}_inter" in z.files else "completa"


def criterio(runs, variante):
    """(líneas de texto, resultado) para `variante` («E11daB» o «E11daBer») con las corridas de `runs`."""
    ref, regla = VARIANTES[variante]
    info = {e: E.cargar(runs, e) for e in (ref, variante)}
    faltan = [e for e, c in info.items() if c is None or len(c["carpetas"]) != 3
              or not all((x / "por_imagen.npz").exists() for x in c["carpetas"])]
    if faltan:
        raise SystemExit(f"faltan las 3 corridas en el test de {', '.join(faltan)} en {runs}")
    L, res = [], {"variante": variante, "referencia": ref, "regla": regla,
                  "lr": {e: c["lr"] for e, c in info.items()},
                  "validacion": {e: {f"{lr:g}": v for (lr, _), v in sorted(c["validacion"].items(), key=str)}
                                 for e, c in info.items()}}
    if res["validacion"][variante]:
        L.append(f"Validación de {variante} (semilla 0): " + ", ".join(
            f"lr {k}: {v:.2f}" for k, v in res["validacion"][variante].items()) + f" → lr {info[variante]['lr']:g}")
    else:
        L.append(f"{variante}: sin barrido, lr {info[variante]['lr']:g} (la elegida para "
                 f"{E.EXPERIMENTOS[variante].lr_de})")
    conds = [c for c in E.CONDICIONES + E.CONDICIONES_EXTRA if all(c in r for i in info.values() for r in i["res"])]
    L.append(f"\nmIoU, media de 3 semillas\n{'condición':14s} {ref:>9s} {variante:>9s}")
    res["tabla"] = {}
    for c in conds:
        res["tabla"][c] = {e: float(np.mean([r[c]["miou"] for r in i["res"]])) for e, i in info.items()}
        L.append(f"{c:14s} " + " ".join(f"{res['tabla'][c][e]:9.2f}" for e in info))

    L.append(f"\nLa regla: {variante} − {ref}; Holm sobre {len(GUARDA)} (la respuesta es la de la {regla})")
    res["guarda"] = C19.familia([(c, C19.remuestreo([(+1, info[variante], c), (-1, info[ref], c)])) for c in GUARDA],
                                D18.veredicto)
    L += [C19._linea(f, 12) for f in res["guarda"]]
    res["respuesta"] = next(f["veredicto"] for f in res["guarda"] if f["contraste"] == regla)
    L.append(f"  → con la {regla}: {res['respuesta']}")

    if variante == "E11daB":

        def aporte(e):
            return [(+1, info[e], "completa"), (-1, info[e], "sin")]
        a_ref = C19.remuestreo(aporte(ref))
        res["aporte_referencia"] = {"modelo": ref, "dif": a_ref[0], "semillas": a_ref[1],
                                    "ic95": [float(x) for x in np.percentile(a_ref[2], [2.5, 97.5])]}
        L.append(f"\nPrincipal 2, ¿sigue aportando la profundidad? A = completa − sin; Holm sobre 2")
        L.append(f"  A de {ref:22s} {a_ref[0]:+6.2f}  IC 95 % [{res['aporte_referencia']['ic95'][0]:+6.2f}, "
                 f"{res['aporte_referencia']['ic95'][1]:+6.2f}]  semillas " + " ".join(f"{x:+.2f}" for x in a_ref[1]))
        filas = [(f"A de {variante}", C19.remuestreo(aporte(variante))),
                 (f"A de {variante} − A de {ref}",
                  C19.remuestreo(aporte(variante) + [(-g, i, c) for g, i, c in aporte(ref)]))]
        fam = C19.familia(filas, D18.veredicto)
        # el segundo contraste lleva los veredictos de D-17 (con el α de Holm de la familia de dos)
        f2 = fam[1]
        f2["veredicto"] = D17.veredicto(f2["dif"], *f2["ic_holm"], f2["semillas"], f2["p_holm"])
        res["principal2"] = fam
        L += [C19._linea(f, 26) for f in fam]

    ruta21 = runs / "d24" / f"analisis_d24_{variante}.json"
    if ruta21.exists():
        d21 = json.loads(ruta21.read_text(encoding="utf-8"))["delta21"]
        res["delta21"] = d21
        L.append(f"\nΔ21 con el color degradado ({d21['cond']}, de {ruta21.name}): {d21['delta21']:+.2f} "
                 f"[{d21['ic'][0]:+.2f}, {d21['ic'][1]:+.2f}] → {d21['veredicto']}")
    else:
        L.append(f"\nΔ21 con el color degradado: falta {ruta21} (tools/evaluar_color_d24.py {variante} --analizar)")

    L.append("\nDescriptivo, IC 95 %")
    clases = info[ref]["clases"]
    iou = {e: np.mean([r["completa"]["iou_clase"] for r in i["res"]], 0) for e, i in info.items()}
    dif = iou[variante] - iou[ref]
    orden = np.argsort(dif)
    res["iou_clase"] = {e: [float(x) for x in v] for e, v in iou.items()}
    L.append(f"  IoU por clase con la completa, {variante} − {ref}: suben " + ", ".join(
        f"{clases[k]} {dif[k]:+.1f}" for k in orden[::-1][:6]) + "; bajan " + ", ".join(
        f"{clases[k]} {dif[k]:+.1f}" for k in orden[:4]) + f"; {int((dif > 0).sum())} de 40 suben")
    frec = frecuencias()
    raras = frec < np.median(frec)
    res["raras_frecuentes"] = {"raras": float(dif[raras].mean()), "frecuentes": float(dif[~raras].mean())}
    L.append(f"  20 clases menos frecuentes {dif[raras].mean():+.2f}; 20 más frecuentes {dif[~raras].mean():+.2f}")
    res["externos"] = []
    for nombre in EXTERNOS:
        x = externo(runs, nombre)
        if x is None:
            continue
        for cond in ("completa", regla) if regla != "completa" else ("completa",):
            obs, _, d, _ = C19.remuestreo([(+1, info[variante], cond), (-1, x, condicion_de(x, cond))])
            lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
            res["externos"].append({"modelo": nombre, "cond": cond, "dif": obs, "ic95": [lo, hi]})
            L.append(f"  {variante} − {nombre:12s} {cond:8s} {obs:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")

    coste = sorted((runs.parent / "coste").glob("coste_*d24*.json"))
    if coste:
        c = json.loads(coste[-1].read_text(encoding="utf-8"))["experimentos"]
        if all(e in c for e in info):
            res["costo"] = {e: {"gflops": c[e]["flops"] / 1e9, "latencia_ms": c[e]["latencia_ms"]} for e in info}
            L.append(f"\nCosto al inferir ({coste[-1].name}): " + "; ".join(
                f"{e} {v['gflops']:.1f} GFLOPs, {v['latencia_ms']:.1f} ms" for e, v in res["costo"].items()))
    crono = runs.parent / "coste" / "cronometro_d24.json"
    if crono.exists():
        t = json.loads(crono.read_text(encoding="utf-8"))["experimentos"]
        res["entrenamiento"] = {e: t[e] for e in info if e in t}
        L.append("Al entrenar (" + crono.name + "): " + "; ".join(
            f"{e} {v['segundos_por_paso']:.2f} s por paso, {v['memoria_gb']:.2f} GB" for e, v in
            res["entrenamiento"].items()))
    L.append(f"\n{variante} no reemplaza a ningún modelo del robot: es el techo de la receta (D-24).")
    return L, res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cruda", action="store_true", help="E11daBer frente a E11daSer (si no, E11daB frente a E11daS)")
    ap.add_argument("--runs", default=str(RAIZ / "runs" / "rgbd"))
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    variante = "E11daBer" if a.cruda else "E11daB"
    L, res = criterio(runs, variante)
    print("\n".join(L))
    (runs / f"criterio_d24{'r' if a.cruda else ''}.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
