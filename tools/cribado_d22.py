# -*- coding: utf-8 -*-
"""D-22 (DECISIONES.md): cribado en la validación por escenas de siete cambios de receta sobre E11daS. Después del
cierre. No toca el test.

    python tools/cribado_d22.py              # los 7 brazos (semilla 0) y la base con las semillas 1 y 2; retoma
    python tools/cribado_d22.py --solo E11daSl       # una sola corrida (la cola lanza cada una en su proceso)
    python tools/cribado_d22.py --solo E11daS:1      # ídem, la base con la semilla 1
    python tools/cribado_d22.py --analizar   # tabla y regla (sin GPU)
    python tools/cribado_d22.py --dudosos    # repite con la semilla 1 los brazos que quedaron «dudosos»

- La base es la corrida de validación de E11daS con su lr elegida y la semilla 0 (la del barrido de D-19). Cada brazo
  usa esa lr y esa semilla: ve los mismos lotes y arranca de la misma red.
- La base con las semillas 1 y 2 mide el ruido entre semillas en la validación. No entran en la elección de la lr
  (`entrenar_rgbd.elegida` y `estadistica.lr_elegida` solo miran la semilla 0).
- Regla (registrada antes de correr): ganancia = brazo − base con la semilla 0; umbral = max(0.7, desviación de las
  tres corridas de la base). «Pasa» si ganancia ≥ umbral; «dudoso» si 0.3 ≤ ganancia < umbral (se repite con la
  semilla 1, frente a la base con la semilla 1); «no pasa» en los demás casos.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

BASE = "E11daS"
BRAZOS = ("E11daSe", "E11daSp", "E11daSw", "E11daSv", "E11daSm", "E11daSh", "E11daSl")       # LoRA, la más lenta, al final
UMBRAL_MINIMO, DUDOSO = 0.7, 0.3


def veredicto(ganancia, umbral):
    return "pasa" if ganancia >= umbral else "dudoso" if ganancia >= DUDOSO else "no pasa"


def _leer(runs, exp, lr, semilla):
    import entrenar_rgbd as E
    ruta = runs / E.nombre_corrida(exp, lr, semilla, validacion=True) / "resultado.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def correr(dudosos=False, solo=None):
    import entrenar_rgbd as E
    (lr, _), _ = E.elegida(BASE)
    if solo:                                    # «EXP» o «EXP:semilla»
        exp, _, s = solo.partition(":")
        if exp not in BRAZOS + (BASE,) or (exp == BASE and s not in ("1", "2")):
            raise SystemExit(f"--solo {solo}: un brazo de {BRAZOS}, o {BASE}:1 o {BASE}:2")
        E.entrenar(exp, lr, int(s or 0), validacion=True)
        return
    if dudosos:
        r = analizar(imprimir=False)
        pendientes = [b for b in BRAZOS if r["brazos"].get(b, {}).get("veredicto") == "dudoso"]
        print(f"dudosos, con la semilla 1: {pendientes or 'ninguno'}", flush=True)
        for b in pendientes:
            E.entrenar(b, lr, 1, validacion=True)
        return
    print(f"D-22: lr {lr:g} (la elegida para {BASE}); brazos con la semilla 0 y la base con las semillas 1 y 2",
          flush=True)
    for b in BRAZOS:
        E.entrenar(b, lr, 0, validacion=True)
    for s in (1, 2):
        E.entrenar(BASE, lr, s, validacion=True)


def tabla(base, brazos, frec=None):
    """`base`: {semilla: resultado.json}; `brazos`: {exp: {semilla: resultado.json}}. Devuelve (líneas, resultado)."""
    miou = lambda o: o["resultados"]["completa"]["miou"]                        # noqa: E731
    L, res = [], {"base": {s: miou(o) for s, o in base.items()}, "brazos": {}}
    b = [miou(base[s]) for s in sorted(base)]
    sd = float(np.std(b, ddof=1)) if len(b) > 1 else None
    umbral = max(UMBRAL_MINIMO, sd or 0.0)
    res.update({"desviacion_base": sd, "umbral": umbral})
    L.append(f"base {BASE}: " + "  ".join(f"semilla {s} {miou(base[s]):.2f}" for s in sorted(base))
             + (f"  · media {np.mean(b):.2f}, desviación {sd:.2f}" if sd is not None else "")
             + f"  · umbral {umbral:.2f}")
    raras = None
    if frec is not None:
        raras = np.asarray(frec) < np.median(frec)
    L.append(f"{'brazo':9s} {'mIoU':>6s} {'ganancia':>8s} {'veredicto':>9s} {'pérdida':>8s} {'min':>5s} {'GB':>5s}"
             + ("  raras / frecuentes" if raras is not None else "") + "  cambio")
    ic0 = np.array(base[0]["resultados"]["completa"]["iou_clase"])
    for exp, corridas in brazos.items():
        if 0 not in corridas:
            L.append(f"{exp:9s} falta")
            continue
        o = corridas[0]
        g = miou(o) - miou(base[0])
        fila = {"miou": miou(o), "ganancia": g, "veredicto": veredicto(g, umbral), "perdida_final": o["perdida_final"],
                "minutos": o["minutos_entrenamiento"], "memoria_gpu_gb": o.get("memoria_gpu_gb")}
        txt = (f"{exp:9s} {miou(o):6.2f} {g:+8.2f} {fila['veredicto']:>9s} {o['perdida_final']:8.3f} "
               f"{o['minutos_entrenamiento']:5.1f} {(o.get('memoria_gpu_gb') or 0):5.2f}")
        if raras is not None:
            d = np.array(o["resultados"]["completa"]["iou_clase"]) - ic0
            fila["raras"], fila["frecuentes"] = float(d[raras].mean()), float(d[~raras].mean())
            txt += f"  {fila['raras']:+6.2f} / {fila['frecuentes']:+6.2f}    "
        if "sin_media_movil" in o:
            fila["sin_media_movil"] = o["sin_media_movil"]["completa"]["miou"]
            txt += f"  [sin promediar {fila['sin_media_movil']:.2f}: {fila['sin_media_movil'] - miou(base[0]):+.2f} sobre la base]"
        if 1 in corridas and 1 in base:
            fila["ganancia_s1"] = miou(corridas[1]) - miou(base[1])
            fila["ganancia_media"] = (g + fila["ganancia_s1"]) / 2
            fila["veredicto_dos_semillas"] = "pasa" if fila["ganancia_media"] >= umbral else "no pasa"
            txt += (f"  [semilla 1: {fila['ganancia_s1']:+.2f}; media {fila['ganancia_media']:+.2f} → "
                    f"{fila['veredicto_dos_semillas']}]")
        res["brazos"][exp] = fila
        L.append(txt + f"  {o['config'].get('que', '') if 'config' in o else ''}")
    return L, res


def analizar(imprimir=True):
    import entrenar_rgbd as E
    import nyuv2
    (lr, _), _ = E.elegida(BASE)
    base = {s: o for s in range(3) if (o := _leer(E.RUNS, BASE, lr, s)) is not None}
    brazos = {b: {s: o for s in range(2) if (o := _leer(E.RUNS, b, lr, s)) is not None} for b in BRAZOS}
    datos, (pos_tr, _) = nyuv2.cache("entrenamiento"), nyuv2.validacion_por_escenas()
    n = np.zeros(41, np.int64)
    for i in pos_tr:
        n += np.bincount(np.asarray(datos["etiqueta"][int(i)]).ravel(), minlength=41)[:41]
    L, res = tabla(base, brazos, n[1:] / n[1:].sum())
    if imprimir:
        print("\n".join(L))
        (E.RUNS / "cribado_d22.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                                 encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analizar", action="store_true")
    ap.add_argument("--dudosos", action="store_true")
    ap.add_argument("--solo")
    a = ap.parse_args(argv)
    if a.analizar:
        analizar()
    else:
        correr(a.dudosos, a.solo)


if __name__ == "__main__":
    main()
