# -*- coding: utf-8 -*-
"""D-23 (DECISIONES.md): la escala amplia y el drop path juntos (E11daSep) frente a la escala sola (E11daSe), en la
validación por escenas, y la elección de la variante que va al test. Después del cierre. No toca el test.

    python tools/cribado_d23.py --solo E11daSep:0   # una corrida de validación (la cola lanza cada una en su proceso)
    python tools/cribado_d23.py --elegir            # tabla y regla (sin GPU); escribe runs/rgbd/eleccion_d23.json
    python tools/cribado_d23.py --ganadora          # imprime la ganadora (lee eleccion_d23.json)
    python tools/cribado_d23.py --cruda             # imprime su versión entrenada con la cruda

- Las tres corridas nuevas: E11daSep con las semillas 0 y 1, y E11daSe con la semilla 1. E11daSe con la semilla 0 y
  E11daS con las semillas 0 y 1 ya están (D-22). Todas con la lr elegida para E11daS.
- Regla (registrada antes de correr): Δ = media de (E11daSep − E11daSe) en las semillas 0 y 1, pareada por semilla.
  La ganadora es E11daSep si Δ ≥ 0.3; si no, E11daSe, que tiene un cambio menos.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

BASE, SOLA, JUNTAS = "E11daS", "E11daSe", "E11daSep"
CORRIDAS = ((JUNTAS, 0), (JUNTAS, 1), (SOLA, 1))
CRUDA = {SOLA: "E11daSer", JUNTAS: "E11daSepr"}         # la versión de cada una entrenada con la cruda (sobre E11daSr)
MINIMO = 0.3
SEMILLAS = (0, 1)
ARCHIVO = "eleccion_d23.json"


def elegir(juntas, sola):
    """`juntas`, `sola`: {semilla: mIoU}. Devuelve (ganadora, Δ, diferencias por semilla)."""
    falta = [s for s in SEMILLAS if s not in juntas or s not in sola]
    if falta:
        raise SystemExit(f"faltan corridas de validación con las semillas {falta}")
    difs = [juntas[s] - sola[s] for s in SEMILLAS]
    d = float(np.mean(difs))
    return (JUNTAS if d >= MINIMO else SOLA), d, difs


def _miou(runs, exp, lr, semilla):
    import entrenar_rgbd as E
    ruta = runs / E.nombre_corrida(exp, lr, semilla, validacion=True) / "resultado.json"
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))["resultados"]["completa"]["miou"]


def correr(solo):
    import entrenar_rgbd as E
    exp, _, s = solo.partition(":")
    if (exp, int(s or -1)) not in CORRIDAS:
        raise SystemExit(f"--solo {solo}: una de {[f'{e}:{x}' for e, x in CORRIDAS]}")
    (lr, _), _ = E.elegida(BASE)
    E.entrenar(exp, lr, int(s), validacion=True)


def analizar(runs=None, escribir=True):
    import entrenar_rgbd as E
    runs = runs or E.RUNS
    (lr, _), _ = E.elegida(BASE)
    m = {exp: {s: x for s in SEMILLAS if (x := _miou(runs, exp, lr, s)) is not None} for exp in (BASE, SOLA, JUNTAS)}
    ganadora, d, difs = elegir(m[JUNTAS], m[SOLA])
    L = [f"D-23, validación por escenas, profundidad completa, lr {lr:g}",
         f"{'':9s} " + " ".join(f"semilla {s:d}" for s in SEMILLAS) + "    media  − E11daS"]
    for exp in (BASE, SOLA, JUNTAS):
        media = float(np.mean([m[exp][s] for s in SEMILLAS])) if len(m[exp]) == len(SEMILLAS) else None
        base = float(np.mean([m[BASE][s] for s in SEMILLAS])) if len(m[BASE]) == len(SEMILLAS) else None
        L.append(f"{exp:9s} " + " ".join(f"{m[exp][s]:9.2f}" if s in m[exp] else f"{'falta':>9s}" for s in SEMILLAS)
                 + (f"  {media:7.2f}" if media is not None else "")
                 + (f"  {media - base:+7.2f}" if media is not None and base is not None and exp != BASE else ""))
    L.append(f"Δ = {JUNTAS} − {SOLA}: " + " / ".join(f"{x:+.2f}" for x in difs) + f"; media {d:+.2f} "
             + f"({'≥' if d >= MINIMO else '<'} {MINIMO}) → ganadora {ganadora}; con la cruda, {CRUDA[ganadora]}")
    res = {"lr": lr, "miou": {e: {str(s): x for s, x in v.items()} for e, v in m.items()}, "diferencias": difs,
           "delta": d, "minimo": MINIMO, "ganadora": ganadora, "cruda": CRUDA[ganadora]}
    if escribir:
        (runs / ARCHIVO).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return L, res


def leer_eleccion(runs=None):
    import entrenar_rgbd as E
    ruta = (runs or E.RUNS) / ARCHIVO
    if not ruta.exists():
        raise SystemExit(f"falta {ruta}: corre antes «python tools/cribado_d23.py --elegir»")
    return json.loads(ruta.read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--solo")
    g.add_argument("--elegir", action="store_true")
    g.add_argument("--ganadora", action="store_true")
    g.add_argument("--cruda", action="store_true")
    a = ap.parse_args(argv)
    if a.solo:
        correr(a.solo)
    elif a.elegir:
        print("\n".join(analizar()[0]))
    else:
        print(leer_eleccion()["ganadora" if a.ganadora else "cruda"])


if __name__ == "__main__":
    main()
