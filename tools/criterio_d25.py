# -*- coding: utf-8 -*-
"""D-25 (DECISIONES.md): E1aB (solo color con DINOv3 ViT-B/16) frente a los modelos publicados, con el mismo protocolo.
Después del cierre; sin GPU.

    python tools/criterio_d25.py

- Principal, un solo contraste (sin Holm): E1aB − GeminiFusion con la cruda, su condición de entrenamiento. Remuestreo
  pareado de imágenes de D-24 (`criterio_d19.remuestreo`, B = 2000), con la media de las 3 semillas de E1aB.
  «Supera» si el IC al 95 % queda entero sobre 0; «queda por debajo» si queda entero bajo 0; si no, «no concluyente».
- Descriptivo, IC al 95 %: E1aB − M2H-MX-L (solo color: su completa) y E1aB − DFormerv2-L con la cruda.
- E1aB no usa la profundidad: su cifra es la misma en todas las condiciones.
- La cautela de D-24: es la misma evaluación (las 654 imágenes, una escala, sin volteo), no el mismo entrenamiento.
- Salida: runs/rgbd/criterio_d25.json.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tools"))
import criterio_d19 as C19  # noqa: E402  (remuestreo de D-19, sin cambios)
import criterio_d24 as C24  # noqa: E402  (externo, condicion_de y EXTERNOS de D-24)
import estadistica as E  # noqa: E402

COLOR = "E1aB"
PRINCIPAL = ("GeminiFusion", "cruda")
DESCRIPTIVO = (("M2H-MX-L", "completa"), ("DFormerv2-L", "cruda"))


def veredicto(lo, hi):
    if lo > 0:
        return "supera"
    if hi < 0:
        return "queda por debajo"
    return "no concluyente"


def criterio(runs):
    """(líneas, resultado) con las corridas de `runs`."""
    info = E.cargar(runs, COLOR)
    if info is None or len(info["carpetas"]) != 3:
        raise SystemExit(f"faltan las 3 corridas en el test de {COLOR} en {runs}")
    L, res = [], {"principal": None, "descriptivo": []}
    for i, (nombre, cond) in enumerate((PRINCIPAL,) + DESCRIPTIVO):
        x = C24.externo(runs, nombre)
        if x is None:
            raise SystemExit(f"falta {nombre} en {runs.parent / 'externos'}")
        cx = C24.condicion_de(x, cond)
        obs, sem, d, p = C19.remuestreo([(+1, info, "completa"), (-1, x, cx)])
        lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
        fila = {"modelo": nombre, "cond": cx, "dif": obs, "ic95": [lo, hi], "p": p}
        if i == 0:
            fila["veredicto"] = veredicto(lo, hi)
            res["principal"] = fila
            L.append(f"Principal: {COLOR} − {nombre} ({cx})  {obs:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  p {p:.4f}  → "
                     f"{fila['veredicto']}")
            L.append("Descriptivo, IC 95 %")
        else:
            res["descriptivo"].append(fila)
            L.append(f"  {COLOR} − {nombre:12s} ({cx:8s})  {obs:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
    L.append("Misma evaluación (654 imágenes, una escala, sin volteo); no el mismo entrenamiento (D-24).")
    return L, res


def main():
    import entrenar_rgbd as ER
    L, res = criterio(ER.RUNS)
    print("\n".join(L))
    (ER.RUNS / "criterio_d25.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
