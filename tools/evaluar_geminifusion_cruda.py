# -*- coding: utf-8 -*-
"""GeminiFusion (Swin-L-384, pesos oficiales de NYUv2) con las degradaciones aplicadas a la profundidad CRUDA, que es la de su
entrenamiento. `evaluar_geminifusion.py` (D-14) las aplica a la rellenada, como en los demás modelos.

    python tools/evaluar_geminifusion_cruda.py      # tres condiciones, unos 17 min en una RTX 4060 Laptop

Es solo inferencia y comprueba las cifras de la sección 5.1 del artículo sobre el checkpoint oficial. El ajuste fino con la
profundidad degradada no está en este repositorio. Escribe en `runs/externos/GeminiFusion-L384_sobre_cruda/`.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import entrenar_rgbd as E  # noqa: E402
import geminifusion as G  # noqa: E402
import nyuv2  # noqa: E402
import procedencia as P  # noqa: E402

CONDS = ("regiones", "aleatoria_50", "ruido_50cm")
SALIDA = RAIZ / "runs" / "externos" / "GeminiFusion-L384_sobre_cruda"


def main():
    datos = dict(nyuv2.cache("test"))
    datos["prof"] = datos["cruda"]                   # las condiciones parten de la cruda, con sus huecos
    pos = np.arange(len(datos["rgb"]))
    modelo = G.GeminiFusionRGBD(G.cargar_geminifusion().to(E.DEV), "ens")
    por_imagen, t0 = {}, time.time()
    res = E.evaluar(modelo, datos, pos, CONDS, por_imagen=por_imagen)
    SALIDA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA / "por_imagen.npz", indices=pos, **por_imagen)
    E._escribir(SALIDA / "resultado.json",
                {"exp": "GeminiFusion-L384_sobre_cruda", "salida": "ens", "precision": "fp32", "escalas": "una, sin volteo",
                 "profundidad": "cruda, y sobre ella la degradación de cada condición", "clases": nyuv2.clases40()[1:],
                 "evaluado_en": f"test oficial ({len(pos)})", "resultados": res, "protocolo": E.PROTOCOLO,
                 "minutos": (time.time() - t0) / 60, "entorno": P.entorno()})
    print("  ".join(f"{k} {r['miou']:.2f}" for k, r in res.items()))


if __name__ == "__main__":
    main()
