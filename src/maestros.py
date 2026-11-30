# -*- coding: utf-8 -*-
"""D-16: las etiquetas de un maestro para destilar y la pérdida de destilación.

Las etiquetas de un maestro son sus logits sobre las imágenes de entrenamiento de NYUv2, calculados con su entrada
limpia (la de su entrenamiento). Se promedian en bloques de 4×4 (1/4 de resolución: 120×160) y se guardan en fp16 en
`datos/nyuv2/maestros/<maestro>_entrenamiento.npy` (795×40×120×160, ~1.2 GB), en el orden del split. Al lado va un
.json con la procedencia, el SHA-256 del .npy y la calidad del maestro en esas imágenes. Los escribe
`tools/etiquetas_maestro.py`.

Al entrenar (`entrenar_rgbd`), los logits del lote se llevan al cuadro aumentado con la misma escala, recorte y volteo
que la imagen (`entrenar_rgbd.aumentar`, `extra`) y se comparan con los del alumno a la resolución del maestro:

    pérdida = (1 − α)·CE(alumno, etiqueta) + α·T²·KL(softmax(maestro/T) ‖ softmax(alumno/T))

(Hinton, Vinyals y Dean, 2015, arXiv 1503.02531), con la KL media sobre todos los píxeles, también los que no tienen
etiqueta.

Con datos sintéticos (las pruebas) no hay archivo: los logits salen de las etiquetas sintéticas, con ruido.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F

import nyuv2

DIR = nyuv2.DIR / "maestros"
REDUCCION = 4                       # los logits se guardan a 1/4 de la resolución de la imagen
NOMBRES = {"m2hmx": "M2H-MX-L (solo color), pesos de NYUDv2, variante adoptada en D-15",
           "gf": "GeminiFusion Swin-L-384, salida «ens», con la profundidad cruda (D-14)"}


def ruta(maestro):
    return DIR / f"{maestro}_entrenamiento.npy"


def info(maestro):
    """Metadatos de las etiquetas guardadas, con su SHA-256. FileNotFoundError si todavía no se generaron."""
    if nyuv2.sinteticos_activos():
        return {"maestro": maestro, "sha256": "sinteticos"}
    j = ruta(maestro).with_suffix(".json")
    if not j.exists():
        raise FileNotFoundError(f"faltan las etiquetas del maestro «{maestro}»: "
                                f"python tools/etiquetas_maestro.py {maestro}")
    return json.loads(j.read_text(encoding="utf-8"))


def logits(maestro):
    """(N, 40, H/4, W/4) en fp16, en el orden del split de entrenamiento: un memmap (no se carga en RAM)."""
    if nyuv2.sinteticos_activos():
        return sinteticos(maestro)
    x = np.load(ruta(maestro), mmap_mode="r")
    n, h, w = nyuv2.cache("entrenamiento")["etiqueta"].shape
    if x.shape != (n, 40, h // REDUCCION, w // REDUCCION):
        raise ValueError(f"{ruta(maestro)}: forma {x.shape}, se esperaba {(n, 40, h // REDUCCION, w // REDUCCION)}")
    return x


def sinteticos(maestro):
    """Logits de un maestro falso para las pruebas: la etiqueta sintética (4 en su clase), promediada en bloques, con
    ruido gaussiano fijo por maestro."""
    et = torch.from_numpy(np.asarray(nyuv2.cache("entrenamiento")["etiqueta"]).astype(np.int64))
    oh = F.one_hot((et - 1).clamp(min=0), 40).permute(0, 3, 1, 2).float()
    lg = 4.0 * F.avg_pool2d(oh, REDUCCION)
    g = torch.Generator().manual_seed(1000 + sorted(NOMBRES).index(maestro))
    return (lg + torch.randn(lg.shape, generator=g)).half().numpy()


def perdida(lg_alumno, lg_maestro, temperatura):
    """T²·KL(softmax(maestro/T) ‖ softmax(alumno/T)), media sobre los píxeles, a la resolución del maestro: los logits
    del alumno (B,40,h,w) se amplían (bilineal) a los del maestro (B,40,H',W'). En fp32."""
    s = F.interpolate(lg_alumno.float(), lg_maestro.shape[-2:], mode="bilinear", align_corners=False)
    lp_s = F.log_softmax(s / temperatura, 1)
    lp_t = F.log_softmax(lg_maestro.float() / temperatura, 1)
    return (lp_t.exp() * (lp_t - lp_s)).sum(1).mean() * temperatura ** 2


def sha256(ruta_archivo):
    h = hashlib.sha256()
    with open(ruta_archivo, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 24), b""):
            h.update(bloque)
    return h.hexdigest()
