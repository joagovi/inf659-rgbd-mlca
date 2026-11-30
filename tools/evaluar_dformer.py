# -*- coding: utf-8 -*-
"""D-10: DFormer-T con sus pesos oficiales de NYUv2 en las 13 condiciones de nuestro protocolo, solo inferencia.

    python tools/evaluar_dformer.py --validar third_party/dformer_datos/NYUDepthv2.zip   # el port (H1-H4)
    python tools/evaluar_dformer.py                                    # 13 condiciones, «validos» y «literal»
    python tools/evaluar_dformer.py --comparar                         # frente a E11d, E11r y E1u
    python tools/evaluar_dformer.py --n 8 ...                          # prueba rápida (en runs/externos/humo/)

D-11: lo mismo con DFormerv2-L (`src/dformerv2.py`) agregando `--modelo v2L`; las salidas llevan el prefijo
`DFormerv2-L_` en lugar de `DFormer-T_`. Pesos: `third_party/dformerv2_pesos/DFormerv2_Large_NYU.pth`
(huggingface.co/bbynku/DFormerv2, carpeta DFormerv2/NYU; SHA-256 en `dformerv2.SHA256`).

`--validar` evalúa la profundidad completa de dos formas: con sus archivos de test (color JPEG leído en BGR, sus
PNG de profundidad y etiquetas), como su `utils/eval.py`, en una escala, una escala con volteo y 5 escalas con
volteo (su protocolo publicado); y con nuestros datos (`nyuv2.cache`), en 5 escalas con volteo y en una escala
con tres semillas de la NMF. Las condiciones usan `entrenar_rgbd.evaluar` sin cambios: mismas imágenes, mismos
huecos y ruido por imagen, una escala, sin volteo.

Escribe en `runs/externos/` (fuera de runs/rgbd, así no entra en las tablas del protocolo): `DFormer-T_<codificación>/`
con resultado.json y por_imagen.npz en el formato de nuestras corridas, `DFormer-T_validacion.json` y
`DFormer-T_comparacion.json`.

Archivos (no se versionan), de las carpetas de Google Drive que enlaza el README de DFormer:
- `third_party/dformer_pesos/NYUv2_DFormer_Tiny.pth`: carpeta de los DFormer entrenados en NYUv2
  (drive.google.com/drive/folders/1P5HwnAvifEI6xiTAx6id24FUCt_i7GH8); `dformer.SHA256` tiene su SHA-256.
- `third_party/dformer_datos/NYUDepthv2.zip` (solo para `--validar`; se lee sin descomprimir): carpeta de datos
  (drive.google.com/drive/folders/1RIa9t7Wi4krq0YcgjR3EWBxWWJedrYUl), SHA-256 42bc22c2…23502a.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import dformer as D  # noqa: E402
import dformerv2 as D2  # noqa: E402
import entrenar_rgbd as E  # noqa: E402
import estadistica as ST  # noqa: E402
import nyuv2  # noqa: E402
import procedencia as P  # noqa: E402
import rgbd  # noqa: E402

SALIDA = RAIZ / "runs" / "externos"
CONDS = rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
ESCALAS = (0.5, 0.75, 1.0, 1.25, 1.5)               # `utils/eval.py` con --mst, su opción por defecto
CODIFICACIONES = ("validos", "literal")
REFERENCIAS = ("E11d", "E11r", "E1u")
MODELOS = {"T": ("DFormer-T", "DFormer-T (Yin et al., ICLR 2024), pesos oficiales de NYUv2 (época 368)"),
           "v2L": ("DFormerv2-L", "DFormerv2-L (Yin et al., CVPR 2025), pesos oficiales de NYUv2 (Hugging Face)")}
MODELO = "T"                                         # --modelo lo cambia (D-10: T; D-11: v2L)


def nombre():
    return MODELOS[MODELO][0]


def cargar():
    return (D.cargar_dformer("T") if MODELO == "T" else D2.cargar_dformerv2("L")).to(E.DEV)


def carpeta(nombre, n):
    return SALIDA / ("humo" if n else "") / nombre


def acumular(conf, pred, et):
    for p, e in zip(pred, et):
        m = e != E.IGNORAR
        conf += torch.bincount(40 * e[m] + p[m], minlength=1600).view(40, 40)


def metricas(conf):
    conf = conf.double()
    iou = conf.diag() / (conf.sum(0) + conf.sum(1) - conf.diag()).clamp(min=1)
    return {"miou": float(100 * iou.mean()), "acc_pixel": float(100 * conf.diag().sum() / conf.sum())}


def probs_msf(red, rgb, prof, g, escalas=ESCALAS):
    """`evaluate_msf` de su `utils/val_mm.py`: suma de softmax en cada escala (lados redondeados hacia arriba a
    múltiplos de 32) y en su volteo horizontal."""
    H, W = rgb.shape[-2:]
    suma = torch.zeros(rgb.shape[0], 40, H, W, device=rgb.device)
    for s in escalas:
        h, w = math.ceil(int(s * H) / 32) * 32, math.ceil(int(s * W) / 32) * 32
        ims = [F.interpolate(t, (h, w), mode="bilinear", align_corners=True) for t in (rgb, prof)]
        for voltear in (False, True):
            a, b = [t.flip(3) for t in ims] if voltear else ims
            lg = red(a, b, g)
            lg = lg.flip(3) if voltear else lg
            suma += F.interpolate(lg, (H, W), mode="bilinear", align_corners=True).softmax(1)
    return suma


def sus_archivos(ruta_zip, n=None):
    """El test de DFormer como lo lee su cargador (`utils/dataloader/RGBXDataset.py`): color del JPEG sin pasar a
    RGB (queda BGR), su PNG de profundidad en gris y la etiqueta − 1 en uint8 (el 0 pasa a 255, ignorado)."""
    import cv2
    z = zipfile.ZipFile(ruta_zip)
    js = [int(Path(x).stem) for x in z.read("NYUDepthv2/test.txt").decode().split()[::2]][:n]

    def leer(nombre, modo):
        return cv2.imdecode(np.frombuffer(z.read(f"NYUDepthv2/{nombre}"), np.uint8), modo)
    for j in js:
        yield (j, leer(f"RGB/{j}.jpg", cv2.IMREAD_UNCHANGED), leer(f"Depth/{j}.png", cv2.IMREAD_GRAYSCALE),
               leer(f"Label/{j}.png", cv2.IMREAD_GRAYSCALE) - np.uint8(1))


def generador(semilla=0):
    return torch.Generator(E.DEV).manual_seed(semilla)


@torch.no_grad()
def validar(ruta_zip, n=None, lote=4, semillas=(0, 1, 2)):
    red = cargar()
    conf = {k: torch.zeros(40, 40, dtype=torch.long, device=E.DEV) for k in
            ["suyos_1escala", "suyos_1escala_volteo", "suyos_msf", "nuestros_msf"]
            + [f"nuestros_1escala_nmf{s}" for s in semillas]}
    if MODELO != "T":
        del conf["nuestros_msf"]
    m, s = D.S.MEAN.to(E.DEV), D.S.STD.to(E.DEV)
    t0 = time.time()
    for j, bgr, prof, et in sus_archivos(ruta_zip, n):
        x = (torch.from_numpy(bgr).to(E.DEV).permute(2, 0, 1)[None].float() / 255 - m) / s
        d = D.normalizar_profundidad(torch.from_numpy(prof).to(E.DEV)[None, None].float())
        e = torch.from_numpy(et.astype(np.int64)).to(E.DEV)[None]
        acumular(conf["suyos_1escala"], red(x, d, generador()).argmax(1), e)
        acumular(conf["suyos_1escala_volteo"], probs_msf(red, x, d, generador(), (1.0,)).argmax(1), e)
        acumular(conf["suyos_msf"], probs_msf(red, x, d, generador()).argmax(1), e)
    t_suyos = time.time() - t0
    datos = nyuv2.cache("test")
    pos = np.arange(len(datos["rgb"]))[:n]
    for k in range(0, len(pos), lote):
        idx = pos[k:k + lote]
        rgb, _, et = E.lote_a_gpu(datos, idx)
        pv = [rgbd.condicion("completa", datos["prof"][i], datos["cruda"][i], semilla=int(i)) for i in idx]
        prof = torch.from_numpy(np.stack([p for p, _ in pv])).to(E.DEV)[:, None]
        valida = torch.from_numpy(np.stack([v for _, v in pv])).to(E.DEV)[:, None]
        x = D.rgb_dformer(E.normalizar_rgb(rgb))
        d = D.normalizar_profundidad(D.codificar_profundidad(prof, valida))
        for sm in semillas:
            acumular(conf[f"nuestros_1escala_nmf{sm}"], red(x, d, generador(sm)).argmax(1), et)
        if MODELO == "T":                                # con v2L no entra en 8 GB con lote 4, y D-10 ya mostró
            acumular(conf["nuestros_msf"], probs_msf(red, x, d, generador()).argmax(1), et)   # que da lo mismo
    out = {"modelo": MODELOS[MODELO][1], "condicion": "completa", "imagenes": len(pos),
           "resultados": {k: metricas(c) for k, c in conf.items()}, "precision": "fp32",
           "minutos": {"suyos": t_suyos / 60, "total": (time.time() - t0) / 60}, "dispositivo": E.DEV,
           "entorno": P.entorno()}
    c = carpeta(f"{nombre()}_validacion.json", n)
    c.parent.mkdir(parents=True, exist_ok=True)
    E._escribir(c, out)
    for k, r in out["resultados"].items():
        print(f"  {k:24s} mIoU {r['miou']:6.2f}  acierto {r['acc_pixel']:6.2f}")
    return out


def evaluar_condiciones(codificacion, n=None, semilla_nmf=0):
    modelo = D.DFormerRGBD(cargar(), codificacion, semilla_nmf)
    datos = nyuv2.cache("test")
    pos = np.arange(len(datos["rgb"]))[:n]
    por_imagen = {}
    t0 = time.time()
    res = E.evaluar(modelo, datos, pos, CONDS, por_imagen=por_imagen)
    out = {"exp": nombre(), "modelo": MODELOS[MODELO][1],
           "codificacion": codificacion, "semilla_nmf": semilla_nmf, "precision": "fp32", "escalas": "una, sin volteo",
           "clases": nyuv2.clases40()[1:], "evaluado_en": f"test oficial ({len(pos)})", "resultados": res,
           "protocolo": E.PROTOCOLO, "dispositivo": E.DEV, "minutos": (time.time() - t0) / 60,
           "entorno": P.entorno()}
    c = carpeta(f"{nombre()}_{codificacion}", n)
    c.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(c / "por_imagen.npz", indices=pos, **por_imagen)
    E._escribir(c / "resultado.json", out)
    print(f"  {codificacion}: " + "  ".join(f"{k} {r['miou']:.2f}" for k, r in res.items()), flush=True)
    return out


def comparar(n=None, B=2000):
    """mIoU por condición de DFormer-T y de nuestras referencias (media de 3 semillas), y DFormer-T − E11d con su
    IC 95 % por remuestreo pareado de imágenes (`estadistica.bootstrap_pareado`)."""
    df = {k: carpeta(f"{nombre()}_{k}", n) for k in CODIFICACIONES}
    res = {k: json.loads((c / "resultado.json").read_text(encoding="utf-8"))["resultados"] for k, c in df.items()}
    refs = {e: ST.cargar(E.RUNS, e) for e in REFERENCIAS}
    filas = []
    for cond in CONDS:
        f = {"cond": cond, **{f"{nombre()}_{k}": res[k][cond]["miou"] for k in CODIFICACIONES}}
        for e, r in refs.items():
            f[e] = float(np.mean([x.get(cond, x["completa"])["miou"] for x in r["res"]]))
        for e in ("E11d", "E11r"):                       # con --n las imágenes no son las mismas: sin IC
            f[f"dif_{e}"] = None if n else ST.bootstrap_pareado([df["validos"]], refs[e]["carpetas"], cond, B=B)
        filas.append(f)
    c = carpeta(f"{nombre()}_comparacion.json", n)
    E._escribir(c, {"filas": filas, "B": B, "referencias": {e: {"lr": r["lr"], "semillas": r["semillas"]}
                                                            for e, r in refs.items()}})
    print(f"| condición | {nombre()} | {nombre()} literal | E11d | E11r | E1u | {nombre()} − E11d [IC 95 %] |")
    print("|---|---|---|---|---|---|---|")
    for f in filas:
        d = f["dif_E11d"]
        ic = f"{d['dif']:+.2f} [{d['ic95'][0]:+.2f}, {d['ic95'][1]:+.2f}]" if d else "—"
        print(f"| {f['cond']} | {f[nombre() + '_validos']:.2f} | {f[nombre() + '_literal']:.2f} | {f['E11d']:.2f} | "
              f"{f['E11r']:.2f} | {f['E1u']:.2f} | {ic} |")
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--validar", metavar="ZIP", help="NYUDepthv2.zip de DFormer (sus archivos de test)")
    ap.add_argument("--comparar", action="store_true")
    ap.add_argument("--codificacion", nargs="+", default=list(CODIFICACIONES), choices=CODIFICACIONES)
    ap.add_argument("--modelo", default="T", choices=list(MODELOS), help="T: DFormer-T (D-10); v2L: DFormerv2-L (D-11)")
    ap.add_argument("--n", type=int, help="solo las primeras n imágenes del test (prueba rápida)")
    args = ap.parse_args(argv)
    global MODELO
    MODELO = args.modelo
    if E.DEV == "cpu":
        torch.set_num_threads(4)
    if args.validar:
        validar(args.validar, args.n)
    elif args.comparar:
        comparar(args.n)
    else:
        for cod in args.codificacion:
            evaluar_condiciones(cod, args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
