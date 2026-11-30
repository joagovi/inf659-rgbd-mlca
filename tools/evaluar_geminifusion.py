# -*- coding: utf-8 -*-
"""D-14: GeminiFusion (Swin-L-384) con sus pesos de NYUv2 en las 13 condiciones de nuestro protocolo, solo inferencia.

    python tools/evaluar_geminifusion.py --validar     # el port (H1): su test, reconstruido desde nuestro .mat
    python tools/evaluar_geminifusion.py               # 13 condiciones (salida «ens», la publicada)
    python tools/evaluar_geminifusion.py --comparar    # frente a E11d, E11r, E1u, DFormerv2-L y DFormer-T
    python tools/evaluar_geminifusion.py --n 8 ...     # prueba rápida (en runs/externos/humo/)

`--validar` mide la salida publicada («ens») y las de cada rama («rgb», «prof») de dos formas:
- **Su test, como lo arma su código** (`main.py`, `utils/datasets.py`, `utils/augmentations_mm.py`): color y etiquetas
  recortados a 468×625 (`geminifusion.RECORTE`) y su profundidad (la cruda × 5000, en enteros) sin recortar; las
  tres llevadas a 480×641 y luego a 480×672 (bilineal; la etiqueta, al vecino más cercano), la profundidad dividida
  por 255; los logits de 1/4 llevados a 480×672 con `cv2.resize` bicúbico, y el mIoU sobre los píxeles con etiqueta
  < 40. Sus archivos son estos mismos datos: en 15 imágenes del test bajadas de su carpeta (la que enlaza el README
  de TokenFusion), el color es idéntico en 14 (en la otra difiere el 0.2 % de los píxeles), la etiqueta en las 15,
  y la profundidad es round(rawDepths × 5000) salvo 1 unidad (0.2 mm) en el ~0.02 % de los píxeles, con los mismos
  huecos.
- **Nuestros datos** (`nyuv2.cache`), con la cruda (su condición de entrenamiento) y la completa, a 480×640 sin
  recortar y con la interpolación bilineal de `entrenar_rgbd.evaluar`.

Las condiciones usan `entrenar_rgbd.evaluar` sin cambios: mismas imágenes, mismos huecos y ruido por imagen, una
escala, sin volteo, lote 4, en fp32. Escribe en `runs/externos/` (fuera de runs/rgbd, así no entra en las tablas del
protocolo): `GeminiFusion-L384/` con resultado.json y por_imagen.npz en el formato de nuestras corridas,
`GeminiFusion-L384_validacion.json` y `GeminiFusion-L384_comparacion.json`.

Pesos (no se versionan): `third_party/geminifusion_pesos/swin_large_384.pth.tar`, de la release NYUDv2_V2 de
github.com/JiaDingCN/GeminiFusion; `geminifusion.SHA256` tiene su SHA-256.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import entrenar_rgbd as E  # noqa: E402
import estadistica as ST  # noqa: E402
import geminifusion as G  # noqa: E402
import nyuv2  # noqa: E402
import procedencia as P  # noqa: E402
import rgbd  # noqa: E402

SALIDA = RAIZ / "runs" / "externos"
CONDS = rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
NOMBRE = "GeminiFusion-L384"
DESCRIPCION = ("GeminiFusion Swin-L-384 (Jia et al., ICML 2024), pesos oficiales de NYUv2 "
               "(release NYUDv2_V2, swin_large_384.pth.tar)")
PUBLICADO = 60.2                                      # su README, para este checkpoint
REFERENCIAS = ("E11d", "E11r", "E1u")
EXTERNOS = {"DFormerv2-L": "DFormerv2-L_validos", "DFormer-T": "DFormer-T_validos"}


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


def su_entrada(muestra):
    """Una imagen del test como la arma su código: (rgb sin normalizar, profundidad /255 en 3 canales, etiqueta),
    a 480×672, en el dispositivo."""
    rgb = torch.from_numpy(np.ascontiguousarray(muestra["rgb"][G.RECORTE])).permute(2, 0, 1)[None].float()
    prof = torch.from_numpy(np.round(muestra["cruda"].astype(np.float64) * 5000)).float()[None, None]
    et = muestra["etiqueta"][G.RECORTE].astype(np.int64) - 1
    et[et < 0] = E.IGNORAR
    et = torch.from_numpy(et)[None, None].float()
    rgb, prof, et = rgb.to(E.DEV), prof.expand(1, 3, -1, -1).to(E.DEV), et.to(E.DEV)
    h, w = rgb.shape[-2:]                            # `Resize` de augmentations_mm: lado corto a 480, luego a ×32
    f = 480 / min(h, w)
    nh, nw = round(h * f), round(w * f)
    for t in ((nh, nw), (math.ceil(nh / 32) * 32, math.ceil(nw / 32) * 32)):
        rgb = F.interpolate(rgb, t, mode="bilinear", align_corners=False)
        prof = F.interpolate(prof, t, mode="bilinear", align_corners=False)
        et = F.interpolate(et, t, mode="nearest")
    return rgb, prof / 255, et[:, 0].long()


@torch.no_grad()
def validar(n=None, lote=4):
    import cv2
    red = G.cargar_geminifusion().to(E.DEV)
    conf = {f"{p}_{s}": torch.zeros(40, 40, dtype=torch.long, device=E.DEV)
            for p in ("suyo", "nuestros_cruda", "nuestros_completa") for s in G.SALIDAS}
    ds = nyuv2.NYUv2("test")
    pos = np.arange(len(ds))[:n]
    t0 = time.time()
    for p in pos:
        rgb, prof, et = su_entrada(ds[int(p)])
        h, w = et.shape[-2:]
        for s, lg in zip(G.SALIDAS, red(E.normalizar_rgb(rgb), prof)):
            pred = cv2.resize(lg[0].cpu().numpy().transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_CUBIC)
            acumular(conf[f"suyo_{s}"], torch.from_numpy(pred.argmax(2)).to(E.DEV)[None], et)
    t_suyo = time.time() - t0
    datos = nyuv2.cache("test")
    for cond in ("cruda", "completa"):
        for k in range(0, len(pos), lote):
            idx = pos[k:k + lote]
            rgb, _, et = E.lote_a_gpu(datos, idx)
            pv = [rgbd.condicion(cond, datos["prof"][i], datos["cruda"][i], semilla=int(i)) for i in idx]
            prof = torch.from_numpy(np.stack([p for p, _ in pv])).to(E.DEV)[:, None]
            valida = torch.from_numpy(np.stack([v for _, v in pv])).to(E.DEV)[:, None]
            for s, lg in zip(G.SALIDAS, red(E.normalizar_rgb(rgb), G.profundidad_entrada(prof, valida))):
                pred = F.interpolate(lg, et.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
                acumular(conf[f"nuestros_{cond}_{s}"], pred, et)
    out = {"modelo": DESCRIPCION, "publicado": PUBLICADO, "imagenes": len(pos),
           "resultados": {k: metricas(c) for k, c in conf.items()}, "precision": "fp32",
           "alpha_softmax": red.alpha.detach().softmax(0).tolist(),
           "minutos": {"suyo": t_suyo / 60, "total": (time.time() - t0) / 60}, "dispositivo": E.DEV,
           "entorno": P.entorno()}
    c = carpeta(f"{NOMBRE}_validacion.json", n)
    c.parent.mkdir(parents=True, exist_ok=True)
    E._escribir(c, out)
    for k, r in out["resultados"].items():
        print(f"  {k:28s} mIoU {r['miou']:6.2f}  acierto {r['acc_pixel']:6.2f}", flush=True)
    return out


def evaluar_condiciones(n=None, salida="ens"):
    modelo = G.GeminiFusionRGBD(G.cargar_geminifusion().to(E.DEV), salida)
    datos = nyuv2.cache("test")
    pos = np.arange(len(datos["rgb"]))[:n]
    por_imagen = {}
    t0 = time.time()
    res = E.evaluar(modelo, datos, pos, CONDS, por_imagen=por_imagen)
    out = {"exp": NOMBRE, "modelo": DESCRIPCION, "salida": salida, "precision": "fp32", "escalas": "una, sin volteo",
           "profundidad": "metros × 5000 / 255 en 3 canales, 0 en los huecos (como su entrenamiento, con la cruda)",
           "clases": nyuv2.clases40()[1:], "evaluado_en": f"test oficial ({len(pos)})", "resultados": res,
           "protocolo": E.PROTOCOLO, "dispositivo": E.DEV, "minutos": (time.time() - t0) / 60,
           "entorno": P.entorno()}
    c = carpeta(NOMBRE, n)
    c.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(c / "por_imagen.npz", indices=pos, **por_imagen)
    E._escribir(c / "resultado.json", out)
    print("  " + "  ".join(f"{k} {r['miou']:.2f}" for k, r in res.items()), flush=True)
    return out


def comparar(n=None, B=2000):
    """mIoU por condición de GeminiFusion, de los dos DFormer (D-10, D-11) y de nuestras referencias (media de 3
    semillas), y GeminiFusion − E11d, − E11r y − DFormerv2-L con su IC 95 % por remuestreo pareado de imágenes."""
    gf = carpeta(NOMBRE, n)
    res = json.loads((gf / "resultado.json").read_text(encoding="utf-8"))["resultados"]
    ext = {k: carpeta(v, n) for k, v in EXTERNOS.items()}
    res_ext = {k: json.loads((c / "resultado.json").read_text(encoding="utf-8"))["resultados"]
               for k, c in ext.items() if (c / "resultado.json").exists()}
    refs = {e: ST.cargar(E.RUNS, e) for e in REFERENCIAS}
    filas = []
    for cond in CONDS:
        f = {"cond": cond, NOMBRE: res[cond]["miou"], **{k: r[cond]["miou"] for k, r in res_ext.items()}}
        for e, r in refs.items():
            f[e] = float(np.mean([x.get(cond, x["completa"])["miou"] for x in r["res"]]))
        for e in ("E11d", "E11r"):                       # con --n las imágenes no son las mismas: sin IC
            f[f"dif_{e}"] = None if n else ST.bootstrap_pareado([gf], refs[e]["carpetas"], cond, B=B)
        f["dif_DFormerv2-L"] = (None if n or "DFormerv2-L" not in res_ext
                                else ST.bootstrap_pareado([gf], [ext["DFormerv2-L"]], cond, B=B))
        filas.append(f)
    c = carpeta(f"{NOMBRE}_comparacion.json", n)
    E._escribir(c, {"filas": filas, "B": B, "referencias": {e: {"lr": r["lr"], "semillas": r["semillas"]}
                                                            for e, r in refs.items()}})

    def ic(d):
        return f"{d['dif']:+.2f} [{d['ic95'][0]:+.2f}, {d['ic95'][1]:+.2f}]" if d else "—"
    print(f"| condición | {NOMBRE} | DFormerv2-L | DFormer-T | E11d | E11r | E1u | − E11d [IC 95 %] | "
          f"− E11r [IC 95 %] | − DFormerv2-L [IC 95 %] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for f in filas:
        print(f"| {f['cond']} | {f[NOMBRE]:.2f} | {f.get('DFormerv2-L', float('nan')):.2f} | "
              f"{f.get('DFormer-T', float('nan')):.2f} | {f['E11d']:.2f} | {f['E11r']:.2f} | {f['E1u']:.2f} | "
              f"{ic(f['dif_E11d'])} | {ic(f['dif_E11r'])} | {ic(f['dif_DFormerv2-L'])} |")
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--validar", action="store_true", help="el port (H1): su test reconstruido y nuestros datos")
    ap.add_argument("--comparar", action="store_true")
    ap.add_argument("--salida", default="ens", choices=G.SALIDAS, help="salida evaluada en las condiciones")
    ap.add_argument("--n", type=int, help="solo las primeras n imágenes del test (prueba rápida)")
    args = ap.parse_args(argv)
    if E.DEV == "cpu":
        torch.set_num_threads(4)
    if args.validar:
        validar(args.n)
    elif args.comparar:
        comparar(args.n)
    else:
        evaluar_condiciones(args.n, args.salida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
