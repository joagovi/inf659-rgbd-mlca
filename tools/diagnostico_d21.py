# -*- coding: utf-8 -*-
"""D-21 (DECISIONES.md): dos diagnósticos de solo evaluación sobre modelos ya entrenados. Después del cierre.
Exploratorios y sobre el test: no sirven para elegir modelos.

    python tools/diagnostico_d21.py --bordes        # dónde ayuda la profundidad: borde o interior, medida o hueco
    python tools/diagnostico_d21.py --resolucion    # evaluar a mayor resolución, con volteo y con 3 escalas
    python tools/diagnostico_d21.py --analizar      # tablas (sin GPU)

Bordes. E11da, E11daS y E11daSr (3 semillas) con la profundidad completa, la cruda y sin ella. Cada píxel etiquetado
cae en uno de cuatro grupos: a `RADIO` px o menos de un cambio de etiqueta («borde») o no («interior»), y con medida
en la profundidad cruda o en un hueco. Por imagen, grupo y clase se guardan la intersección y la unión; sumadas sobre
los grupos tienen que dar el por_imagen.npz de la corrida, y si no, se detiene.

Resolución. E11daS (completa y sin) y E11daSr (cruda y sin), 3 semillas. La imagen se amplía (bilineal) y la
profundidad también (vecino más cercano: los huecos siguen siendo ceros), y los logits vuelven al tamaño de la
etiqueta. Variantes: ×1.0 (tiene que reproducir el por_imagen.npz), ×1.2, ×1.4, ×1.0 con volteo horizontal (media de
las probabilidades) y las 3 escalas (media de las probabilidades).

Salida: runs/rgbd/d21/bordes/<corrida>.npz, runs/rgbd/d21/resolucion/<corrida>.npz y runs/rgbd/d21/diagnostico_d21.json.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

RADIO = 4
GRUPOS = ("borde y medida", "borde y hueco", "interior y medida", "interior y hueco")     # g = 2·interior + hueco
MODELOS_BORDES = {"E11da": ("completa", "cruda", "sin"), "E11daS": ("completa", "cruda", "sin"),
                  "E11daSr": ("completa", "cruda", "sin")}
ESCALAS = (("x1.0", 1.0), ("x1.2", 1.2), ("x1.4", 1.4))
VARIANTES = ("x1.0", "x1.2", "x1.4", "x1.0 + volteo", "3 escalas")
MODELOS_RES = {"E11daS": ("completa", "sin"), "E11daSr": ("cruda", "sin")}
B = 4000


def grupos(etiqueta, cruda, radio=RADIO):
    """Grupo de cada píxel (H,W) -> 0..3 (`GRUPOS`). `etiqueta` es la de la caché (0 = sin etiqueta, 1..40); un borde
    es cualquier cambio de etiqueta entre vecinos, también hacia «sin etiqueta». `cruda` en mm (0 = hueco)."""
    from scipy import ndimage
    et = np.asarray(etiqueta).astype(np.int16)
    b = np.zeros(et.shape, bool)
    h = et[:, 1:] != et[:, :-1]
    v = et[1:, :] != et[:-1, :]
    b[:, 1:] |= h
    b[:, :-1] |= h
    b[1:, :] |= v
    b[:-1, :] |= v
    cerca = ndimage.binary_dilation(b, iterations=radio) if radio > 0 else b
    return (2 * (~cerca) + (np.asarray(cruda) == 0)).astype(np.uint8)


def tamano(h, w, s):
    """Tamaño de entrada para la escala s: múltiplos de 32 (lo que piden DINOv3 y DeFM)."""
    return int(round(h * s / 32)) * 32, int(round(w * s / 32)) * 32


def _corridas(exp):
    import entrenar_rgbd as E
    import estadistica
    c = estadistica.cargar(E.RUNS, exp)
    if c is None or len(c["carpetas"]) != 3:
        raise SystemExit(f"faltan las 3 corridas de {exp} en {E.RUNS}")
    return c["carpetas"]


def _lote(E, rgbd, datos, idx, cond):
    import torch
    rgb, _, et = E.lote_a_gpu(datos, idx)
    pv = [rgbd.condicion(cond, datos["prof"][i], datos["cruda"][i], semilla=int(i)) for i in idx]
    prof = torch.from_numpy(np.stack([p for p, _ in pv])).to(E.DEV)[:, None]
    valida = torch.from_numpy(np.stack([v for _, v in pv])).to(E.DEV)[:, None]
    return E.normalizar_rgb(rgb), prof, valida, et


def _comprobar(carpeta, cond, inter, union, que):
    z = np.load(carpeta / "por_imagen.npz")
    if not (np.array_equal(z[f"{cond}_inter"], inter) and np.array_equal(z[f"{cond}_union"], union)):
        raise SystemExit(f"{carpeta.name} {cond}: {que} no reproduce su por_imagen.npz; no se sigue")


def evaluar_bordes(modelo, datos, posiciones, condiciones, G, lote=4):
    """{cond: (inter, union)} con forma (N, 4, 40): por imagen, grupo y clase. `G` (N,H,W) uint8, de `grupos`."""
    import torch
    import torch.nn.functional as F
    import entrenar_rgbd as E
    import rgbd
    modelo.eval()
    out = {}
    for cond in condiciones:
        inter, union = [], []
        for k in range(0, len(posiciones), lote):
            idx = np.sort(posiciones[k:k + lote])
            x, prof, valida, et = _lote(E, rgbd, datos, idx, cond)
            with torch.no_grad(), E.autocast():
                lg = modelo(x, prof, valida)
            pred = F.interpolate(lg.float(), et.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
            g = torch.from_numpy(np.stack([G[i] for i in idx])).to(E.DEV).long()
            for j in range(len(idx)):
                m = et[j] != E.IGNORAR
                c = torch.bincount(1600 * g[j][m] + 40 * et[j][m] + pred[j][m], minlength=6400).view(4, 40, 40)
                d = c.diagonal(dim1=1, dim2=2)
                inter.append(d.cpu().numpy())
                union.append((c.sum(1) + c.sum(2) - d).cpu().numpy())
        out[cond] = (np.stack(inter).astype(np.int32), np.stack(union).astype(np.int32))
    return out


def evaluar_resolucion(modelo, datos, posiciones, condiciones, escalas=ESCALAS, lote=4):
    """{cond: (inter, union)} con forma (N, V, 40): por imagen, variante (las escalas, la primera con volteo y la
    media de todas las escalas) y clase."""
    import torch
    import torch.nn.functional as F
    import entrenar_rgbd as E
    import rgbd
    modelo.eval()
    out = {}

    def logits(x, prof, valida, tam):
        with torch.no_grad(), E.autocast():
            lg = modelo(x, prof, valida)
        return F.interpolate(lg.float(), tam, mode="bilinear", align_corners=False)

    for cond in condiciones:
        inter, union = [], []
        for k in range(0, len(posiciones), lote):
            idx = np.sort(posiciones[k:k + lote])
            x, prof, valida, et = _lote(E, rgbd, datos, idx, cond)
            tam = et.shape[-2:]
            preds, probs = [], []
            for _, s in escalas:
                t = tamano(*tam, s)
                if t == tuple(tam):
                    xs, ps, vs = x, prof, valida
                else:
                    xs = F.interpolate(x, t, mode="bilinear", align_corners=False)
                    ps = F.interpolate(prof, t, mode="nearest")
                    vs = F.interpolate(valida.float(), t, mode="nearest") > 0.5
                lg = logits(xs, ps, vs, tam)
                preds.append(lg.argmax(1))
                probs.append(lg.softmax(1))
            volteado = logits(x.flip(-1), prof.flip(-1), valida.flip(-1), tam).flip(-1).softmax(1)
            preds.append((probs[0] + volteado).argmax(1))
            preds.append(sum(probs).argmax(1))
            for j in range(len(idx)):
                m = et[j] != E.IGNORAR
                fi, fu = [], []
                for p in preds:
                    c = torch.bincount(40 * et[j][m] + p[j][m], minlength=1600).view(40, 40)
                    d = c.diag()
                    fi.append(d.cpu().numpy())
                    fu.append((c.sum(0) + c.sum(1) - d).cpu().numpy())
                inter.append(np.stack(fi))
                union.append(np.stack(fu))
        out[cond] = (np.stack(inter).astype(np.int32), np.stack(union).astype(np.int32))
    return out


def correr(que):
    import torch
    import entrenar_rgbd as E
    import nyuv2
    salida = E.RUNS / "d21" / que
    salida.mkdir(parents=True, exist_ok=True)
    datos = nyuv2.cache("test")
    n = len(datos["rgb"])
    posiciones = np.arange(n)
    G = None
    if que == "bordes":
        G = np.stack([grupos(datos["etiqueta"][i], datos["cruda"][i]) for i in range(n)])
        print(f"grupos: " + ", ".join(f"{g} {100 * np.mean(G[np.asarray(datos['etiqueta']) > 0] == i):.1f} %"
                                      for i, g in enumerate(GRUPOS)), flush=True)
    modelos = MODELOS_BORDES if que == "bordes" else MODELOS_RES
    for exp, conds in modelos.items():
        for c in _corridas(exp):
            destino = salida / f"{c.name}.npz"
            if destino.exists():
                continue
            modelo = E.cargar(c)[0]
            if que == "bordes":
                r = evaluar_bordes(modelo, datos, posiciones, conds, G)
                for cond, (i, u) in r.items():
                    _comprobar(c, cond, i.sum(1), u.sum(1), "la suma de los grupos")
            else:
                r = evaluar_resolucion(modelo, datos, posiciones, conds)
                for cond, (i, u) in r.items():
                    _comprobar(c, cond, i[:, 0], u[:, 0], "la escala ×1.0")
            np.savez_compressed(destino, **{f"{cond}_{k}": v for cond, (i, u) in r.items()
                                            for k, v in (("inter", i), ("union", u))})
            print(f"{que}: {c.name} " + "  ".join(
                f"{cond} " + "/".join(f"{_miou(i[:, v], u[:, v]):.2f}" for v in range(i.shape[1]))
                for cond, (i, u) in r.items()), flush=True)
            del modelo
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ análisis (sin GPU)
def _miou(inter, union):
    i, u = inter.sum(0).astype(np.float64), union.sum(0).astype(np.float64)
    return 100 * float(np.mean(i[u > 0] / u[u > 0]))


def _miou_boot(ms, W):
    """mIoU de la media de semillas para cada fila de pesos de W. `ms`: [(inter, union)] con forma (N, 40)."""
    out = []
    for i, u in ms:
        I, U = W @ i, W @ u
        ok = U > 0
        out.append(100 * np.where(ok, I / np.maximum(U, 1), 0).sum(1) / np.maximum(ok.sum(1), 1))
    return np.mean(out, 0)


def _dif(a, b, W):
    """Media de semillas de a − b: valor, por semilla e IC 95 % por remuestreo pareado de imágenes."""
    uno = np.ones((1, W.shape[1]))
    sem = [float(_miou_boot([x], uno)[0] - _miou_boot([y], uno)[0]) for x, y in zip(a, b)]
    lo, hi = np.percentile(_miou_boot(a, W) - _miou_boot(b, W), [2.5, 97.5])
    return float(np.mean(sem)), sem, [float(lo), float(hi)]


def analizar_bordes(datos_modelo, W):
    """`datos_modelo`: {cond: [(inter, union) por semilla]} con forma (N, 4, 40). Devuelve (líneas, resultado)."""
    partes = {"borde": (0, 1), "interior": (2, 3), "medida": (0, 2), "hueco": (1, 3), **{g: (k,) for k, g in
                                                                                         enumerate(GRUPOS)}}
    L, res = [], {}

    def de(cond, gs):
        return [(i[:, gs].sum(1).astype(np.float64), u[:, gs].sum(1).astype(np.float64)) for i, u in datos_modelo[cond]]
    uno = np.ones((1, W.shape[1]))
    conds = [c for c in ("completa", "cruda") if c in datos_modelo]
    for nombre, gs in partes.items():
        fila = {"sin": float(_miou_boot(de("sin", gs), uno)[0])}
        txt = f"   {nombre:20s} sin {fila['sin']:6.2f}"
        for cond in conds:
            d, sem, ic = _dif(de(cond, gs), de("sin", gs), W)
            fila[cond] = {"aporte": d, "semillas": sem, "ic95": ic}
            txt += f"   {cond} − sin {d:+6.2f} [{ic[0]:+6.2f}, {ic[1]:+6.2f}]"
        res[nombre] = fila
        L.append(txt)
    res["contrastes"] = {}
    for nombre, (x, y) in (("interior − borde", ("interior", "borde")), ("medida − hueco", ("medida", "hueco"))):
        for cond in conds:
            a = _miou_boot(de(cond, partes[x]), W) - _miou_boot(de("sin", partes[x]), W)
            b = _miou_boot(de(cond, partes[y]), W) - _miou_boot(de("sin", partes[y]), W)
            d = res[x][cond]["aporte"] - res[y][cond]["aporte"]
            lo, hi = np.percentile(a - b, [2.5, 97.5])
            res["contrastes"][f"{nombre}, {cond}"] = {"dif": d, "ic95": [float(lo), float(hi)]}
            L.append(f"   aporte en {nombre}, {cond}: {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
    return L, res


def analizar_resolucion(datos_modelo, W, variantes=VARIANTES):
    """`datos_modelo`: {cond: [(inter, union) por semilla]} con forma (N, V, 40). Devuelve (líneas, resultado)."""
    L, res = [], {}
    uno = np.ones((1, W.shape[1]))
    for cond, ms in datos_modelo.items():
        def de(v):
            return [(i[:, v].astype(np.float64), u[:, v].astype(np.float64)) for i, u in ms]
        base = float(_miou_boot(de(0), uno)[0])
        res[cond] = {variantes[0]: {"miou": base}}
        L.append(f"   {cond:9s} {variantes[0]} {base:6.2f}")
        for v in range(1, len(variantes)):
            d, sem, ic = _dif(de(v), de(0), W)
            res[cond][variantes[v]] = {"miou": base + d, "dif": d, "semillas": sem, "ic95": ic}
            L.append(f"   {cond:9s} {variantes[v]:14s} {base + d:6.2f}  {d:+6.2f} [{ic[0]:+6.2f}, {ic[1]:+6.2f}]  semillas "
                     + " ".join(f"{x:+.2f}" for x in sem))
    return L, res


def _leer(carpeta_npz, conds):
    z = np.load(carpeta_npz)
    return {c: (z[f"{c}_inter"], z[f"{c}_union"]) for c in conds}


def analizar():
    import entrenar_rgbd as E
    salida = E.RUNS / "d21"
    res = {"bordes": {}, "resolucion": {}}
    W = None
    for que, modelos, f in (("bordes", MODELOS_BORDES, analizar_bordes), ("resolucion", MODELOS_RES, analizar_resolucion)):
        print(f"\n== {que} (mIoU dentro de cada grupo; IC 95 %, remuestreo pareado de imágenes, B = {B})" if que == "bordes"
              else f"\n== {que} (variante − ×1.0; IC 95 %, remuestreo pareado de imágenes, B = {B})")
        for exp, conds in modelos.items():
            archivos = [salida / que / f"{c.name}.npz" for c in _corridas(exp)]
            if not all(a.exists() for a in archivos):
                print(f"  {exp}: falta la evaluación")
                continue
            por_semilla = [_leer(a, conds) for a in archivos]
            d = {c: [s[c] for s in por_semilla] for c in conds}
            n = d[conds[0]][0][0].shape[0]
            if W is None:
                W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
            L, r = f(d, W)
            res[que][exp] = r
            print(f"  {exp}")
            print("\n".join(L))
    (salida / "diagnostico_d21.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                                 encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bordes", action="store_true")
    g.add_argument("--resolucion", action="store_true")
    g.add_argument("--analizar", action="store_true")
    a = ap.parse_args(argv)
    if a.analizar:
        analizar()
    else:
        correr("bordes" if a.bordes else "resolucion")


if __name__ == "__main__":
    main()
