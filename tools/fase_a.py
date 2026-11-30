# -*- coding: utf-8 -*-
"""Fase A: disección instrumentada de los tres modelos que el artículo compara: la base (E11), el intermedio (E11daS) y
el final (E11daB). Calcula lo que muestra `notebooks/13_fase_a_diseccion.ipynb` y lo guarda en `runs/fase_a/`.

    python tools/fase_a.py                       # todo (unos minutos en una RTX 4060 Laptop)
    python tools/fase_a.py bloques rasgos        # solo esas partes

Partes:
- `bloques`: parámetros (totales y ajustados) y FLOPs de cada bloque a 480×640.
- `constantes`: cuánto cambian con la imagen y con la posición las salidas de DeFM ResNet-18.
- `rasgos`: PCA de los rasgos intermedios y norma de lo que suma la profundidad, en tres imágenes del test.
- `erf`: campo receptivo efectivo (Luo et al., 2016) de los codificadores preentrenados, en 64 imágenes del test: media
  de |d suma_canales(celda central) / d entrada|. En DINOv3 se mide antes y después de la LayerNorm final.
- `logit`: lo mismo para el logit central (clase predicha) de los modelos entrenados, respecto al color y a la entrada de
  DeFM.
- `aporte`: norma de lo que la profundidad suma, W·F_d con profundidad menos sin ella, relativa a los rasgos de color, en
  las 654 imágenes del test (modelo final, semilla 0).

Necesita NYUv2 (`datos/nyuv2`), los pesos preentrenados y los `cabeza.pt` de `runs/rgbd/` (semilla 0). Solo evalúa: no
entrena ni cambia ningún resultado. Es un teardown, no una ablación: no lleva predicción previa.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import efficientvit_seg as sg  # noqa: E402
import entrenar_rgbd as E  # noqa: E402
import nyuv2  # noqa: E402
import procedencia as P  # noqa: E402
import rgbd  # noqa: E402

SALIDA = RAIZ / "runs" / "fase_a"
MODELOS = {"E11": ("base", 0.003), "E11daS": ("intermedio", 0.001), "E11daB": ("final", 0.001)}
IMAGENES = (32, 231, 619)                        # las tres del cuaderno 12 (anexo D)
PARTES = ("bloques", "constantes", "rasgos", "erf", "logit", "aporte")


def escribir(nombre, datos):
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / nombre).write_text(json.dumps({**datos, "entorno": P.entorno()}, indent=1, ensure_ascii=False),
                                 encoding="utf-8")


def modelo(exp, lr):
    m, _ = E.cargar(E.RUNS / f"{exp}_lr{lr:g}_s0")
    return m.to(E.DEV).eval()


def entrada_color(rgb):
    return E.normalizar_rgb(torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].to(E.DEV))


def profundidad(mm):
    p = torch.from_numpy(np.array(mm, dtype=np.float32) / 1e3)[None, None].to(E.DEV)
    return p, p > 0


def muestra(n, total):
    return np.linspace(0, total - 1, n).round().astype(int)


# ----------------------------------------------------------------------------------------------------- bloques
def lista_bloques(m):
    """[(parte, bloque, prefijo del módulo)] en orden de cómputo. Cubre todos los parámetros (se comprueba)."""
    b = []
    if m.dino is None:
        b += [("color", "EfficientViT-B1 · entrada (1/2)", "evit.backbone.input_stem")]
        b += [("color", f"EfficientViT-B1 · etapa {i + 1} (1/{4 * 2 ** i})", f"evit.backbone.stages.{i}") for i in range(4)]
    else:
        nombre = {384: "DINOv3 ViT-S/16", 768: "DINOv3 ViT-B/16"}[m.dino.config.hidden_size]
        b += [("color", f"{nombre} · parches y tokens", "dino.embeddings")]
        b += [("color", f"{nombre} · capa {i + 1}", f"dino.layer.{i}") for i in range(len(m.dino.layer))]
        b += [("color", f"{nombre} · LayerNorm final", "dino.norm")]
        b += [("color", f"adaptador a {e}", f"adapt.{k}") for k, e in (("stage2", "1/8"), ("stage3", "1/16"), ("stage4", "1/32"))]
    b += [("DeFM", "DeFM · ResNet-18", "defm.backbone"), ("DeFM", "DeFM · BiFPN", "defm.fpn"),
          ("DeFM", "DeFM · LayerNorm", "defm.norm_patch")]
    b += [("fusión", "suma a la entrada de la última etapa", "fus_cod")]
    b += [("fusión", f"suma en la cabeza, {e}", f"fus.{k}") for k, e in (("stage2", "1/8"), ("stage3", "1/16"), ("stage4", "1/32"))]
    b += [("cabeza", "cabeza de EfficientViT-B1", "evit.head")]
    return b


def de(nombre, prefijo):
    return nombre == prefijo or nombre.startswith(prefijo + ".")


def bloques():
    from torch.utils.flop_counter import FlopCounterMode
    coste = {}
    for f in ("coste_cuda_bf16_d07.json", "coste_cuda_bf16_d24_sin_pesos.json"):
        coste.update(json.loads((RAIZ / "runs" / "coste" / f).read_text(encoding="utf-8"))["experimentos"])
    out = {}
    x = torch.zeros(1, 3, 480, 640, device=E.DEV)
    d, v = torch.full((1, 1, 480, 640), 2.0, device=E.DEV), torch.ones(1, 1, 480, 640, dtype=torch.bool, device=E.DEV)
    for exp in MODELOS:
        m = E.construir(exp).eval()
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(x, d, v)
        cuentas = fc.get_flop_counts()
        c = {k: sum(q.values()) for k, q in cuentas.items()}
        filas, vistos = [], set()
        for parte, nombre, pref in lista_bloques(m):
            ps = [(n, p) for n, p in m.named_parameters() if de(n, pref)]
            vistos |= {n for n, _ in ps}
            filas.append({"parte": parte, "bloque": nombre, "modulo": pref, "parametros": sum(p.numel() for _, p in ps),
                          "ajustados": sum(p.numel() for _, p in ps if p.requires_grad), "flops": c.get(f"RGBD.{pref}", 0)})
        resto = sum(p.numel() for n, p in m.named_parameters() if n not in vistos)
        total_p, total_f = sum(p.numel() for p in m.parameters()), c["Global"]
        filas.append({"parte": "resto", "bloque": "otros parámetros (no se usan en la pasada)", "modulo": "", "parametros": resto,
                      "ajustados": 0, "flops": total_f - sum(f["flops"] for f in filas)})
        assert abs(total_f - coste[exp]["flops"]) < 1 and total_p == coste[exp]["parametros"], (exp, total_f, coste[exp]["flops"])
        out[exp] = {"papel": MODELOS[exp][0], "parametros": total_p, "ajustados": sum(p.numel() for p in m.parameters() if p.requires_grad),
                    "flops": total_f, "bloques": filas, "latencia_ms": coste[exp]["latencia_ms"],
                    "latencia_de_ms": coste[exp]["latencia_de_ms"], "vram_pico_mib": coste[exp]["vram_pico_mib"]}
        if m.dino is not None:
            at = cuentas["RGBD.dino.layer.0.attention"]         # la mezcla de tokens (cuadrática) y las proyecciones
            mezcla = sum(v for k, v in at.items() if "scaled_dot_product" in str(k))
            out[exp]["capa_1"] = {"mezcla": mezcla, "proyecciones": sum(at.values()) - mezcla, "mlp": c["RGBD.dino.layer.0.mlp"]}
            assert mezcla > 0, at
        print(f"  {exp}: {total_p / 1e6:.2f} M, {total_f / 1e9:.2f} GFLOPs (coincide con runs/coste); fuera de los bloques: "
              f"{resto} parámetros y {filas[-1]['flops'] / 1e9:.3f} GFLOPs", flush=True)
        del m
    escribir("bloques.json", {"entrada": "480×640", "modelos": out,
                              "nota": "FlopCounterMode: 2 FLOPs por multiplicación-suma en convoluciones y productos de matrices"})


# -------------------------------------------------------------------------------------------------- constantes
@torch.no_grad()
def constantes(n=16):
    datos = nyuv2.cache("test")
    defm = rgbd.cargar_defm().to(E.DEV).eval()
    R = {}
    for i in muestra(n, len(datos["rgb"])):
        xd = rgbd.entrada_defm(*profundidad(datos["prof"][i]))
        c = defm.backbone(xd)
        pir = defm(xd)["dense_bifpn"]
        for k, t in {"C3": c["c3"], "C4": c["c4"], "C5": c["c5"], **{k: pir[k] for k in ("P3", "P4", "P5")}}.items():
            R.setdefault(k, []).append(t[0].float().flatten(1).cpu().numpy())
    out = {}
    for k, L in R.items():
        A = np.stack(L)                                                 # (imágenes, canales, posiciones)
        media_img = A.mean(0, keepdims=True)
        media_pos = A.mean(2, keepdims=True)
        norma = np.sqrt((A ** 2).sum())
        out[k] = {"varia_con_la_imagen": float(np.sqrt(((A - media_img) ** 2).sum()) / norma),
                  "varia_con_la_posicion": float(np.sqrt(((A - media_pos) ** 2).sum()) / norma)}
        print(f"  {k}: varía con la imagen {out[k]['varia_con_la_imagen']:.4f}, con la posición {out[k]['varia_con_la_posicion']:.4f}")
    chicos = {n: float(p.norm()) for n, p in defm.named_parameters() if p.dim() > 1 and float(p.norm()) < 1e-6}
    print("  pesos con norma < 1e-6:", chicos)
    escribir("constantes.json", {"imagenes": n, "salidas": out, "pesos_nulos": chicos})


# ------------------------------------------------------------------------------------------------------ rasgos
def pca_rgb(L):
    """Lista de (C,h,w) de varias imágenes -> lista de (h,w,3) uint8 con las 3 primeras componentes comunes."""
    A = np.concatenate([t.reshape(t.shape[0], -1).T for t in L]).astype(np.float64)
    A -= A.mean(0)
    _, _, V = np.linalg.svd(A, full_matrices=False)
    Y = A @ V[:3].T
    lo, hi = np.percentile(Y, 2, 0), np.percentile(Y, 98, 0)
    Y = (255 * np.clip((Y - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    out, k = [], 0
    for t in L:
        h, w = t.shape[1:]
        out.append(Y[k:k + h * w].reshape(h, w, 3))
        k += h * w
    return out


def defm_rasgos(defm, xd):
    """Lo que el modelo lee de DeFM (C3, P4 y C5), como `rgbd.rasgos_defm` pero con gradiente hasta su entrada."""
    c = OrderedDict(defm.backbone(xd).items())
    por = lambda t, ln: ln(t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)                       # noqa: E731
    sin = lambda t: F.layer_norm(t, t.shape[-1:])                                            # noqa: E731
    return {"C3": por(c["c3"], sin), "P4": por(defm.fpn(c)["c4"], defm.norm_patch), "C5": por(c["c5"], sin)}


def dino_mapas(m, x):
    """{(capa, 'pre'|'post'): (1,d,H/16,W/16)}: tokens de imagen de las capas 6, 9 y 12, sin y con la LayerNorm final."""
    t, rope, out = m.embeddings(x), m.rope_embeddings(x), {}
    for i, capa in enumerate(m.layer):
        t = capa(t, position_embeddings=rope)
        if i in (5, 8, 11):
            for cual, z in (("pre", t), ("post", m.norm(t))):
                z = z[:, 1 + m.config.num_register_tokens:]
                out[f"capa{i + 1}", cual] = z.transpose(1, 2).reshape(1, -1, x.shape[-2] // 16, x.shape[-1] // 16)
    return out


def etapas_efficientvit(bb, x):
    t, out = bb.input_stem(x), {}
    for i, et in enumerate(bb.stages, 1):
        t = et(t)
        if i >= 2:
            out[f"etapa{i}"] = t
    return out


@torch.no_grad()
def rasgos():
    datos = nyuv2.cache("test")
    R = {}
    bb = sg.cargar_efficientvit("b1", "ade20k").backbone.to(E.DEV).eval()
    defm = rgbd.cargar_defm().to(E.DEV).eval()
    for i in IMAGENES:
        x = entrada_color(datos["rgb"][i])
        for k, t in etapas_efficientvit(bb, x).items():
            R.setdefault(f"EfficientViT-B1 {k}", []).append(t[0].float().cpu().numpy())
        for k, t in defm_rasgos(defm, rgbd.entrada_defm(*profundidad(datos["prof"][i]))).items():
            R.setdefault(f"DeFM {k}", []).append(t[0].float().cpu().numpy())
    del bb, defm
    for variante, nombre in (("dinov3_vits16", "DINOv3-S"), ("dinov3_vitb16_timm", "DINOv3-B")):
        m = rgbd.cargar_dinov3(variante).to(E.DEV).eval()
        for i in IMAGENES:
            for (capa, cual), t in dino_mapas(m, entrada_color(datos["rgb"][i])).items():
                if cual == "post":
                    R.setdefault(f"{nombre} {capa}", []).append(t[0].float().cpu().numpy())
        del m
    S = {f"pca|{k}": np.stack(pca_rgb(L)) for k, L in R.items()}
    # lo que suma la profundidad en el modelo final: norma por posición de W·F_d (con profundidad menos sin ella)
    m = modelo("E11daB", 0.001)
    for i in IMAGENES:
        x = entrada_color(datos["rgb"][i])
        f = m.color(x, 3)
        z = torch.zeros(1, 1, 480, 640, device=E.DEV)
        fs = rgbd.rasgos_defm(m.defm, z, z > 0, m.rasgos_prof)
        for cond in ("prof", "cruda"):
            fd = rgbd.rasgos_defm(m.defm, *profundidad(datos[cond][i]), m.rasgos_prof)
            f4 = m.etapa_dino(f, m.fus_cod(fd["P4"]))
            col = {"stage2": f["stage2"], "stage3": f["stage3"], "stage4": f4}
            for s, d in m.pares:
                dif = m.fus[s](fd[d]) - m.fus[s](fs[d])
                rel = dif.norm(dim=1)[0] / col[s].norm(dim=1)[0].mean()
                S.setdefault(f"aporte|{cond}|{s}", []).append(rel.float().cpu().numpy())
    S = {k: (np.stack(v).astype(np.float32) if k.startswith("aporte") else v) for k, v in S.items()}
    SALIDA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA / "rasgos.npz", imagenes=np.array(IMAGENES), **S)
    print(f"  {len(S)} mapas")


# --------------------------------------------------------------------------------------------------------- ERF
def radios(G, cy, cx):
    H, W = G.shape
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(yy + .5 - cy, xx + .5 - cx).ravel()
    o = np.argsort(r)
    c = np.cumsum(G.ravel()[o]) / G.sum()
    return float(r[o][np.searchsorted(c, .5)]), float(r[o][np.searchsorted(c, .9)])


class Acumulador:
    """Media de |gradiente| de la celda central de cada mapa respecto a la entrada."""

    def __init__(self):
        self.s, self.n = {}, {}

    def sumar(self, nombre, escalar, x, retener):
        g, = torch.autograd.grad(escalar, x, retain_graph=retener)
        g = g[0].abs().sum(0).double()
        self.s[nombre] = self.s[nombre] + g if nombre in self.s else g
        self.n[nombre] = self.n.get(nombre, 0) + 1

    def mapas(self, prefijo, centro, guardar, tabla):
        for k, g in self.s.items():
            G = (g / self.n[k]).cpu().numpy()
            cy, cx = centro[k]
            r50, r90 = radios(G, cy, cx)
            nombre = f"{prefijo}|{k}"
            tabla[nombre] = {"r50": r50, "r90": r90, "imagenes": self.n[k], "centro": [cy, cx]}
            guardar[nombre] = G.reshape(240, 2, 320, 2).mean((1, 3)).astype(np.float32)
            print(f"  {nombre:34s} r50 {r50:6.1f} px   r90 {r90:6.1f} px", flush=True)


def centro_de(t, H=480, W=640):
    h, w = t.shape[-2:]
    return (h // 2 + .5) * H / h, (w // 2 + .5) * W / w


def erf(n=64):
    datos = nyuv2.cache("test")
    idx = muestra(n, len(datos["rgb"]))
    guardar, tabla = {}, {}

    def pasar(prefijo, rasgos_de, entrada, cuatro=False):
        ac, centro = Acumulador(), {}
        for i in idx:
            x = entrada(i).requires_grad_(True)
            f = rasgos_de(x)
            for j, (k, t) in enumerate(f.items()):
                nombre = "|".join(k) if isinstance(k, tuple) else k
                cy, cx = t.shape[-2] // 2, t.shape[-1] // 2
                if cuatro:                      # además, las 4 celdas que tocan el centro de la imagen
                    centro[nombre + "|4"] = (240.0, 320.0)
                    ac.sumar(nombre + "|4", t[0, :, cy - 1:cy + 1, cx - 1:cx + 1].sum(), x, True)
                centro[nombre] = centro_de(t)
                ac.sumar(nombre, t[0, :, cy, cx].sum(), x, j < len(f) - 1)
        ac.mapas(prefijo, centro, guardar, tabla)

    bb = sg.cargar_efficientvit("b1", "ade20k").backbone.to(E.DEV).eval().requires_grad_(False)
    pasar("EfficientViT-B1", lambda x: etapas_efficientvit(bb, x), lambda i: entrada_color(datos["rgb"][i]))
    del bb
    defm = rgbd.cargar_defm().to(E.DEV).eval().requires_grad_(False)

    def mapas_defm(xd):
        c = OrderedDict(defm.backbone(xd).items())
        return {"C3": c["c3"], "C4": c["c4"], "P4": defm.fpn(c)["c4"], "C5": c["c5"]}
    pasar("DeFM ResNet-18", mapas_defm, lambda i: rgbd.entrada_defm(*profundidad(datos["prof"][i])))
    del defm
    for variante, nombre in (("dinov3_vits16", "DINOv3 ViT-S/16"), ("dinov3_vitb16_timm", "DINOv3 ViT-B/16")):
        m = rgbd.cargar_dinov3(variante).to(E.DEV).eval().requires_grad_(False)
        pasar(nombre, lambda x, m=m: dino_mapas(m, x), lambda i: entrada_color(datos["rgb"][i]), cuatro=True)
        del m
    escribir("erf.json", {"imagenes": n, "mapas": tabla})
    np.savez_compressed(SALIDA / "erf.npz", **guardar)


def adelante(m, x, xd):
    """Los logits del modelo, como `RGBD.forward`, con gradiente hasta el color (x) y hasta la entrada de DeFM (xd)."""
    if m.dino is not None:
        d = m.dino
        t, rope = d.embeddings(x), d.rope_embeddings(x)
        for i in range(m.capas_dino[1] + 1):
            t = d.layer[i](t, position_embeddings=rope)
            if i == m.capas_dino[0]:
                t2 = t
        f = {"input": x, "stage2": m.adapt["stage2"](m.mapa_dino(t2, x)), "stage3": m.adapt["stage3"](m.mapa_dino(t, x)),
             "tokens3": t, "rope": rope}
    else:
        bb, f = m.evit.backbone, {}
        t = bb.input_stem(x)
        for i in range(1, 4):
            f[f"stage{i}"] = t = bb.stages[i - 1](t)
    fd = None if m.defm is None else defm_rasgos(m.defm, xd)
    if m.dino is not None:
        f["stage4"] = m.etapa_dino(f, None if fd is None else m.fus_cod(fd["P4"]))
    else:
        f["stage4"] = m.evit.backbone.stages[3](f["stage3"] + m.fus_cod(fd["P4"]))
    g = dict(f) if fd is None else {**f, **{c: f[c] + m.fus[c](fd[d]) for c, d in m.pares}}
    g["stage_final"] = f["stage4"]
    return rgbd.salida(m.evit.head, g)


def logit(n=64):
    datos = nyuv2.cache("test")
    idx = muestra(n, len(datos["rgb"]))
    guardar, tabla = {}, {}
    for exp, lr in (("E11", 0.003), ("E11daS", 0.001), ("E11daB", 0.001), ("E1aB", 0.001)):
        m = modelo(exp, lr)
        for p in m.parameters():
            p.requires_grad_(False)
        ac, centro = Acumulador(), {}
        peor = 0.0
        for i in idx:
            x = entrada_color(datos["rgb"][i]).requires_grad_(True)
            p, v = profundidad(datos["prof"][i])
            xd = rgbd.entrada_defm(p, v).requires_grad_(True)
            lg = adelante(m, x, xd)
            with torch.no_grad():                                   # tiene que ser la misma red
                peor = max(peor, float((lg - m(x, p, v)).abs().max()))
            cy, cx = lg.shape[-2] // 2, lg.shape[-1] // 2
            s = lg[0, lg[0, :, cy, cx].argmax(), cy, cx]
            centro["color"] = centro["profundidad"] = centro_de(lg)
            ac.sumar("color", s, x, m.defm is not None)
            if m.defm is not None:
                ac.sumar("profundidad", s, xd, False)
        print(f"  {exp}: diferencia máxima con `forward` {peor:.1e}")
        assert peor < 1e-2, exp
        ac.mapas(f"{exp} logit", centro, guardar, tabla)
        del m
    escribir("logit.json", {"imagenes": n, "mapas": tabla, "que": "logit de la clase predicha en la celda central; semilla 0; profundidad "
                                                                "completa; gradiente respecto al color normalizado y a la entrada de DeFM"})
    np.savez_compressed(SALIDA / "logit.npz", **guardar)


# ------------------------------------------------------------------------------------------------------ aporte
@torch.no_grad()
def aporte():
    datos = nyuv2.cache("test")
    m = modelo("E11daB", 0.001)
    z = torch.zeros(1, 1, 480, 640, device=E.DEV)
    fs = rgbd.rasgos_defm(m.defm, z, z > 0, m.rasgos_prof)
    e0 = m.fus_cod(fs["P4"])
    R = {}
    for i in range(len(datos["rgb"])):
        f = m.color(entrada_color(datos["rgb"][i]), 3)
        tok = f["tokens3"][:, 1 + m.dino.config.num_register_tokens:]
        for cond, campo in (("completa", "prof"), ("cruda", "cruda")):
            fd = rgbd.rasgos_defm(m.defm, *profundidad(datos[campo][i]), m.rasgos_prof)
            e = m.fus_cod(fd["P4"])
            R.setdefault(f"{cond}|capa 10", []).append(((e - e0).norm() / tok.norm()).item())
            f4 = m.etapa_dino(f, e)
            col = {"stage2": f["stage2"], "stage3": f["stage3"], "stage4": f4}
            for (s, d), nom in zip(m.pares, ("cabeza 1/8", "cabeza 1/16", "cabeza 1/32")):
                dif = m.fus[s](fd[d]) - m.fus[s](fs[d])
                R.setdefault(f"{cond}|{nom}", []).append((dif.norm() / col[s].norm()).item())
    for k, v in R.items():
        print(f"  {k:22s} media {np.mean(v):.3f}   p5 {np.percentile(v, 5):.3f}   p95 {np.percentile(v, 95):.3f}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA / "aporte.npz", **{k: np.array(v, np.float32) for k, v in R.items()})


def main():
    partes = sys.argv[1:] or PARTES
    assert set(partes) <= set(PARTES), PARTES
    for p in partes:
        t0 = time.time()
        print(f"== {p}", flush=True)
        globals()[p]()
        if E.DEV == "cuda":
            torch.cuda.empty_cache()
        print(f"   {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
