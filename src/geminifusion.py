# -*- coding: utf-8 -*-
"""GeminiFusion (Jia et al., ICML 2024) con Swin-L de ventana 12, en PyTorch puro, para evaluar sus pesos de NYUv2 con
nuestras condiciones (D-14).

Adaptación de `models/swin_transformer.py`, `models/segformer.py` y `models/modules.py` del repositorio oficial
(github.com/JiaDingCN/GeminiFusion, commit 1f102f6, licencia MIT; construido sobre TokenFusion y Swin Transformer,
ambos MIT), sin timm, mmcv ni mmdet. Lo que solo actúa al entrenar (DropPath, Dropout, la carga de los pesos de
ImageNet) no está. Los parámetros se llaman como en el checkpoint, que carga en modo estricto quitando solo el prefijo
`module.` de DDP (`cargar_geminifusion`).

La red. Un solo Swin-L procesa el color y la profundidad (cada una como imagen de 3 canales) con los mismos pesos,
salvo las LayerNorm del tallo y de las cuatro salidas, que son propias de cada modalidad. En cada uno de los 24
bloques, después de la atención por ventanas, cada token de una modalidad atiende a dos claves: él mismo más un
«ruido» aprendido, y su par de la otra modalidad en la misma posición, con la clave modulada por un «juez de
relación» (un MLP sobre los dos tokens con softmax por canal). Es la fusión píxel a píxel de GeminiFusion, lineal en
el número de tokens. La misma cabeza de SegFormer (MLP de 256 canales) decodifica las dos ramas; la salida publicada
es su mezcla con pesos softmax(alpha) («ens»). La red devuelve las tres a 1/4 de la entrada: color, profundidad y
mezcla.

La entrada, como la prepara su código para NYUv2 (`utils/datasets.py`, `utils/augmentations_mm.py`): el color en RGB
con la media y la desviación de ImageNet; la profundidad, su PNG de 16 bits repetido en 3 canales y dividido por 255,
sin más normalización. Sus PNG son la profundidad cruda del sensor × 5000, con 0 en los huecos (comprobado contra
`rawDepths` del .mat, D-14): GeminiFusion se entrenó con la cruda, no con la rellenada. Su color y sus etiquetas son
los nuestros recortados a 468×625 (filas 6-473, columnas 7-631); su profundidad no se recortó, así que en su
entrenamiento y en su test la profundidad entra estirada sobre el recorte (hasta ~8 píxeles de desfase en los bordes).

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import procedencia as P

RAIZ = Path(__file__).resolve().parents[1]
# NYUDv2_V2/swin_large_384.pth.tar de las releases de JiaDingCN/GeminiFusion (60.2 en su README); RGBD_GEMINIFUSION_PESOS
# la cambia. SHA-256 del archivo descargado el 2026-11-06 (1 481 174 178 bytes, el tamaño que da la API de GitHub).
PESOS = RAIZ / "third_party" / "geminifusion_pesos" / "swin_large_384.pth.tar"
SHA256 = "d0ed417998f102ac78e3e2be84682e9865501f0ea40e5a833d63fc2e537ddb4f"
ESCALA_PROF = 5000 / 255           # metros -> su entrada (PNG de 16 bits con m × 5000, dividido por 255)
RECORTE = (slice(6, 474), slice(7, 632))   # su color y sus etiquetas: el nuestro recortado a 468×625
SALIDAS = ("rgb", "prof", "ens")


class Paralelo(nn.Module):
    """`ModuleParallel` y sus variantes: el mismo módulo, con los mismos pesos, aplicado a cada modalidad."""

    def __init__(self, modulo):
        super().__init__()
        self.module = modulo

    def forward(self, xs, *args):
        return [self.module(x, *args) for x in xs]


class LayerNormParalela(nn.Module):
    """Una LayerNorm propia de cada modalidad (eps 1e-6): las del tallo y las de las cuatro salidas."""

    def __init__(self, c):
        super().__init__()
        self.ln_0 = nn.LayerNorm(c, eps=1e-6)
        self.ln_1 = nn.LayerNorm(c, eps=1e-6)

    def forward(self, xs):
        return [self.ln_0(xs[0]), self.ln_1(xs[1])]


def particionar(x, v):
    """(B,H,W,C) -> ventanas (nW·B, v·v, C)."""
    B, H, W, C = x.shape
    return x.view(B, H // v, v, W // v, v, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, v * v, C)


def reunir(ventanas, v, H, W):
    """Ventanas (nW·B, v·v, C) -> (B,H,W,C)."""
    B = int(ventanas.shape[0] / (H * W / v / v))
    x = ventanas.view(B, H // v, W // v, v, v, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)


class AtencionVentana(nn.Module):
    """W-MSA / SW-MSA de Swin con sesgo de posición relativa."""

    def __init__(self, dim, v, cabezas):
        super().__init__()
        self.cabezas, self.escala = cabezas, (dim // cabezas) ** -0.5
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * v - 1) ** 2, cabezas))
        c = torch.stack(torch.meshgrid(torch.arange(v), torch.arange(v), indexing="ij")).flatten(1)
        r = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0) + (v - 1)
        self.register_buffer("relative_position_index", r[..., 0] * (2 * v - 1) + r[..., 1])
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mascara=None):
        B_, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B_, N, 3, self.cabezas, C // self.cabezas).permute(2, 0, 3, 1, 4)
        a = (q * self.escala) @ k.transpose(-2, -1)
        sesgo = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N, N, -1)
        a = a + sesgo.permute(2, 0, 1).unsqueeze(0)
        if mascara is not None:
            nW = mascara.shape[0]
            a = (a.view(B_ // nW, nW, self.cabezas, N, N) + mascara[None, :, None]).view(-1, self.cabezas, N, N)
        return self.proj((a.softmax(-1) @ v).transpose(1, 2).reshape(B_, N, C))


class MlpParalelo(nn.Module):
    def __init__(self, dim, oculta):
        super().__init__()
        self.fc1 = Paralelo(nn.Linear(dim, oculta))
        self.fc2 = Paralelo(nn.Linear(oculta, dim))

    def forward(self, xs):
        return self.fc2([F.gelu(x) for x in self.fc1(xs)])


class Mlp2(nn.Module):
    """`Mlp_2` del juez de relación (una sola modalidad)."""

    def __init__(self, entrada, oculta, salida):
        super().__init__()
        self.fc1 = nn.Linear(entrada, oculta)
        self.fc2 = nn.Linear(oculta, salida)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class BloqueGemini(nn.Module):
    """`SwinTransformerBlock` de GeminiFusion: atención por ventanas de cada modalidad (pesos compartidos), fusión
    píxel a píxel entre modalidades y MLP."""

    def __init__(self, dim, cabezas, v, desplazamiento):
        super().__init__()
        self.v, self.desp = v, desplazamiento
        self.norm1 = Paralelo(nn.LayerNorm(dim))
        self.attn = Paralelo(AtencionVentana(dim, v, cabezas))
        self.norm2 = Paralelo(nn.LayerNorm(dim))
        self.mlp = MlpParalelo(dim, 4 * dim)
        self.cross_attn_0_to_1 = nn.MultiheadAttention(dim, 8)
        self.cross_attn_1_to_0 = nn.MultiheadAttention(dim, 8)
        self.relation_judger = nn.Sequential(Mlp2(2 * dim, dim, dim), nn.Softmax(dim=-1))
        self.k_noise = nn.Embedding(2, dim)
        self.v_noise = nn.Embedding(2, dim)

    def fusion(self, a, b, i, atencion):
        """Cada token de `a` atiende a dos claves, [a + ruido_k, a · juez(a, b)], con valores [a + ruido_v, b].
        Su código recorre el lote imagen por imagen y pasa los tokens de una imagen como el «lote» de
        `nn.MultiheadAttention` (secuencia de largo 1, 2 claves). Aquí se hace la misma cuenta con los pesos de ese
        módulo, para todos los tokens del lote a la vez: con lote 4, la `nn.MultiheadAttention` de PyTorch 2.5 falla
        en la GPU (demasiados «lotes» para su núcleo). `tests/test_geminifusion.py` la compara con su bucle."""
        B, L, C = a.shape
        h = atencion.num_heads
        q, b = a.reshape(B * L, C), b.reshape(B * L, C)
        rel = self.relation_judger(torch.cat([q, b], -1))
        Wq, Wk, Wv = atencion.in_proj_weight.chunk(3)
        bq, bk, bv = atencion.in_proj_bias.chunk(3)
        cabezas = lambda t: t.view(-1, h, C // h)                                   # noqa: E731
        qp = cabezas(F.linear(q, Wq, bq)) * (C // h) ** -0.5
        k0, k1 = cabezas(F.linear(self.k_noise.weight[i] + q, Wk, bk)), cabezas(F.linear(q * rel, Wk, bk))
        v0, v1 = cabezas(F.linear(self.v_noise.weight[i] + q, Wv, bv)), cabezas(F.linear(b, Wv, bv))
        w = torch.stack([(qp * k0).sum(-1), (qp * k1).sum(-1)]).softmax(0)[..., None]   # (2, N, h, 1)
        return a + atencion.out_proj((w[0] * v0 + w[1] * v1).reshape(-1, C)).reshape(B, L, C)

    def forward(self, xs, H, W, mascara):
        B, L, C = xs[0].shape
        atajo = xs
        xs = [x.view(B, H, W, C) for x in self.norm1(xs)]
        pr, pb = (self.v - W % self.v) % self.v, (self.v - H % self.v) % self.v
        xs = [F.pad(x, (0, 0, 0, pr, 0, pb)) for x in xs]
        Hp, Wp = xs[0].shape[1:3]
        if self.desp:
            xs = [torch.roll(x, (-self.desp, -self.desp), (1, 2)) for x in xs]
        ys = self.attn([particionar(x, self.v) for x in xs], mascara if self.desp else None)
        ys = [reunir(y, self.v, Hp, Wp) for y in ys]
        if self.desp:
            ys = [torch.roll(y, (self.desp, self.desp), (1, 2)) for y in ys]
        ys = [y[:, :H, :W].reshape(B, H * W, C) for y in ys]
        f0 = self.fusion(ys[0], ys[1], 0, self.cross_attn_0_to_1)       # las dos, desde los tokens sin fusionar
        f1 = self.fusion(ys[1], ys[0], 1, self.cross_attn_1_to_0)
        xs = [s + f for s, f in zip(atajo, (f0, f1))]
        return [x + m for x, m in zip(xs, self.mlp(self.norm2(xs)))]


class Fusionar(nn.Module):
    """`PatchMerging`: 2×2 tokens -> 1, con el doble de canales."""

    def __init__(self, dim):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        if H % 2 or W % 2:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.reduction(self.norm(x.view(B, -1, 4 * C)))


class Etapa(nn.Module):
    """`BasicLayer`: bloques alternando ventanas fijas y desplazadas, y la reducción al final (salvo la última)."""

    def __init__(self, dim, profundidad, cabezas, v, reducir):
        super().__init__()
        self.v = v
        self.blocks = nn.ModuleList([BloqueGemini(dim, cabezas, v, 0 if i % 2 == 0 else v // 2)
                                     for i in range(profundidad)])
        self.downsample = Paralelo(Fusionar(dim)) if reducir else None

    def mascara(self, H, W, dispositivo):
        """Máscara de la atención con ventanas desplazadas (−100 entre regiones distintas), como la de Swin."""
        v, s = self.v, self.v // 2
        Hp, Wp = math.ceil(H / v) * v, math.ceil(W / v) * v
        m = torch.zeros(1, Hp, Wp, 1, device=dispositivo)
        cortes = (slice(0, -v), slice(-v, -s), slice(-s, None))
        n = 0
        for h in cortes:
            for w in cortes:
                m[:, h, w, :] = n
                n += 1
        mw = particionar(m, v).squeeze(-1)
        a = mw[:, None, :] - mw[:, :, None]
        return a.masked_fill(a != 0, -100.0).masked_fill(a == 0, 0.0)

    def forward(self, xs, H, W):
        m = self.mascara(H, W, xs[0].device)
        for b in self.blocks:
            xs = b(xs, H, W, m)
        if self.downsample is None:
            return xs, H, W, xs, H, W
        return xs, H, W, self.downsample(xs, H, W), (H + 1) // 2, (W + 1) // 2


class Tallo(nn.Module):
    """`PatchEmbed`: convolución 4×4 de paso 4 (compartida) y LayerNorm propia de cada modalidad."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.proj = Paralelo(nn.Conv2d(3, dim, 4, 4))
        self.norm = LayerNormParalela(dim)

    def forward(self, xs):
        assert xs[0].shape[-1] % 4 == 0 and xs[0].shape[-2] % 4 == 0, "lados múltiplos de 4 (su relleno no funciona)"
        xs = self.proj(xs)
        h, w = xs[0].shape[2:]
        xs = self.norm([x.flatten(2).transpose(1, 2) for x in xs])
        return [x.transpose(1, 2).view(-1, self.dim, h, w) for x in xs]


class Swin(nn.Module):
    """`SwinTransformer` de GeminiFusion: salidas de las 4 etapas de cada modalidad, con su LayerNorm."""

    def __init__(self, dim=192, profundidades=(2, 2, 18, 2), cabezas=(6, 12, 24, 48), v=12):
        super().__init__()
        self.patch_embed = Tallo(dim)
        self.layers = nn.ModuleList([Etapa(dim * 2 ** i, p, c, v, i < 3)
                                     for i, (p, c) in enumerate(zip(profundidades, cabezas))])
        self.num_features = [dim * 2 ** i for i in range(4)]
        for i, c in enumerate(self.num_features):
            self.add_module(f"norm{i}", LayerNormParalela(c))

    def forward(self, xs):
        xs = self.patch_embed(xs)
        Wh, Ww = xs[0].shape[2:]
        xs = [x.flatten(2).transpose(1, 2) for x in xs]
        salidas = []
        for i, etapa in enumerate(self.layers):
            xo, H, W, xs, Wh, Ww = etapa(xs, Wh, Ww)
            xo = getattr(self, f"norm{i}")(xo)
            salidas.append([x.view(-1, H, W, self.num_features[i]).permute(0, 3, 1, 2).contiguous() for x in xo])
        return [s[0] for s in salidas], [s[1] for s in salidas]


class Codificador(nn.Module):
    """`TransformerBackbone` (solo para que los nombres sean `encoder.body.*`)."""

    def __init__(self, **cfg):
        super().__init__()
        self.body = Swin(**cfg)

    def forward(self, xs):
        return self.body(xs)


class MLP(nn.Module):
    def __init__(self, entrada, salida):
        super().__init__()
        self.proj = nn.Linear(entrada, salida)

    def forward(self, x):
        return self.proj(x.flatten(2).transpose(1, 2))


class ConvBNReLU(nn.Module):
    """`ConvModule` de mmcv con BN: convolución 1×1 sin sesgo, BatchNorm y ReLU."""

    def __init__(self, entrada, salida):
        super().__init__()
        self.conv = nn.Conv2d(entrada, salida, 1, bias=False)
        self.bn = nn.BatchNorm2d(salida)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class CabezaSegFormer(nn.Module):
    """`SegFormerHead`: cada escala a 256 canales con una lineal, todo a 1/4, fusión 1×1 y clasificador."""

    def __init__(self, canales=(192, 384, 768, 1536), emb=256, clases=40):
        super().__init__()
        for i, c in zip((4, 3, 2, 1), canales[::-1]):
            setattr(self, f"linear_c{i}", MLP(c, emb))
        self.linear_fuse = ConvBNReLU(4 * emb, emb)
        self.linear_pred = nn.Conv2d(emb, clases, 1)

    def forward(self, cs):
        n, _, h, w = cs[0].shape
        partes = []
        for i in (4, 3, 2, 1):
            c = cs[i - 1]
            t = getattr(self, f"linear_c{i}")(c).permute(0, 2, 1).reshape(n, -1, *c.shape[2:])
            partes.append(t if i == 1 else F.interpolate(t, (h, w), mode="bilinear", align_corners=False))
        return self.linear_pred(self.linear_fuse(torch.cat(partes, 1)))


class GeminiFusion(nn.Module):
    """`WeTr` con `swin_large_window12`: (rgb normalizado, profundidad en su escala), ambos (B,3,H,W) con H y W
    múltiplos de 4 -> logits (color, profundidad, mezcla), cada uno (B,40,H/4,W/4). `cfg` (dim, profundidades,
    cabezas, v) solo cambia en las pruebas, para armar una red chica."""

    def __init__(self, clases=40, **cfg):
        super().__init__()
        self.encoder = Codificador(**cfg)
        dim = cfg.get("dim", 192)
        self.decoder = CabezaSegFormer(tuple(dim * 2 ** i for i in range(4)), clases=clases)
        self.alpha = nn.Parameter(torch.ones(2))

    def forward(self, rgb, prof):
        f_rgb, f_prof = self.encoder([rgb, prof])
        a, b = self.decoder(f_rgb), self.decoder(f_prof)
        w = self.alpha.softmax(0)
        return a, b, w[0] * a + w[1] * b


def profundidad_entrada(prof_m, valida):
    """Profundidad (B,1,H,W) en metros y su validez -> su entrada (B,3,H,W): m × 5000 / 255, 0 en los huecos."""
    return ((prof_m * valida).float() * ESCALA_PROF).expand(-1, 3, -1, -1).contiguous()


class GeminiFusionRGBD(nn.Module):
    """GeminiFusion con la firma de nuestros modelos: `modelo(x, prof_m, valida)` -> logits (B,40,H/4,W/4) de la
    salida elegida: «ens» (la publicada), «rgb» o «prof» (las de cada rama). La profundidad entra como en su
    entrenamiento: metros × 5000 / 255, con 0 en los huecos (los de `valida`). Sin profundidad, toda en 0, como un
    hueco que cubre la imagen. Corre en fp32 aunque se llame dentro de `autocast`."""
    fusion = "geminifusion"                              # `entrenar_rgbd.evaluar` solo trata aparte «rgb»

    def __init__(self, red, salida="ens"):
        super().__init__()
        assert salida in SALIDAS
        self.red, self.salida = red, salida

    def forward(self, x, prof_m=None, valida=None):
        if prof_m is None:
            prof_m = torch.zeros_like(x[:, :1])
            valida = torch.zeros_like(prof_m, dtype=torch.bool)
        with torch.autocast(x.device.type, enabled=False):
            return self.red(x.float(), profundidad_entrada(prof_m, valida))[SALIDAS.index(self.salida)]


def cargar_geminifusion(pesos=None):
    """GeminiFusion Swin-L-384 con sus pesos de NYUv2 (ruta: `pesos`, RGBD_GEMINIFUSION_PESOS o `PESOS`), en modo
    evaluación. Registra el SHA-256 en `procedencia` y falla si no es el esperado. El checkpoint solo trae tensores
    y un OrderedDict (revisado con `pickletools` antes de cargarlo): se lee con `weights_only=True`."""
    ruta = Path(pesos or os.environ.get("RGBD_GEMINIFUSION_PESOS") or PESOS)
    info = P.registrar(ruta.name, ruta)
    if info["sha256"] != SHA256:
        raise RuntimeError(f"{ruta}: SHA-256 {info['sha256']} distinto del esperado {SHA256}")
    ck = torch.load(ruta, map_location="cpu", weights_only=True)
    sd = ck.get("segmenter", ck)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    red = GeminiFusion()
    red.load_state_dict(sd, strict=True)
    return red.eval()
