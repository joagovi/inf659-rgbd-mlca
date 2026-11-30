# -*- coding: utf-8 -*-
"""DFormerv2 (Yin et al., CVPR 2025) en PyTorch puro, para evaluar sus pesos de NYUv2 con nuestras condiciones (D-11).

Adaptación de `models/encoders/DFormerv2.py` y `models/builder.py` del repositorio oficial
(github.com/VCIP-RGBD/DFormer, commit e327300, licencia MIT; el aviso está en `dformer.py`), sin timm ni mmengine:
el DropPath (la identidad al evaluar) no está y las SyncBatchNorm son BatchNorm2d (en evaluación son lo mismo). Los
parámetros se llaman como en el checkpoint, que carga sin renombrar nada (`cargar_dformerv2`). La cabeza es la de
DFormer (`dformer.LightHamHead`), con `channels` 1024 (`decoder_embed_dim` de `DFormerv2_L.py`).

A diferencia de DFormer, la profundidad no entra como imagen: el tallo y los bloques son solo de color. En cada
bloque, la profundidad (un canal, ya normalizado como en DFormer, interpolada a la resolución del bloque) arma un
sesgo de la atención: a la logit de cada par de posiciones se le suma
w0 · decay · |distancia en la grilla| + w1 · decay · |d_i − d_j|, con decay < 0 por cabeza y w0, w1 aprendidos.
En las etapas 1-3 la atención va por filas y luego por columnas (`Decomposed_GSA`); en la 4, entre todas las
posiciones (`Full_GSA`). Con la profundidad constante (por ejemplo, toda en 0) el término de profundidad es 0 y
queda solo el de posición.

La entrada (color BGR, profundidad 8 bits de `Greys_r` normalizada con 0.48 y 0.28) es la de DFormer
(`utils/dataloader/dataloader.py` no distingue entre versiones), así que se reutilizan `dformer.rgb_dformer`,
`dformer.codificar_profundidad` y `dformer.DFormerRGBD`.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import dformer as D
import procedencia as P

RAIZ = Path(__file__).resolve().parents[1]
PESOS = {"L": RAIZ / "third_party" / "dformerv2_pesos" / "DFormerv2_Large_NYU.pth"}  # RGBD_DFORMERV2_PESOS la cambia
# SHA-256 de DFormerv2_Large_NYU.pth descargado el 2026-11-04 (huggingface.co/bbynku/DFormerv2, coincide con su LFS)
SHA256 = {"L": "eb51f267caf19f2f4c6c85d25aea723e2f99e72e47187dd46a90b4cc9d86cdd3"}
# `DFormerv2_S/B/L`: embed_dims, depths, num_heads, heads_ranges, layerscales; mlp_ratios (4, 4, 3, 3) e
# init_values 2 en las tres
VARIANTES = {"S": ((64, 128, 256, 512), (3, 4, 18, 4), (4, 4, 8, 16), (4, 4, 6, 6), (False,) * 4),
             "B": ((80, 160, 320, 512), (4, 8, 25, 8), (5, 5, 10, 16), (5, 5, 6, 6), (False, False, True, True)),
             "L": ((112, 224, 448, 640), (4, 8, 25, 8), (7, 7, 14, 20), (6, 6, 6, 6), (False, False, True, True))}
SALIDA_CABEZA = {"S": 512, "B": 512, "L": 1024}      # `decoder_embed_dim` de local_configs/NYUDepthv2/DFormerv2_*.py


class DWConv2d(nn.Module):
    """Convolución por canal sobre (B,H,W,C)."""

    def __init__(self, dim, k, p):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, k, 1, p, groups=dim)

    def forward(self, x):
        return self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class PatchEmbed(nn.Module):
    """Tallo de color: cuatro convoluciones 3×3 (dos con paso 2) -> 1/4, (B,H,W,C)."""

    def __init__(self, c):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(3, c // 2, 3, 2, 1), nn.BatchNorm2d(c // 2), nn.GELU(),
                                  nn.Conv2d(c // 2, c // 2, 3, 1, 1), nn.BatchNorm2d(c // 2), nn.GELU(),
                                  nn.Conv2d(c // 2, c, 3, 2, 1), nn.BatchNorm2d(c), nn.GELU(),
                                  nn.Conv2d(c, c, 3, 1, 1), nn.BatchNorm2d(c))

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class PatchMerging(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.reduction = nn.Conv2d(dim, out_dim, 3, 2, 1)
        self.norm = nn.BatchNorm2d(out_dim)

    def forward(self, x):
        return self.norm(self.reduction(x.permute(0, 3, 1, 2))).permute(0, 2, 3, 1)


def angle_transform(x, sin, cos):
    """Rotación tipo RoPE con el índice lineal de cada posición (no depende de la profundidad)."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    return x * cos + torch.stack([-x2, x1], -1).flatten(-2) * sin


class GeoPriorGen(nn.Module):
    """El sesgo geométrico del bloque: posición (|Δfila| + |Δcolumna|) y profundidad (|Δd|), cada uno por el
    decaimiento de cada cabeza y por un peso aprendido (`weight[0]`, `weight[1]`)."""

    def __init__(self, dim, cabezas, init_value, heads_range):
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, dim // cabezas // 2))
        self.weight = nn.Parameter(torch.ones(2, 1, 1, 1))
        self.register_buffer("angle", angle.unsqueeze(-1).repeat(1, 2).flatten())
        self.register_buffer("decay", torch.log(1 - 2 ** (-init_value - heads_range * torch.arange(
            cabezas, dtype=torch.float) / cabezas)))

    def decaimiento_1d(self, n):
        i = torch.arange(n).to(self.decay)
        return (i[:, None] - i[None, :]).abs() * self.decay[:, None, None]             # (n_cab, n, n)

    def forward(self, hw, prof, dividida):
        H, W = hw
        prof = F.interpolate(prof, size=hw, mode="bilinear", align_corners=False)      # (B,1,H,W)
        i = torch.arange(H * W).to(self.decay)
        sin = torch.sin(i[:, None] * self.angle[None, :]).reshape(H, W, -1)
        cos = torch.cos(i[:, None] * self.angle[None, :]).reshape(H, W, -1)
        dec = self.decay[:, None, None, None]
        if dividida:
            # por columna (W) entre filas (H×H) y por fila (H) entre columnas (W×W): (B, n_cab, ·, n, n)
            pt = prof.transpose(-2, -1)
            d_h = (pt[..., :, None] - pt[..., None, :]).abs() * dec
            d_w = (prof[..., :, None] - prof[..., None, :]).abs() * dec
            m_h = self.weight[0] * self.decaimiento_1d(H).unsqueeze(0).unsqueeze(2) + self.weight[1] * d_h
            m_w = self.weight[0] * self.decaimiento_1d(W).unsqueeze(0).unsqueeze(2) + self.weight[1] * d_w
            return (sin, cos), (m_h, m_w)
        g = torch.stack(torch.meshgrid(torch.arange(H).to(self.decay), torch.arange(W).to(self.decay),
                                       indexing="ij"), -1).reshape(H * W, 2)
        m_pos = (g[:, None, :] - g[None, :, :]).abs().sum(-1) * self.decay[:, None, None]  # (n_cab, HW, HW)
        p = prof.reshape(prof.shape[0], H * W)
        m_prof = (p[:, :, None] - p[:, None, :]).abs().unsqueeze(1) * self.decay[None, :, None, None]
        return (sin, cos), self.weight[0] * m_pos + self.weight[1] * m_prof


class GSA(nn.Module):
    """Atención con el sesgo geométrico: `Decomposed_GSA` (filas y luego columnas) o `Full_GSA` (todas)."""

    def __init__(self, dim, cabezas, dividida):
        super().__init__()
        self.cabezas, self.dividida = cabezas, dividida
        self.escala = (dim // cabezas) ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.lepe = DWConv2d(dim, 5, 2)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, geo):
        B, H, W, _ = x.shape
        (sin, cos), mask = geo
        q, k, v = self.q_proj(x), self.k_proj(x) * self.escala, self.v_proj(x)
        lepe = self.lepe(v)
        q = q.view(B, H, W, self.cabezas, -1).permute(0, 3, 1, 2, 4)                   # (B, n, H, W, d)
        k = k.view(B, H, W, self.cabezas, -1).permute(0, 3, 1, 2, 4)
        qr, kr = angle_transform(q, sin, cos), angle_transform(k, sin, cos)
        if self.dividida:
            m_h, m_w = mask
            v = v.reshape(B, H, W, self.cabezas, -1).permute(0, 1, 3, 2, 4)             # (B, H, n, W, d)
            a = qr.transpose(1, 2) @ kr.transpose(1, 2).transpose(-1, -2)               # por fila: (B,H,n,W,W)
            v = (a + m_w.transpose(1, 2)).softmax(-1) @ v
            qh, kh = qr.permute(0, 3, 1, 2, 4), kr.permute(0, 3, 1, 2, 4)              # (B, W, n, H, d)
            a = qh @ kh.transpose(-1, -2)                                              # por columna: (B,W,n,H,H)
            out = (a + m_h.transpose(1, 2)).softmax(-1) @ v.permute(0, 3, 2, 1, 4)
            out = out.permute(0, 3, 1, 2, 4).flatten(-2, -1)                           # (B, H, W, C)
        else:
            qr, kr = qr.flatten(2, 3), kr.flatten(2, 3)
            vr = v.reshape(B, H, W, self.cabezas, -1).permute(0, 3, 1, 2, 4).flatten(2, 3)
            out = ((qr @ kr.transpose(-1, -2) + mask).softmax(-1) @ vr).transpose(1, 2).reshape(B, H, W, -1)
        return self.out_proj(out + lepe)


class FFN(nn.Module):
    def __init__(self, dim, oculta):
        super().__init__()
        self.fc1 = nn.Linear(dim, oculta)
        self.fc2 = nn.Linear(oculta, dim)
        self.dwconv = DWConv2d(oculta, 3, 1)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        return self.fc2(x + self.dwconv(x))


class Bloque(nn.Module):
    """`RGBD_Block`: posición por convolución, atención con el sesgo geométrico y FFN (con LayerScale en las
    etapas 3 y 4 de B y L)."""

    def __init__(self, dim, cabezas, oculta, dividida, layerscale, init_value, heads_range):
        super().__init__()
        self.layerscale, self.dividida = layerscale, dividida
        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.layer_norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.Attention = GSA(dim, cabezas, dividida)
        self.ffn = FFN(dim, oculta)
        self.cnn_pos_encode = DWConv2d(dim, 3, 1)
        self.Geo = GeoPriorGen(dim, cabezas, init_value, heads_range)
        if layerscale:
            self.gamma_1 = nn.Parameter(torch.full((1, 1, 1, dim), 1e-6))
            self.gamma_2 = nn.Parameter(torch.full((1, 1, 1, dim), 1e-6))

    def forward(self, x, prof):
        x = x + self.cnn_pos_encode(x)
        geo = self.Geo(x.shape[1:3], prof, self.dividida)
        y = self.Attention(self.layer_norm1(x), geo)
        x = x + (self.gamma_1 * y if self.layerscale else y)
        y = self.ffn(self.layer_norm2(x))
        return x + (self.gamma_2 * y if self.layerscale else y)


class Etapa(nn.Module):
    def __init__(self, dim, out_dim, n, cabezas, oculta, dividida, layerscale, heads_range, init_value=2):
        super().__init__()
        self.blocks = nn.ModuleList(Bloque(dim, cabezas, oculta, dividida, layerscale, init_value, heads_range)
                                    for _ in range(n))
        self.downsample = PatchMerging(dim, out_dim) if out_dim else None


class DFormerv2(nn.Module):
    """Codificador: tallo de color y cuatro etapas (1/4 ... 1/32). Devuelve los rasgos de las cuatro etapas, las
    tres últimas con su LayerNorm de salida (`extra_norms`, eps 1e-5)."""

    def __init__(self, dims, depths, cabezas, rangos, layerscales, ratios=(4, 4, 3, 3)):
        super().__init__()
        self.patch_embed = PatchEmbed(dims[0])
        self.layers = nn.ModuleList(
            Etapa(dims[i], dims[i + 1] if i < 3 else None, depths[i], cabezas[i], int(ratios[i] * dims[i]),
                  dividida=(i != 3), layerscale=layerscales[i], heads_range=rangos[i]) for i in range(4))
        self.extra_norms = nn.ModuleList(nn.LayerNorm(dims[i + 1]) for i in range(3))

    def forward(self, x, prof):
        x, prof = self.patch_embed(x), prof[:, :1]
        salidas = []
        for i, etapa in enumerate(self.layers):
            for bloque in etapa.blocks:
                x = bloque(x, prof)
            salidas.append((self.extra_norms[i - 1](x) if i else x).permute(0, 3, 1, 2))
            if etapa.downsample is not None:
                x = etapa.downsample(x)
        return salidas


class DFormerv2Seg(nn.Module):
    """`EncoderDecoder` del original: logits a la resolución de la entrada (bilineal desde 1/8)."""

    def __init__(self, variante="L", clases=40):
        super().__init__()
        dims, depths, cabezas, rangos, layerscales = VARIANTES[variante]
        self.backbone = DFormerv2(dims, depths, cabezas, rangos, layerscales)
        self.decode_head = D.LightHamHead(dims[1:], clases=clases, salida=SALIDA_CABEZA[variante])

    def forward(self, rgb, prof, generador=None):
        lg = self.decode_head(self.backbone(rgb, prof)[1:], generador)
        return F.interpolate(lg, rgb.shape[-2:], mode="bilinear", align_corners=False)


def cargar_dformerv2(variante="L", pesos=None):
    """DFormerv2 con sus pesos de NYUv2 (ruta: `pesos`, RGBD_DFORMERV2_PESOS o `PESOS`), en modo evaluación. Registra
    el SHA-256 en `procedencia` y falla si no es el esperado."""
    ruta = Path(pesos or os.environ.get("RGBD_DFORMERV2_PESOS") or PESOS[variante])
    info = P.registrar(ruta.name, ruta)
    if variante in SHA256 and info["sha256"] != SHA256[variante]:
        raise RuntimeError(f"{ruta}: SHA-256 {info['sha256']} distinto del esperado {SHA256[variante]}")
    sd = torch.load(ruta, map_location="cpu", weights_only=True)
    sd = dict(sd.get("state_dict", sd.get("model", sd)))
    red = DFormerv2Seg(variante)
    red.load_state_dict(sd, strict=True)
    return red.eval()
