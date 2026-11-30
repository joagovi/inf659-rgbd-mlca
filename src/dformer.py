# -*- coding: utf-8 -*-
"""DFormer (Yin et al., ICLR 2024) en PyTorch puro, para evaluar sus pesos de NYUv2 con nuestras condiciones (D-10).

Adaptación de `models/encoders/DFormer.py`, `models/decoders/ham_head.py` y `models/builder.py` del repositorio
oficial (github.com/VCIP-RGBD/DFormer, commit e327300, licencia MIT; aviso al final del docstring), sin mmcv ni
mmengine: `ConvModule` es conv 1×1 + BN + ReLU con los mismos nombres de parámetros, y el DropPath (la identidad al
evaluar) no está. Los parámetros se llaman como en el checkpoint, que carga sin renombrar nada (`cargar_dformer`).

Lo que la red espera, tal como lo prepara su código para NYUv2 (`utils/dataloader/`):

- color en orden **BGR** (lo lee `cv2.imread` y no lo convierte), normalizado con la media y la desviación de
  ImageNet en el orden RGB habitual: 0.485 y 0.229 para el canal B;
- profundidad como imagen de 8 bits: la rellenada pasada por `plt.imsave(cmap='Greys_r')` (README del
  repositorio), que normaliza cada imagen con su mínimo y su máximo; se lee en gris y se normaliza con media 0.48
  y desviación 0.28. La red usa un solo canal.

Dos cosas del original que aquí se fijan:

- La cabeza (Hamburger) factoriza los rasgos con NMF partiendo de bases aleatorias en cada pasada (`torch.rand`).
  Con `generador`, salen de un generador con semilla y la salida es determinista.
- El checkpoint trae `backbone.norm0..3` (LayerNorm de salida) que el código oficial no aplica y que valen la
  identidad (pesos 1, sesgos 0: nunca se entrenaron); `cargar_dformer` lo comprueba y las descarta.

`DFormerRGBD` envuelve la red con la firma de nuestros modelos, `modelo(rgb normalizado, profundidad en m,
validez)`, para evaluarla con `entrenar_rgbd.evaluar` en las mismas condiciones (`rgbd.condicion`).

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.

Aviso de la licencia del código adaptado:

    MIT License

    Copyright (c) 2023 VCIP-RGBD

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without
    limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
    Software, and to permit persons to whom the Software is furnished to do so, subject to the following
    conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial
    portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
    TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
    CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import efficientvit_seg as S
import procedencia as P

RAIZ = Path(__file__).resolve().parents[1]
PESOS = {"T": RAIZ / "third_party" / "dformer_pesos" / "NYUv2_DFormer_Tiny.pth"}   # RGBD_DFORMER_PESOS la cambia
# SHA-256 de NYUv2_DFormer_Tiny.pth descargado el 2026-11-03 (Google Drive del README; época 368)
SHA256 = {"T": "d3a717128a16a77e742e42a5c5de5fa563bcc38dce37a21ec78714ddb3445c24"}
# dims y depths de `DFormer_Tiny` ... `DFormer_Large`; las cuatro comparten mlp_ratios, num_heads y windows
VARIANTES = {"T": ((32, 64, 128, 256), (3, 3, 5, 2)), "S": ((64, 128, 256, 512), (2, 2, 4, 2)),
             "B": ((64, 128, 256, 512), (3, 3, 12, 2)), "L": ((96, 192, 288, 576), (3, 3, 12, 2))}
PROF_MEDIA, PROF_DESV = 0.48, 0.28          # `ValPre` de su cargador


# --------------------------------------------------------------------------------------------- codificador
class LayerNorm(nn.Module):
    """LayerNorm sobre el último eje (canales al final), eps 1e-6."""

    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-6)


class MLP(nn.Module):
    def __init__(self, dim, ratio):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * ratio)
        self.pos = nn.Conv2d(dim * ratio, dim * ratio, 3, padding=1, groups=dim * ratio)
        self.fc2 = nn.Linear(dim * ratio, dim)

    def forward(self, x):                                  # (B,H,W,C)
        x = self.fc1(self.norm(x)).permute(0, 3, 1, 2)
        x = (self.pos(x) + x).permute(0, 2, 3, 1)
        return self.fc2(F.gelu(x))


class Atencion(nn.Module):
    """`attention` del original. LEA: una convolución de 7×7 sobre la profundidad multiplica la mitad de los
    canales de color (`cutted_x * x_e`). GAA (si `window`): 7×7 consultas, promedios de [color, profundidad],
    atienden a todos los píxeles de color; la salida se interpola a la resolución del bloque."""

    def __init__(self, dim, cabezas, window, sin_rama_prof):
        super().__init__()
        self.cabezas, self.window, self.sin_rama_prof = cabezas, window, sin_rama_prof
        self.q = nn.Linear(dim, dim)
        self.q_cut = nn.Linear(dim, dim // 2)
        self.a = nn.Linear(dim, dim)
        self.l = nn.Linear(dim, dim)                     # noqa: E741 (nombre del checkpoint)
        self.conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.e_conv = nn.Conv2d(dim // 2, dim // 2, 7, padding=3, groups=dim // 2)
        self.e_fore = nn.Linear(dim // 2, dim // 2)
        self.e_back = nn.Linear(dim // 2, dim // 2)
        ancho = 2 * dim if window else dim // 2 * 3      # [q·a, (GAA), color × profundidad]
        self.proj = nn.Linear(ancho, dim)
        if not sin_rama_prof:
            self.proj_e = nn.Linear(ancho, dim // 2)
        if window:
            self.short_cut_linear = nn.Linear(dim // 2 * 3, dim // 2)
            self.kv = nn.Linear(dim, dim)
        self.norm = LayerNorm(dim)
        self.norm_e = LayerNorm(dim // 2)

    def forward(self, x, x_e):
        B, H, W, C = x.shape
        x, x_e = self.norm(x), self.norm_e(x_e)
        if self.window:
            atajo = torch.cat([x, x_e], 3).permute(0, 3, 1, 2)
        q, cutted_x = self.q(x), self.q_cut(x)
        x = F.gelu(self.l(x).permute(0, 3, 1, 2))
        a = self.a(self.conv(x).permute(0, 2, 3, 1))
        if self.window:
            d = C // self.cabezas // 2
            k, v = self.kv(x.permute(0, 2, 3, 1)).reshape(B, H * W, 2, self.cabezas, d).permute(2, 0, 3, 1, 4).unbind(0)
            m = self.short_cut_linear(F.adaptive_avg_pool2d(atajo, 7).permute(0, 2, 3, 1))
            m = m.reshape(B, -1, self.cabezas, d).permute(0, 2, 1, 3)
            attn = ((m * d ** -0.5) @ k.transpose(-2, -1)).softmax(-1) @ v
            attn = attn.reshape(B, self.cabezas, self.window, self.window, d).permute(0, 1, 4, 2, 3)
            attn = attn.reshape(B, C // 2, self.window, self.window)
            attn = F.interpolate(attn, (H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        x_e = self.e_back(self.e_conv(self.e_fore(x_e).permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
        x = torch.cat([q * a, attn, cutted_x * x_e] if self.window else [q * a, cutted_x * x_e], 3)
        if not self.sin_rama_prof:
            x_e = self.proj_e(x)
        return self.proj(x), x_e


class Bloque(nn.Module):
    """`Block` del original. El último bloque de la última etapa no actualiza la profundidad (`drop_depth`)."""

    def __init__(self, dim, cabezas, ratio, window, sin_rama_prof):
        super().__init__()
        self.sin_rama_prof = sin_rama_prof
        self.attn = Atencion(dim, cabezas, window, sin_rama_prof)
        self.mlp = MLP(dim, ratio)
        self.layer_scale_1 = nn.Parameter(torch.full((dim,), 1e-6))
        self.layer_scale_2 = nn.Parameter(torch.full((dim,), 1e-6))
        if not sin_rama_prof:
            self.layer_scale_1_e = nn.Parameter(torch.full((dim // 2,), 1e-6))
            self.layer_scale_2_e = nn.Parameter(torch.full((dim // 2,), 1e-6))
            self.mlp_e2 = MLP(dim // 2, ratio)

    def forward(self, x, x_e):
        y, y_e = self.attn(x, x_e)
        x = x + self.layer_scale_1 * y
        x = x + self.layer_scale_2 * self.mlp(x)
        if self.sin_rama_prof:
            return x, y_e
        x_e = x_e + self.layer_scale_1_e * y_e
        return x, x_e + self.layer_scale_2_e * self.mlp_e2(x_e)


class DFormer(nn.Module):
    """Codificador RGB-D: dos corrientes (la de profundidad con la mitad de canales) que se actualizan juntas en
    cada bloque. Devuelve los rasgos de color de las cuatro etapas (1/4 ... 1/32)."""

    def __init__(self, dims, depths, ratios=(8, 8, 4, 4), cabezas=(1, 2, 4, 8), windows=(0, 7, 7, 7)):
        super().__init__()

        def tallo(cin, c):
            return nn.Sequential(nn.Conv2d(cin, c // 2, 3, 2, 1), nn.BatchNorm2d(c // 2), nn.GELU(),
                                 nn.Conv2d(c // 2, c, 3, 2, 1), nn.BatchNorm2d(c))
        self.downsample_layers = nn.ModuleList([tallo(3, dims[0])])
        self.downsample_layers_e = nn.ModuleList([tallo(1, dims[0] // 2)])
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(nn.BatchNorm2d(dims[i]),
                                                        nn.Conv2d(dims[i], dims[i + 1], 3, 2, 1)))
            self.downsample_layers_e.append(nn.Sequential(nn.BatchNorm2d(dims[i] // 2),
                                                          nn.Conv2d(dims[i] // 2, dims[i + 1] // 2, 3, 2, 1)))
        self.stages = nn.ModuleList(nn.Sequential(*[
            Bloque(dims[i], cabezas[i], ratios[i], windows[i], sin_rama_prof=(i == 3 and j == depths[i] - 1))
            for j in range(depths[i])]) for i in range(4))

    def forward(self, x, x_e):
        x_e = x_e[:, :1]
        salidas = []
        for i in range(4):
            x = self.downsample_layers[i](x).permute(0, 2, 3, 1)
            x_e = self.downsample_layers_e[i](x_e).permute(0, 2, 3, 1)
            for bloque in self.stages[i]:
                x, x_e = bloque(x, x_e)
            x, x_e = x.permute(0, 3, 1, 2), x_e.permute(0, 3, 1, 2)
            salidas.append(x)
        return salidas


# --------------------------------------------------------------------------------------------- cabeza
class ConvModule(nn.Module):
    """Lo que la cabeza usa de `mmcv.cnn.ConvModule`: conv 1×1 (sin sesgo si hay BN), BN y ReLU opcionales. La BN
    de la cabeza tiene eps 1e-3: su `init_weight` lo fija con `bn_eps` de la configuración al construir el modelo,
    también para evaluar (`utils/eval.py`)."""

    def __init__(self, cin, cout, bn=True, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=not bn)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3) if bn else None
        self.relu = relu

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return F.relu(x) if self.relu else x


def nmf(x, generador=None, rango=64, pasos=7):
    """`NMF2D` de Hamburger tal como evalúa (S = 1, R = 64, 7 pasos, inv_t = 1). x (B,C,H,W)."""
    B, C, H, W = x.shape
    x = x.reshape(B, C, H * W)
    bases = F.normalize(torch.rand((B, C, rango), generator=generador, device=x.device, dtype=x.dtype), dim=1)
    coef = torch.bmm(x.transpose(1, 2), bases).softmax(-1)

    def coeficientes(bases, coef):
        return coef * torch.bmm(x.transpose(1, 2), bases) / (coef.bmm(bases.transpose(1, 2).bmm(bases)) + 1e-6)
    for _ in range(pasos):
        coef = coeficientes(bases, coef)
        bases = bases * torch.bmm(x, coef) / (bases.bmm(coef.transpose(1, 2).bmm(coef)) + 1e-6)
    coef = coeficientes(bases, coef)
    return torch.bmm(bases, coef.transpose(1, 2)).reshape(B, C, H, W)


class Hamburger(nn.Module):
    def __init__(self, c=512):
        super().__init__()
        self.ham_in = ConvModule(c, c, bn=False, relu=False)
        self.ham_out = ConvModule(c, c, relu=False)

    def forward(self, x, generador=None):
        return F.relu(x + self.ham_out(nmf(F.relu(self.ham_in(x)), generador)))


class LightHamHead(nn.Module):
    """Cabeza de DFormer: las etapas 2-4 llevadas a 1/8, concatenadas y comprimidas, Hamburger y clasificador.
    `salida` es su `channels` (`decoder_embed_dim`): 512 en DFormer, 1024 en DFormerv2-L; la Hamburger queda en 512."""

    def __init__(self, entradas, c=512, clases=40, salida=None):
        super().__init__()
        salida = salida or c
        self.squeeze = ConvModule(sum(entradas), c)
        self.hamburger = Hamburger(c)
        self.align = ConvModule(c, salida)
        self.conv_seg = nn.Conv2d(salida, clases, 1)

    def forward(self, rasgos, generador=None):
        rasgos = [F.interpolate(f, rasgos[0].shape[-2:], mode="bilinear", align_corners=False) for f in rasgos]
        return self.conv_seg(self.align(self.hamburger(self.squeeze(torch.cat(rasgos, 1)), generador)))


class DFormerSeg(nn.Module):
    """`EncoderDecoder` del original: logits a la resolución de la entrada (bilineal desde 1/8)."""

    def __init__(self, variante="T", clases=40):
        super().__init__()
        dims, depths = VARIANTES[variante]
        self.backbone = DFormer(dims, depths)
        self.decode_head = LightHamHead(dims[1:], clases=clases)

    def forward(self, rgb, prof, generador=None):
        lg = self.decode_head(self.backbone(rgb, prof)[1:], generador)
        return F.interpolate(lg, rgb.shape[-2:], mode="bilinear", align_corners=False)


def cargar_dformer(variante="T", pesos=None):
    """DFormer con sus pesos de NYUv2 (ruta: `pesos`, RGBD_DFORMER_PESOS o `PESOS`), en modo evaluación. Registra el
    SHA-256 en `procedencia` y falla si no es el esperado."""
    ruta = Path(pesos or os.environ.get("RGBD_DFORMER_PESOS") or PESOS[variante])
    info = P.registrar(ruta.name, ruta)
    if variante in SHA256 and info["sha256"] != SHA256[variante]:
        raise RuntimeError(f"{ruta}: SHA-256 {info['sha256']} distinto del esperado {SHA256[variante]}")
    sd = torch.load(ruta, map_location="cpu", weights_only=True)
    sd = dict(sd.get("model", sd))
    for i in range(4):                                   # LayerNorm de salida sin usar: deben ser la identidad
        w, b = sd.pop(f"backbone.norm{i}.weight", None), sd.pop(f"backbone.norm{i}.bias", None)
        if w is not None and not (torch.all(w == 1) and torch.all(b == 0)):
            raise RuntimeError(f"backbone.norm{i} no es la identidad: el código oficial no la aplica")
    red = DFormerSeg(variante)
    red.load_state_dict(sd, strict=True)
    return red.eval()


# --------------------------------------------------------------------------------------------- entradas
_LUT = {}


def lut_greys_r(dispositivo):
    """Los 256 niveles de `Greys_r` en bytes, como los escribe `plt.imsave` (R = G = B)."""
    if dispositivo not in _LUT:
        import matplotlib
        lut = matplotlib.colormaps["Greys_r"](np.arange(256), bytes=True)[:, 0]
        _LUT[dispositivo] = torch.from_numpy(lut.astype(np.float32)).to(dispositivo)
    return _LUT[dispositivo]


def codificar_profundidad(prof_m, valida, modo="validos"):
    """Profundidad (B,1,H,W) en metros y validez -> imagen de 8 bits (B,1,H,W, float 0..255) como sus PNG.

    Es `plt.imsave(cmap='Greys_r')`: x = (d − mín) / (máx − mín) en cada imagen y nivel = LUT[min(⌊256·x⌋, 255)];
    con máx = mín, todo LUT[0] = 0 (negro). `modo`:
    - «validos» (D-10, como D-01 con DeFM): mínimo y máximo solo sobre los píxeles válidos; los huecos, 0.
    - «literal»: mínimo y máximo de toda la imagen con los huecos en 0 m, como haría `plt.imsave` con la cruda.
    Sin huecos, los dos modos coinciden.
    """
    d = torch.where(valida, prof_m.float(), torch.zeros_like(prof_m, dtype=torch.float32))
    if modo == "validos":
        inf = torch.full_like(d, float("inf"))
        mn = torch.where(valida, d, inf).amin((2, 3), keepdim=True)
        mx = torch.where(valida, d, -inf).amax((2, 3), keepdim=True)
    elif modo == "literal":
        mn, mx = d.amin((2, 3), keepdim=True), d.amax((2, 3), keepdim=True)
    else:
        raise ValueError(modo)
    rango = mx - mn
    ok = torch.isfinite(rango) & (rango > 0)
    x = torch.where(ok, (d - mn) / torch.where(ok, rango, torch.ones_like(rango)), torch.zeros_like(d))
    nivel = lut_greys_r(d.device)[(x * 256).floor().clamp(0, 255).long()]
    return torch.where(valida, nivel, torch.zeros_like(nivel)) if modo == "validos" else nivel


def normalizar_profundidad(nivel):
    return (nivel / 255 - PROF_MEDIA) / PROF_DESV


def rgb_dformer(x):
    """Color normalizado como en nuestras corridas (RGB; media y desviación de ImageNet) -> entrada de DFormer: el
    mismo color en orden BGR, normalizado con la media y la desviación en el orden RGB."""
    m, s = S.MEAN.to(x.device), S.STD.to(x.device)
    return ((x * s + m).flip(1) - m) / s


class DFormerRGBD(nn.Module):
    """DFormer con la firma de nuestros modelos: `modelo(x, prof_m, valida)` -> logits (B,40,H,W).

    Corre en fp32 aunque se llame dentro de `autocast` (la NMF divide), con las bases de la NMF de un generador
    con `semilla_nmf` en cada pasada: la misma imagen en la misma posición del lote parte de las mismas bases en
    todas las condiciones."""
    fusion = "dformer"                                   # `entrenar_rgbd.evaluar` solo trata aparte «rgb»

    def __init__(self, red, codificacion="validos", semilla_nmf=0):
        super().__init__()
        self.red, self.codificacion, self.semilla_nmf = red, codificacion, semilla_nmf

    def forward(self, x, prof_m=None, valida=None):
        if prof_m is None:                               # sin profundidad: como la condición «sin»
            prof_m = torch.zeros_like(x[:, :1])
            valida = torch.zeros_like(prof_m, dtype=torch.bool)
        d = normalizar_profundidad(codificar_profundidad(prof_m, valida, self.codificacion))
        g = torch.Generator(x.device).manual_seed(self.semilla_nmf)
        with torch.autocast(x.device.type, enabled=False):
            return self.red(rgb_dformer(x.float()), d, g)
