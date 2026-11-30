# -*- coding: utf-8 -*-
"""D-18: aumento fotométrico del color al entrenar, el `PhotoMetricDistortion` de MMSegmentation con sus valores por
omisión (el que usa SegFormer para entrenar), en la GPU y por lotes:
https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/datasets/transforms/transforms.py

Por muestra y en este orden, cada paso con probabilidad 0.5:
1. brillo: x + δ, δ ~ U(−32, 32) sobre 0-255;
2. contraste, si `modo` = 1: x · a, a ~ U(0.5, 1.5) (MMSeg multiplica, no acerca a la media);
3. saturación: S · s en HSV, s ~ U(0.5, 1.5);
4. tono: H + k unidades de la escala 0-180 de OpenCV (2° cada una), k entero en [−18, 18];
5. contraste, si `modo` = 0.
Cada paso recorta a [0, 255]. A diferencia de MMSeg, no se redondea a 8 bits entre pasos, y saturación y tono
comparten una sola conversión a HSV (sin redondeo, da lo mismo que convertir dos veces).

No hay ruido, desenfoque ni sombras: en D-17 esas degradaciones quedan como no vistas.

Los números al azar salen de un generador propio, siempre los mismos por lote (9 por muestra, se apliquen o no los
pasos): E11da y E11dda reciben el mismo aumento, y nada más del entrenamiento cambia.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import torch

BRILLO = 32.0
CONTRASTE = (0.5, 1.5)
SATURACION = (0.5, 1.5)
TONO = 18                       # unidades de OpenCV (0-180): ±36°
N_ALEATORIOS = 9


def rgb_a_hsv(x):
    """(B,3,H,W) en [0, 1] -> H, S, V en [0, 1] (H en vueltas, como colorsys y skimage)."""
    r, g, b = x.unbind(1)
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    delta = maxc - minc
    s = torch.where(maxc > 0, delta / maxc.clamp_min(1e-12), torch.zeros_like(maxc))
    d = delta.clamp_min(1e-12)
    h = torch.where(maxc == r, (g - b) / d, torch.where(maxc == g, 2 + (b - r) / d, 4 + (r - g) / d))
    h = torch.where(delta > 0, torch.remainder(h / 6, 1.0), torch.zeros_like(h))
    return h, s, maxc


def hsv_a_rgb(h, s, v):
    """Inversa de `rgb_a_hsv` -> (B,3,H,W) en [0, 1]."""
    h6 = torch.remainder(h, 1.0) * 6
    i = torch.floor(h6)
    f = h6 - i
    i = i.long() % 6
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    sel = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    canales = []
    for c in range(3):
        out = torch.zeros_like(v)
        for k, trio in enumerate(sel):
            out = torch.where(i == k, trio[c], out)
        canales.append(out)
    return torch.stack(canales, 1)


def parametros(b, gen):
    """Los parámetros de un lote de `b` muestras: siempre `N_ALEATORIOS` números por muestra del generador."""
    u = torch.rand(b, N_ALEATORIOS, generator=gen)
    return {"brillo": u[:, 0] < 0.5, "delta": -BRILLO + 2 * BRILLO * u[:, 1],
            "modo": (u[:, 2] < 0.5).long(),
            "contraste": u[:, 3] < 0.5, "a": CONTRASTE[0] + (CONTRASTE[1] - CONTRASTE[0]) * u[:, 4],
            "saturacion": u[:, 5] < 0.5, "s": SATURACION[0] + (SATURACION[1] - SATURACION[0]) * u[:, 6],
            "tono": u[:, 7] < 0.5, "k": (torch.floor(u[:, 8] * (2 * TONO + 1)) - TONO).clamp(-TONO, TONO)}


def aplicar(x, p):
    """El aumento con parámetros dados. x (B,3,H,W) float en [0, 255] (después del aumento geométrico)."""
    hay_hsv = bool((p["saturacion"] | p["tono"]).any())         # antes de pasar a la GPU: sin sincronizar
    dev = x.device
    p = {k: v.to(dev) for k, v in p.items()}

    def por_muestra(m):
        return m.view(-1, 1, 1, 1)

    def contraste(y, cuando):
        aplica = p["contraste"] & (p["modo"] == cuando)
        return torch.where(por_muestra(aplica), (y * por_muestra(p["a"])).clamp(0, 255), y)

    x = torch.where(por_muestra(p["brillo"]), (x + por_muestra(p["delta"])).clamp(0, 255), x)
    x = contraste(x, 1)
    hsv = p["saturacion"] | p["tono"]
    if hay_hsv:
        h, s, v = rgb_a_hsv(x / 255)
        s = torch.where(p["saturacion"].view(-1, 1, 1), (s * p["s"].view(-1, 1, 1)).clamp(0, 1), s)
        h = torch.where(p["tono"].view(-1, 1, 1), torch.remainder(h + p["k"].view(-1, 1, 1) / 180, 1.0), h)
        y = (hsv_a_rgb(h, s, v) * 255).clamp(0, 255)
        x = torch.where(por_muestra(hsv), y, x)
    return contraste(x, 0)


def distorsion_fotometrica(x, gen):
    """Aumento fotométrico de un lote: x (B,3,H,W) float en [0, 255]; `gen`, el generador propio del aumento."""
    return aplicar(x, parametros(len(x), gen))
