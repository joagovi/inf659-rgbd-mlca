# -*- coding: utf-8 -*-
"""Degradaciones del color para D-17 (DECISIONES.md): ¿aporta más la profundidad cuando el color empeora?

Solo se degrada la imagen en color; la profundidad queda como esté en cada condición de `rgbd.condicion`. Siete
degradaciones, cada una con tres severidades (leve, media, fuerte). Deterministas por imagen: la semilla es el
índice de la imagen en el split. Dentro de una degradación, las tres severidades parten del mismo generador: el mismo
ángulo de movimiento y las mismas sombras, y solo cambia la intensidad (el ruido de Poisson sí cambia con c).

- oscuro: x**γ con x en [0, 1], γ = 1.5 / 2 / 3. La media es la de Bui y Alexis (arXiv 2409.15117, γ = 2).
- ruido: ruido de disparo de ImageNet-C (Hendrycks y Dietterich, ICLR 2019), Poisson(x·c)/c con c = 60 / 12 / 3
  (sus severidades 1, 3 y 5).
- poca_luz: ruido(oscuro(x)) con las severidades emparejadas (γ, c) = (1.5, 60) / (2, 12) / (3, 3): oscurecer con
  el ruido que trae la poca luz, más fuerte en lo oscuro.
- brillo: brightness de ImageNet-C, V += c en HSV con recorte, c = 0.1 / 0.3 / 0.5 (severidades 1, 3 y 5).
  Satura los claros, como el sol o un reflejo.
- contraste: contrast de ImageNet-C, (x − media por canal)·c + media, c = 0.4 / 0.2 / 0.05 (severidades 1, 3 y 5).
- movimiento: desenfoque de movimiento con un núcleo gaussiano de un solo lado, como el de ImageMagick que usa
  ImageNet-C, con su (radio, σ) = (10, 3) / (15, 8) / (20, 15) (severidades 1, 3 y 5) escalado de 224 a 480 píxeles,
  y ángulo U(−45°, 45°).
- sombras (propia): dos cuadriláteros convexos al azar (juntos, ~20-40 % de la imagen), de bordes suaves (σ = 4
  px), que dejan pasar el 50 / 25 / 10 % de la luz, en luz lineal (sRGB linealizado).

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import numpy as np

CORRUPCIONES = ("oscuro", "ruido", "poca_luz", "brillo", "contraste", "movimiento", "sombras")
SEVERIDADES = ("leve", "media", "fuerte")
PARAMS = {
    "oscuro": (1.5, 2.0, 3.0),
    "ruido": (60, 12, 3),
    "poca_luz": ((1.5, 60), (2.0, 12), (3.0, 3)),
    "brillo": (0.1, 0.3, 0.5),
    "contraste": (0.4, 0.2, 0.05),
    "movimiento": ((10, 3), (15, 8), (20, 15)),
    "sombras": (0.5, 0.25, 0.1),
}
ESCALA_MOVIMIENTO = 480 / 224     # ImageNet-C se definió para imágenes de 224×224
SIGMA_BORDE_SOMBRA = 4.0


def srgb_a_lineal(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lineal_a_srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def _poisson(x, c, rng):
    return np.clip(rng.poisson(x * c) / c, 0, 1)


def _brillo(x, c):
    """V += c en HSV, como ImageNet-C (skimage rgb2hsv → hsv2rgb), sin pasar por HSV: con el tono y la saturación
    fijos, cada canal es proporcional a V, así que basta escalar por V'/V; el negro (V = 0, S = 0) pasa al gris V'.
    `tests/test_color_adverso.py` lo compara con skimage."""
    v = x.max(axis=-1, keepdims=True)
    v2 = np.clip(v + c, 0, 1)
    return np.clip(np.where(v > 0, x * (v2 / np.maximum(v, 1e-12)), v2), 0, 1)


def _contraste(x, c):
    m = x.mean(axis=(0, 1), keepdims=True)
    return np.clip((x - m) * c + m, 0, 1)


def nucleo_movimiento(radio, sigma, angulo_grados):
    """Núcleo 2D de un solo lado: pesos exp(−i²/2σ²) a lo largo de la recta, i = 0..radio, normalizado."""
    r = int(round(radio * ESCALA_MOVIMIENTO))
    s = sigma * ESCALA_MOVIMIENTO
    a = np.deg2rad(angulo_grados)
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float64)
    for i in range(r + 1):
        k[r + int(round(i * np.sin(a))), r + int(round(i * np.cos(a)))] += np.exp(-i * i / (2 * s * s))
    return (k / k.sum()).astype(np.float32)


def _movimiento(x, radio, sigma, angulo):
    import cv2
    k = nucleo_movimiento(radio, sigma, angulo)
    return np.clip(cv2.filter2D(x.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT), 0, 1)


def mascara_sombras(h, w, rng):
    """Dos cuadriláteros convexos de bordes suaves; (h,w) en [0, 1]. Cada uno tiene sus 4 vértices sobre una elipse
    al azar, uno por cuadrante (ángulos base + U(−π/6, π/6)), para que no salgan astillas: juntos cubren ~20-40 %
    de la imagen."""
    import cv2
    m = np.zeros((h, w), np.float32)
    for _ in range(2):
        cx, cy = rng.uniform(0.2 * w, 0.8 * w), rng.uniform(0.2 * h, 0.8 * h)
        rx, ry = rng.uniform(0.2 * w, 0.4 * w), rng.uniform(0.2 * h, 0.4 * h)
        ang = rng.uniform(0, 2 * np.pi) + np.arange(4) * np.pi / 2 + rng.uniform(-np.pi / 6, np.pi / 6, 4)
        pts = np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], 1).round().astype(np.int32)
        cv2.fillConvexPoly(m, pts, 1.0)
    return np.clip(cv2.GaussianBlur(m, (0, 0), SIGMA_BORDE_SOMBRA), 0, 1)


def _sombras(x, paso_luz, mascara):
    lin = srgb_a_lineal(x) * (1 - (1 - paso_luz) * mascara[..., None])
    return lineal_a_srgb(lin)


def degradar(rgb, nombre, severidad, semilla):
    """rgb (H,W,3) uint8 -> (H,W,3) uint8 degradado. `severidad` en SEVERIDADES; determinista por `semilla`."""
    if nombre not in PARAMS:
        raise ValueError(nombre)
    p = PARAMS[nombre][SEVERIDADES.index(severidad)]
    # mismos números aleatorios en las tres severidades de una degradación; distintos entre degradaciones
    rng = np.random.default_rng([17, CORRUPCIONES.index(nombre), int(semilla)])
    x = np.asarray(rgb, np.float32) / np.float32(255)
    if nombre == "oscuro":
        y = x ** p
    elif nombre == "ruido":
        y = _poisson(x, p, rng)
    elif nombre == "poca_luz":
        y = _poisson(x ** p[0], p[1], rng)
    elif nombre == "brillo":
        y = _brillo(x, p)
    elif nombre == "contraste":
        y = _contraste(x, p)
    elif nombre == "movimiento":
        y = _movimiento(x, *p, angulo=rng.uniform(-45, 45))
    else:
        y = _sombras(x, p, mascara_sombras(*x.shape[:2], rng))
    return np.clip(np.round(y * 255), 0, 255).astype(np.uint8)


def condiciones_color():
    """Las 21 condiciones del color, en orden: (nombre, severidad, clave)."""
    return [(c, s, f"{c}_{s}") for c in CORRUPCIONES for s in SEVERIDADES]
