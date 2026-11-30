# -*- coding: utf-8 -*-
"""D-17: las degradaciones del color (`color_adverso`) y la estadística de `tools/evaluar_color_d17.py`."""
import importlib.util
import sys

import numpy as np
import pytest

import color_adverso as CA
from conftest import RAIZ

H, W = 96, 128
TODAS = CA.condiciones_color()


def imagen(semilla=0):
    """Gradiente suave con textura y bordes, en uint8."""
    rng = np.random.default_rng(semilla)
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([xx / W, yy / H, 0.5 + 0.3 * np.sin(xx / 7.0)], -1)
    base[30:60, 40:90] = [0.8, 0.2, 0.3]
    return np.clip(255 * (0.15 + 0.7 * base) + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)


def herramienta():
    spec = importlib.util.spec_from_file_location("evaluar_color_d17", RAIZ / "tools" / "evaluar_color_d17.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evaluar_color_d17"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_veintiuna_condiciones():
    assert len(TODAS) == 21 and len({k for _, _, k in TODAS}) == 21
    assert set(CA.PARAMS) == set(CA.CORRUPCIONES)


@pytest.mark.parametrize("nombre,sev,clave", TODAS)
def test_forma_tipo_y_determinismo(nombre, sev, clave):
    x = imagen()
    a = CA.degradar(x, nombre, sev, semilla=3)
    b = CA.degradar(x, nombre, sev, semilla=3)
    assert a.shape == x.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, x)


@pytest.mark.parametrize("nombre", ["ruido", "poca_luz", "movimiento", "sombras"])
def test_semillas_distintas_dan_resultados_distintos(nombre):
    x = imagen()
    assert not np.array_equal(CA.degradar(x, nombre, "media", 1), CA.degradar(x, nombre, "media", 2))


def _g(y):
    y = y.astype(np.float64)
    return np.abs(np.diff(y, axis=0)).mean() + np.abs(np.diff(y, axis=1)).mean()


@pytest.mark.parametrize("nombre,medida,sentido", [
    ("oscuro", np.mean, -1),
    ("poca_luz", np.mean, -1),
    ("brillo", np.mean, +1),
    ("contraste", np.std, -1),
    ("movimiento", _g, -1),
    ("sombras", np.mean, -1),
])
def test_la_severidad_empeora_en_el_sentido_esperado(nombre, medida, sentido):
    x = imagen()
    v = [medida(CA.degradar(x, nombre, s, semilla=5)) for s in CA.SEVERIDADES]
    assert all(sentido * (b - a) > 0 for a, b in zip(v, v[1:])), v


def test_el_ruido_crece_con_la_severidad():
    x = imagen()
    d = [np.abs(CA.degradar(x, "ruido", s, 5).astype(float) - x).mean() for s in CA.SEVERIDADES]
    assert d[0] < d[1] < d[2]


def test_brillo_igual_que_imagenet_c_con_skimage():
    color = pytest.importorskip("skimage.color")
    x = np.random.default_rng(0).random((H, W, 3))
    x[0, 0] = 0                                               # negro: pasa al gris V'
    for c in CA.PARAMS["brillo"]:
        hsv = color.rgb2hsv(x)
        hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
        ref = np.clip(color.hsv2rgb(hsv), 0, 1)
        assert np.allclose(CA._brillo(x.astype(np.float32), c), ref, atol=1e-5)


def test_contraste_igual_que_imagenet_c():
    x = np.random.default_rng(1).random((H, W, 3)).astype(np.float32)
    m = np.mean(x, axis=(0, 1), keepdims=True)
    assert np.allclose(CA._contraste(x, 0.2), np.clip((x - m) * 0.2 + m, 0, 1))


def test_nucleo_de_movimiento_de_un_solo_lado():
    k = CA.nucleo_movimiento(10, 3, 0.0)
    r = k.shape[0] // 2
    assert abs(k.sum() - 1) < 1e-5
    assert k[r, r] == k.max()                                  # el peso mayor en el origen
    assert k[r, :r].sum() == 0 and k[r, r + 1:].sum() > 0      # solo hacia un lado


def test_sombras_cubren_una_parte_y_dejan_el_resto_igual():
    cov = [CA.mascara_sombras(120, 160, np.random.default_rng([17, 6, i])).mean() for i in range(30)]
    assert 0.1 < np.mean(cov) < 0.5
    x = imagen()
    rng = np.random.default_rng([17, CA.CORRUPCIONES.index("sombras"), 4])
    m = CA.mascara_sombras(H, W, rng)
    y = CA.degradar(x, "sombras", "fuerte", 4)
    fuera = m == 0
    assert fuera.any() and np.abs(y[fuera].astype(int) - x[fuera]).max() <= 1   # solo el redondeo de sRGB


def test_srgb_ida_y_vuelta():
    x = np.linspace(0, 1, 101, dtype=np.float32)
    assert np.allclose(CA.lineal_a_srgb(CA.srgb_a_lineal(x)), x, atol=1e-5)


# --------------------------------------------------------------------------------- estadística de la herramienta
def test_rgb_degradado_devuelve_las_imagenes_pedidas():
    t = herramienta()
    ims = {i: np.full((2, 2, 3), i, np.uint8) for i in (3, 5, 9)}
    r = t.RGBDegradado(20, ims)
    assert len(r) == 20
    assert r[np.array([3, 9])][:, 0, 0, 0].tolist() == [3, 9]


def test_holm_y_veredictos():
    t = herramienta()
    ajust, alfas = t.holm([0.01, 0.04, 0.03])
    assert ajust == pytest.approx([0.03, 0.06, 0.06])
    assert alfas == pytest.approx([0.05 / 3, 0.05 / 1, 0.05 / 2])
    assert t.veredicto(1.0, 0.2, 1.8, [0.8, 1.0, 1.2], 0.01) == "aporta más"
    assert t.veredicto(-1.0, -1.8, -0.2, [-0.8, -1.0, -1.2], 0.01) == "aporta menos"
    assert t.veredicto(0.1, -0.3, 0.5, [0.1, -0.1, 0.2], 0.6) == "no cambia"
    assert t.veredicto(1.0, 0.2, 1.8, [0.8, -0.1, 1.2], 0.01) == "no concluyente"


def test_diferencia_en_diferencias_recupera_el_efecto():
    """Si sin profundidad se pierden 10 puntos de IoU por clase con el color degradado y con ella solo 4, la DD es
    +6 (en mIoU) y el remuestreo lo confirma."""
    t = herramienta()
    n, rng = 60, np.random.default_rng(0)
    union = rng.integers(50, 150, (n, 40)).astype(float)
    R = {}
    for s in range(3):
        for k, (iou_c, iou_s) in {"limpio": (0.55, 0.50), "oscuro_media": (0.51, 0.40)}.items():
            for cond, iou in (("completa", iou_c), ("sin", iou_s)):
                R[("E11d", s, k, cond)] = (np.round(union * (iou + 0.01 * s)), union)
    W = rng.multinomial(n, np.full(n, 1 / n), size=500).astype(float)
    dd, sem, boot, p = t.contraste_dd(R, W, ("E11d", "completa"), ("E11d", "sin"), "oscuro_media")
    assert dd == pytest.approx(6.0, abs=0.3)
    assert all(x > 5 for x in sem) and p < 0.01 and np.percentile(boot, 2.5) > 5
