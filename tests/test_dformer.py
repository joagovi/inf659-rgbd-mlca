# -*- coding: utf-8 -*-
"""DFormer (D-10): el port, sus entradas y su envoltorio, con pesos aleatorios salvo donde se indica.

La codificación de la profundidad se compara con lo que hace su preparación de datos de verdad: `plt.imsave` con
`Greys_r` a PNG, leído en gris con OpenCV (README y `utils/dataloader/RGBXDataset.py` de DFormer)."""
import io

import numpy as np
import pytest
import torch

import dformer as D
import entrenar_rgbd as E
import nyuv2
import rgbd

H, W = 96, 128


def png_de_dformer(a):
    """Lo que leería su cargador del PNG que escribe `plt.imsave(ruta, a, cmap='Greys_r')`."""
    import cv2
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    plt.imsave(buf, a, cmap="Greys_r", format="png")
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)


@pytest.fixture(scope="module")
def prof():
    g = np.random.default_rng(0)
    yy, xx = np.mgrid[:H, :W]
    p = (1.0 + 3 * xx / W + 0.5 * np.sin(yy / 7) + 0.05 * g.random((H, W))).astype(np.float32)
    huecos = np.zeros((H, W), bool)
    huecos[10:30, 20:60] = True
    huecos[:, :8] = True                                  # el marco donde el Kinect no mide
    return p, ~huecos


def codificar(p, v, modo):
    return D.codificar_profundidad(torch.from_numpy(p)[None, None], torch.from_numpy(v)[None, None], modo)[0, 0]


def test_sin_huecos_es_su_png(prof):
    p, _ = prof
    unos = np.ones_like(p, bool)
    for modo in ("validos", "literal"):
        assert np.array_equal(codificar(p, unos, modo).numpy().astype(np.uint8), png_de_dformer(p))


def test_huecos_literal_y_validos(prof):
    """«literal» es `plt.imsave` sobre la cruda (huecos en 0 m); «validos» codifica lo medido con su propio mínimo y
    máximo, igual que si esos píxeles fueran toda la imagen, y deja los huecos en 0."""
    p, v = prof
    cruda = np.where(v, p, 0).astype(np.float32)
    lit, val = codificar(cruda, v, "literal"), codificar(cruda, v, "validos")
    assert np.array_equal(lit.numpy().astype(np.uint8), png_de_dformer(cruda))
    assert (val[~torch.from_numpy(v)] == 0).all() and (lit[~torch.from_numpy(v)] == 0).all()
    relleno = np.where(v, p, p[v].min()).astype(np.float32)   # mismo mínimo y máximo que los válidos
    assert np.array_equal(val.numpy()[v], png_de_dformer(relleno)[v])
    assert not np.array_equal(val.numpy()[v], lit.numpy()[v])


def test_sin_profundidad_es_negro():
    p, v = np.zeros((H, W), np.float32), np.zeros((H, W), bool)
    for modo in ("validos", "literal"):
        assert (codificar(p, v, modo) == 0).all()
    assert (png_de_dformer(p) == 0).all()


def test_color_en_bgr():
    g = torch.Generator().manual_seed(0)
    rgb = torch.randint(0, 256, (2, 3, H, W), generator=g, dtype=torch.uint8)
    esperado = (rgb.flip(1).float() / 255 - D.S.MEAN) / D.S.STD           # su cargador: BGR, media en orden RGB
    assert torch.allclose(D.rgb_dformer(E.normalizar_rgb(rgb)), esperado, atol=1e-5)


def red_aleatoria(semilla=0):
    torch.manual_seed(semilla)
    return D.DFormerSeg("T").eval()


def test_tamano_y_salida():
    red = red_aleatoria()
    n = sum(p.numel() for p in red.parameters())
    assert abs(n / 1e6 - 6.0) < 0.05, n                   # 6.0 M en su Tabla 1
    x, d = torch.randn(2, 3, H, W), torch.randn(2, 1, H, W)
    with torch.no_grad():
        assert red(x, d, torch.Generator().manual_seed(0)).shape == (2, 40, H, W)


@torch.no_grad()
def test_nmf_determinista_con_semilla():
    red = red_aleatoria()
    x, d = torch.randn(1, 3, H, W), torch.randn(1, 1, H, W)
    a = red(x, d, torch.Generator().manual_seed(0))
    assert torch.equal(a, red(x, d, torch.Generator().manual_seed(0)))
    assert not torch.equal(a, red(x, d, torch.Generator().manual_seed(1)))


@torch.no_grad()
def test_la_profundidad_cambia_la_salida():
    red = red_aleatoria()
    x = torch.randn(1, 3, H, W)
    g = lambda: torch.Generator().manual_seed(0)   # noqa: E731
    assert not torch.equal(red(x, torch.randn(1, 1, H, W), g()), red(x, torch.randn(1, 1, H, W), g()))


@torch.no_grad()
def test_envoltorio_fp32_y_sin_profundidad(prof):
    p, v = prof
    m = D.DFormerRGBD(red_aleatoria())
    x = torch.randn(1, 3, H, W)
    pm, vm = torch.from_numpy(p)[None, None], torch.from_numpy(v)[None, None]
    ref = m(x, pm, vm)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf = m(x, pm, vm)
    assert bf.dtype == torch.float32 and torch.equal(ref, bf)
    assert torch.equal(m(x), m(x, torch.zeros_like(pm), torch.zeros_like(vm)))


def test_evaluar_las_13_condiciones():
    """`entrenar_rgbd.evaluar` sin cambios: DFormer no es «rgb», así que se evalúa cada condición."""
    datos = nyuv2.cache("test")
    conds = rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    por_imagen = {}
    res = E.evaluar(D.DFormerRGBD(red_aleatoria()), datos, np.arange(4), conds, lote=2, por_imagen=por_imagen)
    assert list(res) == conds and por_imagen["completa_inter"].shape == (4, 40)


@pytest.mark.skipif(not D.PESOS["T"].exists(), reason="sin los pesos de DFormer-T (third_party/dformer_pesos)")
def test_checkpoint_carga_entero():
    red = D.cargar_dformer("T")
    sd = torch.load(D.PESOS["T"], map_location="cpu", weights_only=True)["model"]
    usadas = {k for k in sd if not k.startswith("backbone.norm")}
    assert set(red.state_dict()) == usadas
    assert all(red.state_dict()[k].shape == sd[k].shape for k in usadas)
