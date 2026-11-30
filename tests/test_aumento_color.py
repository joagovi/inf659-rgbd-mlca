# -*- coding: utf-8 -*-
"""D-18: el aumento fotométrico del color (`aumento_color`), frente a una referencia en numpy con skimage que sigue
paso a paso el `PhotoMetricDistortion` de MMSegmentation (sin redondear a 8 bits)."""
import numpy as np
import pytest
import torch

import aumento_color as AC

PASOS = ("brillo", "contraste", "saturacion", "tono")


def lote(semilla=0, b=4, h=24, w=32):
    return 255 * torch.rand(b, 3, h, w, generator=torch.Generator().manual_seed(semilla))


def apagados(b, semilla=0):
    p = AC.parametros(b, torch.Generator().manual_seed(semilla))
    for k in PASOS:
        p[k] = torch.zeros(b, dtype=torch.bool)
    return p


def referencia(x, p, i):
    """Una muestra (3,H,W) en 0-255, en el orden de MMSeg: brillo, contraste si modo = 1, saturación y tono (cada uno
    con su ida y vuelta a HSV), contraste si modo = 0."""
    color = pytest.importorskip("skimage.color")
    y = x.permute(1, 2, 0).numpy().astype(np.float64)
    if p["brillo"][i]:
        y = np.clip(y + float(p["delta"][i]), 0, 255)
    if p["contraste"][i] and int(p["modo"][i]) == 1:
        y = np.clip(y * float(p["a"][i]), 0, 255)
    if p["saturacion"][i]:
        hsv = color.rgb2hsv(y / 255)
        hsv[..., 1] = np.clip(hsv[..., 1] * float(p["s"][i]), 0, 1)
        y = np.clip(color.hsv2rgb(hsv) * 255, 0, 255)
    if p["tono"][i]:
        hsv = color.rgb2hsv(y / 255)
        hsv[..., 0] = (hsv[..., 0] + float(p["k"][i]) / 180) % 1
        y = np.clip(color.hsv2rgb(hsv) * 255, 0, 255)
    if p["contraste"][i] and int(p["modo"][i]) == 0:
        y = np.clip(y * float(p["a"][i]), 0, 255)
    return y


def test_con_los_pasos_apagados_no_cambia_nada():
    x = lote()
    assert torch.equal(AC.aplicar(x, apagados(len(x))), x)


def test_igual_que_la_referencia_con_parametros_al_azar():
    x = lote(1, b=24)
    p = AC.parametros(len(x), torch.Generator().manual_seed(3))
    y = AC.aplicar(x, p)
    for i in range(len(x)):
        assert np.allclose(y[i].permute(1, 2, 0).numpy(), referencia(x[i], p, i), atol=2e-3), i
    assert {int(m) for m in p["modo"]} == {0, 1} and all(p[k].any() and not p[k].all() for k in PASOS)


def test_el_orden_del_contraste_importa_cuando_recorta():
    """Con valores que saturan, contraste antes o después de la saturación da distinto, como en MMSeg."""
    x = torch.full((2, 3, 4, 4), 120.0)                   # (200, 120, 120): ×1.5 recorta solo el rojo
    x[:, 0] = 200.0
    p = apagados(2)
    p["contraste"][:] = True
    p["a"] = torch.tensor([1.5, 1.5])
    p["saturacion"][:] = True
    p["s"] = torch.tensor([0.5, 0.5])
    p["modo"] = torch.tensor([1, 0])
    y = AC.aplicar(x, p)
    assert not torch.allclose(y[0], y[1])
    for i in range(2):
        assert np.allclose(y[i].permute(1, 2, 0).numpy(), referencia(x[i], p, i), atol=2e-3)


def test_determinista_y_siempre_los_mismos_numeros_al_azar():
    x = lote()
    a = AC.distorsion_fotometrica(x, torch.Generator().manual_seed(5))
    assert torch.equal(a, AC.distorsion_fotometrica(x, torch.Generator().manual_seed(5)))
    assert not torch.equal(a, AC.distorsion_fotometrica(x, torch.Generator().manual_seed(6)))
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    AC.distorsion_fotometrica(x, g1)
    torch.rand(len(x), AC.N_ALEATORIOS, generator=g2)
    assert torch.equal(torch.rand(3, generator=g1), torch.rand(3, generator=g2))


def test_rango_forma_y_tipo():
    x = lote()
    for s in range(20):
        y = AC.distorsion_fotometrica(x, torch.Generator().manual_seed(s))
        assert y.shape == x.shape and y.dtype == x.dtype and float(y.min()) >= 0 and float(y.max()) <= 255


def test_parametros_en_los_rangos_de_mmseg():
    p = AC.parametros(20000, torch.Generator().manual_seed(1))
    assert float(p["delta"].abs().max()) <= 32
    assert 0.5 <= float(p["a"].min()) and float(p["a"].max()) <= 1.5
    assert 0.5 <= float(p["s"].min()) and float(p["s"].max()) <= 1.5
    assert set(p["k"].long().tolist()) == set(range(-18, 19))
    for k in PASOS + ("modo",):
        assert abs(float(p[k].float().mean()) - 0.5) < 0.02


def test_hsv_ida_y_vuelta_e_igual_que_skimage():
    color = pytest.importorskip("skimage.color")
    x = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(2))
    x[0, :, 0, 0] = 0.5                                   # gris: sin tono
    x[0, :, 0, 1] = 0.0                                   # negro
    x[1, :, 3, 3] = torch.tensor([1.0, 0.0, 0.0])         # rojo puro: tono 0
    h, s, v = AC.rgb_a_hsv(x)
    ref = np.stack([color.rgb2hsv(im.permute(1, 2, 0).numpy()) for im in x])
    dh = np.abs(h.numpy() - ref[..., 0])
    assert np.minimum(dh, 1 - dh).max() < 1e-5
    assert np.allclose(s.numpy(), ref[..., 1], atol=1e-5) and np.allclose(v.numpy(), ref[..., 2], atol=1e-6)
    assert torch.allclose(AC.hsv_a_rgb(h, s, v), x, atol=1e-5)
