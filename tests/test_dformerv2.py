# -*- coding: utf-8 -*-
"""DFormerv2 (D-11): el port y su envoltorio, con pesos aleatorios salvo donde se indica. La fidelidad al original
la decide la validación con sus archivos de test (H1 de `predicciones/D11_claude.md`)."""
import pytest
import torch

import dformer as D
import dformerv2 as D2

H, W = 64, 96


@pytest.fixture(scope="module")
def red():
    torch.manual_seed(0)
    return D2.DFormerv2Seg("L").eval()


def test_tamano_y_salida(red):
    n = sum(p.numel() for p in red.parameters())
    assert abs(n / 1e6 - 95.5) < 0.1, n                  # 95.5 M en su Tabla 1
    with torch.no_grad():
        assert red(torch.randn(2, 3, H, W), torch.randn(2, 1, H, W), torch.Generator().manual_seed(0)).shape \
            == (2, 40, H, W)


@torch.no_grad()
def test_profundidad_constante_es_solo_posicion(red):
    """Con la profundidad constante el término |d_i − d_j| es 0: da igual qué constante sea."""
    x = torch.randn(1, 3, H, W)
    g = lambda: torch.Generator().manual_seed(0)   # noqa: E731
    a = red(x, torch.full((1, 1, H, W), -1.7), g())
    assert torch.allclose(a, red(x, torch.full((1, 1, H, W), 2.0), g()), atol=1e-5)
    assert not torch.allclose(a, red(x, torch.randn(1, 1, H, W), g()), atol=1e-3)


@torch.no_grad()
def test_prior_dividido_y_completo_coinciden_en_la_profundidad():
    """El sesgo por filas y columnas (etapas 1-3) es el completo (etapa 4) restringido a la misma fila o columna."""
    torch.manual_seed(0)
    geo = D2.GeoPriorGen(64, 4, 2, 4)
    prof = torch.randn(1, 1, 5, 7)
    _, (m_h, m_w) = geo((5, 7), prof, True)
    _, m = geo((5, 7), prof, False)
    m = m.reshape(1, 4, 5, 7, 5, 7)
    assert torch.allclose(m_w[0, :, 2], m[0, :, 2, :, 2, :], atol=1e-6)          # fila 2
    assert torch.allclose(m_h[0, :, 3], m[0, :, :, 3, :, 3], atol=1e-6)          # columna 3


@torch.no_grad()
def test_envoltorio_sin_profundidad(red):
    m = D.DFormerRGBD(red)
    x = torch.randn(1, 3, H, W)
    assert torch.equal(m(x), m(x, torch.zeros(1, 1, H, W), torch.zeros(1, 1, H, W, dtype=torch.bool)))


@pytest.mark.skipif(not D2.PESOS["L"].exists(), reason="sin los pesos de DFormerv2-L (third_party/dformerv2_pesos)")
def test_checkpoint_carga_entero():
    red = D2.cargar_dformerv2("L")
    sd = torch.load(D2.PESOS["L"], map_location="cpu", weights_only=True)["state_dict"]
    assert set(red.state_dict()) == set(sd)
    assert all(red.state_dict()[k].shape == sd[k].shape for k in sd)
