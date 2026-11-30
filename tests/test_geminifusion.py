# -*- coding: utf-8 -*-
"""GeminiFusion (D-14): el port y su envoltorio, con pesos aleatorios y una red chica salvo donde se indica. La
fidelidad al original la decide la validación con su test (H1 de `predicciones/D14_claude.md`)."""
import pytest
import torch
import torch.nn as nn

import geminifusion as G

CHICA = dict(dim=32, profundidades=(2, 2, 2, 2), cabezas=(2, 4, 8, 16), v=4)
H, W = 64, 96


@pytest.fixture(scope="module")
def red():
    torch.manual_seed(0)
    r = G.GeminiFusion(**CHICA).eval()
    with torch.no_grad():                               # alpha distinto de 1 para que la mezcla se note
        r.alpha.copy_(torch.tensor([0.3, -0.2]))
    return r


def test_salidas(red):
    with torch.no_grad():
        a, b, e = red(torch.randn(2, 3, H, W), torch.rand(2, 3, H, W) * 50)
    assert a.shape == b.shape == e.shape == (2, 40, H // 4, W // 4)
    w = red.alpha.softmax(0)
    assert torch.allclose(e, w[0] * a + w[1] * b, atol=1e-6)


def su_fusion(bloque, x0, x1):
    """El bucle de su `SwinTransformerBlock.forward` (líneas 415-456 de `models/swin_transformer.py`), transcrito:
    imagen por imagen, con `nn.MultiheadAttention` (batch_first=False) y los tokens como «lote»."""
    n0, n1 = [], []
    for bs in range(x0.shape[0]):
        q = x0[bs].unsqueeze(0)
        rel = bloque.relation_judger(torch.cat([x0[bs].unsqueeze(0), x1[bs].unsqueeze(0)], dim=-1))
        k = torch.cat([bloque.k_noise.weight[0] + q, torch.mul(q, rel)], dim=0)
        v = torch.cat([bloque.v_noise.weight[0] + q, x1[bs].unsqueeze(0)], dim=0)
        n0.append(x0[bs] + bloque.cross_attn_0_to_1(q, k, v)[0].squeeze(0))
        q = x1[bs].unsqueeze(0)
        rel = bloque.relation_judger(torch.cat([x1[bs].unsqueeze(0), x0[bs].unsqueeze(0)], dim=-1))
        k = torch.cat([bloque.k_noise.weight[1] + q, torch.mul(q, rel)], dim=0)
        v = torch.cat([bloque.v_noise.weight[1] + q, x0[bs].unsqueeze(0)], dim=0)
        n1.append(x1[bs] + bloque.cross_attn_1_to_0(q, k, v)[0].squeeze(0))
    return torch.stack(n0), torch.stack(n1)


@torch.no_grad()
def test_fusion_igual_a_su_bucle():
    torch.manual_seed(1)
    bloque = G.BloqueGemini(64, 4, 4, 0).eval()
    for p in bloque.parameters():                       # que ningún sesgo quede en 0
        p.add_(0.05 * torch.randn_like(p))
    x0, x1 = torch.randn(3, 50, 64), torch.randn(3, 50, 64)
    r0, r1 = su_fusion(bloque, x0, x1)
    assert torch.allclose(bloque.fusion(x0, x1, 0, bloque.cross_attn_0_to_1), r0, atol=1e-5)
    assert torch.allclose(bloque.fusion(x1, x0, 1, bloque.cross_attn_1_to_0), r1, atol=1e-5)


def test_mascara_de_ventanas_desplazadas():
    """La de Swin: 0 dentro de una misma región, −100 entre regiones; sin efecto en las ventanas interiores."""
    m = G.Etapa(32, 2, 2, 4, False).mascara(12, 16, "cpu")
    assert m.shape == (12, 16, 16)
    assert set(m.unique().tolist()) == {0.0, -100.0}
    assert (m[0] == 0).all()                            # la primera ventana no toca el borde desplazado
    assert (m[-1] != 0).any()


def test_profundidad_entrada():
    prof = torch.tensor([[[[1.0, 2.0], [3.0, 0.5]]]])
    valida = torch.tensor([[[[True, True], [False, True]]]])
    d = G.profundidad_entrada(prof, valida)
    assert d.shape == (1, 3, 2, 2)
    assert torch.allclose(d[0, 0], torch.tensor([[5000 / 255, 10000 / 255], [0.0, 2500 / 255]]))
    assert torch.equal(d[0, 0], d[0, 2])


@torch.no_grad()
def test_envoltorio(red):
    torch.manual_seed(2)
    x = torch.randn(1, 3, H, W)
    prof = torch.rand(1, 1, H, W) * 5 + 0.5
    valida = torch.rand(1, 1, H, W) > 0.3
    m = G.GeminiFusionRGBD(red)
    assert torch.equal(m(x), m(x, torch.zeros(1, 1, H, W), torch.zeros(1, 1, H, W, dtype=torch.bool)))
    assert torch.equal(m(x, prof, valida), m(x, prof * valida, torch.ones_like(valida)))   # huecos = 0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert m(x, prof, valida).dtype == torch.float32
    assert torch.equal(G.GeminiFusionRGBD(red, "rgb")(x, prof, valida),
                       red(x, G.profundidad_entrada(prof, valida))[0])


@pytest.mark.skipif(not G.PESOS.exists(), reason="sin los pesos de GeminiFusion (third_party/geminifusion_pesos)")
def test_checkpoint_carga_entero():
    red = G.cargar_geminifusion()
    sd = torch.load(G.PESOS, map_location="cpu", weights_only=True)["segmenter"]
    assert {k[len("module."):] for k in sd} == set(red.state_dict())
    assert abs(sum(p.numel() for p in red.parameters()) / 1e6 - 369.22) < 0.01
    assert torch.equal(red.alpha.data, torch.ones(2))   # nunca entrenado: su optimizador no lo recibe
    assert isinstance(red.encoder.body.layers[2].blocks[1].cross_attn_0_to_1, nn.MultiheadAttention)
