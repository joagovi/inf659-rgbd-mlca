# -*- coding: utf-8 -*-
"""`tools/comparar_pesos_meta.py` (paquete de auditoría v6), en CPU con redes diminutas y pesos aleatorios: que da
«idénticos» cuando el oficial solo agrega sesgos de q y v nulos, y que detecta un sesgo distinto de cero, un tensor
distinto y una arquitectura distinta."""
import sys

import pytest
import torch

from conftest import RAIZ

sys.path.insert(0, str(RAIZ / "tools"))
import comparar_pesos_meta as C  # noqa: E402
import dinov3_timm as D  # noqa: E402


def _par(sesgo=0.0, **cambios):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    cfg = D.configuracion("dinov3_vits16", pequeno=True)
    torch.manual_seed(0)
    nuestro = DINOv3ViTModel(cfg).eval()
    arq = {**D.PEQUENO, **cambios}
    cfg_of = DINOv3ViTConfig(**arq, patch_size=16, num_register_tokens=4, query_bias=True, key_bias=False,
                             value_bias=True, layerscale_value=1e-5)                  # como la configuración oficial
    cfg_of._attn_implementation = "sdpa"
    oficial = DINOv3ViTModel(cfg_of).eval()
    if not cambios:
        r = oficial.load_state_dict(nuestro.state_dict(), strict=False)
        assert not r.unexpected_keys
        assert set(r.missing_keys) == {k for k in oficial.state_dict() if k.endswith(("q_proj.bias", "v_proj.bias"))}
    with torch.no_grad():
        for k, v in oficial.named_parameters():
            if k.endswith(("q_proj.bias", "v_proj.bias")):
                v.fill_(sesgo)
    return oficial, nuestro


def test_identicos_si_el_oficial_solo_agrega_sesgos_nulos():
    res = C.comparar(*_par())
    assert res["ok"] and res["diferencia_max"] == 0.0
    assert len(res["solo_en_el_oficial"]) == 2 * D.PEQUENO["num_hidden_layers"]
    assert max(res["salidas_error_relativo"].values()) <= C.TOL_SALIDAS


def test_detecta_un_sesgo_distinto_de_cero():
    res = C.comparar(*_par(sesgo=1e-3))
    assert not res["ok"] and max(res["solo_en_el_oficial"].values()) == pytest.approx(1e-3)


def test_detecta_un_tensor_distinto():
    oficial, nuestro = _par()
    with torch.no_grad():
        oficial.layer[0].mlp.up_proj.weight[0, 0] += 1e-4
    res = C.comparar(oficial, nuestro)
    assert not res["ok"] and res["diferencia_max"] == pytest.approx(1e-4, rel=1e-3)
    assert "salidas_error_relativo" not in res          # con tensores distintos ya no se comparan las salidas


def test_detecta_otra_arquitectura():
    res = C.comparar(*_par(num_hidden_layers=D.PEQUENO["num_hidden_layers"] + 1))
    assert not res["ok"] and "salidas_error_relativo" not in res
