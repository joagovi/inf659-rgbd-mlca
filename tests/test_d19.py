# -*- coding: utf-8 -*-
"""D-19: E11da con otro codificador de color. E11daS (DINOv3 ViT-S/16 con los pesos convertidos por timm) y E11daB2
(EfficientViT-B2, el control de tamaño).

En CPU, con datos sintéticos y pesos aleatorios, como las demás (D-06): la conversión de los nombres de timm, la
compuerta contra timm, qué ve y qué entrena cada variante, que nada de lo anterior cambia y la estadística del
criterio. Dos pruebas usan lo que haya en disco y, si falta, se saltan: timm (para comparar con su modelo) y los pesos
reales del ViT-S (para pasar la compuerta de verdad)."""
import dataclasses
import importlib.util
import json
import sys

import numpy as np
import pytest
import torch

import dinov3_timm as D
import entrenar_rgbd as E
import procedencia as P
import rgbd
from conftest import RAIZ
from test_entrenamiento import HUELLAS_ANTES_DE_D18

D19 = ("E11daS", "E11daB2")
COLOR = {"E11daS": "dinov3_vits16", "E11daB2": "evit_b2"}
H, W = 96, 128
VITS = "dinov3_vits16"


# ------------------------------------------------------------------------------- conversión de los pesos de timm
def estado_de_timm(cfg, semilla=0):
    """state_dict con los nombres y las formas de un ViT de DINOv3 de timm (sin sesgos en qkv), con valores al azar."""
    g = torch.Generator().manual_seed(semilla)
    d, m = cfg.hidden_size, cfg.intermediate_size

    def r(*s):
        return torch.randn(*s, generator=g)
    e = {"cls_token": r(1, 1, d), "reg_token": r(1, cfg.num_register_tokens, d),
         "patch_embed.proj.weight": r(d, 3, 16, 16), "patch_embed.proj.bias": r(d), "norm.weight": r(d),
         "norm.bias": r(d)}
    for i in range(cfg.num_hidden_layers):
        a = f"blocks.{i}."
        e.update({a + "attn.qkv.weight": r(3 * d, d), a + "attn.proj.weight": r(d, d), a + "attn.proj.bias": r(d),
                  a + "gamma_1": r(d), a + "gamma_2": r(d), a + "mlp.fc1.weight": r(m, d), a + "mlp.fc1.bias": r(m),
                  a + "mlp.fc2.weight": r(d, m), a + "mlp.fc2.bias": r(d), a + "norm1.weight": r(d),
                  a + "norm1.bias": r(d), a + "norm2.weight": r(d), a + "norm2.bias": r(d)})
    return e


def test_la_arquitectura_es_la_del_vits_de_timm():
    cfg = D.configuracion(VITS)
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size,
            cfg.num_register_tokens, cfg.patch_size) == (384, 12, 6, 1536, 4, 16)
    assert not (cfg.query_bias or cfg.key_bias or cfg.value_bias)          # timm no trae los sesgos de q, k y v
    assert D.capas_de_la_cabeza(12) == (5, 8, 11)                          # capas 6, 9 y 12
    assert D.capas_de_la_cabeza(24) == (11, 17, 23)                        # la regla de D-13 con el ViT-L
    assert D.TOLERANCIA == 1e-3


def test_convertir_lleva_cada_tensor_de_timm_a_su_sitio():
    from transformers import DINOv3ViTModel
    cfg = D.configuracion(VITS, pequeno=True)
    d = cfg.hidden_size
    e = estado_de_timm(cfg)
    c = D.convertir(e, cfg)
    DINOv3ViTModel(cfg).load_state_dict(c, strict=True)                    # ni falta ni sobra ninguno
    assert sum(v.numel() for v in c.values()) == sum(v.numel() for v in e.values()) + d       # + mask_token
    assert not c["embeddings.mask_token"].any()
    qkv = e["blocks.2.attn.qkv.weight"]
    assert torch.equal(c["layer.2.attention.q_proj.weight"], qkv[:d])
    assert torch.equal(c["layer.2.attention.k_proj.weight"], qkv[d:2 * d])
    assert torch.equal(c["layer.2.attention.v_proj.weight"], qkv[2 * d:])
    for destino, origen in (("layer.3.layer_scale1.lambda1", "blocks.3.gamma_1"),
                            ("layer.3.layer_scale2.lambda1", "blocks.3.gamma_2"),
                            ("layer.0.mlp.up_proj.weight", "blocks.0.mlp.fc1.weight"),
                            ("layer.0.mlp.down_proj.bias", "blocks.0.mlp.fc2.bias"),
                            ("layer.1.attention.o_proj.weight", "blocks.1.attn.proj.weight"),
                            ("layer.1.norm2.bias", "blocks.1.norm2.bias"), ("norm.weight", "norm.weight"),
                            ("embeddings.register_tokens", "reg_token"), ("embeddings.cls_token", "cls_token"),
                            ("embeddings.patch_embeddings.weight", "patch_embed.proj.weight")):
        assert torch.equal(c[destino], e[origen]), destino
    assert not any(k.endswith(("q_proj.bias", "k_proj.bias", "v_proj.bias")) for k in c)
    assert len(estado_de_timm(D.configuracion(VITS))) == 162               # los del archivo real de timm


def test_convertir_falla_si_falta_o_sobra_un_tensor():
    cfg = D.configuracion(VITS, pequeno=True)
    e = estado_de_timm(cfg)
    falta = dict(e)
    falta.pop("blocks.1.gamma_1")
    with pytest.raises(KeyError, match="falta"):
        D.convertir(falta, cfg)
    with pytest.raises(KeyError, match="sin destino"):                     # p. ej. una variante «qkvb» de timm
        D.convertir({**e, "blocks.0.attn.q_bias": torch.zeros(cfg.hidden_size)}, cfg)
    with pytest.raises(ValueError):
        D.convertir({**e, "blocks.0.attn.qkv.weight": e["blocks.0.attn.qkv.weight"][: 2 * cfg.hidden_size]}, cfg)


def aleatorizar(modelo, semilla=0):
    """Pesos al azar de tamaño apreciable (las escalas de capa valen 1e-5 al inicio: los bloques no pesarían)."""
    g = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for n, p in modelo.named_parameters():
            centro = 1.0 if ("gamma" in n or "lambda1" in n or (".norm" in "." + n and n.endswith("weight"))) else 0.0
            p.copy_(centro + 0.3 * torch.randn(p.shape, generator=g))
    return modelo.eval()


def test_el_modelo_convertido_calcula_lo_mismo_que_el_de_timm():
    """Con pesos al azar y rejillas no cuadradas: la misma red que timm en las capas que lee la cabeza y al final. Una
    conversión con q y v cruzadas no pasaría la compuerta."""
    timm = pytest.importorskip("timm")
    from transformers import DINOv3ViTModel
    de_timm = aleatorizar(timm.create_model(D.TIMM[VITS], pretrained=False, num_classes=0, embed_dim=32, depth=4,
                                            num_heads=2, mlp_ratio=2))
    cfg = D.configuracion(VITS, pequeno=True)
    m = DINOv3ViTModel(cfg)
    m.load_state_dict(D.convertir(de_timm.state_dict(), cfg), strict=True)
    m.eval()
    capas = D.capas_de_la_cabeza(len(m.layer))
    for tam in ((96, 128), (64, 160)):
        x = D.entrada_referencia(*tam)
        a, b = D.salidas(m, x, capas), D.salidas_timm(de_timm, x, capas)
        assert [t.shape for t in a] == [t.shape for t in b] and a[0].shape[1] == 5 + (tam[0] // 16) * (tam[1] // 16)
        assert max(D.error_relativo(u, v) for u, v in zip(a, b)) < 1e-5
        with torch.no_grad():
            assert D.error_relativo(m(pixel_values=x).last_hidden_state, de_timm.forward_features(x)) < 1e-5
    mal = D.convertir(de_timm.state_dict(), cfg)
    q, v = "layer.0.attention.q_proj.weight", "layer.0.attention.v_proj.weight"
    mal[q], mal[v] = mal[v], mal[q]
    m.load_state_dict(mal, strict=True)
    assert D.error_relativo(D.salidas(m, x, capas)[-1], b[-1]) > 10 * D.TOLERANCIA


# -------------------------------------------------------------------------------------------------- la compuerta
def referencia_de(tmp_path, modelo, pesos="pesos de prueba", tam=(96, 128)):
    capas = D.capas_de_la_cabeza(len(modelo.layer))
    sal = D.salidas(modelo, D.entrada_referencia(*tam), capas)
    ruta = tmp_path / "referencia.npz"
    np.savez_compressed(ruta, tam=np.array(tam), capas=np.array(capas), pesos_sha256=np.array(pesos),
                        timm=np.array("prueba"), **{f"capa_{c + 1}": t.numpy() for c, t in zip(capas, sal)})
    return ruta


def test_la_entrada_de_referencia_es_fija_y_no_es_cuadrada():
    x = D.entrada_referencia(*D.TAM_REFERENCIA)
    assert x.shape == (1, 3, 96, 128) and torch.equal(x, D.entrada_referencia(96, 128))
    u8 = (x[0] * D.STD + D.MEAN) * 255
    assert torch.allclose(u8, u8.round(), atol=1e-3) and u8.min() >= -1e-3 and u8.max() <= 255 + 1e-3
    assert x.std() > 0.5 and not torch.equal(x[0, 0], x[0, 1])
    assert float(x[0, 0, 0, 0]) == pytest.approx((0 / 255 - 0.485) / 0.229)      # un valor a mano: el píxel (0, 0)


def test_la_compuerta_pasa_con_la_misma_red_y_no_con_otra(tmp_path):
    m = aleatorizar(D.cargar(VITS, pesos=False))
    ref = referencia_de(tmp_path, m)
    res = D.compuerta(m, VITS, referencia=ref, registrar=False)
    assert res["error_relativo_max"] < 1e-6 and set(res["error_relativo"]) == {"capa_2", "capa_3", "capa_4"}
    assert res["tolerancia"] == D.TOLERANCIA and res["entrada"] == [96, 128]
    with torch.no_grad():                                  # un cambio del 2 % en una sola matriz
        m.layer[1].mlp.down_proj.weight.mul_(1.02)
    with pytest.raises(RuntimeError, match="no coincide"):
        D.compuerta(m, VITS, referencia=ref, registrar=False)
    with pytest.raises(RuntimeError, match="falta la referencia"):
        D.compuerta(m, VITS, referencia=tmp_path / "no_esta.npz", registrar=False)


def test_la_compuerta_no_acepta_otra_referencia_que_la_registrada(tmp_path):
    """Con el registro (lo que hace la carga), el SHA-256 de la referencia tiene que ser el fijado en `procedencia`."""
    m = aleatorizar(D.cargar(VITS, pesos=False))
    antes = dict(P._REGISTRO)
    try:
        with pytest.raises(RuntimeError, match="SHA-256"):
            D.compuerta(m, VITS, referencia=referencia_de(tmp_path, m))
        assert f"compuerta_{VITS}_timm" not in P._REGISTRO
    finally:
        P._REGISTRO.clear()
        P._REGISTRO.update(antes)


def test_la_referencia_guardada_es_la_registrada():
    ruta = D.ruta_referencia(VITS)
    assert P.sha256(ruta) == P.SHA256_ESPERADO[f"referencia_{VITS}_timm.npz"]
    z = np.load(ruta)
    meta = json.loads(ruta.with_suffix(".json").read_text(encoding="utf-8"))
    assert tuple(int(v) for v in z["tam"]) == D.TAM_REFERENCIA and tuple(int(c) for c in z["capas"]) == (5, 8, 11)
    assert all(z[f"capa_{c}"].shape == (1, 5 + 6 * 8, 384) and z[f"capa_{c}"].dtype == np.float32 for c in (6, 9, 12))
    assert str(z["pesos_sha256"]) == meta["pesos_sha256"] == P.SHA256_ESPERADO[f"{VITS}_timm.safetensors"]
    assert meta["referencia_sha256"] == P.sha256(ruta) and meta["tolerancia"] == D.TOLERANCIA
    assert set(meta["error_relativo_en_vivo"]) == {"96x128", "480x640"}
    assert max(max(e.values()) for e in meta["error_relativo_en_vivo"].values()) < D.TOLERANCIA


def test_los_pesos_reales_pasan_la_compuerta():
    """Con los pesos de timm en disco: la carga los convierte, pasa la compuerta y deja constancia. Sin ellos, se
    salta."""
    ruta = RAIZ / "third_party" / "dinov3_timm_pesos" / P.DINOV3_TIMM[VITS][0].split("/")[1] / "model.safetensors"
    if not ruta.exists():
        pytest.skip("faltan los pesos de timm de DINOv3 ViT-S/16")
    antes = dict(P._REGISTRO)
    try:
        m = rgbd.cargar_dinov3(VITS, pesos=True)
        assert len(m.layer) == 12 and not m.training and not any(p.requires_grad for p in m.parameters())
        assert sum(p.numel() for p in m.parameters()) == 21_586_944 + 384                    # + mask_token
        r = P._REGISTRO[f"compuerta_{VITS}_timm"]
        assert r["error_relativo_max"] < 1e-4 and r["tolerancia"] == 1e-3 and r["timm"] == "1.0.30"
        assert P._REGISTRO[f"{VITS}_timm.safetensors"]["sha256"] == r["pesos_sha256"]
        assert "compuerta_dinov3_vits16_timm" in P.entorno()["pesos"]                      # va al resultado.json
        with torch.no_grad():                               # la misma carga con un peso cambiado no pasa
            m.layer[4].mlp.up_proj.weight.mul_(1.05)
        with pytest.raises(RuntimeError, match="no se entrena"):
            D.compuerta(m, VITS)
    finally:
        P._REGISTRO.clear()
        P._REGISTRO.update(antes)


def test_la_procedencia_de_d13_no_cambia():
    assert P.DINOV3_HF == {
        "dinov3_vitl16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
        "dinov3_vitb16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "5931719e67bbdb9737e363e781fb0c67687896bc")}
    assert P.SHA256_ESPERADO["dinov3_vitl16.safetensors"].startswith("dcb2e451")
    assert P.SHA256_ESPERADO["efficientvit_seg_b1_ade20k.pt"].startswith("59cca6a7")
    assert set(rgbd.DINOV3_ARQ) == {"dinov3_vitl16", "dinov3_vitb16"} and VITS not in rgbd.DINOV3_ARQ
    assert E.EXPERIMENTOS["E11dino"].color == "dinov3_vitl16" and not E.EXPERIMENTOS["E11dino"].aumento_color


# ------------------------------------------------------------------------------------------------------ el modelo
def construir(exp, semilla=0):
    torch.manual_seed(semilla)
    return E.construir(exp).eval()


@pytest.fixture(scope="module")
def entrada():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, H, W, generator=g)
    p = 1 + 4 * torch.rand(2, 1, H, W, generator=g)
    return x, p, torch.ones_like(p, dtype=torch.bool)


def test_d19_es_e11da_con_otro_codificador_y_con_barrido():
    base = E.EXPERIMENTOS["E11da"]
    for exp in D19:
        y = E.EXPERIMENTOS[exp]
        assert dataclasses.replace(base, lr_de=None, color=COLOR[exp], familia=y.familia, que=y.que) == y
        assert exp in E.BORDE and exp not in E.AUX                         # barrido de lr con la regla del extremo


@pytest.mark.modelo
@torch.no_grad()
@pytest.mark.parametrize("exp", D19)
def test_al_inicio_cada_variante_es_su_solo_color(entrada, exp):
    """Con W y W' en cero, la red con profundidad es la de solo color con el mismo codificador."""
    x, p, v = entrada
    torch.manual_seed(0)
    solo = rgbd.RGBD("rgb", entrenable=("stage4",), color=COLOR[exp]).eval()
    m = construir(exp)
    assert torch.equal(solo(x), m(x, p, v)) and tuple(m(x, p, v).shape) == (2, 40, H // 8, W // 8)


@pytest.mark.modelo
@pytest.mark.parametrize("exp,esperado", [
    ("E11daS", {"evit.head", "fus", "fus_cod", "adapt", "dino.layer.3"}),                  # 4 capas en las pruebas
    ("E11daB2", {"evit.head", "fus", "fus_cod", "evit.backbone.stages.3"})])
def test_solo_se_entrena_lo_previsto(entrada, exp, esperado):
    x, p, v = entrada
    m = construir(exp)
    m.train()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for q in m.fus.parameters():
            q.copy_(0.05 * torch.randn(q.shape, generator=g))
    m(x, p, v).pow(2).mean().backward()
    con_grad = {n for n, q in m.named_parameters() if q.grad is not None and q.grad.abs().sum() > 0}
    for n, q in m.named_parameters():
        assert q.requires_grad == any(n.startswith(e) for e in esperado), n
    assert all(any(n.startswith(e) for e in esperado) for n in con_grad)
    assert all(any(n.startswith(e) for n in con_grad) for e in esperado)
    assert not m.evit.backbone.training and not m.defm.training
    assert m.dino is None or not any(s.training for s in m.dino.modules())                 # RoPE sin aumento


@pytest.mark.modelo
@torch.no_grad()
def test_el_vits_da_a_la_cabeza_del_b1_sus_tres_escalas(entrada):
    x, p, v = entrada
    a, b = construir("E11da"), construir("E11daS")
    fa, fb = a.color(x), b.color(x)
    for c, _ in b.pares:
        assert fa[c].shape == fb[c].shape, c
    n = len(b.dino.layer)
    assert b.capas_dino == D.capas_de_la_cabeza(n)[:2] and b.fus_cod.out_channels == b.dino.config.hidden_size
    capa = b.dino.layer[0].attention
    assert capa.q_proj.bias is None and capa.k_proj.bias is None and capa.v_proj.bias is None
    assert b.evit.head.output_ops[0].op_list[-1].conv.in_channels == 64                    # la cabeza del B1
    t = b.color(x, 3)["tokens3"]                         # recorrer las capas a mano da lo que `transformers`
    for capa in b.dino.layer[b.capas_dino[1] + 1:]:
        t = capa(t, position_embeddings=b.dino.rope_embeddings(x))
    assert torch.allclose(b.dino.norm(t), b.dino(pixel_values=x).last_hidden_state, atol=1e-6)
    assert torch.equal(D.salidas(b.dino, x, D.capas_de_la_cabeza(n))[-1], b.dino.norm(t))  # y lo que mira la compuerta


@pytest.mark.modelo
@torch.no_grad()
def test_el_b2_trae_sus_anchuras_y_su_cabeza(entrada):
    x, p, v = entrada
    m = construir("E11daB2")
    f, fd = m.color(x), rgbd.rasgos_defm(m.defm, p, v, "c3p4c5")
    assert m.dino is None and [f[c].shape[1] for c, _ in m.pares] == [96, 192, 384]
    for c, d in m.pares:
        assert f[c].shape[-2:] == fd[d].shape[-2:], c
        assert (m.fus[c].in_channels, m.fus[c].out_channels) == (rgbd.CANALES_PROF[d], f[c].shape[1])
    assert (m.fus_cod.in_channels, m.fus_cod.out_channels) == (128, 192)
    clasificador = m.evit.head.output_ops[0].op_list[-1].conv
    assert (clasificador.in_channels, clasificador.out_channels) == (96, 40)
    assert sum(q.numel() for q in m.evit.backbone.parameters()) > 3 * sum(
        q.numel() for q in construir("E11da").evit.backbone.parameters())


@pytest.mark.modelo
@pytest.mark.parametrize("color", ["dinov3_vits16", "evit_b2"])
@pytest.mark.parametrize("kw", [dict(fusion="mlca"), dict(fusion="concat", codificador="mlca", mascara="binaria"),
                                dict(fusion="respaldo"), dict(fusion="rgb", entrenable=("stage3",)),
                                dict(fusion="rgb", aux_prof=True)])
def test_opciones_invalidas_con_los_codificadores_de_d19(color, kw):
    with pytest.raises(ValueError):
        rgbd.RGBD(color=color, **kw)
    with pytest.raises(ValueError):
        rgbd.RGBD(color="evit_b3")


@pytest.mark.modelo
def test_los_pesos_del_b2_tienen_su_propia_variable(monkeypatch):
    """RGBD_EVIT_PESOS es el archivo del B1: el B2 no lo usa (su SHA-256 no coincidiría)."""
    import efficientvit_seg as S
    vistas = []

    def alto(nombre, variable, repo, revision):
        vistas.append((nombre, variable, repo, revision))
        raise RuntimeError("hasta aquí")
    monkeypatch.setattr(P, "ruta_pesos", alto)
    for variante in ("b1", "b2"):
        with pytest.raises(RuntimeError, match="hasta aquí"):
            S.cargar_efficientvit(variante, "ade20k", pesos=True)
    assert vistas == [("efficientvit_seg_b1_ade20k.pt", "RGBD_EVIT_PESOS", P.EVIT_HF_REPO, P.EVIT_HF_REVISION),
                      ("efficientvit_seg_b2_ade20k.pt", "RGBD_EVIT_B2_PESOS", P.EVIT_HF_REPO, P.EVIT_HF_REVISION)]
    assert P.SHA256_ESPERADO["efficientvit_seg_b2_ade20k.pt"].startswith("fabfa716")


@pytest.mark.modelo
@torch.no_grad()
def test_el_costo_cuenta_dinov3_y_sus_adaptadores_como_color(entrada):
    import coste
    x, p, v = entrada
    for exp in ("E11da",) + D19:
        m = construir(exp)
        tot, ent, por = coste.contar(m)
        fl, por_f = coste.flops(m, x, p, v)
        assert sum(por.values()) == tot and ent == sum(q.numel() for q in m.entrenables())
        assert sum(por_f.values()) == fl and all(por_f[g] > 0 for g in coste.GRUPOS), exp
    m = construir("E11daS")
    assert coste.contar(m)[2]["color"] == sum(q.numel() for q in m.dino.parameters()) + sum(
        q.numel() for q in m.adapt.parameters())


# ------------------------------------------------------------------------------------------------ el entrenamiento
@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "RUNS", tmp_path)
    return tmp_path


@pytest.mark.modelo
@pytest.mark.lenta
@pytest.mark.parametrize("exp", D19)
def test_cada_variante_entrena_evalua_y_se_recarga(runs, exp):
    out = E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=2, guardar_cada=1)
    assert list(out["resultados"]) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert out["huella"] == E.huella(exp, 1e-3, 0, 1, 8, False, False, None)
    assert out["config"]["color"] == COLOR[exp] and out["config"]["aumento_color"] and out["entorno"]["sin_pesos"]
    d = runs / E.nombre_corrida(exp, 1e-3, 0)
    z = np.load(d / "por_imagen.npz")
    miou = 100 * float(np.mean(z["completa_inter"].sum(0) / np.maximum(z["completa_union"].sum(0), 1)))
    assert abs(miou - out["resultados"]["completa"]["miou"]) < 1e-9
    assert not (d / "estado.pt").exists()                  # como en D-13: se borra al terminar
    guardado = torch.load(d / "cabeza.pt", weights_only=True)
    partes = {k.split(".")[0] for k in guardado}
    if exp == "E11daS":
        assert partes == {"evit", "dino", "adapt", "fus", "fus_cod"}
        assert all(k.startswith("dino.layer.3.") for k in guardado if k.startswith("dino."))       # lo que se ajusta
        assert not any(k.startswith("evit.backbone") for k in guardado)
    else:
        assert partes == {"evit", "fus", "fus_cod"}
        assert all(k.startswith(("evit.head.", "evit.backbone.stages.3.")) for k in guardado if k.startswith("evit."))
    modelo, _ = E.cargar(d)
    datos = E.nyuv2.cache("test")
    de_nuevo = E.evaluar(modelo, datos, np.arange(len(datos["rgb"])), ["completa", "sin"])
    assert de_nuevo["completa"] == out["resultados"]["completa"] and de_nuevo["sin"] == out["resultados"]["sin"]
    E.entrenar(exp, 1e-3, 0, validacion=True, epocas=1, pasos_max=2, guardar_cada=1)
    dv = runs / E.nombre_corrida(exp, 1e-3, 0, validacion=True)
    assert (dv / "resultado.json").exists() and not (dv / "cabeza.pt").exists() and not (dv / "estado.pt").exists()


def _entradas(monkeypatch, exp, pasos=4):
    """Lo que recibe el modelo en cada paso del entrenamiento: (color normalizado, profundidad en m)."""
    vistas = []
    original = rgbd.RGBD.forward

    def espia(self, rgb_norm, prof_m=None, valida=None, todo=False, rasgos=False):
        if self.training:
            vistas.append((rgb_norm.detach().clone(), prof_m.detach().clone()))
        return original(self, rgb_norm, prof_m, valida, todo, rasgos)
    monkeypatch.setattr(rgbd.RGBD, "forward", espia)
    E.entrenar(exp, 1e-3, 0, epocas=2, pasos_max=pasos, nombre=f"entradas_{exp}")
    monkeypatch.setattr(rgbd.RGBD, "forward", original)
    return vistas


@pytest.mark.modelo
@pytest.mark.lenta
def test_d19_ve_en_cada_paso_lo_mismo_que_e11da(runs, monkeypatch):
    """Por semilla, los mismos lotes, el mismo recorte y volteo, el mismo aumento del color y la misma profundidad
    quitada que E11da: lo único que cambia es la red."""
    v = {e: _entradas(monkeypatch, e) for e in ("E11da", "E11d") + D19}
    assert all(len(x) == 4 for x in v.values())
    for exp in D19:
        for (color_a, prof_a), (color_b, prof_b) in zip(v["E11da"], v[exp]):
            assert torch.equal(color_a, color_b) and torch.equal(prof_a, prof_b)
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(v["E11da"], v["E11d"]))        # con el aumento del color
    assert any((p == 0).flatten(1).all(1).any() for _, p in v["E11daS"])                    # y con el dropout


@pytest.mark.modelo
@pytest.mark.lenta
def test_d19_reanudar_da_el_mismo_resultado(runs):
    """El último cuarto de DINOv3 y el generador del aumento se guardan en estado.pt y se recuperan."""
    E.entrenar("E11daS", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=0, nombre="seguida19")
    with pytest.raises(KeyboardInterrupt):
        E.entrenar("E11daS", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, cortar_en=3, nombre="cortada19")
    estado = torch.load(runs / "cortada19" / "estado.pt", weights_only=False)
    assert "gen_c" in estado and any(k.startswith("dino.layer.3.") for k in estado["modelo"])
    E.entrenar("E11daS", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, nombre="cortada19")
    a, b = (torch.load(runs / n / "cabeza.pt", weights_only=True) for n in ("seguida19", "cortada19"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_d19_completo_barre_la_lr_con_la_regla_del_extremo(runs, monkeypatch):
    """A diferencia de D-18, la lr no se hereda de E11d: barrido en la validación, la regla del extremo y 3 semillas.
    `estadistica` encuentra la lr elegida."""
    import estadistica
    miou = {3e-4: 50.0, 1e-3: 49.0, 3e-3: 48.0, 1e-4: 49.5}
    llamadas = []

    def falso(exp, lr, semilla, validacion=False, aux=None, **kw):
        llamadas.append((exp, lr, semilla, validacion, aux))
        d = runs / E.nombre_corrida(exp, lr, semilla, validacion, aux)
        d.mkdir(parents=True, exist_ok=True)
        (d / "resultado.json").write_text(json.dumps(
            {"exp": exp, "lr": lr, "aux": aux, "huella": "x", "clases": [],
             "resultados": {"completa": {"miou": miou[lr]}}}), encoding="utf-8")
    monkeypatch.setattr(E, "entrenar", falso)
    E.completo("E11daS")
    assert [x[1] for x in llamadas if x[3]] == [3e-4, 1e-3, 3e-3, 1e-4]              # 3e-4 quedó en el extremo
    assert [x for x in llamadas if not x[3]] == [("E11daS", 3e-4, s, False, None) for s in range(3)]
    clave, val = estadistica.lr_elegida(runs, "E11daS")
    assert clave == (3e-4, None) and len(val) == 4
    assert ("E11daS", "E11da") in [(a, b) for a, b, _ in estadistica.PARES]
    assert ("E11daS", "E11daB2") in [(a, b) for a, b, _ in estadistica.PARES]


# ------------------------------------------------------------- ampliación: qué se ajusta dentro de E11daS
AJUSTE = {"E11daSc": (), "E11daSu": ("stage4", "defm_layer4")}


def test_la_ampliacion_solo_cambia_lo_que_se_ajusta():
    base = E.EXPERIMENTOS["E11daS"]
    for exp, entrenable in AJUSTE.items():
        y = E.EXPERIMENTOS[exp]
        assert dataclasses.replace(base, entrenable=entrenable, lr_de="E11daS", familia=y.familia, que=y.que) == y
        assert exp not in E.AUX                                   # sin barrido: la lr de E11daS


@pytest.mark.modelo
@pytest.mark.parametrize("exp,esperado", [
    ("E11daSc", {"evit.head", "fus", "fus_cod", "adapt"}),
    ("E11daSu", {"evit.head", "fus", "fus_cod", "adapt", "dino.layer.3", "defm.backbone.layer4"})])
def test_la_ampliacion_entrena_lo_previsto_y_empieza_como_e11das(entrada, exp, esperado):
    x, p, v = entrada
    m, base = construir(exp), construir("E11daS")
    with torch.no_grad():
        assert torch.equal(m(x, p, v), base(x, p, v))             # la misma red al inicio
    m.train()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for q in list(m.fus.parameters()) + list(m.fus_cod.parameters()):
            q.copy_(0.05 * torch.randn(q.shape, generator=g))
    m(x, p, v).pow(2).mean().backward()
    con_grad = {n for n, q in m.named_parameters() if q.grad is not None and q.grad.abs().sum() > 0}
    for n, q in m.named_parameters():
        assert q.requires_grad == any(n.startswith(e) for e in esperado), n
    assert all(any(n.startswith(e) for n in con_grad) for e in esperado)


@pytest.mark.modelo
@pytest.mark.lenta
def test_la_ampliacion_entrena_con_la_lr_de_e11das(runs, monkeypatch):
    for exp in AJUSTE:
        out = E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=2)
        assert list(out["resultados"]) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
        E.cargar(runs / E.nombre_corrida(exp, 1e-3, 0))
    llamadas = []
    d = runs / E.nombre_corrida("E11daS", 3e-4, 0, True)
    d.mkdir()
    (d / "resultado.json").write_text(json.dumps({"exp": "E11daS", "lr": 3e-4, "huella": "x",
                                                  "resultados": {"completa": {"miou": 50.0}}}), encoding="utf-8")
    monkeypatch.setattr(E, "entrenar", lambda exp, lr, s, **kw: llamadas.append((exp, lr, s)))
    E.completo("E11daSu")
    assert llamadas == [("E11daSu", 3e-4, s) for s in range(3)]


# -------------------------------------------------------------------------- nada de lo anterior cambia (huellas)
# Huellas antes de D-19: las de antes de D-18 más E11da, E11dd y E11dda (calculadas con el código de a21bad2, en el
# entorno de las pruebas), con lr 1e-3, semilla 0, 60 épocas, lote 8, en el test.
HUELLAS_ANTES_DE_D19 = {**HUELLAS_ANTES_DE_D18, "E11da": "69f0819c6d0230bf", "E11dd": "db95bebf25219272",
                        "E11dda": "dcc2148c6be26e65"}


def test_d19_no_cambia_la_huella_de_los_experimentos_anteriores():
    """D-19 no añade ningún campo a la configuración: las corridas de D-01 a D-18 siguen reconociéndose."""
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D19} == HUELLAS_ANTES_DE_D19
    assert set(HUELLAS_ANTES_DE_D19) | set(D19) | set(AJUSTE) | {"E11daSr", "E11daSd", "E11daSrd", "E1aS"} \
        <= set(E.EXPERIMENTOS)                    # desde D-22, que no quede ninguno fuera se comprueba en test_d22
    assert E.huella("E7", 1e-3, 0, 60, 8, True, False, 3.0) == "28991c26bef37cec"
    assert E.huella("E11dm", 1e-3, 0, 60, 8, False, False, 0.5) == "05ffd699dbf80c51"
    nuevas = {E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in D19}
    assert len(nuevas) == 2 and not nuevas & set(HUELLAS_ANTES_DE_D19.values())
    d22 = ("escala", "drop_path", "ema", "pesos_clase", "lovasz", "lora", "cabeza_ancho")      # ver test_d22
    assert [f.name for f in dataclasses.fields(E.Exp) if f.name not in d22] == [
        "fusion", "entrenable", "aux", "fijo", "rasgos", "codificador", "dropout", "huecos", "mascara", "umbral",
        "gen_fallos", "borde", "historico", "color", "maestro", "temperatura", "lr_de", "aumento_color",
        "dropout_color", "familia", "que"]


# ---------------------------------------------------------------------------------------- el criterio (sin GPU)
def herramienta(nombre):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "tools" / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


CLASES = [f"clase{i}" for i in range(40)]


def corridas_sinteticas(runs, iou, n=80, lr=None):
    """Corridas del test (3 semillas) de E11da, E11daS y E11daB2 con por_imagen.npz y resultado.json sintéticos:
    `iou(exp, s, cond)` es la IoU de todas las clases. Más las validaciones que `estadistica.cargar` busca."""
    lr = lr or {"E11da": 1e-3, "E11daS": 3e-4, "E11daB2": 1e-3}
    rng = np.random.default_rng(0)
    union = rng.integers(5000, 15000, (n, 40))             # uniones grandes: el redondeo no mueve las cifras
    conds = rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA

    def escribir(nombre, out):
        d = runs / nombre
        d.mkdir(parents=True, exist_ok=True)
        (d / "resultado.json").write_text(json.dumps(out), encoding="utf-8")
        return d
    escribir(E.nombre_corrida("E11d", 1e-3, 0, True), {"exp": "E11d", "lr": 1e-3, "huella": "x",
                                                        "resultados": {"completa": {"miou": 47.0}}})
    for exp in D19:
        for x, m in ((3e-4, 50.0), (1e-3, 49.0), (3e-3, 48.0)):
            escribir(E.nombre_corrida(exp, x, 0, True), {
                "exp": exp, "lr": x, "huella": "x",
                "resultados": {"completa": {"miou": m + (2.0 if x == lr[exp] else 0.0)}}})
    for exp in ("E11da",) + D19:
        for s in range(3):
            pi, res = {}, {}
            for c in conds:
                inter = np.round(union * iou(exp, s, c)).astype(np.int64)
                pi[f"{c}_inter"], pi[f"{c}_union"] = inter, union
                por_clase = 100 * inter.sum(0) / union.sum(0)
                res[c] = {"miou": float(por_clase.mean()), "iou_clase": [float(v) for v in por_clase]}
            d = escribir(E.nombre_corrida(exp, lr[exp], s), {"exp": exp, "lr": lr[exp], "semilla": s, "huella": "x",
                                                             "clases": CLASES, "resultados": res})
            np.savez_compressed(d / "por_imagen.npz", indices=np.arange(n), **pi)


def iou_d19(exp, s, cond):
    """E11daS +4 y E11daB2 +2 sobre E11da con la completa; el aporte de la profundidad, 4, 2 y 4 puntos."""
    color = {"E11da": 0.48, "E11daS": 0.54, "E11daB2": 0.50}[exp]
    aporte = {"E11da": 0.04, "E11daS": 0.02, "E11daB2": 0.04}[exp]
    return color + (0.0 if cond == "sin" else aporte) + 0.001 * s


def test_criterio_d19_recupera_las_diferencias_y_aplica_la_regla(tmp_path):
    t = herramienta("criterio_d19")
    corridas_sinteticas(tmp_path, iou_d19)
    L, res = t.criterio(tmp_path)
    assert res["lr"] == {"E11da": 1e-3, "E11daS": 3e-4, "E11daB2": 1e-3}
    p1 = {f["contraste"]: f for f in res["principal1"]}
    assert p1["E11daS − E11da"]["dif"] == pytest.approx(4.0, abs=0.05) and p1["E11daS − E11da"]["veredicto"] == "aporta"
    assert p1["E11daB2 − E11da"]["dif"] == pytest.approx(2.0, abs=0.05)
    assert p1["E11daS − E11daB2"]["dif"] == pytest.approx(2.0, abs=0.05)
    assert all(len(f["semillas"]) == 3 for f in res["principal1"])
    a = {f["contraste"]: f for f in res["principal2_aporte"]}
    assert a["A de E11daS"]["dif"] == pytest.approx(2.0, abs=0.05) and a["A de E11daS"]["veredicto"] == "aporta"
    assert res["aporte_base"]["dif"] == pytest.approx(4.0, abs=0.05)
    dd = {f["contraste"]: f for f in res["principal2_diferencia"]}
    assert dd["A de E11daS − A de E11da"]["dif"] == pytest.approx(-2.0, abs=0.05)
    assert dd["A de E11daS − A de E11da"]["veredicto"] == "aporta menos"
    assert abs(dd["A de E11daB2 − A de E11da"]["dif"]) < 0.05 and dd["A de E11daB2 − A de E11da"][
        "veredicto"] != "aporta menos"
    assert [f["contraste"] for f in res["guarda"]["E11daS"]] == list(t.GUARDA)
    assert res["candidata"]["cumple"] == {"E11daS": None, "E11daB2": None}               # falta Δ21
    (tmp_path / "d19").mkdir()
    (tmp_path / "d19" / "analisis_d19.json").write_text(json.dumps({"guarda": [
        {"variante": "E11daS", "delta21": 6.0, "veredicto": "aporta"},
        {"variante": "E11daB2", "delta21": -1.0, "veredicto": "perjudica"}]}), encoding="utf-8")
    L, res = t.criterio(tmp_path)
    assert res["candidata"] == {"cumple": {"E11daS": True, "E11daB2": False}, "resultado": "E11daS"}
    assert any("no cambia por sí solo el modelo del robot" in x for x in L)


def test_criterio_d19_usa_el_remuestreo_de_d06(tmp_path):
    """Con dos modelos y una condición, las cifras son las de `tools/criterio_d06.py`: el mismo remuestreo."""
    import estadistica
    t, d06 = herramienta("criterio_d19"), herramienta("criterio_d06")
    corridas_sinteticas(tmp_path, iou_d19, n=40)
    a, b = estadistica.cargar(tmp_path, "E11daS"), estadistica.cargar(tmp_path, "E11da")
    obs, d, p = d06.boot(a, b, "cruda", B=300)
    obs2, sem, d2, p2 = t.remuestreo([(+1, a, "cruda"), (-1, b, "cruda")], B=300)
    assert obs2 == pytest.approx(obs) and np.allclose(d, d2) and p == p2 and len(sem) == 3


def test_la_regla_de_la_candidata():
    t = herramienta("criterio_d19")

    def p1(s, b2, s_b2):
        return [{"contraste": "E11daS − E11da", "veredicto": s}, {"contraste": "E11daB2 − E11da", "veredicto": b2},
                {"contraste": "E11daS − E11daB2", "veredicto": s_b2}]

    def guarda(s="no concluyente", b2="no concluyente"):
        return {"E11daS": [{"contraste": "cruda", "veredicto": s}],
                "E11daB2": [{"contraste": "cruda", "veredicto": b2}]}
    bien = {"E11daS": "aporta", "E11daB2": "no concluyente"}
    assert t.candidata(p1("aporta", "aporta", "aporta"), guarda(), bien)[1] == "E11daS"
    assert t.candidata(p1("aporta", "aporta", "no concluyente"), guarda(), bien)[1] == "E11daB2"   # la más barata
    assert t.candidata(p1("aporta", "no concluyente", "no concluyente"), guarda(), bien)[1] == "E11daS"
    assert t.candidata(p1("aporta", "aporta", "aporta"), guarda(s="perjudica"), bien)[1] == "E11daB2"
    assert t.candidata(p1("aporta", "aporta", "aporta"), guarda(), {**bien, "E11daS": "perjudica"})[1] == "E11daB2"
    assert t.candidata(p1("no concluyente", "no aporta", "aporta"), guarda(), bien)[1].startswith("ninguna")
    assert t.candidata(p1("aporta", "no aporta", "aporta"), guarda(), None)[1].startswith("pendiente")
    assert t.candidata(p1("no aporta", "no aporta", "aporta"), guarda(), None)[1].startswith("ninguna")


def test_el_analisis_del_color_de_d19(tmp_path):
    """Δ21 y la DD con cifras sintéticas: E11daS cae la mitad que E11da con el color degradado."""
    t = herramienta("evaluar_color_d19")
    rng = np.random.default_rng(0)
    n, modelos = 60, (t.BASE,) + t.VARIANTES
    union = rng.integers(5000, 15000, (n, 40)).astype(float)
    limpio = {"E11da": 0.52, "E11daS": 0.56, "E11daB2": 0.54}
    caida = {"E11da": 0.12, "E11daS": 0.06, "E11daB2": 0.12}

    def iou(exp, s, k, cond):
        degradado = k != "limpio"
        sin = (0.07 if degradado else 0.04) if cond == "sin" else 0.0      # la profundidad aporta 3 puntos más
        return limpio[exp] - (caida[exp] if degradado else 0.0) - sin + 0.001 * s
    R = {(e, s, k, c): (np.round(union * iou(e, s, k, c)), union)
         for e in modelos for s in range(3) for k in t.D17.claves() for c in t.CONDS}
    W = rng.multinomial(n, np.full(n, 1 / n), size=400).astype(float)
    L, res = t.analizar_cifras(t.D18.Cifras(R, W, {e: [0, 1, 2] for e in modelos}))
    g = {f["variante"]: f for f in res["guarda"]}
    assert g["E11daS"]["delta21"] == pytest.approx(10.0, abs=0.05) and g["E11daS"]["veredicto"] == "aporta"
    assert g["E11daB2"]["delta21"] == pytest.approx(2.0, abs=0.05)
    assert res["media21"]["E11da"]["completa"] == pytest.approx(40.1, abs=0.05)
    entre = [f for f in res["descriptivo"]["delta21"]
             if (f["a"], f["b"], f["cond"]) == ("E11daS", "E11daB2", "completa")]
    assert len(entre) == 1 and entre[0]["dif"] == pytest.approx(8.0, abs=0.05)
    assert all(f["dd"] == pytest.approx(3.0, abs=0.05) for m in modelos for f in res["descriptivo"]["DD"][m])
    assert len(res["descriptivo"]["por condición"]) == 22 and len(res["tablas"]) == 22
    assert any("caída media" in x for x in L)
