# -*- coding: utf-8 -*-
"""D-24: DINOv3 ViT-B/16 de timm en lugar del ViT-S, sobre E11daS (E11daB) y sobre E11daSer (E11daBer).

En CPU, con datos sintéticos y pesos aleatorios, como las demás (D-06): que cada variante es su referencia con solo el
codificador; la arquitectura y la conversión del ViT-B; la compuerta y los nombres de sus archivos; qué se entrena; que
por semilla ve lo mismo que su referencia; el barrido; que nada de lo anterior cambia (tampoco D-13); y las herramientas
del criterio. Dos pruebas usan lo que haya en disco y, si falta, se saltan: la cabecera del archivo de timm del ViT-B y
sus pesos reales (para pasar la compuerta de verdad)."""
import dataclasses
import json
import re
import struct

import numpy as np
import pytest
import torch

import dinov3_timm as D
import entrenar_rgbd as E
import procedencia as P
import rgbd
from conftest import RAIZ
from test_d19 import (_entradas, aleatorizar, construir, entrada, herramienta, referencia_de,  # noqa: F401
                      runs)                                                                # entrada, runs: fixtures
from test_d23 import D23, HUELLAS_ANTES_DE_D23

VITB, VITS = "dinov3_vitb16_timm", "dinov3_vits16"
D24 = {"E11daB": "E11daS", "E11daBer": "E11daSer"}                 # variante: referencia
# Huellas de D-23 (calculadas con el código de 0d0fab8, en el entorno de las pruebas)
HUELLAS_ANTES_DE_D24 = {**HUELLAS_ANTES_DE_D23, "E11daSep": "dcbaf5683c8161a0", "E11daSer": "bec9311712809c20",
                        "E11daSepr": "e1e6f8096ec22cd1"}
ARCHIVO_VITB = RAIZ / "third_party" / "dinov3_timm_pesos" / "vit_base_patch16_dinov3.lvd1689m" / "model.safetensors"


# ------------------------------------------------------------------------------------------- configuración y huellas
def test_cada_variante_es_su_referencia_con_solo_el_vitb():
    for exp, ref in D24.items():
        y, r = E.EXPERIMENTOS[exp], E.EXPERIMENTOS[ref]
        lr_de = None if exp == "E11daB" else "E11daB"
        assert dataclasses.replace(r, color=VITB, lr_de=lr_de, familia=y.familia, que=y.que) == y, exp
        assert y.familia == "ViT-B D-24" and exp not in E.AUX
    assert "E11daB" in E.BORDE and E.EXPERIMENTOS["E11daB"].lr_de is None     # barre la lr, con la regla del extremo
    assert E.EXPERIMENTOS["E11daBer"].lr_de == "E11daB"                       # E11daBer, con la de E11daB
    assert E.EXPERIMENTOS["E11daBer"].huecos == "cruda" and E.EXPERIMENTOS["E11daBer"].escala == (0.5, 2.0)


def test_d24_no_cambia_la_huella_de_los_experimentos_anteriores():
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D24} == HUELLAS_ANTES_DE_D24
    assert set(HUELLAS_ANTES_DE_D24) == set(HUELLAS_ANTES_DE_D23) | set(D23)
    assert set(HUELLAS_ANTES_DE_D24) | set(D24) <= set(E.EXPERIMENTOS)    # desde D-25, la lista entera: test_d25
    nuevas = {E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in D24}
    assert len(nuevas) == 2 and not nuevas & set(HUELLAS_ANTES_DE_D24.values())
    assert [f.name for f in dataclasses.fields(E.Exp)] == [                               # D-24 no añade campos
        "fusion", "entrenable", "aux", "fijo", "rasgos", "codificador", "dropout", "huecos", "mascara", "umbral",
        "gen_fallos", "borde", "historico", "color", "maestro", "temperatura", "lr_de", "aumento_color",
        "dropout_color", "escala", "drop_path", "ema", "pesos_clase", "lovasz", "lora", "cabeza_ancho", "familia",
        "que"]
    import estadistica
    assert {(a, b) for a, b, _ in estadistica.PARES} >= {("E11daB", "E11daS"), ("E11daBer", "E11daSer")}


def test_d24_no_toca_d13_ni_los_nombres_del_vits():
    assert P.DINOV3_HF == {
        "dinov3_vitl16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
        "dinov3_vitb16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "5931719e67bbdb9737e363e781fb0c67687896bc")}
    assert P.SHA256_ESPERADO["dinov3_vitb16.safetensors"].startswith("9a21ac3d")         # el archivo de Meta (D-13)
    assert set(rgbd.DINOV3_ARQ) == {"dinov3_vitl16", "dinov3_vitb16"} and "dinov3_vitb16" not in D.ARQ
    # «dinov3_vitb16» sigue yendo por el camino de D-13 (con sesgos en q y v); el ViT-B de timm, sin ellos
    d13, vitb = rgbd.cargar_dinov3("dinov3_vitb16", pesos=False), rgbd.cargar_dinov3(VITB, pesos=False)
    assert d13.layer[0].attention.q_proj.bias is not None and vitb.layer[0].attention.q_proj.bias is None
    assert P.DINOV3_TIMM == {
        VITS: ("timm/vit_small_patch16_dinov3.lvd1689m", "3bf4720a82ec2066db88137180ff1f83a675cef0"),
        VITB: ("timm/vit_base_patch16_dinov3.lvd1689m", "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da")}
    assert P.SHA256_ESPERADO["dinov3_vits16_timm.safetensors"].startswith("2a1ec16a")
    assert P.SHA256_ESPERADO["dinov3_vitb16_timm.safetensors"].startswith("1f9ed8a2")
    assert D.raiz(VITS) == "dinov3_vits16_timm" and D.ruta_referencia(VITS).name == "dinov3_vits16_timm.npz"
    assert D.raiz(VITB) == VITB and D.ruta_referencia(VITB).name == "dinov3_vitb16_timm.npz"


def test_cada_vit_de_timm_tiene_su_variable(monkeypatch, tmp_path):
    """RGBD_DINOV3_TIMM_PESOS es el archivo del ViT-S: el ViT-B no lo usa (su SHA-256 no coincidiría)."""
    monkeypatch.setenv("RGBD_DINOV3_TIMM_PESOS", str(tmp_path / "vits.safetensors"))
    monkeypatch.setenv("RGBD_DINOV3_VITB_TIMM_PESOS", str(tmp_path / "vitb.safetensors"))
    assert P.ruta_dinov3_timm(VITS) == str(tmp_path / "vits.safetensors")
    assert P.ruta_dinov3_timm(VITB) == str(tmp_path / "vitb.safetensors")
    assert P.VARIABLE_TIMM == {VITS: "RGBD_DINOV3_TIMM_PESOS", VITB: "RGBD_DINOV3_VITB_TIMM_PESOS"}


# --------------------------------------------------------------------------------- arquitectura y conversión del ViT-B
def nombres_y_formas_de_timm(cfg):
    """Los tensores de un ViT de DINOv3 de timm (sin sesgos en qkv) y sus formas, sin crearlos."""
    d, m, r = cfg.hidden_size, cfg.intermediate_size, cfg.num_register_tokens
    f = {"cls_token": [1, 1, d], "reg_token": [1, r, d], "patch_embed.proj.weight": [d, 3, 16, 16],
         "patch_embed.proj.bias": [d], "norm.weight": [d], "norm.bias": [d]}
    for i in range(cfg.num_hidden_layers):
        a = f"blocks.{i}."
        f.update({a + "attn.qkv.weight": [3 * d, d], a + "attn.proj.weight": [d, d], a + "attn.proj.bias": [d],
                  a + "gamma_1": [d], a + "gamma_2": [d], a + "mlp.fc1.weight": [m, d], a + "mlp.fc1.bias": [m],
                  a + "mlp.fc2.weight": [d, m], a + "mlp.fc2.bias": [d], a + "norm1.weight": [d],
                  a + "norm1.bias": [d], a + "norm2.weight": [d], a + "norm2.bias": [d]})
    return f


def test_la_arquitectura_es_la_del_vitb_de_timm():
    from transformers import DINOv3ViTModel
    cfg = D.configuracion(VITB)
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size,
            cfg.num_register_tokens, cfg.patch_size) == (768, 12, 12, 3072, 4, 16)
    assert not (cfg.query_bias or cfg.key_bias or cfg.value_bias)          # timm no trae los sesgos de q, k y v
    assert D.TIMM[VITB] == "vit_base_patch16_dinov3" and D.capas_de_la_cabeza(cfg.num_hidden_layers) == (5, 8, 11)
    with torch.device("meta"):                                             # sin reservar memoria
        m = DINOv3ViTModel(cfg)
    assert sum(p.numel() for p in m.parameters()) == 85_641_216 + 768     # + mask_token (la tarjeta: 85.6 M)
    assert sum(p.numel() for p in m.layer[9:].parameters()) == 21_261_312  # las capas 10 a 12, las que se ajustan
    assert len(nombres_y_formas_de_timm(cfg)) == 162


def test_la_conversion_lleva_el_vitb_entero_a_la_red_de_transformers():
    """Con el tamaño real (en el dispositivo «meta», sin memoria): cada tensor de timm tiene su destino y la red de
    `transformers` queda cubierta, con las mismas formas."""
    from transformers import DINOv3ViTModel
    cfg = D.configuracion(VITB)
    c = D.convertir({k: torch.empty(s, device="meta") for k, s in nombres_y_formas_de_timm(cfg).items()}, cfg)
    with torch.device("meta"):
        m = DINOv3ViTModel(cfg)
    assert {k: tuple(v.shape) for k, v in c.items()} == {k: tuple(v.shape) for k, v in m.state_dict().items()}


def test_el_archivo_del_vitb_tiene_la_estructura_que_convierte_d19():
    """La cabecera del archivo de timm (sin cargar los pesos): los 162 tensores, con sus nombres y formas."""
    if not ARCHIVO_VITB.exists():
        pytest.skip("faltan los pesos de timm de DINOv3 ViT-B/16")
    with open(ARCHIVO_VITB, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        cab = json.loads(f.read(n))
    cab.pop("__metadata__", None)
    assert {k: v["shape"] for k, v in cab.items()} == nombres_y_formas_de_timm(D.configuracion(VITB))
    assert {v["dtype"] for v in cab.values()} == {"F32"} and ARCHIVO_VITB.stat().st_size == 342_579_728


# -------------------------------------------------------------------------------------------------- la compuerta
def test_la_compuerta_del_vitb_pasa_con_la_misma_red_y_no_con_otra(tmp_path):
    m = aleatorizar(D.cargar(VITB, pesos=False))
    ref = referencia_de(tmp_path, m)
    res = D.compuerta(m, VITB, referencia=ref, registrar=False)
    assert res["error_relativo_max"] < 1e-6 and res["tolerancia"] == D.TOLERANCIA == 1e-3
    with torch.no_grad():                                  # un cambio del 2 % en una sola matriz
        m.layer[2].mlp.up_proj.weight.mul_(1.02)
    with pytest.raises(RuntimeError, match="no coincide"):
        D.compuerta(m, VITB, referencia=ref, registrar=False)
    with pytest.raises(RuntimeError, match="--variante dinov3_vitb16_timm"):
        D.compuerta(m, VITB, referencia=tmp_path / "no_esta.npz", registrar=False)


def test_la_compuerta_registra_los_nombres_de_cada_vit(tmp_path, monkeypatch):
    """Los del ViT-S siguen siendo los de D-19; los del ViT-B no repiten «_timm»."""
    vistos = []
    monkeypatch.setattr(P, "registrar", lambda nombre, ruta: vistos.append(nombre) or {"sha256": "x"})
    monkeypatch.setattr(P, "anotar", lambda nombre, info: vistos.append(nombre))
    for variante in (VITB, VITS):
        m = aleatorizar(D.cargar(variante, pesos=False))
        D.compuerta(m, variante, referencia=referencia_de(tmp_path, m))
    assert vistos == ["referencia_dinov3_vitb16_timm.npz", "compuerta_dinov3_vitb16_timm",
                      "referencia_dinov3_vits16_timm.npz", "compuerta_dinov3_vits16_timm"]


def test_la_compuerta_del_vitb_no_acepta_otra_referencia_que_la_registrada(tmp_path):
    m = aleatorizar(D.cargar(VITB, pesos=False))
    antes = dict(P._REGISTRO)
    try:
        with pytest.raises(RuntimeError, match="SHA-256"):
            D.compuerta(m, VITB, referencia=referencia_de(tmp_path, m))
        assert f"compuerta_{VITB}" not in P._REGISTRO
    finally:
        P._REGISTRO.clear()
        P._REGISTRO.update(antes)


def test_la_referencia_guardada_del_vitb_es_la_registrada():
    ruta = D.ruta_referencia(VITB)
    assert P.sha256(ruta) == P.SHA256_ESPERADO["referencia_dinov3_vitb16_timm.npz"]
    z = np.load(ruta)
    meta = json.loads(ruta.with_suffix(".json").read_text(encoding="utf-8"))
    assert tuple(int(v) for v in z["tam"]) == D.TAM_REFERENCIA and tuple(int(c) for c in z["capas"]) == (5, 8, 11)
    assert all(z[f"capa_{c}"].shape == (1, 5 + 6 * 8, 768) and z[f"capa_{c}"].dtype == np.float32 for c in (6, 9, 12))
    assert str(z["pesos_sha256"]) == meta["pesos_sha256"] == P.SHA256_ESPERADO["dinov3_vitb16_timm.safetensors"]
    assert meta["variante"] == VITB and meta["modelo_timm"] == "vit_base_patch16_dinov3" and str(z["timm"]) == "1.0.30"
    assert meta["referencia_sha256"] == P.sha256(ruta) and meta["tolerancia"] == D.TOLERANCIA
    assert set(meta["error_relativo_en_vivo"]) == {"96x128", "480x640"}
    assert max(max(e.values()) for e in meta["error_relativo_en_vivo"].values()) < D.TOLERANCIA


def test_los_pesos_reales_del_vitb_pasan_la_compuerta():
    """Con los pesos de timm en disco: la carga los convierte, pasa la compuerta y deja constancia. Sin ellos, se
    salta."""
    if not ARCHIVO_VITB.exists():
        pytest.skip("faltan los pesos de timm de DINOv3 ViT-B/16")
    antes = dict(P._REGISTRO)
    try:
        m = rgbd.cargar_dinov3(VITB, pesos=True)
        assert len(m.layer) == 12 and not m.training and not any(p.requires_grad for p in m.parameters())
        assert sum(p.numel() for p in m.parameters()) == 85_641_216 + 768
        r = P._REGISTRO[f"compuerta_{VITB}"]
        assert r["error_relativo_max"] < 1e-4 and r["tolerancia"] == 1e-3 and r["timm"] == "1.0.30"
        assert P._REGISTRO[f"{VITB}.safetensors"]["sha256"] == r["pesos_sha256"]
        assert f"compuerta_{VITB}" in P.entorno()["pesos"]                                  # va al resultado.json
        with torch.no_grad():                               # la misma carga con un peso cambiado no pasa
            m.layer[7].attention.o_proj.weight.mul_(1.05)
        with pytest.raises(RuntimeError, match="no se entrena"):
            D.compuerta(m, VITB)
    finally:
        P._REGISTRO.clear()
        P._REGISTRO.update(antes)


# ------------------------------------------------------------------------------------------------------ el modelo
@pytest.mark.modelo
@torch.no_grad()
@pytest.mark.parametrize("exp", list(D24))
def test_al_inicio_cada_variante_es_su_solo_color(entrada, exp):
    """Con W y W' en cero, la red con profundidad es la de solo color con el ViT-B."""
    x, p, v = entrada
    torch.manual_seed(0)
    solo = rgbd.RGBD("rgb", entrenable=("stage4",), color=VITB).eval()
    m = construir(exp)
    assert torch.equal(solo(x), m(x, p, v)) and m.dino is not None and m.fus_cod.out_channels == m.dino.config.hidden_size


@pytest.mark.modelo
def test_solo_se_entrena_lo_previsto_con_el_vitb(entrada):
    x, p, v = entrada
    esperado = {"evit.head", "fus", "fus_cod", "adapt", "dino.layer.3"}                  # 4 capas en las pruebas
    m = construir("E11daB")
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
    assert not any(s.training for s in m.dino.modules()) and not m.defm.training         # RoPE sin aumento


# ------------------------------------------------------------------------------------------------ el entrenamiento
@pytest.mark.modelo
@pytest.mark.lenta
@pytest.mark.parametrize("exp", list(D24))
def test_cada_variante_entrena_evalua_y_se_recarga(runs, exp):
    out = E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=2, guardar_cada=1)
    assert list(out["resultados"]) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert out["huella"] == E.huella(exp, 1e-3, 0, 1, 8, False, False, None)
    assert out["config"]["color"] == VITB and out["config"]["aumento_color"] and out["entorno"]["sin_pesos"]
    assert (out["config"]["huecos"] == "cruda") == (exp == "E11daBer")
    d = runs / E.nombre_corrida(exp, 1e-3, 0)
    assert not (d / "estado.pt").exists()                  # como en D-13 y D-19: se borra al terminar
    guardado = torch.load(d / "cabeza.pt", weights_only=True)
    assert {k.split(".")[0] for k in guardado} == {"evit", "dino", "adapt", "fus", "fus_cod"}
    assert all(k.startswith("dino.layer.3.") for k in guardado if k.startswith("dino."))   # lo que se ajusta
    modelo, _ = E.cargar(d)
    datos = E.nyuv2.cache("test")
    de_nuevo = E.evaluar(modelo, datos, np.arange(len(datos["rgb"])), ["completa", "cruda"])
    assert de_nuevo["completa"] == out["resultados"]["completa"] and de_nuevo["cruda"] == out["resultados"]["cruda"]
    E.entrenar(exp, 1e-3, 0, validacion=True, epocas=1, pasos_max=2, guardar_cada=1)
    dv = runs / E.nombre_corrida(exp, 1e-3, 0, validacion=True)
    assert (dv / "resultado.json").exists() and not (dv / "cabeza.pt").exists() and not (dv / "estado.pt").exists()


@pytest.mark.modelo
@pytest.mark.lenta
def test_d24_ve_en_cada_paso_lo_mismo_que_su_referencia(runs, monkeypatch):
    """Por semilla, los mismos lotes, el mismo recorte y volteo, el mismo aumento del color y la misma profundidad
    quitada que su referencia: lo único que cambia es el codificador."""
    v = {e: _entradas(monkeypatch, e) for e in ("E11daS", "E11daB", "E11daSer", "E11daBer")}
    assert all(len(x) == 4 for x in v.values())
    for exp, ref in D24.items():
        for (color_a, prof_a), (color_b, prof_b) in zip(v[ref], v[exp]):
            assert torch.equal(color_a, color_b) and torch.equal(prof_a, prof_b), exp
    assert any(not torch.equal(a[1], b[1]) for a, b in zip(v["E11daB"], v["E11daBer"]))   # la cruda y la escala


@pytest.mark.modelo
@pytest.mark.lenta
def test_d24_reanudar_da_el_mismo_resultado(runs):
    E.entrenar("E11daB", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=0, nombre="seguida24")
    with pytest.raises(KeyboardInterrupt):
        E.entrenar("E11daB", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, cortar_en=3, nombre="cortada24")
    estado = torch.load(runs / "cortada24" / "estado.pt", weights_only=False)
    assert "gen_c" in estado and any(k.startswith("dino.layer.3.") for k in estado["modelo"])
    E.entrenar("E11daB", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, nombre="cortada24")
    a, b = (torch.load(runs / n / "cabeza.pt", weights_only=True) for n in ("seguida24", "cortada24"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_e11dab_barre_la_lr_y_e11daber_usa_la_suya(runs, monkeypatch):
    """E11daB: barrido en la validación con la regla del extremo (con `--semillas 0`, solo el barrido) y 3 semillas;
    E11daBer, sin barrido, con la lr elegida para E11daB."""
    import estadistica
    miou = {3e-4: 50.0, 1e-3: 49.0, 3e-3: 48.0, 1e-4: 49.5}
    llamadas = []

    def falso(exp, lr, semilla, validacion=False, aux=None, **kw):
        llamadas.append((exp, lr, semilla, validacion))
        d = runs / E.nombre_corrida(exp, lr, semilla, validacion, aux)
        d.mkdir(parents=True, exist_ok=True)
        (d / "resultado.json").write_text(json.dumps(
            {"exp": exp, "lr": lr, "aux": aux, "huella": "x", "clases": [],
             "resultados": {"completa": {"miou": miou[lr]}}}), encoding="utf-8")
    monkeypatch.setattr(E, "entrenar", falso)
    E.main(["--completo", "E11daB", "--semillas", "0"])
    assert llamadas == [("E11daB", x, 0, True) for x in (3e-4, 1e-3, 3e-3, 1e-4)]       # 3e-4 quedó en el extremo
    llamadas.clear()
    E.completo("E11daB")
    assert [x for x in llamadas if not x[3]] == [("E11daB", 3e-4, s, False) for s in range(3)]
    llamadas.clear()
    E.completo("E11daBer")
    assert llamadas == [("E11daBer", 3e-4, s, False) for s in range(3)]
    assert estadistica.lr_elegida(runs, "E11daBer")[0] == (3e-4, None)


def test_la_cola_de_d24_usa_lo_previsto():
    texto = (RAIZ / "tools" / "cola_d24.sh").read_text(encoding="utf-8")
    assert "compuerta_dinov3_timm.py --variante dinov3_vitb16_timm" in texto
    assert "--completo E11daB --semillas 0" in texto and "--completo E11daBer" in texto
    for nombre in ("compuerta_dinov3_timm", "criterio_d06", "criterio_d24", "evaluar_color_d24"):
        assert (RAIZ / "tools" / f"{nombre}.py").exists() and f"tools/{nombre}.py" in texto
    assert set(re.findall(r"--completo (\w+)", texto)) == set(D24)
    assert set(re.findall(r"--contrastes (\S+)", texto)) == {f"{e}-{r}" for e, r in D24.items()}


# ---------------------------------------------------------------------------------------- el criterio (sin GPU)
CLASES = [f"clase{i}" for i in range(40)]
LR = {"E11daS": 1e-3, "E11daB": 3e-4}


def corridas_d24(raiz, iou, n=80):
    """Corridas del test (3 semillas) de E11daS, E11daB, E11daSer y E11daBer con por_imagen.npz y resultado.json
    sintéticos (`iou(exp, s, cond)` es la IoU de todas las clases), las validaciones que `estadistica` busca y dos
    modelos publicados en `externos` (uno de solo color, que guarda solo la completa). Devuelve la carpeta de las
    corridas."""
    runs = raiz / "rgbd"
    rng = np.random.default_rng(0)
    union = rng.integers(5000, 15000, (n, 40))
    conds = rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA

    def escribir(d, out, pi=None):
        d.mkdir(parents=True, exist_ok=True)
        (d / "resultado.json").write_text(json.dumps(out), encoding="utf-8")
        if pi is not None:
            np.savez_compressed(d / "por_imagen.npz", indices=np.arange(n), **pi)

    for exp in ("E11daS", "E11daB"):
        for x, m in ((3e-4, 50.0), (1e-3, 49.0), (3e-3, 48.0)):
            escribir(runs / E.nombre_corrida(exp, x, 0, True), {
                "exp": exp, "lr": x, "huella": "x", "resultados": {"completa": {"miou": m + (2 if x == LR[exp] else 0)}}})
    for exp in D24.keys() | D24.values():
        lr = LR["E11daB" if exp.startswith("E11daB") else "E11daS"]
        for s in range(3):
            pi, res = {}, {}
            for c in conds:
                inter = np.round(union * iou(exp, s, c)).astype(np.int64)
                pi[f"{c}_inter"], pi[f"{c}_union"] = inter, union
                por_clase = 100 * inter.sum(0) / union.sum(0)
                res[c] = {"miou": float(por_clase.mean()), "iou_clase": [float(v) for v in por_clase]}
            escribir(runs / E.nombre_corrida(exp, lr, s), {"exp": exp, "lr": lr, "semilla": s, "huella": "x",
                                                           "clases": CLASES, "resultados": res}, pi)
    for nombre, mios, conds_ext in (("GeminiFusion-L384", {"completa": 0.57, "cruda": 0.595}, ("completa", "cruda")),
                                    ("M2H-MX-L", {"completa": 0.66}, ("completa",))):
        pi = {}
        for c in conds_ext:
            pi[f"{c}_inter"], pi[f"{c}_union"] = np.round(union * mios[c]).astype(np.int64), union
        escribir(raiz / "externos" / nombre, {"resultados": {}}, pi)
    return runs


def iou_d24(exp, s, cond):
    """E11daB +3 sobre E11daS con la completa, con la mitad del aporte de la profundidad (0.6 frente a 1.2); E11daBer +2
    sobre E11daSer con la cruda."""
    color = {"E11daS": 0.573, "E11daB": 0.606, "E11daSer": 0.578, "E11daBer": 0.598}[exp]
    aporte = {"E11daS": 0.012, "E11daB": 0.006, "E11daSer": 0.008, "E11daBer": 0.008}[exp]
    return color + (0.0 if cond == "sin" else aporte) + 0.001 * s


def test_criterio_d24_recupera_las_diferencias_y_lee_lo_demas(tmp_path, monkeypatch):
    t = herramienta("criterio_d24")
    runs = corridas_d24(tmp_path, iou_d24)
    monkeypatch.setattr(t, "frecuencias", lambda: np.r_[np.full(20, 0.001), np.full(20, 0.049)])
    L, res = t.criterio(runs, "E11daB")
    assert res["lr"] == {"E11daS": 1e-3, "E11daB": 3e-4} and res["regla"] == "completa"
    g = {f["contraste"]: f for f in res["guarda"]}
    assert [f["contraste"] for f in res["guarda"]] == list(t.GUARDA)
    assert g["completa"]["dif"] == pytest.approx(2.7, abs=0.05) and res["respuesta"] == "aporta"
    assert g["sin"]["dif"] == pytest.approx(3.3, abs=0.05)
    p2 = {f["contraste"]: f for f in res["principal2"]}
    assert p2["A de E11daB"]["dif"] == pytest.approx(0.6, abs=0.05) and p2["A de E11daB"]["veredicto"] == "aporta"
    assert p2["A de E11daB − A de E11daS"]["dif"] == pytest.approx(-0.6, abs=0.05)
    assert p2["A de E11daB − A de E11daS"]["veredicto"] == "aporta menos"
    assert res["aporte_referencia"]["dif"] == pytest.approx(1.2, abs=0.05)
    assert res["raras_frecuentes"]["raras"] == pytest.approx(2.7, abs=0.05)
    ext = {(f["modelo"], f["cond"]): f["dif"] for f in res["externos"]}
    assert ext[("GeminiFusion", "completa")] == pytest.approx(61.3 - 57.0, abs=0.05)     # 61.3: media de semillas
    assert ext[("M2H-MX-L", "completa")] == pytest.approx(61.3 - 66.0, abs=0.05)
    assert "delta21" not in res and any("falta" in x and "analisis_d24_E11daB" in x for x in L)
    assert any("no reemplaza a ningún modelo del robot" in x for x in L)
    # con el Δ21 y el costo medidos, los lee
    (runs / "d24").mkdir()
    (runs / "d24" / "analisis_d24_E11daB.json").write_text(json.dumps({"delta21": {
        "cond": "completa", "delta21": 3.1, "ic": [2.0, 4.2], "semillas": [3, 3, 3], "p": 0.0,
        "veredicto": "aporta"}}), encoding="utf-8")
    (tmp_path / "coste").mkdir()
    (tmp_path / "coste" / "coste_cuda_bf16_d24_sin_pesos.json").write_text(json.dumps({"experimentos": {
        "E11daS": {"flops": 105.2e9, "latencia_ms": 24.6}, "E11daB": {"flops": 285e9, "latencia_ms": 40.0}}}))
    (tmp_path / "coste" / "cronometro_d24.json").write_text(json.dumps({"experimentos": {
        "E11daS": {"segundos_por_paso": 0.28, "memoria_gb": 2.3}, "E11daB": {"segundos_por_paso": 0.7,
                                                                             "memoria_gb": 4.0}}}))
    L, res = t.criterio(runs, "E11daB")
    assert res["delta21"]["veredicto"] == "aporta" and res["costo"]["E11daB"]["gflops"] == pytest.approx(285)
    assert res["entrenamiento"]["E11daB"]["segundos_por_paso"] == 0.7
    # E11daBer: la regla es la cruda; el modelo de solo color se compara con su única condición
    L, res = t.criterio(runs, "E11daBer")
    assert res["regla"] == "cruda" and "principal2" not in res
    assert {f["contraste"]: f for f in res["guarda"]}["cruda"]["dif"] == pytest.approx(2.0, abs=0.05)
    assert res["respuesta"] == "aporta" and res["lr"] == {"E11daSer": 1e-3, "E11daBer": 3e-4}
    ext = {(f["modelo"], f["cond"]): f["dif"] for f in res["externos"]}
    assert ext[("GeminiFusion", "cruda")] == pytest.approx(60.7 - 59.5, abs=0.05)
    assert ext[("M2H-MX-L", "cruda")] == pytest.approx(60.7 - 66.0, abs=0.05)


def test_el_analisis_del_color_de_d24():
    """Δ21 con cifras sintéticas, solo con la condición de la regla: la variante da +1 con el color degradado."""
    t = herramienta("evaluar_color_d24")
    rng = np.random.default_rng(0)
    n = 60
    union = rng.integers(5000, 15000, (n, 40)).astype(float)

    def cifras(ref, exp, cond, mejora):
        def iou(e, s, k):
            return (0.58 if k == "limpio" else 0.50) + (mejora if e == exp and k != "limpio" else 0.0) + 0.001 * s
        R = {(e, s, k, cond): (np.round(union * iou(e, s, k)), union)
             for e in (ref, exp) for s in range(3) for k in t.D17.claves()}
        W = rng.multinomial(n, np.full(n, 1 / n), size=400).astype(float)
        return t.D18.Cifras(R, W, {ref: [0, 1, 2], exp: [0, 1, 2]})

    L, res = t.analizar_cifras(cifras("E11daS", "E11daB", "completa", 0.01), "E11daB")
    assert res["referencia"] == "E11daS" and res["cond_regla"] == "completa"
    assert res["delta21"]["delta21"] == pytest.approx(1.0, abs=0.05) and res["delta21"]["veredicto"] == "aporta"
    assert abs(res["descriptivo"]["por condición"]["limpio"]["dif"]) < 0.05
    assert len(res["descriptivo"]["por condición"]) == 22 and len(res["tablas"]) == 22
    L, res = t.analizar_cifras(cifras("E11daSer", "E11daBer", "cruda", 0.0), "E11daBer")
    assert res["referencia"] == "E11daSer" and res["cond_regla"] == "cruda"
    assert res["delta21"]["veredicto"] in ("no aporta", "no concluyente") and abs(res["delta21"]["delta21"]) < 0.05
    json.dumps(res, default=float)


def test_las_carpetas_y_la_comprobacion_del_color_de_d24(tmp_path):
    t = herramienta("evaluar_color_d24")
    assert t.carpeta_de("E11daS", tmp_path) == tmp_path / "d19" and t.carpeta_de("E11daSer", tmp_path) == tmp_path / "d23"
    assert t.carpeta_de("E11daB", tmp_path) == tmp_path / "d24" == t.carpeta_de("E11daBer", tmp_path)
    assert t.REFERENCIA == D24 and t.COND_DE_LA_REGLA == {"E11daB": "completa", "E11daBer": "cruda"}
    with pytest.raises(SystemExit):
        t.variante("E11daS")
    # con el color limpio, la corrida tiene que reproducir su por_imagen en la condición evaluada (solo esa)
    d = tmp_path / "E11daB_lr0.0003_s0"
    d.mkdir()
    inter, union = np.ones((5, 40), np.int32), 2 * np.ones((5, 40), np.int32)
    np.savez_compressed(d / "por_imagen.npz", completa_inter=inter, completa_union=union)
    (d / "resultado.json").write_text(json.dumps({"resultados": {"completa": {"miou": 50.0}}}), encoding="utf-8")
    filas = t.comprobar_limpio(d, {"completa_inter": inter, "completa_union": union}, {"completa": {"miou": 50.0}},
                               ["completa"])
    assert filas == [{"corrida": d.name, "cond": "completa", "guardado": 50.0, "ahora": 50.0, "dif": 0.0,
                      "por_imagen_identico": True}]
    with pytest.raises(SystemExit):
        t.comprobar_limpio(d, {"completa_inter": inter, "completa_union": union}, {"completa": {"miou": 51.0}},
                           ["completa"])


@pytest.mark.modelo
@pytest.mark.lenta
def test_el_cronometro_de_d24_mide_y_estima(runs):
    """En CPU y con pesos aleatorios: unos pasos de E11daB cronometrados, sin dejar nada en las corridas; y la cuenta de
    la cola a partir de los segundos por paso."""
    t = herramienta("cronometro_d24")
    sp, mem = t.medir("E11daB", pasos=4, descarte=1)
    assert sp > 0 and mem == 0.0 and E.RUNS == runs and not list(runs.iterdir())
    est = t.estimacion(0.7, 8.0)
    assert est["corrida_validacion_min"] == pytest.approx(4980 * 0.7 / 60)
    assert est["corrida_test_min"] == pytest.approx(5940 * 0.7 / 60 + 8.0)
    assert est["pasos_0_a_3_min"] == pytest.approx(3 * est["corrida_validacion_min"] + 3 * est["corrida_test_min"])
    assert est["pasos_0_a_3_con_extremo_min"] - est["pasos_0_a_3_min"] == pytest.approx(est["corrida_validacion_min"])
