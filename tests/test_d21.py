# -*- coding: utf-8 -*-
"""D-21: E1aS (solo color con DINOv3 ViT-S/16) y los dos diagnósticos de solo evaluación (bordes y resolución). En
CPU, con datos sintéticos y pesos aleatorios, como las demás: que E1aS es E11daS sin profundidad y ve el mismo color,
que nada de lo anterior cambia, que los diagnósticos reproducen la evaluación normal y la estadística de sus tablas."""
import dataclasses

import numpy as np
import pytest
import torch

import entrenar_rgbd as E
import rgbd
from test_d19 import _entradas, herramienta, runs  # noqa: F401  (runs: fixture)
from test_d20 import HUELLAS_ANTES_DE_D20

# Huellas de D-20 (calculadas con el código de c744e4d, en el entorno de las pruebas)
HUELLAS_ANTES_DE_D21 = {**HUELLAS_ANTES_DE_D20, "E11daSr": "66660d86ff3f321d", "E11daSd": "3fe3ef097e91a803",
                        "E11daSrd": "04b400eec6dd2d43"}


def test_e1as_es_el_solo_color_de_e11das_con_barrido():
    y, s = E.EXPERIMENTOS["E1aS"], E.EXPERIMENTOS["E11daS"]
    assert dataclasses.replace(E.EXPERIMENTOS["E1dino"], color="dinov3_vits16", aumento_color=True,
                               familia=y.familia, que=y.que) == y
    assert (y.fusion, y.entrenable, y.color, y.aumento_color) == ("rgb", s.entrenable, s.color, s.aumento_color)
    assert "E1aS" in E.BORDE and "E1aS" not in E.AUX and y.lr_de is None       # con su propio barrido de lr


def test_d21_no_cambia_la_huella_de_los_experimentos_anteriores():
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D21} == HUELLAS_ANTES_DE_D21
    assert set(HUELLAS_ANTES_DE_D21) | {"E1aS"} <= set(E.EXPERIMENTOS)                     # la lista entera: test_d22
    assert E.huella("E1aS", 1e-3, 0, 60, 8, False, False, None) not in HUELLAS_ANTES_DE_D21.values()


@pytest.mark.modelo
@pytest.mark.lenta
def test_e1as_ve_el_mismo_color_que_e11das_y_entrena(runs, monkeypatch):
    v = {e: _entradas(monkeypatch, e) for e in ("E11daS", "E1aS")}
    assert len(v["E1aS"]) == 4
    for (c0, _), (c1, _) in zip(v["E11daS"], v["E1aS"]):
        assert torch.equal(c0, c1)                                # los mismos lotes, recorte, volteo y aumento
    out = E.entrenar("E1aS", 1e-3, 0, epocas=1, pasos_max=2)
    res = out["resultados"]
    assert list(res) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert all(res[c]["miou"] == res["completa"]["miou"] for c in res)       # no usa la profundidad
    modelo, _ = E.cargar(runs / E.nombre_corrida("E1aS", 1e-3, 0))
    assert modelo.defm is None and modelo.dino is not None


# ------------------------------------------------------------------------------------------------ los diagnósticos
def test_los_grupos_de_borde_y_hueco():
    t = herramienta("diagnostico_d21")
    et = np.ones((40, 60), np.uint8)
    et[:, 30:] = 2                                                # un solo borde vertical entre las columnas 29 y 30
    cruda = np.full((40, 60), 1500, np.uint16)
    cruda[:10] = 0                                                # las 10 primeras filas, hueco
    g = t.grupos(et, cruda, radio=4)
    borde = g < 2
    assert borde[:, 25:35].all() and not borde[:, :25].any() and not borde[:, 35:].any()      # 29 − 4 = 25; 30 + 4 = 34
    assert ((g % 2) == 1)[:10].all() and not ((g % 2) == 1)[10:].any()
    assert t.GRUPOS[int(g[0, 0])] == "interior y hueco" and t.GRUPOS[int(g[20, 30])] == "borde y medida"
    assert t.tamano(480, 640, 1.0) == (480, 640) and t.tamano(480, 640, 1.2) == (576, 768)
    assert t.tamano(480, 640, 1.4) == (672, 896)


@pytest.mark.modelo
@pytest.mark.lenta
def test_los_diagnosticos_reproducen_la_evaluacion_normal(runs):
    t = herramienta("diagnostico_d21")
    E.entrenar("E11daS", 1e-3, 0, epocas=1, pasos_max=2)
    carpeta = runs / E.nombre_corrida("E11daS", 1e-3, 0)
    modelo, _ = E.cargar(carpeta)
    datos = E.nyuv2.cache("test")
    n = len(datos["rgb"])
    pos = np.arange(n)
    z = np.load(carpeta / "por_imagen.npz")
    G = np.stack([t.grupos(datos["etiqueta"][i], datos["cruda"][i], radio=2) for i in range(n)])
    r = t.evaluar_bordes(modelo, datos, pos, ["completa", "sin"], G)
    for cond, (i, u) in r.items():
        assert i.shape == (n, 4, 40)
        assert np.array_equal(i.sum(1), z[f"{cond}_inter"]) and np.array_equal(u.sum(1), z[f"{cond}_union"])
        t._comprobar(carpeta, cond, i.sum(1), u.sum(1), "la suma")
    h, w = datos["etiqueta"].shape[1:]
    r = t.evaluar_resolucion(modelo, datos, pos, ["cruda"], escalas=(("x1.0", 1.0), ("x2.0", 2.0)))
    i, u = r["cruda"]
    assert i.shape == (n, 4, 40) and t.tamano(h, w, 2.0) == (2 * h, 2 * w)        # 2 escalas, volteo y la media
    assert np.array_equal(i[:, 0], z["cruda_inter"]) and np.array_equal(u[:, 0], z["cruda_union"])
    assert not np.array_equal(i[:, 1], i[:, 0])                                   # la otra escala cambia algo
    with pytest.raises(SystemExit):
        t._comprobar(carpeta, "cruda", i[:, 1], u[:, 1], "otra escala")


def test_las_tablas_de_los_diagnosticos():
    """Con cifras sintéticas: la profundidad da 4 puntos en el interior y nada en el borde; ×1.2 da 1 punto."""
    t = herramienta("diagnostico_d21")
    rng = np.random.default_rng(0)
    n = 60
    union = rng.integers(5000, 15000, (n, 4, 40)).astype(np.int64)
    W = rng.multinomial(n, np.full(n, 1 / n), size=300).astype(float)

    def con(iou_por_grupo, s):
        f = np.array(iou_por_grupo)[None, :, None] + 0.001 * s
        return np.round(union * f).astype(np.int64), union
    d = {"sin": [con([0.40, 0.40, 0.60, 0.60], s) for s in range(3)],
         "completa": [con([0.40, 0.40, 0.64, 0.64], s) for s in range(3)],
         "cruda": [con([0.42, 0.38, 0.64, 0.60], s) for s in range(3)]}
    L, res = t.analizar_bordes(d, W)
    assert res["interior"]["completa"]["aporte"] == pytest.approx(4.0, abs=0.05)
    assert res["borde"]["completa"]["aporte"] == pytest.approx(0.0, abs=0.05)
    assert res["contrastes"]["interior − borde, completa"]["dif"] == pytest.approx(4.0, abs=0.05)
    assert res["medida"]["cruda"]["aporte"] == pytest.approx(3.0, abs=0.1)
    assert res["hueco"]["cruda"]["aporte"] == pytest.approx(-1.0, abs=0.1)
    assert res["contrastes"]["medida − hueco, cruda"]["ic95"][0] > 0 and len(L) == 12
    u2 = rng.integers(5000, 15000, (n, 5, 40)).astype(np.int64)
    f = np.array([0.58, 0.59, 0.585, 0.584, 0.595])[None, :, None]
    r = {"completa": [(np.round(u2 * (f + 0.001 * s)).astype(np.int64), u2) for s in range(3)]}
    L, res = t.analizar_resolucion(r, W)
    assert res["completa"]["x1.2"]["dif"] == pytest.approx(1.0, abs=0.05) and res["completa"]["x1.2"]["ic95"][0] > 0
    assert res["completa"]["3 escalas"]["dif"] == pytest.approx(1.5, abs=0.05)
    assert res["completa"]["x1.0"]["miou"] == pytest.approx(58.1, abs=0.05)


def test_el_analisis_del_color_de_d21():
    """Δ21 con cifras sintéticas: E11daS da 3 puntos más que E1aS con la completa y 2 con la cruda; E11daSr, 3."""
    t = herramienta("evaluar_color_d21")
    rng = np.random.default_rng(0)
    n = 60
    union = rng.integers(5000, 15000, (n, 40)).astype(float)
    nivel = {("E1aS", "completa"): 0.48, ("E1aS", "cruda"): 0.48, ("E1aS", "sin"): 0.48,
             ("E11daS", "completa"): 0.51, ("E11daS", "cruda"): 0.50, ("E11daS", "sin"): 0.48,
             ("E11daSr", "completa"): 0.50, ("E11daSr", "cruda"): 0.51, ("E11daSr", "sin"): 0.48}
    R = {(e, s, k, c): (np.round(union * (v + (0.08 if k == "limpio" else 0.0) + 0.001 * s)), union)
         for (e, c), v in nivel.items() for s in range(3) for k in t.D17.claves()}
    W = rng.multinomial(n, np.full(n, 1 / n), size=300).astype(float)
    L, res = t.analizar_cifras(t.D18.Cifras(R, W, {e: [0, 1, 2] for e in ("E1aS", "E11daS", "E11daSr")}))
    d = {(f["modelo"], f["cond"]): f for f in res["delta21"]}
    assert d[("E11daS", "completa")]["delta21"] == pytest.approx(3.0, abs=0.05)
    assert d[("E11daS", "cruda")]["delta21"] == pytest.approx(2.0, abs=0.05)
    assert d[("E11daSr", "cruda")]["delta21"] == pytest.approx(3.0, abs=0.05)
    assert all(f["veredicto"] == "aporta" for f in res["delta21"])
    assert res["sin profundidad"]["delta21"] == pytest.approx(0.0, abs=0.05)
    assert len(res["tablas"]) == 22 and res["media21"]["E1aS"] == pytest.approx(48.1, abs=0.05)
