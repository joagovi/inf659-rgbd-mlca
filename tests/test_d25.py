# -*- coding: utf-8 -*-
"""D-25: E11daB sin profundidad con el color degradado (P1) y E1aB, solo color con el ViT-B (P2).

En CPU, con datos sintéticos y pesos aleatorios, como las demás (D-06): que E1aB es E1aS con el ViT-B y ve el mismo
color que E11daB; que entrena, evalúa y se recarga sin DeFM; que las herramientas recuperan diferencias sintéticas
conocidas (A21, DD21, Δ21 y el contraste con GeminiFusion); que P1 no escribe en runs/rgbd/d24; y que nada de lo
anterior cambia."""
import dataclasses
import inspect
import json
import re

import numpy as np
import pytest
import torch

import entrenar_rgbd as E
import rgbd
from conftest import RAIZ
from test_d19 import _entradas, herramienta, runs  # noqa: F401  (runs: fixture)
from test_d24 import D24, HUELLAS_ANTES_DE_D24, VITB

# Huellas de D-24 (calculadas con el código de e342bdb, en el entorno de las pruebas)
HUELLAS_ANTES_DE_D25 = {**HUELLAS_ANTES_DE_D24, "E11daB": "182e62c83f9116c7", "E11daBer": "be425246a141f716"}


# ------------------------------------------------------------------------------------------- configuración y huellas
def test_e1ab_es_el_solo_color_de_e11dab_con_barrido():
    y, b = E.EXPERIMENTOS["E1aB"], E.EXPERIMENTOS["E11daB"]
    assert dataclasses.replace(E.EXPERIMENTOS["E1aS"], color=VITB, familia=y.familia, que=y.que) == y
    assert (y.fusion, y.entrenable, y.color, y.aumento_color) == ("rgb", b.entrenable, b.color, b.aumento_color)
    assert "E1aB" in E.BORDE and "E1aB" not in E.AUX and y.lr_de is None       # con su propio barrido de lr
    assert y.familia == "solo color D-25"
    import estadistica
    assert {(a, c) for a, c, _ in estadistica.PARES} >= {("E11daB", "E1aB"), ("E11daBer", "E1aB")}


def test_d25_no_cambia_la_huella_de_los_experimentos_anteriores():
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D25} == HUELLAS_ANTES_DE_D25
    assert set(HUELLAS_ANTES_DE_D25) == set(HUELLAS_ANTES_DE_D24) | set(D24)
    assert set(HUELLAS_ANTES_DE_D25) | {"E1aB"} <= set(E.EXPERIMENTOS)    # desde D-26, la lista entera: test_d26
    assert E.huella("E1aB", 1e-3, 0, 60, 8, False, False, None) not in HUELLAS_ANTES_DE_D25.values()
    assert [f.name for f in dataclasses.fields(E.Exp)][-2:] == ["familia", "que"] and len(dataclasses.fields(E.Exp)) == 28


# ------------------------------------------------------------------------------------------------ el entrenamiento
@pytest.mark.modelo
@pytest.mark.lenta
def test_e1ab_ve_el_mismo_color_que_e11dab_y_entrena(runs, monkeypatch):
    v = {e: _entradas(monkeypatch, e) for e in ("E11daB", "E1aB")}
    assert len(v["E1aB"]) == 4
    for (c0, _), (c1, _) in zip(v["E11daB"], v["E1aB"]):
        assert torch.equal(c0, c1)                                # los mismos lotes, recorte, volteo y aumento
    out = E.entrenar("E1aB", 1e-3, 0, epocas=1, pasos_max=2)
    res = out["resultados"]
    assert list(res) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert all(res[c]["miou"] == res["completa"]["miou"] for c in res)       # no usa la profundidad
    assert out["config"]["color"] == VITB and out["config"]["aumento_color"]
    d = runs / E.nombre_corrida("E1aB", 1e-3, 0)
    assert not (d / "estado.pt").exists()                                    # como en D-24: se borra al terminar
    modelo, _ = E.cargar(d)
    assert modelo.defm is None and modelo.dino is not None
    datos = E.nyuv2.cache("test")
    assert E.evaluar(modelo, datos, np.arange(len(datos["rgb"])), ["completa"])["completa"] == res["completa"]


def test_e1ab_barre_la_lr_con_la_regla_del_extremo(runs, monkeypatch):
    miou = {3e-4: 48.0, 1e-3: 49.0, 3e-3: 50.0, 1e-2: 49.5}
    llamadas = []

    def falso(exp, lr, semilla, validacion=False, aux=None, **kw):
        llamadas.append((exp, lr, semilla, validacion))
        d = runs / E.nombre_corrida(exp, lr, semilla, validacion, aux)
        d.mkdir(parents=True, exist_ok=True)
        (d / "resultado.json").write_text(json.dumps(
            {"exp": exp, "lr": lr, "aux": aux, "huella": "x", "clases": [],
             "resultados": {"completa": {"miou": miou[lr]}}}), encoding="utf-8")
    monkeypatch.setattr(E, "entrenar", falso)
    E.completo("E1aB")
    assert [x for x in llamadas if x[3]] == [("E1aB", x, 0, True) for x in (3e-4, 1e-3, 3e-3, 1e-2)]
    assert [x for x in llamadas if not x[3]] == [("E1aB", 3e-3, s, False) for s in range(3)]


def test_la_cola_de_d25_usa_lo_previsto():
    texto = (RAIZ / "tools" / "cola_d25.sh").read_text(encoding="utf-8")
    assert "compuerta_dinov3_timm.py --variante dinov3_vitb16_timm" in texto
    for nombre in ("compuerta_dinov3_timm", "criterio_d06", "criterio_d25", "evaluar_color_d25"):
        assert (RAIZ / "tools" / f"{nombre}.py").exists() and f"tools/{nombre}.py" in texto
    assert set(re.findall(r"--completo (\w+)", texto)) == {"E1aB"}
    assert set(re.findall(r"--contrastes (\S+) (\S+)", texto)[0]) == {"E11daB-E1aB", "E11daBer-E1aB"}
    assert "evaluar_color_d25.py E11daB\n" in texto and "evaluar_color_d25.py E1aB\n" in texto


# --------------------------------------------------------------------------------------- las herramientas (sin GPU)
def test_p1_solo_escribe_en_d25_y_no_repite_la_completa():
    t = herramienta("evaluar_color_d25")
    assert t.CONDS_EVALUADAS == {"E11daB": ["cruda", "sin"], "E1aB": ["completa"]}
    fuente = inspect.getsource(t.evaluar_todo)
    assert 'E.RUNS / "d25"' in fuente and "d24" not in fuente
    assert t.FUENTES[("E11daB", "completa")] == "d24" and t.FUENTES[("E11daBer", "cruda")] == "d24"
    assert {b for (e, c), b in t.FUENTES.items() if e == "E1aB" or (e == "E11daB" and c != "completa")} == {"d25"}
    with pytest.raises(SystemExit):
        t.variante("E11daS")
    # E1aB repite su única cifra en las tres condiciones; E11daB guarda lo evaluado tal cual
    inter, union = np.ones((5, 40)), 2 * np.ones((5, 40))
    pi, rs = t.para_guardar("E1aB", {"completa_inter": inter, "completa_union": union}, {"completa": {"miou": 50.0}})
    assert set(pi) == {f"{c}_{x}" for c in ("completa", "cruda", "sin") for x in ("inter", "union")}
    assert rs == {c: {"miou": 50.0} for c in ("completa", "cruda", "sin")}
    pi2 = {"cruda_inter": inter, "cruda_union": union, "sin_inter": inter, "sin_union": union}
    assert t.para_guardar("E11daB", pi2, {"cruda": 1, "sin": 2}) == (pi2, {"cruda": 1, "sin": 2})


def cifras(t, nivel, exps, n=60, B=400):
    """`D18.Cifras` sintéticas: `nivel(exp, s, k, cond)` es la IoU de todas las clases."""
    rng = np.random.default_rng(0)
    union = rng.integers(5000, 15000, (n, 40)).astype(float)
    R = {(e, s, k, c): (np.round(union * nivel(e, s, k, c)), union)
         for e in exps for s in range(3) for k in t.D17.claves() for c in t.CONDS}
    W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    return t.D18.Cifras(R, W, {e: [0, 1, 2] for e in exps})


def test_el_analisis_de_p1_recupera_a21_y_dd21():
    """E11daB: A = +0.2 con el color limpio y +2.2 con el degradado (DD21 = +2.0); E11daS, +1.2 y +3.2."""
    t = herramienta("evaluar_color_d25")

    def nivel(e, s, k, c):
        base = (0.64 if k == "limpio" else 0.55) + 0.001 * s
        if c == "sin":
            return base
        a = {"E11daB": (0.002, 0.022), "E11daS": (0.012, 0.032)}[e][k != "limpio"]
        return base + (a if c == "completa" else a / 2)
    L, res = t.analizar_p1(cifras(t, nivel, ("E11daB", "E11daS")))
    p = {f["nombre"]: f for f in res["principal"]}
    assert p["A21"]["dif"] == pytest.approx(2.2, abs=0.05) and p["A21"]["veredicto"] == "aporta"
    assert p["DD21"]["dif"] == pytest.approx(2.0, abs=0.05) and p["DD21"]["veredicto"] == "aporta más"
    d = res["descriptivo"]
    assert d["A limpio"]["dif"] == pytest.approx(0.2, abs=0.05)
    assert d["A21 cruda"]["dif"] == pytest.approx(1.1, abs=0.05)
    assert d["A21 E11daB − E11daS, completa"]["dif"] == pytest.approx(-1.0, abs=0.05)
    assert d["A21 E11daB − E11daS, completa"]["E11daS"] == pytest.approx(3.2, abs=0.05)
    assert len(d["A por condición"]) == 22 and len(res["tablas"]) == 22
    assert res["media21"]["sin"] == pytest.approx(55.1, abs=0.05)
    json.dumps(res, default=float)
    # sin aporte de la profundidad: «no aporta» y «no cambia»
    L, res = t.analizar_p1(cifras(t, lambda e, s, k, c: (0.64 if k == "limpio" else 0.55) + 0.001 * s,
                                  ("E11daB", "E11daS")))
    assert [f["veredicto"] for f in res["principal"]] == ["no aporta", "no cambia"]


def test_el_analisis_de_p2_recupera_delta21():
    """Con el color degradado: E11daB con la completa +2 sobre E1aB, con la cruda +1, E11daBer con la cruda 0; E11daB
    sin profundidad, +0.5."""
    t = herramienta("evaluar_color_d25")

    def nivel(e, s, k, c):
        base = (0.63 if k == "limpio" else 0.55) + 0.001 * s
        if e == "E1aB" or k == "limpio":
            return base
        return base + {("E11daB", "completa"): 0.02, ("E11daB", "cruda"): 0.01, ("E11daB", "sin"): 0.005,
                       ("E11daBer", "completa"): 0.0, ("E11daBer", "cruda"): 0.0, ("E11daBer", "sin"): 0.0}[(e, c)]
    L, res = t.analizar_p2(cifras(t, nivel, ("E1aB", "E11daB", "E11daBer")))
    d = {(f["modelo"], f["cond"]): f for f in res["delta21"]}
    assert d[("E11daB", "completa")]["delta21"] == pytest.approx(2.0, abs=0.05)
    assert d[("E11daB", "completa")]["veredicto"] == "aporta"
    assert d[("E11daB", "cruda")]["delta21"] == pytest.approx(1.0, abs=0.05)
    assert d[("E11daBer", "cruda")]["veredicto"] == "no aporta"
    assert res["sin profundidad"]["delta21"] == pytest.approx(0.5, abs=0.05)
    assert abs(res["por condición"]["limpio"]["E11daB completa"]["dif"]) < 0.05
    json.dumps(res, default=float)


def test_criterio_d25_frente_a_los_publicados(tmp_path):
    t = herramienta("criterio_d25")
    runs, n = tmp_path / "rgbd", 80
    rng = np.random.default_rng(0)
    union = rng.integers(5000, 15000, (n, 40))

    def escribir(d, out, pi):
        d.mkdir(parents=True, exist_ok=True)
        (d / "resultado.json").write_text(json.dumps(out), encoding="utf-8")
        np.savez_compressed(d / "por_imagen.npz", indices=np.arange(n), **pi)

    conds = rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    for x, m in ((3e-4, 50.0), (1e-3, 52.0), (3e-3, 48.0)):
        (runs / E.nombre_corrida("E1aB", x, 0, True)).mkdir(parents=True)
        (runs / E.nombre_corrida("E1aB", x, 0, True) / "resultado.json").write_text(json.dumps(
            {"exp": "E1aB", "lr": x, "huella": "x", "resultados": {"completa": {"miou": m}}}), encoding="utf-8")
    for s in range(3):
        inter = np.round(union * (0.63 + 0.001 * s)).astype(np.int64)
        pi = {f"{c}_{k}": v for c in conds for k, v in (("inter", inter), ("union", union))}
        res = {c: {"miou": float((100 * inter.sum(0) / union.sum(0)).mean())} for c in conds}
        escribir(runs / E.nombre_corrida("E1aB", 1e-3, s), {"exp": "E1aB", "lr": 1e-3, "semilla": s, "huella": "x",
                                                            "clases": [], "resultados": res}, pi)
    for nombre, mios in (("GeminiFusion-L384", {"completa": 0.57, "cruda": 0.595}), ("M2H-MX-L", {"completa": 0.66}),
                         ("DFormerv2-L_validos", {"completa": 0.58, "cruda": 0.58})):
        pi = {}
        for c, v in mios.items():
            pi[f"{c}_inter"], pi[f"{c}_union"] = np.round(union * v).astype(np.int64), union
        escribir(tmp_path / "externos" / nombre, {"resultados": {}}, pi)
    L, res = t.criterio(runs)
    assert res["principal"]["modelo"] == "GeminiFusion" and res["principal"]["cond"] == "cruda"
    assert res["principal"]["dif"] == pytest.approx(63.1 - 59.5, abs=0.05) and res["principal"]["veredicto"] == "supera"
    ext = {f["modelo"]: f for f in res["descriptivo"]}
    assert ext["M2H-MX-L"]["dif"] == pytest.approx(63.1 - 66.0, abs=0.05) and ext["M2H-MX-L"]["cond"] == "completa"
    assert ext["DFormerv2-L"]["dif"] == pytest.approx(63.1 - 58.0, abs=0.05)
    assert t.veredicto(-2.0, -1.0) == "queda por debajo" and t.veredicto(-0.5, 0.5) == "no concluyente"
    assert any("no el mismo entrenamiento" in x for x in L)
