# -*- coding: utf-8 -*-
"""D-20: E11daS entrenado con la profundidad cruda (E11daSr), con dropout del color (E11daSd) y con las dos cosas
(E11daSrd). En CPU, con datos sintéticos y pesos aleatorios, como las demás: que solo cambia lo previsto, qué ve cada
variante en cada paso, que nada de lo anterior cambia y la estadística del análisis del color."""
import dataclasses
import json

import numpy as np
import pytest
import torch

import entrenar_rgbd as E
import rgbd
from test_d19 import HUELLAS_ANTES_DE_D19, _entradas, herramienta, runs  # noqa: F401  (runs: fixture)

D20 = {"E11daSr": dict(huecos="cruda"), "E11daSd": dict(dropout_color=0.3),
       "E11daSrd": dict(huecos="cruda", dropout_color=0.3)}
# Huellas de D-19 (calculadas con el código de a2e6b56, en el entorno de las pruebas), con lr 1e-3, semilla 0, 60
# épocas, lote 8, en el test
HUELLAS_ANTES_DE_D20 = {**HUELLAS_ANTES_DE_D19, "E11daS": "b635381dadba712b", "E11daB2": "6affac421f9150e5",
                        "E11daSc": "5650b79c3b1efcd5", "E11daSu": "da03e0c7470d8341"}


def test_d20_solo_cambia_la_profundidad_de_entrenamiento_y_el_dropout_del_color():
    base = E.EXPERIMENTOS["E11daS"]
    for exp, cambio in D20.items():
        y = E.EXPERIMENTOS[exp]
        assert dataclasses.replace(base, lr_de="E11daS", familia=y.familia, que=y.que, **cambio) == y
        assert exp not in E.AUX                                   # sin barrido: la lr de E11daS


def test_d20_no_cambia_la_huella_de_los_experimentos_anteriores():
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D20} == HUELLAS_ANTES_DE_D20
    assert set(HUELLAS_ANTES_DE_D20) | set(D20) | {"E1aS"} <= set(E.EXPERIMENTOS)          # la lista entera: test_d22
    nuevas = {E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in D20}
    assert len(nuevas) == 3 and not nuevas & set(HUELLAS_ANTES_DE_D20.values())


@pytest.mark.modelo
@pytest.mark.lenta
def test_d20_ve_en_cada_paso_lo_previsto(runs, monkeypatch):
    """Por semilla, frente a E11daS: con la cruda cambia solo la profundidad; con el dropout del color, solo el color
    de algunas muestras, nunca las que se quedaron sin profundidad; con las dos cosas, el color de E11daSd y la
    profundidad de E11daSr."""
    v = {e: _entradas(monkeypatch, e, pasos=6) for e in ("E11daS",) + tuple(D20)}
    assert all(len(x) == 6 for x in v.values())

    def sin(t):                                                   # muestras con toda la entrada en cero
        return (t == 0).flatten(1).all(1)
    quitado_color, distinta_prof = 0, False
    for (c0, p0), (cr, pr), (cd, pd), (crd, prd) in zip(*(v[e] for e in ("E11daS",) + tuple(D20))):
        assert torch.equal(c0, cr) and torch.equal(sin(p0), sin(pr))          # cruda: el mismo color y el mismo dropout
        distinta_prof |= not torch.equal(p0, pr)
        assert torch.equal(p0, pd)                                            # dropout del color: la misma profundidad
        q = sin(cd)
        assert not (q & sin(pd)).any()                                        # nunca sin color y sin profundidad
        assert torch.equal(cd[~q], c0[~q])
        quitado_color += int(q.sum())
        assert torch.equal(crd, cd) and torch.equal(prd, pr)                  # las dos cosas
    assert distinta_prof and quitado_color > 0


@pytest.mark.modelo
@pytest.mark.lenta
def test_d20_entrena_evalua_y_usa_la_lr_de_e11das(runs, monkeypatch):
    out = E.entrenar("E11daSrd", 1e-3, 0, epocas=1, pasos_max=2)
    assert list(out["resultados"]) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert out["config"]["huecos"] == "cruda" and out["config"]["dropout_color"] == 0.3
    E.cargar(runs / E.nombre_corrida("E11daSrd", 1e-3, 0))
    llamadas = []
    d = runs / E.nombre_corrida("E11daS", 3e-4, 0, True)
    d.mkdir()
    (d / "resultado.json").write_text(json.dumps({"exp": "E11daS", "lr": 3e-4, "huella": "x",
                                                  "resultados": {"completa": {"miou": 50.0}}}), encoding="utf-8")
    monkeypatch.setattr(E, "entrenar", lambda exp, lr, s, **kw: llamadas.append((exp, lr, s)))
    E.completo("E11daSr")
    assert llamadas == [("E11daSr", 3e-4, s) for s in range(3)]


def test_el_analisis_del_color_de_d20():
    """Δ21, el factorial y «sin color» con cifras sintéticas: la cruda da +1 con el color degradado, el dropout del
    color +3, y juntas +3 (interacción −1); sin color, solo las variantes con dropout del color responden."""
    t = herramienta("evaluar_color_d20")
    rng = np.random.default_rng(0)
    n, modelos = 60, (t.BASE,) + t.VARIANTES
    union = rng.integers(5000, 15000, (n, 40)).astype(float)
    degradado = {"E11daS": 0.50, "E11daSr": 0.51, "E11daSd": 0.53, "E11daSrd": 0.53}
    sin_color = {"E11daS": 0.02, "E11daSr": 0.02, "E11daSd": 0.34, "E11daSrd": 0.36}

    def iou(exp, s, k, cond):
        if k == t.SIN_COLOR:
            return sin_color[exp] + 0.001 * s
        base = 0.58 if k == "limpio" else degradado[exp]
        return base - (0.02 if cond == "sin" else 0.0) + 0.001 * s
    R = {(e, s, k, c): (np.round(union * iou(e, s, k, c)), union)
         for e in modelos for s in range(3) for k in t.D17.claves() for c in t.CONDS}
    R.update({(e, s, t.SIN_COLOR, c): (np.round(union * iou(e, s, t.SIN_COLOR, c)), union)
              for e in modelos for s in range(3) for c in t.CONDS_SIN_COLOR})
    W = rng.multinomial(n, np.full(n, 1 / n), size=400).astype(float)
    solo = {nom: [(np.round(union * 0.31), union)] * 3 for nom in ("E0d", "E0dr")}
    L, res = t.analizar_cifras(t.D18.Cifras(R, W, {e: [0, 1, 2] for e in modelos}), solo)
    g = {f["variante"]: f for f in res["delta21"]}
    assert g["E11daSr"]["delta21"] == pytest.approx(1.0, abs=0.05)
    assert g["E11daSd"]["delta21"] == pytest.approx(3.0, abs=0.05) and g["E11daSd"]["veredicto"] == "aporta"
    f = {(x["sobre"], x["efecto"]): x["dif"] for x in res["descriptivo"]["factorial"]}
    assert f[("media de las 21, completa", "interacción")] == pytest.approx(-1.0, abs=0.05)
    assert f[("media de las 21, completa", "dropout del color, con la cruda")] == pytest.approx(2.0, abs=0.05)
    assert f[("color limpio, completa", "interacción")] == pytest.approx(0.0, abs=0.05)
    sc = res["descriptivo"]["sin color"]
    assert sc["E11daSrd"]["cruda"]["dif"] == pytest.approx(5.1, abs=0.05) and sc["E11daS"]["completa"]["dif"] < -28
    assert len(res["tablas"]) == 23 and res["media21"]["E11daSd"]["completa"] == pytest.approx(53.1, abs=0.05)
    assert all(abs(x["dd"]) < 0.05 for m in modelos for x in res["descriptivo"]["DD"][m])
