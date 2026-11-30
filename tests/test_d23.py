# -*- coding: utf-8 -*-
"""D-23: la escala amplia y el drop path juntos sobre E11daS (E11daSep) y sus versiones entrenadas con la cruda sobre
E11daSr (E11daSer, E11daSepr). En CPU, con datos sintéticos y pesos aleatorios, como las demás: que cada variante es su
base con solo sus cambios, que nada de lo anterior cambia, la regla de elección y el análisis del color."""
import dataclasses
import json

import numpy as np
import pytest
import torch

import entrenar_rgbd as E
import rgbd
from test_d19 import _entradas, herramienta, runs  # noqa: F401  (runs: fixture)
from test_d22 import D22, HUELLAS_ANTES_DE_D22

ESCALA, DROP_PATH = dict(escala=(0.5, 2.0)), dict(drop_path=0.1)
D23 = {"E11daSep": ("E11daS", {**ESCALA, **DROP_PATH}), "E11daSer": ("E11daSr", ESCALA),
       "E11daSepr": ("E11daSr", {**ESCALA, **DROP_PATH})}
# Huellas de D-22 (calculadas con el código de 6c9fcc7, en el entorno de las pruebas)
HUELLAS_ANTES_DE_D23 = {**HUELLAS_ANTES_DE_D22, "E11daSe": "4138f152fecfb818", "E11daSp": "3bfb8c04c8de03f8",
                        "E11daSm": "5b69ad77e4a255d1", "E11daSw": "5e2659fbaad16154", "E11daSv": "ba9047f7a52244d7",
                        "E11daSl": "041d810873981d38", "E11daSh": "27be7ddc4ee425e4"}


# ------------------------------------------------------------------------------------------- configuración y huellas
def test_cada_variante_es_su_base_con_solo_sus_cambios_y_la_lr_de_e11das():
    for exp, (base, cambio) in D23.items():
        b, y = E.EXPERIMENTOS[base], E.EXPERIMENTOS[exp]
        assert dataclasses.replace(b, lr_de="E11daS", familia=y.familia, que=y.que, **cambio) == y, exp
        assert exp not in E.AUX and y.familia == "receta D-23"
    # E11daSep es E11daSe más el drop path de E11daSp
    se, sp, sep = (E.EXPERIMENTOS[e] for e in ("E11daSe", "E11daSp", "E11daSep"))
    assert dataclasses.replace(se, drop_path=sp.drop_path, familia=sep.familia, que=sep.que) == sep
    assert E.EXPERIMENTOS["E11daSr"].huecos == "cruda" and E.EXPERIMENTOS["E11daS"].huecos != "cruda"


def test_d23_no_cambia_la_huella_de_los_experimentos_anteriores():
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D23} == HUELLAS_ANTES_DE_D23
    assert set(HUELLAS_ANTES_DE_D23) == set(HUELLAS_ANTES_DE_D22) | set(D22)
    assert set(HUELLAS_ANTES_DE_D23) | set(D23) <= set(E.EXPERIMENTOS)    # desde D-24, la lista entera: test_d24
    nuevas = {E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in D23}
    assert len(nuevas) == 3 and not nuevas & set(HUELLAS_ANTES_DE_D23.values())
    assert [f.name for f in dataclasses.fields(E.Exp)] == [                               # D-23 no añade campos
        "fusion", "entrenable", "aux", "fijo", "rasgos", "codificador", "dropout", "huecos", "mascara", "umbral",
        "gen_fallos", "borde", "historico", "color", "maestro", "temperatura", "lr_de", "aumento_color",
        "dropout_color", "escala", "drop_path", "ema", "pesos_clase", "lovasz", "lora", "cabeza_ancho", "familia",
        "que"]


# ------------------------------------------------------------------------------------------------ el entrenamiento
@pytest.mark.modelo
@pytest.mark.lenta
def test_d23_ve_en_cada_paso_lo_previsto(runs, monkeypatch):
    """Por semilla, frente a E11daSe: E11daSep ve lo mismo (el drop path tiene su generador); E11daSer, el mismo color
    y el mismo recorte con la profundidad cruda, con el dropout en las mismas muestras; E11daSepr, lo de E11daSer."""
    v = {e: _entradas(monkeypatch, e, pasos=5) for e in ("E11daSe",) + tuple(D23)}
    assert all(len(x) == 5 for x in v.values())

    def sin(t):                                                   # muestras con toda la profundidad en cero
        return (t == 0).flatten(1).all(1)
    distinta = False
    for (ce, pe), (cep, pep), (cer, per), (cepr, pepr) in zip(*(v[e] for e in ("E11daSe",) + tuple(D23))):
        assert torch.equal(ce, cep) and torch.equal(pe, pep)
        assert torch.equal(ce, cer) and torch.equal(sin(pe), sin(per))
        assert torch.equal(cer, cepr) and torch.equal(per, pepr)
        distinta |= not torch.equal(pe, per)
    assert distinta


@pytest.mark.modelo
@pytest.mark.lenta
@pytest.mark.parametrize("exp", list(D23))
def test_cada_variante_entrena_evalua_y_se_recarga(runs, exp):
    out = E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=3, guardar_cada=0)
    assert list(out["resultados"]) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert out["huella"] == E.huella(exp, 1e-3, 0, 1, 8, False, False, None)
    assert out["config"]["escala"] == [0.5, 2.0] or out["config"]["escala"] == (0.5, 2.0)
    assert out["config"]["drop_path"] == D23[exp][1].get("drop_path", 0.0)
    assert (out["config"]["huecos"] == "cruda") == (D23[exp][0] == "E11daSr")
    modelo, _ = E.cargar(runs / E.nombre_corrida(exp, 1e-3, 0))
    datos = E.nyuv2.cache("test")
    de_nuevo = E.evaluar(modelo, datos, np.arange(len(datos["rgb"])), ["completa", "cruda"])
    assert de_nuevo["completa"] == out["resultados"]["completa"] and de_nuevo["cruda"] == out["resultados"]["cruda"]


@pytest.mark.modelo
@pytest.mark.lenta
def test_d23_reanudar_da_el_mismo_resultado(runs):
    E.entrenar("E11daSep", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=0, nombre="seguida23")
    with pytest.raises(KeyboardInterrupt):
        E.entrenar("E11daSep", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, cortar_en=3, nombre="cortada23")
    assert "gen_dp" in torch.load(runs / "cortada23" / "estado.pt", weights_only=False)
    E.entrenar("E11daSep", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, nombre="cortada23")
    a, b = (torch.load(runs / n / "cabeza.pt", weights_only=True) for n in ("seguida23", "cortada23"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_completo_usa_la_lr_de_e11das_sin_barrido(runs, monkeypatch):
    d = runs / E.nombre_corrida("E11daS", 3e-4, 0, True)
    d.mkdir()
    (d / "resultado.json").write_text(json.dumps({"exp": "E11daS", "lr": 3e-4, "huella": "x",
                                                  "resultados": {"completa": {"miou": 50.0}}}), encoding="utf-8")
    llamadas = []
    monkeypatch.setattr(E, "entrenar", lambda exp, lr, s, **kw: llamadas.append((exp, lr, s)))
    for exp in D23:
        E.completo(exp)
    assert llamadas == [(e, 3e-4, s) for e in D23 for s in range(3)]


# ------------------------------------------------------------------------------------------------ la elección
def test_la_regla_de_eleccion():
    t = herramienta("cribado_d23")
    assert t.elegir({0: 58.30, 1: 57.50}, {0: 57.98, 1: 57.22})[0] == "E11daSep"          # Δ = +0.30: juntas
    g, d, difs = t.elegir({0: 58.29, 1: 57.50}, {0: 57.98, 1: 57.22})
    assert g == "E11daSe" and d == pytest.approx(0.295) and difs == pytest.approx([0.31, 0.28])
    assert t.elegir({0: 56.0, 1: 59.0}, {0: 57.0, 1: 57.0})[0] == "E11daSep"              # media, no cada semilla
    with pytest.raises(SystemExit):
        t.elegir({0: 58.0}, {0: 57.0, 1: 57.0})                                           # falta una semilla
    assert t.CRUDA == {"E11daSe": "E11daSer", "E11daSep": "E11daSepr"}
    assert set(t.CORRIDAS) == {("E11daSep", 0), ("E11daSep", 1), ("E11daSe", 1)}
    assert all(e in E.EXPERIMENTOS for e in (t.BASE, t.SOLA, t.JUNTAS, *t.CRUDA.values()))


def test_la_eleccion_lee_las_corridas_y_escribe_su_archivo(runs):
    t = herramienta("cribado_d23")
    miou = {("E11daS", 0): 56.14, ("E11daS", 1): 55.69, ("E11daSe", 0): 57.98, ("E11daSe", 1): 57.10,
            ("E11daSep", 0): 58.60, ("E11daSep", 1): 57.40}
    for (exp, s), m in miou.items():
        d = runs / E.nombre_corrida(exp, 1e-3, s, validacion=True)
        d.mkdir()
        (d / "resultado.json").write_text(json.dumps({"exp": exp, "lr": 1e-3, "huella": "x",
                                                      "resultados": {"completa": {"miou": m}}}), encoding="utf-8")
    L, res = t.analizar(runs)
    assert res["ganadora"] == "E11daSep" and res["cruda"] == "E11daSepr" and res["delta"] == pytest.approx(0.46)
    assert t.leer_eleccion(runs) == json.loads(json.dumps(res)) and any("ganadora E11daSep" in x for x in L)
    with pytest.raises(SystemExit):
        t.correr("E11daSp:0")                                                             # solo las tres previstas


# ------------------------------------------------------------------------------------------------ el color
def test_el_analisis_del_color_de_d23():
    """Δ21 con cifras sintéticas: la variante da +1 con el color degradado y la condición de la regla; con la cruda
    se mide frente a E11daSr."""
    t = herramienta("evaluar_color_d23")
    rng = np.random.default_rng(0)
    n = 60
    union = rng.integers(5000, 15000, (n, 40)).astype(float)

    def cifras(ref, exp, mejora):
        def iou(e, s, k, cond):
            base = 0.58 if k in ("limpio", t.SIN_COLOR) else 0.50
            return base + (mejora if e == exp and k != "limpio" else 0.0) - (0.02 if cond == "sin" else 0.0) + 0.001 * s
        R = {(e, s, k, c): (np.round(union * iou(e, s, k, c)), union)
             for e in (ref, exp) for s in range(3) for k in t.D17.claves() for c in t.CONDS}
        R.update({(e, s, t.SIN_COLOR, c): (np.round(union * iou(e, s, t.SIN_COLOR, c)), union)
                  for e in (ref, exp) for s in range(3) for c in t.CONDS_SIN_COLOR})
        W = rng.multinomial(n, np.full(n, 1 / n), size=400).astype(float)
        return t.D18.Cifras(R, W, {ref: [0, 1, 2], exp: [0, 1, 2]})

    L, res = t.analizar_cifras(cifras("E11daS", "E11daSep", 0.01), "E11daSep")
    assert res["referencia"] == "E11daS" and res["cond_regla"] == "completa"
    assert res["delta21"]["delta21"] == pytest.approx(1.0, abs=0.05) and res["delta21"]["veredicto"] == "aporta"
    limpio = [x for x in res["descriptivo"]["delta21"] if x["sobre"] == "color limpio"]
    assert all(abs(x["dif"]) < 0.05 for x in limpio)
    assert res["descriptivo"]["por condición"][t.SIN_COLOR]["dif"] == pytest.approx(1.0, abs=0.05)
    L, res = t.analizar_cifras(cifras("E11daSr", "E11daSer", 0.0), "E11daSer")
    assert res["referencia"] == "E11daSr" and res["cond_regla"] == "cruda"
    assert res["delta21"]["veredicto"] in ("no aporta", "no concluyente") and abs(res["delta21"]["delta21"]) < 0.05
    json.dumps(res, default=float)


def test_las_carpetas_del_color_y_las_clases_raras():
    t = herramienta("evaluar_color_d23")
    from pathlib import Path
    r = Path("runs")
    assert t.carpetas_de("E11daS", r) == (r / "d19", r / "d20")
    assert t.carpetas_de("E11daSr", r) == (r / "d20", r / "d20")
    assert t.carpetas_de("E11daSep", r) == (r / "d23", r / "d23")
    assert t.REFERENCIA == {"E11daSe": "E11daS", "E11daSep": "E11daS", "E11daSer": "E11daSr", "E11daSepr": "E11daSr"}
    frec = np.r_[np.full(20, 0.001), np.full(20, 0.049)]
    ref = [[50.0] * 40] * 3
    var = [[52.0] * 20 + [49.0] * 20] * 3
    assert t.raras_frecuentes(var, ref, frec) == pytest.approx((2.0, -1.0))
    with pytest.raises(SystemExit):
        t.variante("E11daSp")
