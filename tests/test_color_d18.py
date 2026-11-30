# -*- coding: utf-8 -*-
"""D-18: la estadística de `tools/evaluar_color_d18.py` (Δ21, factorial y DD), con cifras sintéticas."""
import importlib.util
import sys

import numpy as np
import pytest

from conftest import RAIZ


def herramienta():
    spec = importlib.util.spec_from_file_location("evaluar_color_d18", RAIZ / "tools" / "evaluar_color_d18.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evaluar_color_d18"] = mod
    spec.loader.exec_module(mod)
    return mod


def cifras(t, iou, n=60, semillas=3, B=500):
    """`iou(exp, s, clave, cond)` -> IoU de todas las clases e imágenes; devuelve `Cifras` con esas cifras."""
    rng = np.random.default_rng(0)
    union = rng.integers(50, 150, (n, 40)).astype(float)
    R = {}
    exps = (t.BASE,) + t.VARIANTES
    for exp in exps:
        for s in range(semillas):
            for k in t.D17.claves():
                for cond in t.CONDS:
                    R[(exp, s, k, cond)] = (np.round(union * iou(exp, s, k, cond)), union)
            for cond in t.CONDS_SIN_COLOR:
                R[(exp, s, t.SIN_COLOR, cond)] = (np.round(union * iou(exp, s, t.SIN_COLOR, cond)), union)
    W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    return t.Cifras(R, W, {e: list(range(semillas)) for e in exps})


EFECTO = {"E11d": 0.0, "E11da": 0.02, "E11dd": 0.01, "E11dda": 0.03}       # aditivos: sin interacción


def iou_aditivo(exp, s, k, cond):
    base = 0.55 if k == "limpio" else 0.40
    sin = 0.05 if (cond == "sin" and k != "limpio") else 0.0       # sin profundidad, 5 puntos más de caída
    return base + EFECTO[exp] - sin + 0.001 * s


def test_delta21_recupera_el_efecto_y_el_factorial_suma():
    t = herramienta()
    C = cifras(t, iou_aditivo)
    ks = t.degradadas_claves()
    assert len(ks) == 21
    d, sem, boot, p = t.diferencia(C, [(+1, "E11da"), (-1, "E11d")], ks)
    assert d == pytest.approx(2.0, abs=0.05) and all(x == pytest.approx(2.0, abs=0.05) for x in sem)
    assert p < 0.01 and np.percentile(boot, 2.5) > 1.5
    inter, _, boot_i, _ = t.diferencia(C, [(+1, "E11dda"), (-1, "E11dd"), (-1, "E11da"), (+1, "E11d")], ks)
    assert abs(inter) < 0.05 and np.percentile(boot_i, 2.5) < 0.05 and np.percentile(boot_i, 97.5) > -0.05
    lim, _, _, _ = t.diferencia(C, [(+1, "E11dd"), (-1, "E11d")], ["limpio"])
    assert lim == pytest.approx(1.0, abs=0.05)


def test_dd_del_aporte_de_la_profundidad():
    t = herramienta()
    C = cifras(t, iou_aditivo)
    x, sem, boot, p = t.dd(C, "E11da", "ruido_media")
    assert x == pytest.approx(5.0, abs=0.05) and all(v == pytest.approx(5.0, abs=0.05) for v in sem) and p < 0.01


def test_semillas_distintas_por_modelo_en_el_humo():
    """En el humo las variantes tienen una sola semilla y E11d tres: se comparan las comunes."""
    t = herramienta()
    C = cifras(t, iou_aditivo)
    C.semillas["E11da"] = [0]
    d, sem, _, _ = t.diferencia(C, [(+1, "E11da"), (-1, "E11d")], t.degradadas_claves())
    assert len(sem) == 1 and sem[0] == pytest.approx(2.0, abs=0.05)
    assert d == pytest.approx(2.0 - 0.1, abs=0.05)          # E11d promedia sus 3 semillas (+0.1 en media)


def test_veredictos_como_d06():
    t = herramienta()
    assert t.veredicto(1.0, 0.2, 1.8, [0.8, 1.0, 1.2], 0.01) == "aporta"
    assert t.veredicto(-1.0, -1.8, -0.2, [-0.8, -1.0, -1.2], 0.01) == "perjudica"
    assert t.veredicto(0.1, -0.3, 0.5, [0.1, -0.1, 0.2], 0.6) == "no aporta"
    assert t.veredicto(1.0, 0.2, 1.8, [0.8, -0.1, 1.2], 0.01) == "no concluyente"
    assert t.VISTAS == ("oscuro", "brillo", "contraste") and set(t.NO_VISTAS) | set(t.VISTAS) | {"poca_luz"} == set(
        t.CA.CORRUPCIONES)
