# -*- coding: utf-8 -*-
"""Integración: entrenamiento, evaluación, reanudación, huellas, derivación y combinaciones, en CPU con datos
sintéticos y pesos aleatorios (D-06). Los mIoU no significan nada aquí; lo que se comprueba es el protocolo."""
import dataclasses
import json

import numpy as np
import pytest
import torch

import combinar
import entrenar_rgbd as E
import rgbd

pytestmark = [pytest.mark.modelo, pytest.mark.lenta]


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "RUNS", tmp_path)
    monkeypatch.setattr(combinar, "RUNS", tmp_path)
    return tmp_path


def cabeza(carpeta):
    return torch.load(carpeta / "cabeza.pt", weights_only=True)


def iguales(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("exp", ["E1", "E2", "E4", "E5", "E2c", "E3c", "E3cd", "E4c", "E4cd", "E4cf", "E1u", "E4ed",
                                 "E4er", "E0d", "E0dr", "E0du", "E11du", "E1dino", "E11dino", "E11da", "E11dd",
                                 "E11dda"])
def test_cada_experimento_entrena_y_evalua(runs, exp):
    out = E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=2)
    conds = rgbd.CONDICIONES + ([] if E.EXPERIMENTOS[exp].historico else rgbd.CONDICIONES_EXTRA)
    assert list(out["resultados"]) == conds
    assert out["huella"] == E.huella(exp, 1e-3, 0, 1, 8, False, False, None)
    assert out["entorno"]["sin_pesos"] and out["config"]["fusion"] == E.FUSION[exp]
    z = np.load(runs / E.nombre_corrida(exp, 1e-3, 0) / "por_imagen.npz")
    i, u = z["completa_inter"], z["completa_union"]
    assert i.shape == u.shape == (len(z["indices"]), 40)
    miou = 100 * float(np.mean(i.sum(0) / np.maximum(u.sum(0), 1)))
    assert abs(miou - out["resultados"]["completa"]["miou"]) < 1e-9


def test_e3_y_e4_se_entrenan_igual_sin_dropout(runs):
    """Con la profundidad rellenada (m = 1 siempre), las tres máscaras dan los mismos pesos: la máscara solo
    actúa al evaluar. Con dropout, binaria y fraccional también; sin máscara, no."""
    for exp in ("E3c", "E4c", "E4cf", "E3cd", "E4cd", "E4cfd"):
        E.entrenar(exp, 1e-3, 0, epocas=2, pasos_max=4)
    c = {e: cabeza(runs / E.nombre_corrida(e, 1e-3, 0)) for e in ("E3c", "E4c", "E4cf", "E3cd", "E4cd", "E4cfd")}
    assert iguales(c["E3c"], c["E4c"]) and iguales(c["E3c"], c["E4cf"])
    assert iguales(c["E4cd"], c["E4cfd"])
    assert not iguales(c["E3cd"], c["E4cd"])
    assert E.equivalentes_en_entrenamiento("E4c", "E3c") and E.equivalentes_en_entrenamiento("E4cd", "E4cfd")
    assert not E.equivalentes_en_entrenamiento("E4cd", "E3cd") and not E.equivalentes_en_entrenamiento("E4c", "E4cd")


def test_e3e_y_e4e_se_entrenan_igual_sin_dropout(runs):
    """D-07: lo mismo con la MLCA del codificador, que se entrena junto con la última etapa del color."""
    for exp in ("E3e", "E4e"):
        E.entrenar(exp, 1e-3, 0, epocas=2, pasos_max=4)
    a, b = (cabeza(runs / E.nombre_corrida(e, 1e-3, 0)) for e in ("E3e", "E4e"))
    assert iguales(a, b)
    assert any(k.startswith("fus_cod.") for k in a) and any(k.startswith("evit.backbone.stages.3.") for k in a)


def _lotes(monkeypatch, exp):
    vistos = []
    original = E.lote_a_gpu

    def espia(datos, idx):
        vistos.append(tuple(np.sort(idx)))
        return original(datos, idx)
    monkeypatch.setattr(E, "lote_a_gpu", espia)
    E.entrenar(exp, 1e-3, 0, epocas=3, pasos_max=6)
    monkeypatch.setattr(E, "lote_a_gpu", original)
    return vistos[:6]                                  # los del entrenamiento (luego vienen los de la evaluación)


def test_el_dropout_no_cambia_el_orden_de_los_datos(runs, monkeypatch):
    """D-06: en la familia «c» el dropout usa su propio generador. En la v3 (E5) usaba el de los datos."""
    assert _lotes(monkeypatch, "E4c") == _lotes(monkeypatch, "E4cd")
    assert _lotes(monkeypatch, "E4") != _lotes(monkeypatch, "E5")


def _profundidades(monkeypatch, exp):
    vistas = []
    original = E.aumentar

    def espia(rgb, prof, et, gen):
        vistas.append(prof.clone())
        return original(rgb, prof, et, gen)
    monkeypatch.setattr(E, "aumentar", espia)
    E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=2, nombre=f"profundidad_{exp}")   # otra carpeta que la de _lotes
    monkeypatch.setattr(E, "aumentar", original)
    return vistas


def test_d08_solo_cambia_la_profundidad_de_entrenamiento(runs, monkeypatch):
    """D-08: E11r, E3er y E4er son E11d, E3ed y E4ed entrenados con la profundidad cruda, con sus huecos. El orden
    de los datos no cambia, y como la máscara actúa al entrenar, E3er no se puede derivar de E4er."""
    for a, b in (("E11d", "E11r"), ("E3ed", "E3er"), ("E4ed", "E4er")):
        x, y = E.EXPERIMENTOS[a], E.EXPERIMENTOS[b]
        assert dataclasses.replace(x, huecos="cruda", familia=y.familia, que=y.que) == y
    rellenada, cruda = _profundidades(monkeypatch, "E11d"), _profundidades(monkeypatch, "E11r")
    assert all((p > 0).all() for p in rellenada) and all((p == 0).any() for p in cruda)
    assert _lotes(monkeypatch, "E11d") == _lotes(monkeypatch, "E11r")
    assert not E.equivalentes_en_entrenamiento("E4er", "E3er")
    with pytest.raises(ValueError):
        E.derivar("E4er", "E3er")


def test_reanudar_da_el_mismo_resultado(runs, tmp_path, monkeypatch):
    E.entrenar("E4cd", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=0, nombre="seguida")
    with pytest.raises(KeyboardInterrupt):
        E.entrenar("E4cd", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, cortar_en=3, nombre="cortada")
    assert (runs / "cortada" / "estado.pt").exists() and not (runs / "cortada" / "resultado.json").exists()
    out = E.entrenar("E4cd", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, nombre="cortada")
    assert iguales(cabeza(runs / "seguida"), cabeza(runs / "cortada"))
    a = json.loads((runs / "seguida" / "resultado.json").read_text(encoding="utf-8"))
    assert a["resultados"] == out["resultados"] and a["perdida_final"] == out["perdida_final"]
    assert (runs / "cortada" / "estado.pt").exists()          # nunca se borra


def test_huella_distinta_no_se_reutiliza_ni_se_pisa(runs):
    E.entrenar("E4c", 1e-3, 0, epocas=1, pasos_max=2)
    ruta = runs / E.nombre_corrida("E4c", 1e-3, 0) / "resultado.json"
    out = json.loads(ruta.read_text(encoding="utf-8"))
    out["huella"] = "otra"
    ruta.write_text(json.dumps(out), encoding="utf-8")
    with pytest.raises(E.ConfigConflict):
        E.entrenar("E4c", 1e-3, 0, epocas=1, pasos_max=2)
    assert json.loads(ruta.read_text(encoding="utf-8"))["huella"] == "otra"


def test_un_resultado_sin_huella_solo_vale_en_los_historicos(runs):
    for exp, vale in (("E4", True), ("E4c", False)):
        d = runs / E.nombre_corrida(exp, 1e-3, 0)
        d.mkdir()
        (d / "resultado.json").write_text(json.dumps({"exp": exp, "resultados": {}}), encoding="utf-8")
        if vale:
            assert E.resultado_valido(d, exp, "x")
        else:
            with pytest.raises(E.ConfigConflict):
                E.resultado_valido(d, exp, "x")


def test_un_error_queda_registrado_y_se_propaga(runs, monkeypatch):
    def falla(*a, **k):
        raise RuntimeError("fallo provocado")
    monkeypatch.setattr(E, "ce", falla)
    with pytest.raises(RuntimeError):
        E.entrenar("E2c", 1e-3, 0, epocas=1, pasos_max=2)
    d = runs / E.nombre_corrida("E2c", 1e-3, 0)
    assert "fallo provocado" in (d / "error.log").read_text(encoding="utf-8")
    assert not (d / "resultado.json").exists()


def test_completo_y_derivar_e3_de_e4(runs):
    E.completo("E4c", pasos_max=2)
    (lr, _), val = E.elegida("E4c")
    E.derivar("E4c", "E3c")
    (lr3, _), val3 = E.elegida("E3c")
    assert lr3 == lr and val3 == val
    for s in range(3):
        a = json.loads((runs / E.nombre_corrida("E4c", lr, s) / "resultado.json").read_text(encoding="utf-8"))
        b = json.loads((runs / E.nombre_corrida("E3c", lr, s) / "resultado.json").read_text(encoding="utf-8"))
        assert b["derivado_de"] == E.nombre_corrida("E4c", lr, s)
        assert a["resultados"]["completa"] == b["resultados"]["completa"]      # m = 1: la misma red
        modelo, _ = E.cargar(runs / E.nombre_corrida("E3c", lr, s))
        assert modelo.mascara == "ninguna"
    with pytest.raises(ValueError):
        E.derivar("E4cd", "E3cd")
    E.derivar("E4c", "E3c")                                                    # ya está: no repite nada


def test_completo_por_partes(runs):
    """D-13: con `semillas=1` se detiene tras la semilla 0; al relanzar completo, solo entrena las que faltan."""
    E.completo("E2c", semillas=1, pasos_max=2)
    (lr, _), _ = E.elegida("E2c")
    hechas = lambda: sorted(p.parent.name for p in runs.glob("E2c_lr*_s*/resultado.json"))   # noqa: E731
    assert hechas() == [E.nombre_corrida("E2c", lr, 0)]
    antes = (runs / E.nombre_corrida("E2c", lr, 0) / "resultado.json").stat().st_mtime_ns
    E.completo("E2c", pasos_max=2)
    assert hechas() == [E.nombre_corrida("E2c", lr, s) for s in range(3)]
    assert (runs / E.nombre_corrida("E2c", lr, 0) / "resultado.json").stat().st_mtime_ns == antes


def test_mezcla_respaldo_exacto_y_mismo_calculo_que_evaluar(runs):
    p1, p2 = torch.rand(2, 40, 12, 16).softmax(1), torch.rand(2, 40, 12, 16).softmax(1)
    assert torch.equal(combinar.mezclar(p1, p2, torch.zeros(2, 1, 12, 16)), p1)
    E.entrenar("E1", 1e-3, 0, epocas=1, pasos_max=2)
    m, out = E.cargar(runs / E.nombre_corrida("E1", 1e-3, 0))
    datos = E.nyuv2.cache("test")
    r = combinar.recorrer(m, m, datos, np.arange(len(datos["rgb"])), lote=2, interpolar="logits")
    assert abs(r["completa"]["color"] - out["resultados"]["completa"]["miou"]) < 1e-9


def test_main_devuelve_cero_y_lista(capsys):
    assert E.main(["--listar"]) == 0
    assert "E4cd" in capsys.readouterr().out


def test_d12_solo_cambia_lo_que_se_entrena(runs, monkeypatch):
    """D-12: E11du es E11d con la última etapa de DeFM también ajustada: los mismos lotes y el mismo dropout, y su
    cabeza.pt guarda esa etapa (DeFM sigue fuera de lo guardado en E11d)."""
    x, y = E.EXPERIMENTOS["E11d"], E.EXPERIMENTOS["E11du"]
    assert dataclasses.replace(x, entrenable=("stage4", "defm_layer4"), familia=y.familia, que=y.que) == y
    assert _lotes(monkeypatch, "E11d") == _lotes(monkeypatch, "E11du")
    a, b = (cabeza(runs / E.nombre_corrida(e, 1e-3, 0)) for e in ("E11d", "E11du"))
    assert not any(k.startswith("defm.") for k in a)
    assert set(b) - set(a) and all(k.startswith("defm.backbone.layer4.") for k in set(b) - set(a))


# Huellas de todos los experimentos antes de D-13 (calculadas con el código de 39a0d0f, en el entorno de las
# pruebas: datos sintéticos y sin pesos), con lr 1e-3, semilla 0, 60 épocas, lote 8, en el test.
HUELLAS_ANTES_DE_D13 = {
    "E1": "116ae9b8e16dcf07", "E2": "a528e07230009984", "E4": "7cdf9c9ecaa5c1e7", "E5": "18d9c15c165123e1",
    "E1u": "a2fece9e98735509", "E7": "77dbd5345ef78a70", "E8": "728e46c41ae3e6ce", "E2h": "1f1c51eb515034b7",
    "E2u": "1333a8b5dd1963af", "E9": "3b88e530f9e7ae4f", "E10": "e1734a241184ca7c", "E11": "1e3fff863d6187b8",
    "E2c": "d5082f46efb4ccec", "E3c": "aa9c3d4648415ec4", "E3cd": "f47445799df783e9", "E4c": "a8c32fdd527468dd",
    "E4cd": "4d316426408039b0", "E4cf": "0dcdca2658affd8a", "E4cfd": "abf42463e6d75cb4", "E2cd": "510c89ee3031d571",
    "E11d": "ba71c29cb97cbf05", "E3e": "ee98934656f7dbbc", "E4e": "faaa76928a30a19d", "E3ed": "c92f4f13f0647ea6",
    "E4ed": "c3f3fea9007e8cd1", "E11r": "9ffd6399773b8874", "E3er": "901d457ba06a3faf", "E4er": "fdd875ea360603bc",
    "E0d": "c63a4dd874e94101", "E0dr": "205357c989af457d", "E0du": "7189dc0b51d331d7", "E11du": "aacf47817753a9f2"}


def test_d13_no_cambia_la_huella_de_los_experimentos_anteriores():
    """D-13: el campo «color» no entra en la huella cuando es el de siempre: las corridas de D-01 a D-12 siguen
    reconociéndose como terminadas."""
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D13} == HUELLAS_ANTES_DE_D13
    assert E.huella("E11dino", 1e-3, 0, 60, 8, False, False, None) not in HUELLAS_ANTES_DE_D13.values()


def test_d13_solo_cambia_el_codificador_de_color_y_ahorra_disco(runs, monkeypatch):
    """D-13: E11dino es E11d con DINOv3 (los mismos lotes y el mismo dropout); su cabeza.pt guarda de DINOv3 solo el
    último cuarto, el que se ajusta. Al terminar no queda estado.pt, y en la validación tampoco cabeza.pt."""
    x, y = E.EXPERIMENTOS["E11d"], E.EXPERIMENTOS["E11dino"]
    assert dataclasses.replace(x, color="dinov3_vitl16", familia=y.familia, que=y.que) == y
    assert _lotes(monkeypatch, "E11d") == _lotes(monkeypatch, "E11dino")
    d = runs / E.nombre_corrida("E11dino", 1e-3, 0)
    b = cabeza(d)
    assert {k.split(".")[0] for k in b} == {"evit", "dino", "adapt", "fus", "fus_cod"}
    assert all(k.startswith("dino.layer.3.") for k in b if k.startswith("dino."))      # 4 capas en las pruebas
    assert not any(k.startswith("evit.backbone") for k in b)
    for exp in ("E11d", "E11dino"):                     # estado.pt en cada paso: solo E11dino lo borra al terminar
        E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=3, guardar_cada=1, nombre=f"disco_{exp}")
    assert (runs / "disco_E11d" / "estado.pt").exists() and not (runs / "disco_E11dino" / "estado.pt").exists()
    assert (runs / "disco_E11dino" / "cabeza.pt").exists()
    E.entrenar("E11dino", 1e-3, 0, validacion=True, epocas=1, pasos_max=2, guardar_cada=1)
    dv = runs / E.nombre_corrida("E11dino", 1e-3, 0, validacion=True)
    assert (dv / "resultado.json").exists() and not (dv / "cabeza.pt").exists() and not (dv / "estado.pt").exists()
    modelo, _ = E.cargar(d)
    assert modelo.dino is not None


# Huellas antes de D-16: las de antes de D-13 más E11dino y E1dino (calculadas con el código de 6612cb4, en el entorno
# de las pruebas), y la de E7 con su peso auxiliar 3 en la validación.
HUELLAS_ANTES_DE_D16 = {**HUELLAS_ANTES_DE_D13, "E11dino": "f37ab07e53f775d1", "E1dino": "29e24aa7df11d5e0"}


def test_d16_no_cambia_la_huella_de_los_experimentos_anteriores(monkeypatch):
    """D-16: los campos nuevos (maestro, temperatura, lr_de) no entran en la huella cuando no se usan. En los
    destilados, la huella incluye el SHA-256 de las etiquetas del maestro: si se regeneran, la corrida es otra."""
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D16} == HUELLAS_ANTES_DE_D16
    assert E.huella("E7", 1e-3, 0, 60, 8, True, False, 3.0) == "28991c26bef37cec"
    h = E.huella("E11dm", 1e-3, 0, 60, 8, False, False, 0.5)
    assert h not in HUELLAS_ANTES_DE_D16.values()
    monkeypatch.setattr(E.maestros, "info", lambda m: {"sha256": "otras etiquetas"})
    assert E.huella("E11dm", 1e-3, 0, 60, 8, False, False, 0.5) != h


def test_d16_solo_cambia_la_perdida(runs, monkeypatch):
    """D-16: E11dm es E11d con la destilación. Ve los mismos lotes; con α = 0 entrena exactamente lo mismo que E11d
    (los logits del maestro no consumen ningún generador), y con α > 0 no. Su resultado dice qué etiquetas usó."""
    x, y = E.EXPERIMENTOS["E11d"], E.EXPERIMENTOS["E11dm"]
    assert dataclasses.replace(x, aux=(0.25, 0.5, 0.75), maestro="m2hmx", temperatura=2.0, lr_de="E11d",
                               familia=y.familia, que=y.que) == y
    assert _lotes(monkeypatch, "E11d") == _lotes(monkeypatch, "E11dm")
    E.entrenar("E11d", 1e-3, 0, epocas=2, pasos_max=4, nombre="base")
    E.entrenar("E11dm", 1e-3, 0, epocas=2, pasos_max=4, aux=0.0, nombre="alfa0")
    E.entrenar("E11dm", 1e-3, 0, epocas=2, pasos_max=4, aux=0.5, nombre="alfa05")
    assert iguales(cabeza(runs / "base"), cabeza(runs / "alfa0"))
    assert not iguales(cabeza(runs / "base"), cabeza(runs / "alfa05"))
    out = json.loads((runs / "alfa05" / "resultado.json").read_text(encoding="utf-8"))
    assert out["aux"] == 0.5 and out["maestro"]["sha256"] == "sinteticos" and out["maestro"]["temperatura"] == 2.0
    assert list(out["resultados"]) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert not any(k.startswith("cabeza_prof") for k in cabeza(runs / "alfa05"))  # sin la cabeza de E7
    E.cargar(runs / "alfa05")


def test_d16_completo_barre_alfa_con_la_lr_de_e11d(runs, monkeypatch):
    """D-16: el barrido de E11dm usa la lr elegida para E11d y barre α. Si el mejor α queda en un extremo, prueba el
    siguiente de ESCALA_ALFA hacia ese lado (la regla del extremo de D-05); luego, 3 semillas con el elegido."""
    miou = {("E11d", 3e-4, None): 40.0, ("E11d", 1e-3, None): 45.0, ("E11d", 3e-3, None): 44.0,
            ("E11dm", 1e-3, 0.25): 45.5, ("E11dm", 1e-3, 0.5): 46.0, ("E11dm", 1e-3, 0.75): 46.5,
            ("E11dm", 1e-3, 0.9): 46.2}
    llamadas = []

    def falso(exp, lr, semilla, validacion=False, aux=None, **kw):
        llamadas.append((exp, lr, semilla, validacion, aux))
        if validacion:
            d = runs / E.nombre_corrida(exp, lr, semilla, True, aux)
            d.mkdir(parents=True, exist_ok=True)
            (d / "resultado.json").write_text(json.dumps(
                {"exp": exp, "lr": lr, "aux": aux, "huella": "x",
                 "resultados": {"completa": {"miou": miou[(exp, lr, aux)]}}}), encoding="utf-8")
    monkeypatch.setattr(E, "entrenar", falso)
    E.completo("E11d")
    E.completo("E11dm")
    assert [(lr, a) for e, lr, s, v, a in llamadas if e == "E11dm" and v] == [
        (1e-3, 0.25), (1e-3, 0.5), (1e-3, 0.75), (1e-3, 0.9)]
    assert [(lr, s, a) for e, lr, s, v, a in llamadas if e == "E11dm" and not v] == [(1e-3, s, 0.75) for s in range(3)]


# Huellas antes de D-18: las de antes de D-16 más E11dm y E11dg (calculadas con el código de 5bd5775, en el entorno de
# las pruebas), con lr 1e-3, semilla 0, 60 épocas, lote 8, en el test y sin α.
HUELLAS_ANTES_DE_D18 = {**HUELLAS_ANTES_DE_D16, "E11dm": "3d61b52008b4d3d2", "E11dg": "12e941dad0c228c4"}
D18 = ("E11da", "E11dd", "E11dda")


def test_d18_no_cambia_la_huella_de_los_experimentos_anteriores():
    """D-18: los campos nuevos (aumento_color, dropout_color) no entran en la huella cuando no se usan."""
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D18} == HUELLAS_ANTES_DE_D18
    nuevas = {E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in D18}
    assert len(nuevas) == 3 and not nuevas & set(HUELLAS_ANTES_DE_D18.values())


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


def test_d18_solo_cambia_el_color_de_entrenamiento(runs, monkeypatch):
    """D-18: E11da, E11dd y E11dda son E11d con aumento del color, dropout del color o las dos cosas. Ven los mismos
    lotes y la misma profundidad en cada paso (el dropout de la profundidad es el de E11d). El dropout del color pone a
    0 la entrada de color de algunas muestras, nunca de una sin profundidad, y las mismas con y sin aumento; el resto
    del color es el de E11d (E11dd) o el de E11da (E11dda)."""
    x = E.EXPERIMENTOS["E11d"]
    for exp, cambios in (("E11da", dict(aumento_color=True)), ("E11dd", dict(dropout_color=0.3)),
                         ("E11dda", dict(aumento_color=True, dropout_color=0.3))):
        y = E.EXPERIMENTOS[exp]
        assert dataclasses.replace(x, lr_de="E11d", familia=y.familia, que=y.que, **cambios) == y
    assert _lotes(monkeypatch, "E11d") == _lotes(monkeypatch, "E11dda")
    v = {e: _entradas(monkeypatch, e) for e in ("E11d",) + D18}
    assert all(len(v[e]) == 4 for e in v)
    for e in D18:
        assert all(torch.equal(a[1], b[1]) for a, b in zip(v["E11d"], v[e]))

    def sin_color(t):
        return (t == 0).flatten(1).all(1)
    quitadas = 0
    for (c0, _), (ca, _), (cd, pd), (cda, _) in zip(*(v[e] for e in ("E11d",) + D18)):
        q = sin_color(cd)
        quitadas += int(q.sum())
        assert torch.equal(q, sin_color(cda))
        assert not (q & (pd == 0).flatten(1).all(1)).any()          # nunca sin color y sin profundidad a la vez
        assert not sin_color(c0).any() and not sin_color(ca).any()
        assert torch.equal(cd[~q], c0[~q]) and torch.equal(cda[~q], ca[~q])
        assert not torch.equal(ca, c0)                               # el aumento cambia el color
    assert quitadas > 0


def test_d18_reanudar_da_el_mismo_resultado(runs):
    """D-18: el generador del aumento se guarda en estado.pt y se recupera al reanudar."""
    E.entrenar("E11dda", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=0, nombre="seguida18")
    with pytest.raises(KeyboardInterrupt):
        E.entrenar("E11dda", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, cortar_en=3, nombre="cortada18")
    assert "gen_c" in torch.load(runs / "cortada18" / "estado.pt", weights_only=False)
    E.entrenar("E11dda", 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, nombre="cortada18")
    assert iguales(cabeza(runs / "seguida18"), cabeza(runs / "cortada18"))


def test_d18_completo_sin_barrido_con_la_lr_de_e11d(runs, monkeypatch):
    """D-18: sin barrido; 3 semillas con la lr elegida para E11d. `estadistica` encuentra esa lr y las corridas."""
    import estadistica
    miou = {3e-4: 40.0, 1e-3: 45.0, 3e-3: 44.0}
    llamadas = []

    def falso(exp, lr, semilla, validacion=False, aux=None, **kw):
        llamadas.append((exp, lr, semilla, validacion, aux))
        d = runs / E.nombre_corrida(exp, lr, semilla, validacion, aux)
        d.mkdir(parents=True, exist_ok=True)
        (d / "resultado.json").write_text(json.dumps(
            {"exp": exp, "lr": lr, "aux": aux, "huella": "x", "clases": [],
             "resultados": {"completa": {"miou": miou[lr]}}}), encoding="utf-8")
    monkeypatch.setattr(E, "entrenar", falso)
    E.completo("E11d")
    E.completo("E11dda")
    assert [x for x in llamadas if x[0] == "E11dda"] == [("E11dda", 1e-3, s, False, None) for s in range(3)]
    assert estadistica.lr_elegida(runs, "E11dda") == ((1e-3, None), {})
    c = estadistica.cargar(runs, "E11dda")
    assert c["lr"] == 1e-3 and c["semillas"] == [0, 1, 2] and c["validacion"] == {}


def test_d18_evaluar_sin_color_no_mira_el_color(runs):
    """D-18: con `sin_color`, la entrada de color es 0: el resultado no depende de la imagen en color."""
    E.entrenar("E11dd", 1e-3, 0, epocas=1, pasos_max=2)
    modelo, _ = E.cargar(runs / E.nombre_corrida("E11dd", 1e-3, 0))
    datos = E.nyuv2.cache("test")
    pos = np.arange(len(datos["rgb"]))
    otro = dict(datos, rgb=255 - np.asarray(datos["rgb"]))
    a = E.evaluar(modelo, datos, pos, ["completa", "cruda"], sin_color=True)
    assert a == E.evaluar(modelo, otro, pos, ["completa", "cruda"], sin_color=True)
