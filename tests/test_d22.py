# -*- coding: utf-8 -*-
"""D-22: siete cambios de receta sobre E11daS (escala del aumento, drop path, media móvil de los pesos, pesos por
clase, Lovász-softmax, LoRA y cabeza ancha), para cribar en la validación. En CPU, con datos sintéticos y pesos
aleatorios, como las demás: que cada variante cambia solo lo suyo, que nada de lo anterior cambia (huellas, aumento,
pérdida y trayectoria) y la regla del cribado."""
import dataclasses
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import entrenar_rgbd as E
import rgbd
from test_d19 import _entradas, construir, entrada, herramienta, runs  # noqa: F401  (entrada y runs: fixtures)
from test_d21 import HUELLAS_ANTES_DE_D21

D22 = {"E11daSe": dict(escala=(0.5, 2.0)), "E11daSp": dict(drop_path=0.1), "E11daSm": dict(ema=0.999),
       "E11daSw": dict(pesos_clase=0.5), "E11daSv": dict(lovasz=1.0), "E11daSl": dict(lora=8),
       "E11daSh": dict(cabeza_ancho=192)}
# Huella de D-21 (calculada con el código de 84278ef, en el entorno de las pruebas)
HUELLAS_ANTES_DE_D22 = {**HUELLAS_ANTES_DE_D21, "E1aS": "15bb354cd4a0f283"}


# ------------------------------------------------------------------------------------------- configuración y huellas
def test_cada_brazo_es_e11das_con_un_solo_cambio_y_su_lr():
    base = E.EXPERIMENTOS["E11daS"]
    for exp, cambio in D22.items():
        y = E.EXPERIMENTOS[exp]
        assert dataclasses.replace(base, lr_de="E11daS", familia=y.familia, que=y.que, **cambio) == y
        assert exp not in E.AUX
    assert all(getattr(base, k) == d for k, d in (("escala", None), ("drop_path", 0.0), ("ema", 0.0),
                                                   ("pesos_clase", 0.0), ("lovasz", 0.0), ("lora", 0),
                                                   ("cabeza_ancho", 0)))


def test_d22_no_cambia_la_huella_de_los_experimentos_anteriores():
    """Los campos nuevos no entran en la huella si valen lo de antes: las corridas de D-01 a D-21 se reconocen."""
    assert {e: E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in HUELLAS_ANTES_DE_D22} == HUELLAS_ANTES_DE_D22
    assert set(HUELLAS_ANTES_DE_D22) | set(D22) <= set(E.EXPERIMENTOS)    # desde D-23, la lista entera: test_d23
    nuevas = {E.huella(e, 1e-3, 0, 60, 8, False, False, None) for e in D22}
    assert len(nuevas) == 7 and not nuevas & set(HUELLAS_ANTES_DE_D22.values())
    assert [f.name for f in dataclasses.fields(E.Exp)] == [
        "fusion", "entrenable", "aux", "fijo", "rasgos", "codificador", "dropout", "huecos", "mascara", "umbral",
        "gen_fallos", "borde", "historico", "color", "maestro", "temperatura", "lr_de", "aumento_color",
        "dropout_color", "escala", "drop_path", "ema", "pesos_clase", "lovasz", "lora", "cabeza_ancho", "familia",
        "que"]


# ------------------------------------------------------------------------------------------------------ el aumento
def _lote(b=3, h=48, w=64, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    rgb = torch.randint(0, 256, (b, 3, h, w), generator=g, dtype=torch.uint8)
    prof = 500 + 4000 * torch.rand(b, 1, h, w, generator=g)
    et = torch.randint(0, 40, (b, h, w), generator=g)
    return rgb, prof, et


def test_el_aumento_sin_escala_no_cambia_y_con_escala_consume_lo_mismo():
    rgb, prof, et = _lote()
    g0, g1, g2 = (torch.Generator().manual_seed(7) for _ in range(3))
    a = E.aumentar(rgb, prof, et, g0)
    b = E.aumentar(rgb, prof, et, g1, escala=(1.0, 1.5))
    assert len(a) == 3 and len(b) == 4 and all(torch.equal(x, y) for x, y in zip(a, b)) and not b[3].any()
    E.aumentar(rgb, prof, et, g2, escala=(0.5, 0.5))
    assert torch.rand(1, generator=g0).item() == torch.rand(1, generator=g1).item() == torch.rand(1, generator=g2).item()
    with pytest.raises(ValueError):
        E.aumentar(rgb, prof, et, g0, extra=torch.zeros(3, 40, 6, 8), escala=(0.5, 2.0))


def test_con_escala_menor_que_uno_lo_de_fuera_es_relleno():
    rgb, prof, et = _lote()
    h, w = et.shape[-2:]
    r, p, e, m = E.aumentar(rgb, prof, et, torch.Generator().manual_seed(3), escala=(0.5, 0.5))
    assert r.shape == rgb.shape and p.shape == prof.shape and e.shape == et.shape and m.shape == (3, 1, h, w)
    for i in range(3):
        assert int((~m[i]).sum()) == (h // 2) * (w // 2)                      # la imagen, a la mitad, en un rectángulo
        ys, xs = torch.nonzero(~m[i, 0], as_tuple=True)
        assert (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) == (h // 2, w // 2)
        assert (e[i][m[i, 0]] == E.IGNORAR).all() and (p[i][m[i]] == 0).all() and (p[i][~m[i]] > 0).all()
        relleno = r[i][:, m[i, 0]]
        assert torch.allclose(relleno, (255 * E.sg.MEAN)[0, :, 0].expand_as(relleno))
    assert torch.allclose(E.normalizar_rgb(r)[m.expand_as(r)], torch.zeros(1), atol=1e-5)    # normalizado, el relleno es 0


# ------------------------------------------------------------------------------------------------------ las pérdidas
def test_los_pesos_por_clase():
    datos = E.nyuv2.cache("entrenamiento")
    pos = np.arange(len(datos["rgb"]))
    n = np.bincount(np.asarray(datos["etiqueta"]).ravel(), minlength=41)[1:41]
    f = n / n.sum()
    w = E.pesos_de_clase(datos, pos, 0.5)
    presentes = f > 0
    assert w.shape == (40,) and w.dtype == np.float32
    assert np.allclose(w[presentes], np.sqrt(np.median(f[presentes]) / f[presentes]), rtol=1e-5)
    assert (w[~presentes] == 1).all() and w[np.argmax(f)] < 1 < w[np.argmin(np.where(presentes, f, 1))]
    assert np.allclose(E.pesos_de_clase(datos, pos, 1.0)[presentes], np.median(f[presentes]) / f[presentes], rtol=1e-5)
    g = torch.Generator().manual_seed(0)
    lg, et = torch.randn(2, 40, 12, 16, generator=g), torch.randint(0, 40, (2, 96, 128), generator=g)
    et[0, :10] = E.IGNORAR
    peso = torch.from_numpy(w)
    grande = F.interpolate(lg, et.shape[-2:], mode="bilinear", align_corners=False)
    por_pixel = F.cross_entropy(grande, et, ignore_index=E.IGNORAR, reduction="none")
    ok = et != E.IGNORAR
    esperado = (por_pixel[ok] * peso[et[ok]]).sum() / peso[et[ok]].sum()
    assert torch.allclose(E.ce(lg, et, peso), esperado, atol=1e-5)
    assert torch.equal(E.ce(lg, et), F.cross_entropy(grande, et, ignore_index=E.IGNORAR))        # sin pesos, la de antes


def _lovasz_referencia(p, e):
    """Lovász-softmax con numpy, escrita aparte: por clase presente, Σ error ordenado · incremento del Jaccard."""
    perdidas = []
    for c in np.unique(e):
        fg = (e == c).astype(float)
        err = np.abs(fg - p[:, c])
        orden = np.argsort(-err, kind="stable")
        err, fg = err[orden], fg[orden]
        jac = [1 - (fg.sum() - fg[:k + 1].sum()) / (fg.sum() + (1 - fg[:k + 1]).sum()) for k in range(len(fg))]
        perdidas.append(float(np.dot(err, np.diff([0.0] + jac))))
    return float(np.mean(perdidas))


def test_lovasz_softmax():
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(2, 5, 6, 8, generator=g, requires_grad=True)
    et = torch.randint(0, 5, (2, 48, 64), generator=g)
    et[:, :8] = E.IGNORAR                                                    # la primera fila de celdas, sin etiqueta
    centro = et[:, 4::8, 4::8].reshape(-1)
    ok = (centro != E.IGNORAR).numpy()
    p = lg.detach().softmax(1).permute(0, 2, 3, 1).reshape(-1, 5).numpy()
    perdida = E.lovasz_softmax(lg, et)
    assert float(perdida) == pytest.approx(_lovasz_referencia(p[ok], centro.numpy()[ok]), abs=1e-5)
    perdida.backward()
    assert lg.grad.abs().sum() > 0 and (lg.grad[:, :, 0] == 0).all()        # las celdas ignoradas no reciben gradiente
    # una predicción perfecta da ~0 y una al revés, ~1
    e2 = torch.zeros(1, 16, 16, dtype=torch.long)
    e2[:, :, 8:] = 1
    bien = torch.full((1, 2, 2, 2), -20.0)
    bien[0, 0, :, 0], bien[0, 1, :, 1] = 20.0, 20.0
    assert float(E.lovasz_softmax(bien, e2)) < 1e-6 and float(E.lovasz_softmax(bien.flip(1), e2)) > 0.99
    assert float(E.lovasz_softmax(bien, torch.full_like(e2, E.IGNORAR))) == 0.0


# ------------------------------------------------------------------------------------------------------ el modelo
@pytest.mark.modelo
def test_al_inicio_cada_brazo_del_modelo_es_e11das(entrada):
    x, p, v = entrada
    base = construir("E11daS")
    with torch.no_grad():
        ref = base(x, p, v)
        for exp in ("E11daSp", "E11daSl"):                                   # drop path (en evaluación) y LoRA (B = 0)
            assert torch.equal(construir(exp)(x, p, v), ref), exp
    ancha = construir("E11daSh")
    comunes = [k for k in base.state_dict() if not k.startswith("evit.head.")]
    assert all(torch.equal(base.state_dict()[k], ancha.state_dict()[k]) for k in comunes)    # la misma inicialización
    n = lambda m: sum(q.numel() for q in m.evit.head.parameters())                          # noqa: E731
    assert n(ancha) > 6 * n(base) and tuple(ancha(x, p, v).shape) == tuple(ref.shape)
    assert ancha.evit.head.input_ops[2].conv.out_channels == 192
    for kw in (dict(drop_path=0.1), dict(lora=8), dict(cabeza_ancho=192)):
        with pytest.raises(ValueError):
            rgbd.RGBD("concat", entrenable=("stage4",), rasgos_prof="c3p4c5", codificador=True, **kw)     # con el B1


@pytest.mark.modelo
def test_lora_entrena_las_capas_congeladas_sin_tocar_sus_pesos(entrada):
    x, p, v = entrada
    m = construir("E11daSl")
    n = m.dino.config.num_hidden_layers
    assert set(m.lora) == {f"{q}{i}" for q in "qv" for i in range(3 * n // 4)}
    entrenables = {k for k, q in m.named_parameters() if q.requires_grad}
    assert {k for k in entrenables if k.startswith("lora.")} == {f"lora.{c}.{ab}.weight" for c in m.lora for ab in "AB"}
    assert not any(k.startswith("dino.layer.0.") for k in entrenables)
    m.train()
    m(x, p, v).pow(2).mean().backward()
    assert all(m.lora[c].B.weight.grad.abs().sum() > 0 for c in m.lora)      # el gradiente llega hasta la capa 1
    assert all(m.lora[c].A.weight.grad.abs().sum() == 0 for c in m.lora)     # con B = 0, A todavía no
    with torch.no_grad():
        ref = construir("E11daS")(x, p, v)
        for c in m.lora:
            m.lora[c].B.weight.normal_(0, 0.05)
        assert not torch.equal(m.eval()(x, p, v), ref)                       # con B ≠ 0, la red cambia


@pytest.mark.modelo
def test_drop_path_solo_al_entrenar_y_con_su_generador(entrada):
    x, p, v = entrada
    base, m = construir("E11daS").train(), construir("E11daSp").train()
    base.evit.head.eval(), m.evit.head.eval()            # sin las estadísticas del lote, cada muestra va por su lado
    assert len(m.dino.layer[m.capas_dino[1] + 1:]) == 1  # en el modelo de prueba se ajusta una sola capa
    m.drop_path = 0.5
    # semillas con las que el generador deja pasar las dos muestras, ninguna, o solo la primera
    semilla = {}
    for s in range(60):
        semilla.setdefault(tuple((torch.rand(len(x), generator=torch.Generator().manual_seed(s)) >= 0.5).tolist()), s)

    def con(queda):
        m.gen_dp = torch.Generator().manual_seed(semilla[queda])
        with torch.no_grad():
            return m(x, p, v)
    with torch.no_grad():
        ref = base(x, p, v)
    todas, ninguna, primera = con((True, True)), con((False, False)), con((True, False))
    assert torch.equal(todas, con((True, True)))                             # con la misma semilla, lo mismo
    assert not torch.equal(todas, ninguna) and not torch.equal(todas, ref) and not torch.equal(ninguna, ref)
    assert torch.equal(primera[0], todas[0]) and torch.equal(primera[1], ninguna[1])           # por muestra
    m.drop_path = 0.0
    assert torch.equal(con((True, False)), ref)                              # con probabilidad 0, la misma red
    m.drop_path = 0.5
    with torch.no_grad():
        assert torch.equal(m.eval()(x, p, v), base.eval()(x, p, v))          # y al evaluar no se salta nada


# ------------------------------------------------------------------------------------------------ el entrenamiento
@pytest.mark.modelo
@pytest.mark.lenta
@pytest.mark.parametrize("exp", list(D22))
def test_cada_brazo_entrena_evalua_y_se_recarga(runs, exp):
    out = E.entrenar(exp, 1e-3, 0, epocas=1, pasos_max=3, guardar_cada=0)
    assert list(out["resultados"]) == rgbd.CONDICIONES + rgbd.CONDICIONES_EXTRA
    assert out["huella"] == E.huella(exp, 1e-3, 0, 1, 8, False, False, None)
    assert all(out["config"][k] == (list(v) if isinstance(v, tuple) else v) or out["config"][k] == v
               for k, v in D22[exp].items())
    assert ("sin_media_movil" in out) == (exp == "E11daSm")
    d = runs / E.nombre_corrida(exp, 1e-3, 0)
    guardado = torch.load(d / "cabeza.pt", weights_only=True)
    assert any(k.startswith("lora.") for k in guardado) == (exp == "E11daSl")
    modelo, _ = E.cargar(d)
    datos = E.nyuv2.cache("test")
    de_nuevo = E.evaluar(modelo, datos, np.arange(len(datos["rgb"])), ["completa", "sin"])
    assert de_nuevo["completa"] == out["resultados"]["completa"] and de_nuevo["sin"] == out["resultados"]["sin"]
    val = E.entrenar(exp, 1e-3, 0, validacion=True, epocas=1, pasos_max=2, guardar_cada=0)
    assert list(val["resultados"]) == ["completa"]


@pytest.mark.modelo
@pytest.mark.lenta
def test_los_brazos_ven_lo_mismo_que_e11das_salvo_la_escala(runs, monkeypatch):
    v = {e: _entradas(monkeypatch, e) for e in ("E11daS", "E11daSp", "E11daSv", "E11daSw", "E11daSl", "E11daSe")}
    for exp in ("E11daSp", "E11daSv", "E11daSw", "E11daSl"):
        for (c0, p0), (c1, p1) in zip(v["E11daS"], v[exp]):
            assert torch.equal(c0, c1) and torch.equal(p0, p1), exp
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(v["E11daS"], v["E11daSe"]))
    # el dropout de la profundidad sigue cayendo en las mismas muestras: su generador no depende de la escala
    sin = lambda t: (t == 0).flatten(1).all(1)                                                  # noqa: E731
    assert all(torch.equal(sin(a[1]), sin(b[1])) for a, b in zip(v["E11daS"], v["E11daSe"]))


@pytest.mark.modelo
@pytest.mark.lenta
def test_la_media_movil_no_cambia_el_entrenamiento_y_se_guarda_promediada(runs):
    base = E.entrenar("E11daS", 1e-3, 0, epocas=3, pasos_max=6, guardar_cada=0, nombre="base22")
    m = E.entrenar("E11daSm", 1e-3, 0, epocas=3, pasos_max=6, guardar_cada=0, nombre="media22")
    assert m["sin_media_movil"]["completa"]["miou"] == base["resultados"]["completa"]["miou"]   # la misma trayectoria
    assert m["perdida_final"] == base["perdida_final"]
    a, b = (torch.load(runs / n / "cabeza.pt", weights_only=True) for n in ("base22", "media22"))
    assert a.keys() == b.keys() and any(not torch.equal(a[k], b[k]) for k in a)                 # se guarda la media


@pytest.mark.modelo
@pytest.mark.lenta
@pytest.mark.parametrize("exp", ["E11daSm", "E11daSp", "E11daSe"])
def test_d22_reanudar_da_el_mismo_resultado(runs, exp):
    """La media móvil y el generador del drop path se guardan en estado.pt y se recuperan."""
    E.entrenar(exp, 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=0, nombre="seguida22")
    with pytest.raises(KeyboardInterrupt):
        E.entrenar(exp, 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, cortar_en=3, nombre="cortada22")
    estado = torch.load(runs / "cortada22" / "estado.pt", weights_only=False)
    assert ("ema" in estado) == (exp == "E11daSm") and ("gen_dp" in estado) == (exp == "E11daSp")
    E.entrenar(exp, 1e-3, 0, epocas=4, pasos_max=7, guardar_cada=1000, nombre="cortada22")
    a, b = (torch.load(runs / n / "cabeza.pt", weights_only=True) for n in ("seguida22", "cortada22"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------------------------------ el cribado
def test_la_regla_del_cribado():
    t = herramienta("cribado_d22")
    assert [t.veredicto(g, 0.7) for g in (0.9, 0.7, 0.69, 0.3, 0.29, -1.0)] == ["pasa", "pasa", "dudoso", "dudoso",
                                                                                "no pasa", "no pasa"]
    assert t.veredicto(0.9, 1.1) == "dudoso"

    def corrida(miou, clases=None, **extra):
        return {"resultados": {"completa": {"miou": miou, "iou_clase": clases or [miou] * 40}}, "perdida_final": 0.1,
                "minutos_entrenamiento": 20.0, "memoria_gpu_gb": 2.4, "config": {"que": "x"}, **extra}
    frec = np.r_[np.full(20, 0.001), np.full(20, 0.049)]
    base = {0: corrida(56.0), 1: corrida(56.4), 2: corrida(55.6)}                                # desviación 0.4
    brazos = {"E11daSl": {0: corrida(57.0)}, "E11daSv": {0: corrida(56.5), 1: corrida(57.4)},
              "E11daSw": {0: corrida(56.1, [58.0] * 20 + [54.2] * 20)},
              "E11daSm": {0: corrida(56.2, sin_media_movil={"completa": {"miou": 56.05}})}, "E11daSh": {}}
    L, res = t.tabla(base, brazos, frec)
    assert res["umbral"] == 0.7 and res["desviacion_base"] == pytest.approx(0.4)
    b = res["brazos"]
    assert (b["E11daSl"]["veredicto"], b["E11daSv"]["veredicto"], b["E11daSw"]["veredicto"]) == ("pasa", "dudoso",
                                                                                                 "no pasa")
    assert b["E11daSv"]["ganancia_s1"] == pytest.approx(1.0) and b["E11daSv"]["veredicto_dos_semillas"] == "pasa"
    assert b["E11daSw"]["raras"] == pytest.approx(2.0) and b["E11daSw"]["frecuentes"] == pytest.approx(-1.8)
    assert b["E11daSm"]["sin_media_movil"] == 56.05 and "E11daSh" not in b and any("falta" in x for x in L)
    base_ruidosa = {0: corrida(56.0), 1: corrida(57.5), 2: corrida(54.5)}                        # desviación 1.5
    assert t.tabla(base_ruidosa, brazos, frec)[1]["brazos"]["E11daSl"]["veredicto"] == "dudoso"
    json.dumps(res)
