# -*- coding: utf-8 -*-
"""Carga de EfficientViT-Seg con sus pesos oficiales y constantes comunes.

EfficientViT se clona en `third_party/efficientvit` (commit de7d773; ver README). Uso de IA: escrito con
asistencia de IA (Claude, Anthropic).
"""
import sys
import types
from pathlib import Path

import torch

import procedencia as P

RAIZ = Path(__file__).resolve().parents[1]
EV_DIR = RAIZ / "third_party" / "efficientvit"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------------------------- modelos
def cargar_efficientvit(variante="b1", dataset="ade20k", pesos=None):
    """EfficientViT-Seg con sus pesos oficiales, sin instalar las dependencias del repositorio.

    `pesos=False` (o RGBD_SIN_PESOS=1) deja la red con su inicialización aleatoria: solo para pruebas y medidas de
    coste. El checkpoint usado y su SHA-256 quedan en `procedencia` (D-06).

    Dos sustituciones en memoria: un Triton vacío mientras se importa, y el paquete
    `efficientvit.models.efficientvit` registrado sin ejecutar su __init__ (que importa SAM y DC-AE).
    """
    class _Comodin(types.ModuleType):
        def __getattr__(s, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return _Comodin(k)

        def __call__(s, *a, **kw):
            return a[0] if (len(a) == 1 and callable(a[0]) and not kw) else _Comodin("llamada")

    rc = types.ModuleType("efficientvit.apps.trainer.run_config")

    class Scheduler:
        PROGRESS = 0  # solo lo usa DropPath, que estos modelos no activan

    rc.Scheduler = Scheduler
    pkg = types.ModuleType("efficientvit.models.efficientvit")
    pkg.__path__ = [str(EV_DIR / "efficientvit" / "models" / "efficientvit")]
    for k, v in {"triton": _Comodin("triton"), "triton.language": _Comodin("triton.language"),
                 "efficientvit.apps.trainer.run_config": rc, "efficientvit.models.efficientvit": pkg}.items():
        sys.modules.setdefault(k, v)
    if str(EV_DIR) not in sys.path:
        sys.path.insert(0, str(EV_DIR))
    try:
        from efficientvit.models.efficientvit import seg as evseg
        from efficientvit.models.nn.norm import set_norm_eps
        from efficientvit.models.utils import load_state_dict_from_file
    finally:
        for k in ("triton", "triton.language"):
            if isinstance(sys.modules.get(k), _Comodin):
                sys.modules.pop(k)
    m = getattr(evseg, f"efficientvit_seg_{variante}")(dataset=dataset)
    set_norm_eps(m, 1e-5)
    if pesos is None:
        pesos = not P.sin_pesos()
    if not pesos:
        return P.pesos_aleatorios_fijos(m, lambda: getattr(evseg, f"efficientvit_seg_{variante}")(dataset=dataset),
                                        semilla=1)
    nombre = f"efficientvit_seg_{variante}_{dataset}.pt"
    # D-19: RGBD_EVIT_PESOS es el archivo del B1; las demás variantes tienen su variable (RGBD_EVIT_B2_PESOS)
    variable = "RGBD_EVIT_PESOS" if variante == "b1" else f"RGBD_EVIT_{variante.upper()}_PESOS"
    ruta = P.ruta_pesos(nombre, variable, P.EVIT_HF_REPO, P.EVIT_HF_REVISION)
    P.registrar(nombre, ruta)
    m.load_state_dict(load_state_dict_from_file(ruta))
    return m
