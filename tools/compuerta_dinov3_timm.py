# -*- coding: utf-8 -*-
"""D-19 (DECISIONES.md): compuerta de la conversión de los pesos de DINOv3 ViT-S/16 de timm al `DINOv3ViTModel` de
`transformers` (`src/dinov3_timm.py`). Sin GPU; unos segundos.

    python tools/compuerta_dinov3_timm.py              # la compuerta: código 0 si pasa, 1 si no
    python tools/compuerta_dinov3_timm.py --escribir   # una vez: calcula con timm la referencia y la guarda

Qué hace:
- carga los pesos (comprueba su SHA-256), los convierte y arma el modelo de `transformers`;
- si timm está instalado, arma también el modelo de timm con el mismo archivo y compara los dos en vivo, a 96×128 y
  a 480×640, en las tres salidas que lee la cabeza (capas 6, 9 y 12 con la LayerNorm final, todos los tokens);
- compara el modelo convertido con la referencia guardada (`src/referencias/`, 96×128), que es lo que se comprueba
  en cada carga con pesos reales.

La tolerancia (error relativo ≤ 1e-3 en cada salida) se fijó en DECISIONES.md antes de comparar. Si algo no coincide,
no se entrena: la cola de D-19 se detiene aquí.

Con `--escribir` necesita timm y no pisa una referencia que ya exista: su SHA-256 está fijado en `procedencia.py`.

D-24: lo mismo para el ViT-B/16 de timm, con `--variante dinov3_vitb16_timm` (la cola de D-24 se detiene ahí si no
pasa). Sin `--variante`, el ViT-S, como en D-19.
Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")     # en CPU: no toca la GPU

import numpy as np  # noqa: E402
import torch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import dinov3_timm as D  # noqa: E402
import procedencia as P  # noqa: E402

TAMANOS = (D.TAM_REFERENCIA, (480, 640))


def modelos(variante):
    """(modelo convertido, modelo de timm o None, información de los pesos)."""
    from safetensors.torch import load_file
    from transformers import DINOv3ViTModel
    ruta = P.ruta_dinov3_timm(variante)
    info = P.registrar(f"{D.raiz(variante)}.safetensors", ruta)
    estado = load_file(ruta)
    cfg = D.configuracion(variante)
    convertido = DINOv3ViTModel(cfg)
    convertido.load_state_dict(D.convertir(estado, cfg), strict=True)
    try:
        import timm
    except ImportError:
        return convertido.eval(), None, info
    de_timm = timm.create_model(D.TIMM[variante], pretrained=False, num_classes=0)
    de_timm.load_state_dict(estado, strict=True)
    return convertido.eval(), de_timm.eval(), info


def en_vivo(convertido, de_timm, capas):
    """Errores relativos del convertido frente a timm, por tamaño de entrada y salida; y las salidas de timm."""
    errores, ref = {}, {}
    for alto, ancho in TAMANOS:
        x = D.entrada_referencia(alto, ancho)
        a, b = D.salidas(convertido, x, capas), D.salidas_timm(de_timm, x, capas)
        clave = f"{alto}x{ancho}"
        errores[clave] = {f"capa_{c + 1}": D.error_relativo(u, v) for c, u, v in zip(capas, a, b)}
        errores[clave]["salida_final"] = D.error_relativo(convertido(pixel_values=x).last_hidden_state,
                                                          de_timm.forward_features(x))
        ref[clave] = b
    return errores, ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", default="dinov3_vits16", choices=list(D.ARQ))
    ap.add_argument("--escribir", action="store_true", help="guarda la referencia de timm (no pisa una que exista)")
    a = ap.parse_args(argv)
    convertido, de_timm, info = modelos(a.variante)
    capas = D.capas_de_la_cabeza(len(convertido.layer))
    print(f"pesos: {info['ruta']}\n  SHA-256 {info['sha256']} ({info['bytes']} bytes)")
    bien = True
    errores = None
    if de_timm is None:
        print("timm no está instalado: solo se compara con la referencia guardada")
    else:
        import timm
        errores, ref = en_vivo(convertido, de_timm, capas)
        print(f"en vivo contra timm {timm.__version__} (tolerancia {D.TOLERANCIA:g}):")
        for clave, e in errores.items():
            peor = max(e.values())
            bien &= bool(np.isfinite(peor) and peor <= D.TOLERANCIA)
            print(f"  {clave:8s} " + "  ".join(f"{k} {v:.2e}" for k, v in e.items())
                  + ("" if peor <= D.TOLERANCIA else "   ← NO COINCIDE"))
    ruta_ref = D.ruta_referencia(a.variante)
    if a.escribir:
        if de_timm is None:
            raise SystemExit("--escribir necesita timm")
        if ruta_ref.exists():
            raise SystemExit(f"{ruta_ref} ya existe y su SHA-256 está fijado en procedencia.py: no se pisa")
        if not bien:
            raise SystemExit("el modelo convertido no coincide con timm: no se guarda ninguna referencia")
        alto, ancho = D.TAM_REFERENCIA
        ruta_ref.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ruta_ref, tam=np.array([alto, ancho]), capas=np.array(capas),
                            pesos_sha256=np.array(info["sha256"]), timm=np.array(timm.__version__),
                            **{f"capa_{c + 1}": t.numpy().astype(np.float32)
                               for c, t in zip(capas, ref[f"{alto}x{ancho}"])})
        meta = {"variante": a.variante, "modelo_timm": D.TIMM[a.variante], "fecha": datetime.date.today().isoformat(),
                "timm": timm.__version__, "torch": torch.__version__,
                "transformers": __import__("transformers").__version__, "pesos_sha256": info["sha256"],
                "referencia": ruta_ref.name, "referencia_sha256": P.sha256(ruta_ref), "tolerancia": D.TOLERANCIA,
                "capas_desde_1": [c + 1 for c in capas],
                "nota": "Salidas de timm (capas con la LayerNorm final, todos los tokens) sobre la entrada sintética "
                        "de dinov3_timm.entrada_referencia, en CPU y float32. Los errores son los del modelo "
                        "convertido frente a timm en vivo, al generar la referencia.",
                "error_relativo_en_vivo": errores}
        ruta_ref.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8", newline="\n")
        print(f"referencia guardada: {ruta_ref}\n  SHA-256 {meta['referencia_sha256']}  (fijarlo en procedencia.py)")
        return 0
    try:
        res = D.compuerta(convertido, a.variante)
        print(f"referencia guardada ({ruta_ref.name}, timm {res['timm']}): "
              + "  ".join(f"{k} {v:.2e}" for k, v in res["error_relativo"].items()))
        if res["pesos_sha256"] != info["sha256"]:
            bien = False
            print("  la referencia se calculó con otros pesos   ← NO COINCIDE")
    except RuntimeError as e:
        bien = False
        print(e)
    print("compuerta: PASA" if bien else "compuerta: NO PASA; no se entrena")
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
