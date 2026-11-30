# -*- coding: utf-8 -*-
"""D-24 (DECISIONES.md): costo de entrenar E11daB y E11daBer frente a E11daS, medido antes de lanzar, con pesos
aleatorios (RGBD_SIN_PESOS=1: no pasa ninguna imagen por el ViT-B con sus pesos). Usa la GPU unos minutos.

    python tools/cronometro_d24.py                 # 120 pasos por variante, en la validación por escenas
    python tools/cronometro_d24.py --pasos 40      # más corto

Para cada variante entrena `--pasos` pasos con los datos de NYUv2 y anota los segundos por paso (sin el arranque: se
descuentan los primeros `--descarte`) y el pico de memoria de la GPU. Las corridas van a una carpeta temporal y no
dejan nada en runs/rgbd; el resumen queda en runs/coste/cronometro_d24.json, con la estimación de la cola.

El costo al inferir (parámetros, GFLOPs, latencia, memoria) lo mide `src/coste.py`:
    RGBD_SIN_PESOS=1 python src/coste.py --exps E11daS E11daB --sufijo _d24_sin_pesos

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("RGBD_SIN_PESOS", "1")     # antes de importar el código del proyecto
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

EXPS = ("E11daS", "E11daB", "E11daBer")
PASOS = {"validacion": 4980, "test": 5940}       # pasos de una corrida (60 épocas, lote 8)
# minutos de evaluación por corrida del test con E11daS (13 condiciones) y su proporción de cómputo al inferir; la del
# ViT-B se escala con los GFLOPs medidos por `src/coste.py` si están, o con la estimación del diseño (2.7)
EVAL_TEST_E11DAS_MIN = 3.2


class Medidor:
    """Envuelve el paso de AdamW para anotar el instante de cada paso (sin cambiar lo que hace)."""

    def __init__(self):
        self.t = []

    def __call__(self, paso_original):
        def paso(*a, **k):
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.t.append(time.perf_counter())
            return paso_original(*a, **k)
        return paso


def medir(exp, pasos, descarte):
    """(segundos por paso, pico de memoria en GB) de `exp` con pesos aleatorios."""
    import torch
    import entrenar_rgbd as E
    if not E.procedencia.sin_pesos():
        raise SystemExit("cronometro_d24 mide con pesos aleatorios: RGBD_SIN_PESOS=1")
    medidor = Medidor()
    original, runs_antes = torch.optim.AdamW.step, E.RUNS
    torch.optim.AdamW.step = medidor(original)
    try:
        with tempfile.TemporaryDirectory(prefix="cronometro_d24_") as tmp:
            E.RUNS = Path(tmp)
            out = E.entrenar(exp, 1e-3, 0, validacion=True, pasos_max=pasos, guardar_cada=0,
                             nombre=f"cronometro_{exp}")
    finally:
        torch.optim.AdamW.step, E.RUNS = original, runs_antes
    t = medidor.t[descarte:]
    if len(t) < 2:
        raise SystemExit(f"{exp}: muy pocos pasos para medir ({len(medidor.t)})")
    return (t[-1] - t[0]) / (len(t) - 1), float(out["memoria_gpu_gb"] or 0.0)


def estimacion(sp_b, eval_test_b_min):
    """Minutos de la cola de D-24 con `sp_b` segundos por paso para el ViT-B (diseño: pasos 0 a 3, color, E11daBer)."""
    val = PASOS["validacion"] * sp_b / 60
    test = PASOS["test"] * sp_b / 60 + eval_test_b_min
    return {"corrida_validacion_min": val, "corrida_test_min": test, "pasos_0_a_3_min": 3 * val + 3 * test,
            "pasos_0_a_3_con_extremo_min": 4 * val + 3 * test, "e11daber_min": 3 * test}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=list(EXPS))
    ap.add_argument("--pasos", type=int, default=120)
    ap.add_argument("--descarte", type=int, default=20)
    a = ap.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("cronometro_d24 mide en la GPU")
    res = {}
    for exp in a.exps:
        sp, mem = medir(exp, a.pasos, a.descarte)
        res[exp] = {"segundos_por_paso": sp, "memoria_gb": mem, "pasos": a.pasos, "descartados": a.descarte}
        print(f"{exp:9s} {sp:.3f} s por paso · pico de memoria {mem:.2f} GB", flush=True)
        torch.cuda.empty_cache()
    out = {"experimentos": res, "gpu": torch.cuda.get_device_name(0), "sin_pesos": True}
    if "E11daB" in res:
        razon = 2.7
        coste = sorted((RAIZ / "runs" / "coste").glob("coste_*d24*.json"))
        if coste:
            c = json.loads(coste[-1].read_text(encoding="utf-8"))["experimentos"]
            if "E11daS" in c and "E11daB" in c:
                razon = c["E11daB"]["flops"] / c["E11daS"]["flops"]
        est = estimacion(res["E11daB"]["segundos_por_paso"], EVAL_TEST_E11DAS_MIN * razon)
        out["estimacion_cola"] = {**est, "razon_gflops_inferir": razon}
        print(f"Cola estimada: corrida de validación {est['corrida_validacion_min']:.0f} min, del test "
              f"{est['corrida_test_min']:.0f} min; pasos 0 a 3 {est['pasos_0_a_3_min'] / 60:.1f} h "
              f"({est['pasos_0_a_3_con_extremo_min'] / 60:.1f} h con el extremo); E11daBer "
              f"{est['e11daber_min'] / 60:.1f} h, sin contar el color", flush=True)
    ruta = RAIZ / "runs" / "coste" / "cronometro_d24.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"→ {ruta}")


if __name__ == "__main__":
    main()
