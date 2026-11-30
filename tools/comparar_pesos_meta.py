# -*- coding: utf-8 -*-
"""Verificación de procedencia (paquete de auditoría v6): los pesos de DINOv3 que usamos, los de timm convertidos con
`dinov3_timm.convertir`, frente a los oficiales de Meta (huggingface.co/facebook; de acceso controlado: cada persona
pide el acceso con su cuenta). Sin GPU; tarda segundos.

    python tools/comparar_pesos_meta.py --variante dinov3_vits16 --meta <carpeta>         # ViT-S/16 (E11daS, E1aS)
    python tools/comparar_pesos_meta.py --variante dinov3_vitb16_timm --meta <carpeta>    # ViT-B/16 (E11daB, E1aB)

<carpeta> es la descarga de `facebook/dinov3-vits16-pretrain-lvd1689m` (o de `facebook/dinov3-vitb16-pretrain-lvd1689m`),
con config.json y model.safetensors; por ejemplo:

    huggingface-cli download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir pesos_meta/vits16

Los de timm se leen como al entrenar (`procedencia.ruta_dinov3_timm`). Comprueba:

1. que la arquitectura del oficial sea la de nuestra red (ancho, capas, cabezas, registros y parche);
2. tensor por tensor, que los comunes sean iguales (diferencia máxima absoluta);
3. que los que solo tiene el oficial (los sesgos de q y v) valgan cero: nuestra red se arma sin ellos porque «en los
   pesos originales valen cero» (`dinov3_timm.py`), y aquí se verifica;
4. que coincidan las salidas de las tres capas que lee la cabeza, con la entrada sintética de la compuerta.

El `mask_token` solo se usa al preentrenar (el nuestro vale cero): se informa sin exigir nada. También se informa el
SHA-256 del archivo oficial y, con el ViT-B, si es el fijado para D-13 en `procedencia.py` (D-13 no cambia).
Código de salida 0 si 1 a 4 se cumplen, 1 si no. El informe queda en runs/verificacion_meta_<variante>.json.
Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver DECISIONES.md.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import dinov3_timm as D  # noqa: E402

CAMPOS = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_register_tokens",
          "patch_size")
SOLO_PREENTRENAMIENTO = ("embeddings.mask_token",)
TOL_SALIDAS = 1e-5            # error relativo de las salidas (sumar un sesgo nulo puede cambiar el núcleo de cálculo)
OFICIAL_D13 = {"dinov3_vitb16_timm": "dinov3_vitb16.safetensors"}       # el ViT-B oficial es el de D-13


def _dif(a, b):
    return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0


def comparar(oficial, nuestro, tolerancia=0.0):
    """Compara dos `DINOv3ViTModel` (el oficial puede tener tensores de más: los sesgos de q y v). Devuelve un dict
    con "ok" y el detalle de cada comprobación."""
    res = {"arquitectura": {c: [getattr(oficial.config, c), getattr(nuestro.config, c)] for c in CAMPOS}}
    ok = all(a == b for a, b in res["arquitectura"].values())
    so, sn = oficial.state_dict(), nuestro.state_dict()
    res["solo_en_el_nuestro"] = sorted(set(sn) - set(so))
    ok &= not res["solo_en_el_nuestro"]
    res["tensores"], res["formas_distintas"], res["solo_preentrenamiento"] = {}, {}, {}
    for k in sorted(set(sn) & set(so)):
        if tuple(so[k].shape) != tuple(sn[k].shape):
            res["formas_distintas"][k] = [list(so[k].shape), list(sn[k].shape)]
        elif k in SOLO_PREENTRENAMIENTO:
            res["solo_preentrenamiento"][k] = _dif(so[k], sn[k])
        else:
            res["tensores"][k] = _dif(so[k], sn[k])
    ok &= not res["formas_distintas"]
    res["diferencia_max"] = max(res["tensores"].values(), default=0.0)
    ok &= res["diferencia_max"] <= tolerancia
    res["solo_en_el_oficial"] = {k: _dif(so[k], torch.zeros_like(so[k])) for k in sorted(set(so) - set(sn))}
    ok &= all(v <= tolerancia for v in res["solo_en_el_oficial"].values())
    if ok:                                         # las salidas solo se comparan si la arquitectura es la misma
        x = D.entrada_referencia(*D.TAM_REFERENCIA)
        capas = D.capas_de_la_cabeza(len(nuestro.layer))
        res["salidas_error_relativo"] = {f"capa_{c + 1}": D.error_relativo(a, b) for c, a, b in
                                         zip(capas, D.salidas(oficial.eval(), x, capas), D.salidas(nuestro.eval(), x, capas))}
        ok &= max(res["salidas_error_relativo"].values()) <= TOL_SALIDAS
    res["ok"] = bool(ok)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", required=True, choices=sorted(D.ARQ))
    ap.add_argument("--meta", required=True, help="carpeta con config.json y model.safetensors oficiales")
    ap.add_argument("--tolerancia", type=float, default=0.0, help="diferencia absoluta admitida (por omisión, 0)")
    a = ap.parse_args(argv)
    import procedencia as P
    from safetensors.torch import load_file
    from transformers import DINOv3ViTModel

    carpeta = Path(a.meta)
    oficial = DINOv3ViTModel.from_pretrained(carpeta, dtype=torch.float32)          # transformers 4.57.6
    cfg = D.configuracion(a.variante)
    ruta = P.ruta_dinov3_timm(a.variante)
    nuestro = DINOv3ViTModel(cfg)
    nuestro.load_state_dict(D.convertir(load_file(ruta), cfg), strict=True)
    res = comparar(oficial, nuestro, a.tolerancia)
    res.update({"variante": a.variante, "oficial_sha256": P.sha256(carpeta / "model.safetensors"),
                "timm": str(ruta), "timm_sha256": P.sha256(ruta)})
    if a.variante in OFICIAL_D13:
        res["oficial_es_el_fijado_para_d13"] = res["oficial_sha256"] == P.SHA256_ESPERADO[OFICIAL_D13[a.variante]]
    salida = RAIZ / "runs" / f"verificacion_meta_{a.variante}.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{a.variante}: arquitectura " + ("igual" if all(x == y for x, y in res["arquitectura"].values())
                                            else f"DISTINTA {res['arquitectura']}"))
    print(f"  {len(res['tensores'])} tensores comunes; diferencia máxima {res['diferencia_max']:.3g}"
          + (f"; formas distintas: {sorted(res['formas_distintas'])}" if res["formas_distintas"] else ""))
    if res["solo_en_el_oficial"]:
        print(f"  {len(res['solo_en_el_oficial'])} tensores solo en el oficial (sesgos de q y v); mayor valor absoluto "
              f"{max(res['solo_en_el_oficial'].values()):.3g}")
    if res["solo_en_el_nuestro"]:
        print(f"  solo en el nuestro: {res['solo_en_el_nuestro']}")
    for k, v in res["solo_preentrenamiento"].items():
        print(f"  {k} (solo se usa al preentrenar; no se exige): diferencia {v:.3g}")
    if "salidas_error_relativo" in res:
        print("  salidas (error relativo): " + ", ".join(f"{k} {v:.2g}" for k, v in res["salidas_error_relativo"].items()))
    print(f"  SHA-256 oficial {res['oficial_sha256']}" + (
        "" if "oficial_es_el_fijado_para_d13" not in res else
        f" ({'el mismo' if res['oficial_es_el_fijado_para_d13'] else 'DISTINTO del'} fijado para D-13)"))
    print("RESULTADO: " + ("idénticos" if res["ok"] else "NO coinciden; ver " + salida.name))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
