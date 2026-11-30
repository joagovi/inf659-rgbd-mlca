# -*- coding: utf-8 -*-
"""DINOv3 ViT-S/16 con los pesos convertidos por timm, en el `DINOv3ViTModel` de `transformers` (D-19).

D-13 arma DINOv3 con `transformers` y espera los pesos de `facebook/…`, de acceso controlado. Los de
`timm/vit_small_patch16_dinov3.lvd1689m` se bajan sin cuenta, pero traen los nombres de timm (su clase `Eva`). Aquí:

- `convertir`: de los nombres de timm a los de `transformers`, en memoria. `qkv` se parte en q, k y v. No se inventa
  ningún peso: cada tensor de timm va a un único destino y todos los de la red quedan cubiertos, salvo `mask_token`,
  que solo se usa al preentrenar y queda en cero. La red se arma sin sesgos en q y v: la conversión de timm no los
  trae, porque en los pesos originales valen cero (su tarjeta).
- `compuerta`: la salida del modelo convertido tiene que coincidir con la de timm con los mismos pesos; si no, la
  carga falla y no se entrena. Se comparan las tres salidas que lee la cabeza (las capas n/2, 3n/4 y n, con la
  LayerNorm final, todos los tokens) con una referencia calculada con timm y guardada en `src/referencias/`
  (`tools/compuerta_dinov3_timm.py`), sobre una entrada sintética fija. El entrenamiento no importa timm.
- `cargar`: lo que usa `rgbd.cargar_dinov3` para las variantes de aquí. Sin pesos (pruebas, medidas de costo), la misma
  arquitectura con una inicialización aleatoria fija, como en D-13.

La procedencia de los pesos (repositorio, revisión y SHA-256) está en `procedencia.py`; la de D-13 no cambia.

D-24 (después del cierre): también DINOv3 ViT-B/16, de `timm/vit_base_patch16_dinov3.lvd1689m`, con la misma conversión y
la misma compuerta (su archivo tiene los mismos 162 tensores, con los mismos nombres). Se llama «dinov3_vitb16_timm»,
porque «dinov3_vitb16» es el ViT-B de D-13, con los pesos de Meta, y ese camino no cambia. Los nombres de sus archivos y
registros salen de `raiz`; los del ViT-S son los de D-19.
Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import os
from pathlib import Path

import numpy as np
import torch

# Arquitectura de cada variante (la del modelo de timm) y su nombre en timm; con RGBD_DINOV3_PEQUENO, una diminuta de
# la misma estructura para las pruebas en CPU (la de D-13, sin sesgos en q y v).
ARQ = {"dinov3_vits16": dict(hidden_size=384, intermediate_size=1536, num_hidden_layers=12, num_attention_heads=6),
       "dinov3_vitb16_timm": dict(hidden_size=768, intermediate_size=3072, num_hidden_layers=12,      # D-24
                                  num_attention_heads=12)}
TIMM = {"dinov3_vits16": "vit_small_patch16_dinov3", "dinov3_vitb16_timm": "vit_base_patch16_dinov3"}
PEQUENO = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2)
TOLERANCIA = 1e-3               # error relativo máximo de la compuerta; fijado en DECISIONES.md antes de comparar
TAM_REFERENCIA = (96, 128)      # entrada de la referencia guardada: rejilla no cuadrada de 6×8 parches
REFERENCIAS = Path(__file__).resolve().parent / "referencias"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)        # la normalización del color de siempre
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def raiz(variante):
    """Raíz de los nombres de los archivos y registros de una variante (pesos, referencia, compuerta):
    «dinov3_vits16_timm» (D-19, como hasta ahora) y «dinov3_vitb16_timm» (D-24), sin repetir «_timm»."""
    return variante if variante.endswith("_timm") else f"{variante}_timm"


def configuracion(variante, pequeno=False):
    from transformers import DINOv3ViTConfig
    cfg = DINOv3ViTConfig(**(PEQUENO if pequeno else ARQ[variante]), patch_size=16, num_register_tokens=4,
                          query_bias=False, key_bias=False, value_bias=False, layerscale_value=1e-5)
    cfg._attn_implementation = "sdpa"
    return cfg


def capas_de_la_cabeza(n):
    """Índices (desde 0) de las capas cuya salida lee la cabeza: n/2, 3n/4 y n (D-13). Con 12 capas: 6, 9 y 12."""
    return (n // 2 - 1, 3 * n // 4 - 1, n - 1)


def convertir(estado_timm, cfg):
    """state_dict de un ViT de DINOv3 de timm (sin sesgos en qkv) -> state_dict de `DINOv3ViTModel`."""
    d, resto, out = cfg.hidden_size, dict(estado_timm), {}

    def toma(k):
        if k not in resto:
            raise KeyError(f"falta «{k}» en los pesos de timm")
        return resto.pop(k)

    out["embeddings.cls_token"] = toma("cls_token")
    out["embeddings.register_tokens"] = toma("reg_token")
    out["embeddings.mask_token"] = torch.zeros(1, 1, d)             # solo se usa al preentrenar; timm no lo guarda
    out["embeddings.patch_embeddings.weight"] = toma("patch_embed.proj.weight")
    out["embeddings.patch_embeddings.bias"] = toma("patch_embed.proj.bias")
    for i in range(cfg.num_hidden_layers):
        a, b = f"blocks.{i}.", f"layer.{i}."
        qkv = toma(a + "attn.qkv.weight")
        if tuple(qkv.shape) != (3 * d, d):
            raise ValueError(f"{a}attn.qkv.weight: forma {tuple(qkv.shape)}, se esperaba {(3 * d, d)}")
        # en timm, la salida de qkv se reparte en (3, cabezas, d/cabezas): las primeras d filas son q; luego k y v
        for nombre, w in zip(("q_proj", "k_proj", "v_proj"), qkv.chunk(3, dim=0)):
            out[f"{b}attention.{nombre}.weight"] = w.clone()
        for destino, origen in (("attention.o_proj", "attn.proj"), ("mlp.up_proj", "mlp.fc1"),
                                ("mlp.down_proj", "mlp.fc2"), ("norm1", "norm1"), ("norm2", "norm2")):
            for s in ("weight", "bias"):
                out[f"{b}{destino}.{s}"] = toma(f"{a}{origen}.{s}")
        out[b + "layer_scale1.lambda1"] = toma(a + "gamma_1")
        out[b + "layer_scale2.lambda1"] = toma(a + "gamma_2")
    out["norm.weight"], out["norm.bias"] = toma("norm.weight"), toma("norm.bias")
    if resto:
        raise KeyError(f"tensores de timm sin destino: {sorted(resto)[:6]}")
    return out


def entrada_referencia(alto, ancho):
    """Entrada sintética y fija (1,3,alto,ancho), ya normalizada como el color: un patrón de enteros 0-255 que no
    depende de ningún generador ni de la versión de numpy o de torch. No es una imagen de NYUv2."""
    i = torch.arange(alto).view(1, -1, 1)
    j = torch.arange(ancho).view(1, 1, -1)
    c = torch.arange(3).view(-1, 1, 1)
    u8 = (i * 131 + j * 71 + c * 29 + ((i * j) % 17) * 13 + ((i // 7 + j // 5 + c) % 3) * 40) % 256
    return ((u8.float() / 255 - MEAN) / STD)[None]


@torch.no_grad()
def salidas(modelo, x, capas):
    """Tokens (B, 1 + registros + parches, d) a la salida de cada capa de `capas`, con la LayerNorm final: lo que lee
    la cabeza. Recorre las capas como `rgbd.RGBD.color_dino`."""
    t, rope, out = modelo.embeddings(x), modelo.rope_embeddings(x), []
    for i, capa in enumerate(modelo.layer):
        t = capa(t, position_embeddings=rope)
        if i in capas:
            out.append(modelo.norm(t))
    return out


@torch.no_grad()
def salidas_timm(modelo_timm, x, capas):
    """Lo mismo con el modelo de timm (`Eva.forward_intermediates`): token de clase y registros primero, luego los
    parches, que es también el orden de `transformers`."""
    inter = modelo_timm.forward_intermediates(x, indices=list(capas), return_prefix_tokens=True, norm=True,
                                              output_fmt="NLC", intermediates_only=True)
    return [torch.cat([prefijo, parches], 1) for parches, prefijo in inter]


def error_relativo(a, b):
    """‖a − b‖ / ‖b‖, en float64."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def ruta_referencia(variante):
    return REFERENCIAS / f"{raiz(variante)}.npz"


def compuerta(modelo, variante, referencia=None, registrar=True):
    """Compara el modelo convertido con la referencia de timm. Devuelve los errores; RuntimeError si alguno supera
    `TOLERANCIA`, si no es finito o si falta la referencia (sin compuerta no se entrena). Con `registrar`, comprueba
    el SHA-256 de la referencia y deja el resultado en el registro de `procedencia` (va a cada resultado.json)."""
    import procedencia as P
    ruta = Path(referencia) if referencia else ruta_referencia(variante)
    if not ruta.exists():
        raise RuntimeError(f"compuerta de la conversión: falta la referencia de timm ({ruta}); no se entrena. Se "
                           f"genera con `python tools/compuerta_dinov3_timm.py --variante {variante} --escribir`")
    info = P.registrar(f"referencia_{raiz(variante)}.npz", ruta) if registrar else {"sha256": P.sha256(ruta)}
    z = np.load(ruta)
    capas = tuple(int(c) for c in z["capas"])
    if capas != capas_de_la_cabeza(len(modelo.layer)):
        raise RuntimeError(f"compuerta de la conversión: la referencia es de las capas {capas} y la red tiene "
                           f"{len(modelo.layer)} capas")
    era_entrenamiento = modelo.training
    modelo.eval()
    x = entrada_referencia(*(int(v) for v in z["tam"])).to(next(modelo.parameters()))
    errores = {f"capa_{c + 1}": error_relativo(s.cpu(), torch.from_numpy(z[f"capa_{c + 1}"]))
               for c, s in zip(capas, salidas(modelo, x, capas))}
    modelo.train(era_entrenamiento)
    peor = max(errores.values())
    res = {"tolerancia": TOLERANCIA, "error_relativo": errores, "error_relativo_max": peor,
           "entrada": [int(v) for v in z["tam"]], "referencia_sha256": info["sha256"], "timm": str(z["timm"]),
           "pesos_sha256": str(z["pesos_sha256"])}
    if not np.isfinite(peor) or peor > TOLERANCIA:
        raise RuntimeError(f"compuerta de la conversión: la salida del modelo convertido no coincide con la de timm "
                           f"(error relativo {peor:.3g} > {TOLERANCIA:g}; {errores}); no se entrena")
    if registrar:
        P.anotar(f"compuerta_{raiz(variante)}", res)
    return res


def cargar(variante, pesos=None):
    """`DINOv3ViTModel` con los pesos de timm convertidos y la compuerta pasada (sin congelar: lo hace quien llama).
    Sin pesos, la misma arquitectura con una inicialización aleatoria fija. En los dos casos la construcción consume
    igual el generador global."""
    import procedencia as P
    from transformers import DINOv3ViTModel
    if pesos is None:
        pesos = not P.sin_pesos()
    if not pesos:
        cfg = configuracion(variante, pequeno=os.environ.get("RGBD_DINOV3_PEQUENO", "") not in ("", "0"))
        return P.pesos_aleatorios_fijos(DINOv3ViTModel(cfg), lambda: DINOv3ViTModel(cfg), semilla=3)
    from safetensors.torch import load_file
    cfg = configuracion(variante)
    ruta = P.ruta_dinov3_timm(variante)
    info = P.registrar(f"{raiz(variante)}.safetensors", ruta)
    m = DINOv3ViTModel(cfg)
    m.load_state_dict(convertir(load_file(ruta), cfg), strict=True)
    res = compuerta(m.eval(), variante)
    if res["pesos_sha256"] != info["sha256"]:
        raise RuntimeError(f"compuerta de la conversión: la referencia se calculó con otros pesos "
                           f"({res['pesos_sha256'][:12]}… y no {info['sha256'][:12]}…); no se entrena")
    return m
