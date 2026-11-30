# -*- coding: utf-8 -*-
"""Procedencia de los pesos preentrenados y del entorno (D-06).

Fija de dónde salen los dos extractores congelados y deja constancia de qué se usó en cada corrida:

- DeFM: el código se carga de `leggedrobotics/defm` en un commit fijo (`DEFM_COMMIT`), no de `main`. Desde el
  22/10/2026 (`b5538c8`) `main` lee la configuración de la arquitectura de Hugging Face al cargar los pesos; con
  `pretrained_path` se usa la configuración empaquetada en el commit. El código de `defm/models/` no cambia
  entre `63ec5e1` (27/04/2026) y `4849a36` (26/10/2026), así que cualquier commit de ese tramo construye la
  misma red que usaron las corridas de la v3.
- Los checkpoints (`defm_resnet18.pth`, `efficientvit_seg_b1_ade20k.pt`) se descargan una vez de Hugging Face
  (revisión opcionalmente fijada) o se leen de una ruta local, y se registra su SHA-256. Si `SHA256_ESPERADO`
  tiene un valor, la carga falla cuando el archivo no coincide.

Variables de entorno (todas opcionales):

    RGBD_DEFM_REPO     carpeta con un clon local de leggedrobotics/defm (en lugar de torch.hub desde GitHub)
    RGBD_DEFM_PESOS    ruta local de defm_resnet18.pth
    RGBD_EVIT_PESOS    ruta local de efficientvit_seg_b1_ade20k.pt
    RGBD_DINOV3_PESOS  carpeta local con config.json y model.safetensors de DINOv3 (D-13)
    RGBD_DINOV3_TIMM_PESOS  ruta local del model.safetensors de DINOv3 ViT-S/16 convertido por timm (D-19); por
                       omisión, third_party/dinov3_timm_pesos/<modelo de timm>/model.safetensors
    RGBD_DINOV3_VITB_TIMM_PESOS  lo mismo para el ViT-B/16 de timm (D-24); la del ViT-S no se le aplica
    RGBD_EVIT_B2_PESOS ruta local de efficientvit_seg_b2_ade20k.pt (D-19)
    RGBD_SIN_PESOS=1   construye las dos redes con pesos aleatorios: solo para pruebas y medidas de coste
                       (las corridas guardan `sin_pesos: true` y `tablas.py` no las mezcla con las reales)

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

DEFM_COMMIT = "4849a368d669ae5d34bcd612fa3620f0e8a7ab83"      # leggedrobotics/defm, 2026-10-26
# Revisiones de Hugging Face y SHA-256 de los checkpoints que usaron todas las corridas de la v3 a D-08 (los mismos
# en cada resultado.json; fijados el 2026-11-02). Con None se baja la revisión que haya y no se comprueba nada.
DEFM_HF_REPO, DEFM_HF_REVISION = "leggedrobotics/defm", "b6c9eb68ac833ccd93bf2571279235cb9b065251"
EVIT_COMMIT = "de7d773"                                         # third_party/efficientvit (README)
EVIT_HF_REPO, EVIT_HF_REVISION = "han-cai/efficientvit-seg", "cf3ccaf9cbaf670a2cb283612773546824ca0aa1"
SHA256_ESPERADO = {"defm_resnet18.pth": "781d61dda55a789f445f23445cf7cba5d83693e3cc002281245240c523b56a44",
                   "efficientvit_seg_b1_ade20k.pt": "59cca6a7ff4d1a6494b7f12072c6a68fee40ef401e971f26af01a2e0f3c8f5e7"}
# D-13: DINOv3 (Siméoni et al., 2025; licencia propia, la «DINOv3 License»: acceso con aprobación de Meta, sin
# cláusula no comercial, con restricciones de uso y obligación de declararlo). Revisión de Hugging Face y SHA-256 de
# model.safetensors tomados de los metadatos del repositorio el 2026-11-05, antes de descargar nada.
DINOV3_HF = {"dinov3_vitl16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
             "dinov3_vitb16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "5931719e67bbdb9737e363e781fb0c67687896bc")}
SHA256_ESPERADO.update({
    "dinov3_vitl16.safetensors": "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
    "dinov3_vitb16.safetensors": "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b"})

# D-19: DINOv3 ViT-S/16 en la conversión de timm (sin acceso controlado; la misma «DINOv3 License») y EfficientViT-B2
# de ADE20K (el control; Apache-2.0, del mismo repositorio y la misma revisión que el B1). Lo de D-13 no cambia.
# - timm: revisión de Hugging Face y SHA-256 de model.safetensors publicados por el repositorio (leídos el 2026-11-11);
#   el SHA-256 coincide con el del archivo bajado el 2026-11-10 (third_party/dinov3_timm_pesos/PROCEDENCIA.txt).
# - B2: SHA-256 tomado de los metadatos del repositorio el 2026-11-11, antes de descargar el archivo.
# - referencia: salidas de timm con esos pesos para la compuerta de la conversión (`dinov3_timm.compuerta`).
DINOV3_TIMM = {"dinov3_vits16": ("timm/vit_small_patch16_dinov3.lvd1689m", "3bf4720a82ec2066db88137180ff1f83a675cef0")}
SHA256_ESPERADO.update({
    "dinov3_vits16_timm.safetensors": "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040",
    "efficientvit_seg_b2_ade20k.pt": "fabfa7163e35d14888690969cd852069f399137be39697bfe5165f03ea76b510",
    # src/referencias/dinov3_vits16_timm.npz, generada el 2026-11-13 con timm 1.0.30 (tools/compuerta_dinov3_timm.py)
    "referencia_dinov3_vits16_timm.npz": "5d1751fbca90d664dcaae6cfec20a09fc38267d9be5b42280c1e271bd0981704"})

# D-24: DINOv3 ViT-B/16 en la conversión de timm, con el nombre «dinov3_vitb16_timm» («dinov3_vitb16» es el de D-13,
# con los pesos de Meta, que no cambia). Revisión de Hugging Face y SHA-256 de model.safetensors publicados por el
# repositorio (leídos el 2026-11-20); el SHA-256 coincide con el del archivo bajado el 2026-11-10
# (third_party/dinov3_timm_pesos/PROCEDENCIA.txt). Lo de D-13 y D-19 no cambia.
DINOV3_TIMM["dinov3_vitb16_timm"] = ("timm/vit_base_patch16_dinov3.lvd1689m", "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da")
SHA256_ESPERADO["dinov3_vitb16_timm.safetensors"] = "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"
# src/referencias/dinov3_vitb16_timm.npz, generada el 2026-11-20 con timm 1.0.30, después del registro de D-24
# (tools/compuerta_dinov3_timm.py --variante dinov3_vitb16_timm --escribir)
SHA256_ESPERADO["referencia_dinov3_vitb16_timm.npz"] = "96f2bac7c3d7da3fecf19e5d9fab3bdf49fd7ef2cbaca07fea645a7427707f11"
# D-26: DeFM ViT-S/14 de la misma revisión fijada (DEFM_HF_REVISION); el SHA-256 es el que publica Hugging Face (LFS)
SHA256_ESPERADO["defm_vit_s14.pth"] = "37a6e95befea3a16732a743b2ebec854fd5eaed912ebaf9fbffc63a2306f1e90"
# variable de entorno de la ruta local de cada uno (D-19: la del ViT-S)
VARIABLE_TIMM = {"dinov3_vits16": "RGBD_DINOV3_TIMM_PESOS", "dinov3_vitb16_timm": "RGBD_DINOV3_VITB_TIMM_PESOS"}

_REGISTRO = {}          # archivo -> {ruta, sha256, bytes}; lo leen las corridas para su resultado.json


def sin_pesos():
    return os.environ.get("RGBD_SIN_PESOS", "") not in ("", "0")


def pesos_aleatorios_fijos(modelo, construir, semilla):
    """Sin pesos (pruebas): sustituye la inicialización de `modelo` por la de otra construcción con una semilla
    fija, sin tocar el generador global. Así un modelo recargado tiene los mismos codificadores «congelados» que el
    entrenado, y el generador global se consume igual que con los pesos oficiales."""
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(semilla)
        ref = construir()
    modelo.load_state_dict(ref.state_dict())
    return modelo


def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


def registrar(nombre, ruta):
    """Registra el checkpoint usado y comprueba su SHA-256 si se conoce el esperado."""
    ruta = Path(ruta)
    info = {"ruta": str(ruta), "sha256": sha256(ruta), "bytes": ruta.stat().st_size}
    esperado = SHA256_ESPERADO.get(nombre)
    if esperado and esperado != info["sha256"]:
        raise RuntimeError(f"{nombre}: SHA-256 {info['sha256']} distinto del esperado {esperado}")
    _REGISTRO[nombre] = info
    return info


def ruta_pesos(nombre, variable, repo, revision):
    """Ruta local del checkpoint: la de la variable de entorno o la caché de Hugging Face."""
    ruta = os.environ.get(variable)
    if ruta:
        return ruta
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, nombre, revision=revision)


def ruta_dinov3(variante):
    """Carpeta local con config.json y model.safetensors de DINOv3 (D-13): la de RGBD_DINOV3_PESOS o la caché de
    Hugging Face en la revisión fijada. Los pesos tienen acceso controlado: la descarga necesita que la cuenta de
    Hugging Face haya aceptado la licencia y una sesión iniciada (`hf auth login`). Solo se bajan datos (JSON y
    safetensors): la red es la de `transformers`, no código del repositorio."""
    ruta = os.environ.get("RGBD_DINOV3_PESOS")
    if ruta:
        return ruta
    from huggingface_hub import snapshot_download
    repo, revision = DINOV3_HF[variante]
    return snapshot_download(repo, revision=revision, allow_patterns=["config.json", "model.safetensors"])


def ruta_dinov3_timm(variante):
    """Ruta local de model.safetensors de DINOv3 en la conversión de timm (D-19): la de RGBD_DINOV3_TIMM_PESOS, la
    copia de third_party/dinov3_timm_pesos/ o, si no está, la caché de Hugging Face en la revisión fijada (la
    descarga no pide cuenta). Solo se bajan pesos (safetensors): la red es la de `transformers`. D-24: cada variante
    con su variable (`VARIABLE_TIMM`)."""
    ruta = os.environ.get(VARIABLE_TIMM[variante])
    if ruta:
        return ruta
    repo, revision = DINOV3_TIMM[variante]
    local = RAIZ / "third_party" / "dinov3_timm_pesos" / repo.split("/")[1] / "model.safetensors"
    if local.exists():
        return str(local)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, "model.safetensors", revision=revision)


def anotar(nombre, info):
    """Deja en el registro algo que no es un archivo (D-19: el resultado de la compuerta de la conversión), para que
    quede en el resultado.json de la corrida junto a los pesos."""
    _REGISTRO[nombre] = info
    return info


def commit_git(carpeta):
    try:
        return subprocess.run(["git", "-C", str(carpeta), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - sin git o sin repositorio
        return None


def entorno():
    """Lo que se guarda en cada resultado.json para poder repetir la corrida."""
    import numpy as np
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "gpu": gpu, "plataforma": platform.platform(), "repo_commit": commit_git(RAIZ),
            "defm_commit": os.environ.get("RGBD_DEFM_REPO") and commit_git(os.environ["RGBD_DEFM_REPO"]) or DEFM_COMMIT,
            "efficientvit_commit": EVIT_COMMIT, "pesos": dict(_REGISTRO), "sin_pesos": sin_pesos()}


if __name__ == "__main__":
    print(json.dumps(entorno(), indent=1, ensure_ascii=False))
