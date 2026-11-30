# Código, pesos y datos de terceros

Nada de esto se redistribuye en este repositorio, salvo los ports de código marcados. Los pesos y los datos se bajan de su fuente (ver el README).

| Qué | Fuente | Licencia | Cómo se usa aquí |
|---|---|---|---|
| EfficientViT-B1 (código y pesos de ADE20K) | [mit-han-lab/efficientvit](https://github.com/mit-han-lab/efficientvit), commit de7d773 | Apache-2.0 | codificador de color de la base y cabeza de todos los modelos; última etapa y cabeza ajustadas |
| DeFM ResNet-18 (código y pesos) | [leggedrobotics/defm](https://github.com/leggedrobotics/defm), commit 4849a36 | Apache-2.0 | codificador de profundidad, congelado |
| DINOv3 ViT-S/16 y ViT-B/16 (pesos LVD-1689M, conversión de timm) | [timm en Hugging Face](https://huggingface.co/timm), revisiones fijadas en `src/procedencia.py` | DINOv3 License (Meta) | codificador de color; capas 10 a 12 ajustadas. Pide reconocer el uso en las publicaciones y acompañar la licencia si se redistribuyen los pesos o sus derivados |
| DFormer-T y DFormerv2-L | [VCIP-RGBD/DFormer](https://github.com/VCIP-RGBD/DFormer), commit e327300 | archivo de licencia MIT; su README pide uso no comercial | **port** a PyTorch puro en `src/dformer.py` y `src/dformerv2.py`; pesos oficiales, solo inferencia |
| GeminiFusion Swin-L-384 | [JiaDingCN/GeminiFusion](https://github.com/JiaDingCN/GeminiFusion), commit 1f102f6 | MIT | **port** en `src/geminifusion.py`; pesos oficiales, solo inferencia |
| M2H-MX-L | [arXiv:2603.29236v1](https://arxiv.org/abs/2603.29236) y pesos en Hugging Face | todos los derechos reservados; uso académico | solo se evaluó; **el port no se publica**, sí sus resultados por imagen |
| NYUv2 | [Silberman et al., ECCV 2012](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) | términos del conjunto | entrenamiento y evaluación. Interiores privados: solo se muestran los ejemplos de las figuras |
| SUN RGB-D | [Song et al., CVPR 2015](https://rgbd.cs.princeton.edu/) | términos del conjunto | Fase C, fuera de este repositorio |

**Reconocimiento.** Este trabajo usa DINOv3 (Siméoni et al., 2025), de Meta; los pesos ajustados derivan de él.

**Licencia del código propio:** por definir por el equipo. Mientras no haya un archivo `LICENSE`, el código se puede leer y citar, pero no hay permiso de
reutilización.
