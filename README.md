# Robustness from Training, Accuracy from Features: A Controlled Study of RGB-D Fusion for Indoor Semantic Segmentation

Code, results and notebooks of the final project of *Deep Learning INF659* (MSc in Computer Science, Pontificia Universidad Católica del
Perú, 2026-2). It started as a WAIMLAp 2026 poster on **masked linear cross-attention (MLCA)** for RGB-D fusion; the answer to that question was
negative, and the study became one about where robustness and accuracy come from.

**Team:** Mónica Abarca · Marshall Fernández · Joaquin Gonzalez Villarreal · Claudia Suárez.

## What we found (NYUv2, 40 classes, test, 3 seeds)

1. **RQ1 · Masking invalid depth inside linear attention does not make fusion robust; training with the failure does.** With modality dropout, a
   zero-initialized sum beats MLCA by 1.4 to 2.0 mIoU points whenever depth is present and ties without it; dropout alone lifts the no-depth score
   from 15.8 to 47.4. The official GeminiFusion checkpoint shows the same failure.
2. **RQ2 · Accuracy comes from the RGB encoder.** DINOv3 ViT-S/16 adds +6.64 over EfficientViT-B1 and ViT-B/16 another +5.77. Of seven recipe changes,
   the best one adds +0.88 (inconclusive).
3. **RQ3 · With DINOv3-B and clean color, depth adds nothing measurable** (+0.22 [−0.44, +0.91] over the RGB-only control). **With degraded color it
   does**: +0.74 [+0.36, +1.15] on average over 21 color degradations (raw depth), up to +3.2 under strong noise.

| Model (mIoU %, mean of 3 seeds) | Params (M) | GFLOPs | Filled depth | Raw depth | 50 % holes | No depth |
|---|---|---|---|---|---|---|
| **base** · EfficientViT-B1 + DeFM, sum, no dropout (E11) | 16.7 | 31.8 | 51.06 | 47.71 | 33.39 | 15.75 |
| EfficientViT-B1 + DeFM, dropout and color augmentation (E11da) | 16.7 | 31.8 | 51.87 | 50.91 | 45.30 | 47.84 |
| **intermediate** · DINOv3 ViT-S/16 + DeFM (E11daS) | 34.5 | 105.2 | 58.51 | 57.73 | 56.38 | 57.31 |
| DINOv3 ViT-B/16, RGB only (E1aB) | 86.7 | 262.0 | 64.06 | 64.06 | 64.06 | 64.06 |
| **final** · DINOv3 ViT-B/16 + DeFM (E11daB) | 98.7 | 286.7 | **64.28** | **63.99** | **64.37** | **64.14** |
| *GeminiFusion Swin-L (official weights)* | 369.2 | 1628.3 | 57.66 | 59.64 | 49.24 | 53.87 |
| *DFormerv2-L (official weights)* | 95.5 | 273.6 | 57.93 | 57.91 | 57.88 | 57.86 |
| *M2H-MX-L, RGB only (official weights)* | 353.5 | – | 66.05 | 66.05 | 66.05 | 66.05 |

Published models run with their official NYUv2 weights in our protocol (480×640, single scale, no flip). We claim no state of the art. GFLOPs count two per
multiply–add, with the same counter for all.

![Base, intermediate and final model on the same three images as notebook 12](notebooks/figs/16_1_del_parcial.jpg)

## Notebooks: one per phase, with their outputs

| Phase of the assignment | Final version | Partial version, kept as it was |
|---|---|---|
| **A · Dissection**: parameters and FLOPs per block, intermediate features, receptive-field maps, latency and memory | [13_fase_a_diseccion](notebooks/13_fase_a_diseccion.ipynb) | [09_mlca_bloque](notebooks/09_mlca_bloque.ipynb) (the MLCA block), [10_nyuv2_huecos](notebooks/10_nyuv2_huecos.ipynb) (the holes of the raw depth) |
| **B · Intervention**: RQ1 to RQ3, tables 1 and 2 recomputed, registered criteria, predictions against measurements | [14_fase_b_intervencion](notebooks/14_fase_b_intervencion.ipynb) | [11_e1_e2_nyuv2](notebooks/11_e1_e2_nyuv2.ipynb), [12_resultados](notebooks/12_resultados.ipynb) (D-06 to D-08) |
| **C · Stress and honesty**: depth failures, color degradations, failure analysis, what did not work. SUN RGB-D: to be added | [15_fase_c_estres](notebooks/15_fase_c_estres.ipynb) | — |
| **Segmentations**: what the base, the intermediate and the final model predict, and where they fail | [16_segmentaciones](notebooks/16_segmentaciones.ipynb) | appendix D of [12_resultados](notebooks/12_resultados.ipynb) |

Notebooks and code are documented in Spanish. Notebooks 13 to 16 only read results; the scripts that produce them are in the table below.

## Repository

```
REGISTRO_D09_D25.md    design log, second part: what was asked, predicted, measured and decided (D-09 to D-25)
DECISIONES.md          design log, first part (D-01 to D-08)
predicciones/          predictions written before each experiment, who wrote them, and how they compared
LICENCIAS_TERCEROS.md  third-party code, weights and data, with their licenses
ARQUITECTURAS.md       diagrams of every architecture up to D-08
src/
  rgbd.py              the RGB-D model: EfficientViT-B1 or DINOv3 + DeFM ResNet-18 + fusion
  entrenar_rgbd.py     training and evaluation protocol; every experiment is one configuration
  dinov3_timm.py       DINOv3 weights (timm conversion), with a gate that compares the output with timm's
  mlca.py              the MLCA block
  aumento_color.py     photometric color augmentation · color_adverso.py: the 21 color degradations (D-17)
  dformer.py, dformerv2.py, geminifusion.py   ports of the published models, for evaluation only
  nyuv2.py, efficientvit_seg.py, procedencia.py, estadistica.py, coste.py, …
tools/
  fase_a.py            everything notebook 13 shows · segmentaciones.py: everything notebook 16 shows
  lectura_resultados.py, estilo_figuras.py   helpers of notebooks 13 to 16
  criterio_d*.py       the registered decision rules · evaluar_color_d*.py: color degradations
  evaluar_geminifusion.py, evaluar_geminifusion_cruda.py, evaluar_dformer.py   the published models in our protocol
  cola_d*.sh           the exact commands of every experiment
notebooks/             09–12 (partial) and 13–16 (final), with outputs
tests/                 automated tests (CPU, synthetic data, no weights)
auditoria/             D-06 audit
proposal/              project proposal, WAIMLAp extended abstract and poster
```

## Reproduce

```bash
git clone https://github.com/joagovi/inf659-rgbd-mlca.git && cd inf659-rgbd-mlca
python -m venv .venv                                          # Python 3.12
.venv/Scripts/python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/mit-han-lab/efficientvit.git third_party/efficientvit
git -C third_party/efficientvit checkout de7d773
```

**Seeds.** Every training run fixes its seed (0, 1 and 2); every degraded depth or color image uses the image index as its seed, so all models see the same
degradations. GPU training is not bitwise deterministic: two identical runs differ by up to ~0.7 mIoU.

**Level 1 · no GPU, no data.** Run the tests, or recompute the tables from the stored results (release asset `resultados.zip`, unzipped at the root: it creates
`runs/`):

```bash
pytest -q -m "not gpu"
python tools/run_notebook.py notebooks/14_fase_b_intervencion.ipynb
```

Checked in a clean clone with only that file: notebooks 11 and 14 give the stored outputs, and 12 differs only in its first line, which counts the
experiments found (the release also has those after D-08). Notebooks 13, 15 and 16 also show NYUv2 images, so they need the data of level 2.

**Level 2 · NYUv2 and a GPU (4 GB).** Data, in `datos/nyuv2/` (not redistributed):

- `nyu_depth_v2_labeled.mat`: http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
- `splits.mat`: http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
- `classMapping40.mat`: https://github.com/ankurhanda/nyuv2-meta-data

Pretrained weights (DeFM, EfficientViT-B1 and DINOv3 from timm) download themselves at pinned revisions and are checked against their SHA-256
(`src/procedencia.py`).

```bash
python src/entrenar_rgbd.py --exp E11daS --lr 1e-3 --semilla 0   # train on the 795 images and evaluate on the 654 (~28 min, RTX 4060 Laptop)
python tools/fase_a.py                                           # Phase A (5 min); needs cabeza.pt of E11, E11daS, E11daB and E1aB, seed 0
python tools/segmentaciones.py                                   # segmentations and confusion matrices (3 min); same weights
python src/coste.py --exps E11 E11daS E11daB --sufijo _mio       # parameters, FLOPs, latency and memory
bash tools/cola_d24.sh                                           # the exact queue that produced the final model (hours)
```

**Level 3 · published models.** `tools/evaluar_dformer.py`, `tools/evaluar_geminifusion.py` and `tools/evaluar_geminifusion_cruda.py` need their official weights in
`third_party/` (paths and SHA-256 in each file).

## Predictions and AI assistance

Code, analyses and much of the text were written with the help of Claude (Anthropic), as allowed by the course and declared in
[`DECISIONES.md`](DECISIONES.md) and [`REGISTRO_D09_D25.md`](REGISTRO_D09_D25.md). **The AI also wrote the numerical predictions registered before each experiment from D-06
on**, except the one the team wrote for D-08. The team wrote those of E1, E2, E4 and E5; D-03 to D-05 ran without registered predictions. Who wrote each one, and how it
compared with the measurement, is in [`predicciones/LEEME.md`](predicciones/LEEME.md); 62 % of the registered figures fell inside their interval (notebook 14, section 6).

Not in this repository yet, because the team ran them elsewhere: SUN RGB-D without retraining, the fine-tuning of GeminiFusion with degraded depth, and the team's Phase A
predictions.

## Licenses

Third-party code, weights and data keep their own licenses: see [`LICENCIAS_TERCEROS.md`](LICENCIAS_TERCEROS.md). This work uses DINOv3; the fine-tuned layers derive from it. The
license of our own code is still to be chosen by the team.

## Key references

Related work, with published NYUv2 results next to ours and where this work stands: [`proposal/TRABAJO_RELACIONADO.md`](proposal/TRABAJO_RELACIONADO.md) (Spanish).

- H. Cai et al., *EfficientViT: Multi-scale linear attention for high-resolution dense prediction*, ICCV 2023.
- M. Patel et al., *DeFM: Learning foundation representations from depth for robotics*, IEEE T-RO (conditionally
  accepted), 2026. arXiv:2601.18923.
- X. Ying and M. C. Chuah, *UCTNet: Uncertainty-aware cross-modal transformer network for indoor RGB-D semantic
  segmentation*, ECCV 2022 (closest prior work: masks invalid depth inside a softmax self-attention).
- C. Liao et al., *Benchmarking multi-modal semantic segmentation under sensor failures*, CVPR Workshops 2025.
- N. Silberman et al., *Indoor segmentation and support inference from RGBD images*, ECCV 2012 (NYUv2).

---

# Project history: the first part (MLCA, D-01 to D-08)

*What follows is the README of the partial delivery, unchanged. Its figures belong to the EfficientViT-B1 family; the final results are above.*

**MLCA** fuses EfficientViT-B1 (RGB; frozen, or with only its last stage fine-tuned) and a frozen DeFM ResNet-18
(depth) with a linear cross-attention that **excludes the pixels where the depth sensor gave no reading**. RGB
features query; depth features answer.

$$o_i = \frac{\varphi(q_i)^\top S}{\varphi(q_i)^\top z + \varepsilon},\qquad
S = \sum_j m_j\,\varphi(k_j)\,v_j^\top,\qquad z = \sum_j m_j\,\varphi(k_j),\qquad \varphi = \mathrm{ReLU}$$

The validity mask $m_j = 0$ at depth holes removes them from both the summary and the normalizer, at linear
cost. The output projection has no bias and starts at zero, so with no valid depth MLCA contributes exactly
zero and the decoder receives only the RGB features.

Final project of *Deep Learning INF659* (MSc in Computer Science, Pontificia Universidad Católica del Perú,
2026-2) and poster at WAIMLAp 2026. **Work in progress.**

**Team:** Mónica Abarca · Marshall Fernández · Joaquin Gonzalez Villarreal · Claudia Suárez.

![Architecture](proposal/figs/arquitectura_mlca_en.png)

All the architectures we tested, and what changes in each experiment: [`ARQUITECTURAS.md`](ARQUITECTURAS.md)
(Spanish), with English figures: [main](proposal/figs/arquitecturas_principales_en.png) and
[complementary](proposal/figs/arquitecturas_complementarias_en.png).

## Preliminary results (NYUv2, 40 classes, test, 3 seeds)

Frozen extractors; only the fusion and the EfficientViT head are trained. Predictions were written before
training ([`DECISIONES.md`](DECISIONES.md)).

| Depth condition | E1 · RGB only | E2 · RGB + depth, no mask |
|---|---|---|
| Full | 44.99 ± 0.30 | 47.31 ± 0.26 |
| Real sensor holes (`rawDepths`) | 44.99 ± 0.30 | 46.97 ± 0.52 |
| 50 % random holes | 44.99 ± 0.30 | 43.90 ± 0.12 |
| No depth (empty map) | 44.99 ± 0.30 | 42.25 ± 0.45 |

Adding depth without a mask helps while depth is available, but falls below RGB only when much of it is
missing: trained always with depth, E2 cannot tell a missing value from a measured one. E1 does not use depth,
so its value is the same in every condition. Details and all conditions:
[`notebooks/11_e1_e2_nyuv2.ipynb`](notebooks/11_e1_e2_nyuv2.ipynb).

![E1 and E2 per depth condition](proposal/figs/resultados_e1_e2_en.png)

| Experiment | Configuration | Status |
|---|---|---|
| E1 | EfficientViT, RGB only | done |
| E2 | EfficientViT + DeFM, residual 1×1 projection (concatenation with the RGB block fixed to identity) | done (exploratory) |
| E4, E5 | MLCA (fractional mask), with and without modality dropout | done, **not usable to test the hypothesis** (see below) |
| E2c, E3c, E4c, E3cd, E4cd | Corrected depth features; 2×2 factorial mask × modality dropout (binary mask, as in the abstract) | done (D-06; results below) |
| E4cf, E4cfd | Fractional-mask ablation | done (D-06) |
| E2cd | E2c with modality dropout | done (D-07) |
| E10, E11, E11d | Last RGB stage fine-tuned; E11 also adds depth at the input of that stage (sum); E11d adds modality dropout | done (D-05, D-07) |
| E3e, E4e, E4ed | MLCA instead of the sum at the input of the last RGB stage, without and with the mask; E4ed adds modality dropout | done (D-07) |
| E11r, E3er, E4er | E11d, E3ed (not run) and E4ed trained on the raw sensor depth, with its holes, instead of the filled one | done (D-08) |
| E6 | E4 with a masked softmax attention (as in UCTNet) | future work |

**Audit D-06 (2026-10-29).** In the released DeFM ResNet-18 weights only the BiFPN P4 output depends on the input;
P3 and P5 are constant. With constant keys and values, linear attention returns the same value at every
position, so in E4 MLCA added a learned constant bias at 1/8 and 1/32 that the mask removes only when *no* depth
is valid: that is the collapse of E4 without depth (0.78 mIoU), not a property of masking. Also, without modality
dropout the mask never acts during training (filled depth), and the v3 mask was fractional while the abstract
specifies a binary one. The corrected design (family «c») uses depth features that depend on the input at all
three scales and isolates the mask as the only difference between E3c and E4c. All test-set numbers so far are
exploratory (the test set was used for diagnostics). Details: [`auditoria/`](auditoria/).

| E4 / E5 (v3, exploratory) | Full | Raw holes | Regions | 50 % random | No depth |
|---|---|---|---|---|---|
| E4 · MLCA | 45.24 ± 0.29 | 45.04 ± 0.19 | 44.87 ± 0.39 | 41.89 ± 1.40 | 0.78 ± 1.22 |
| E5 · MLCA + dropout 0.3 | 45.48 ± 0.21 | 45.45 ± 0.20 | 45.39 ± 0.07 | 44.25 ± 0.73 | 45.74 ± 0.10 |

## Results of the corrected design (D-06 to D-08)

Test, mean of 3 seeds, mIoU (%). Each cell goes from *no dropout* to *modality dropout* (0.3); MLCA uses the
binary mask. In the encoder rows, depth also enters at the input of the last RGB stage, which is fine-tuned.

| Where depth enters | Fusion | Full depth | Raw sensor holes | No depth |
|---|---|---|---|---|
| head (frozen encoders) | sum (E2c → E2cd) | 47.53 → 48.05 | 43.32 → 47.66 | 20.33 → 45.47 |
| head (frozen encoders) | MLCA (E4c → E4cd) | 44.99 → 45.21 | 40.56 → 44.91 | 14.86 → 46.16 |
| encoder (last stage fine-tuned) | sum (E11 → E11d) | 51.06 → 51.26 | 47.71 → 50.41 | 15.75 → 47.43 |
| encoder (last stage fine-tuned) | MLCA (E4e → E4ed) | 49.39 → 49.24 | 47.78 → 48.49 | 38.75 → 47.29 |
| — | RGB only (E1 · E1u) | 44.99 · 47.31 | same | same |

![mIoU under depth degradation](proposal/figs/robustez_d06_d07_en.png)

- **With full depth, the sum beats MLCA in both places**: +2.5 to +2.8 in the head and +1.7 to +2.0 in the
  encoder. Depth helps more inside the encoder (E11 − E10 = +1.8).
- **Without dropout, MLCA in the encoder trades accuracy for robustness**: −1.7 with full depth, but +6.0 with 50 %
  random holes, +4.2 with 50 cm noise and +23.0 with no depth, mostly from the attention itself rather than the
  mask. In the head it loses in every condition.
- **Modality dropout gives robustness at no cost with full depth** (−0.15 to +0.52 in the four variants). With it,
  the sum stays ahead in every condition except no depth (a tie in the encoder; MLCA +0.7 in the head).
- **The binary mask acts only with large holes or no depth**: +9.4 with no depth in the encoder without dropout;
  −0.6 to +0.1 with the real sensor holes.
- **The best single model, E11d**, is 3.95 above RGB only with full depth and 3.10 with the sensor's holes, and
  matches it with no depth. DeFM takes 24.3 of the ~31.8 GFLOPs; MLCA adds 0.14–0.49 GFLOPs over the sum.

**Training on the raw sensor depth (D-08).** Until D-07 every model was trained on NYUv2's filled depth, which has
no holes, so the mask acted during training only through modality dropout. D-08 retrains the encoder variants with
dropout on the raw depth, where about 31 % of the pixels have no reading:

| Encoder variant, modality dropout | Trained on | Full depth | Raw sensor holes | 50 % random holes | No depth |
|---|---|---|---|---|---|
| sum (E11d → E11r) | filled → raw | 51.26 → 50.63 | 50.41 → **51.39** | 45.48 → 45.46 | 47.43 → 47.31 |
| MLCA (E4ed → E4er) | filled → raw | 49.24 → 46.96 | 48.49 → 48.27 | 44.10 → 41.73 | 47.29 → 45.27 |
| attention without mask (E3er) | raw | 49.00 | 49.34 | 45.55 | 47.12 |

- **On real sensor depth, the best single model is now E11r (51.39)**: +0.98 over E11d and +4.08 over RGB only, at
  a cost of about 0.6 with full depth. Training on the sensor's holes does not help with random holes.
- **It does not help MLCA.** MLCA stays 2.0–3.7 below the sum in all five conditions of the criterion, and the
  mask, now active during training, hurts (E4er − E3er from −1.07 to −3.82). Caveat: the validation picked a higher
  learning rate for E4er (3e-3, the other two 1e-3), and E4er is the least stable variant across seeds.

Pre-registered criterion (paired image bootstrap with Holm, same sign in the 3 seeds), all tables, mechanism and
cost: [`notebooks/12_resultados.ipynb`](notebooks/12_resultados.ipynb) and [`DECISIONES.md`](DECISIONES.md).
