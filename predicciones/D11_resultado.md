# Predicciones para D-11: resultado

Contraste de `predicciones/D11_claude.md` (registradas el 2026-11-04, antes de pasar ninguna imagen por la red con
sus pesos) con lo medido ese mismo día, de 11:41 a 13:26 (`tools/evaluar_dformer.py --modelo v2L`; salidas y registro
en `runs/externos/`, `d11.log`). Analizado el 2026-11-05. El equipo no dio predicción. Las predicciones originales no
se tocan. ✔ dentro del intervalo; ✘ fuera, o con el sentido del efecto equivocado; ≈ fuera por menos de 0.3 con el
sentido correcto. Caídas: frente a la completa de DFormerv2-L (57.93), con la codificación principal («validos»)
salvo en H6; entre corchetes, IC 95 % por remuestreo pareado de imágenes.

## La de la IA

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | Sus archivos, una escala + volteo: 58.4 [57.9, 58.7]; criterio del port 58.4 ± 0.5 | 58.19: el port pasa el criterio | ✔ |
| H2 | Sus archivos, 5 escalas + volteo: 58.8 [58.2, 59.4] | 58.41 | ✔ |
| H3 | Nuestros datos, una escala sin volteo: 58.1 [57.4, 58.6] | 57.93 | ✔ |
| H4 | Rango por la semilla de la NMF ≤ 0.2 (~80 %) | 0.01 (57.93 / 57.92 / 57.94) | ✔ |
| H5 | Cruda −3 [−7, −1] | −0.03 [−0.07, +0.01] | ✘ |
| H6 | Cruda con la codificación literal −4 [−9, −1.5] | −0.05 | ✘ |
| H6 | La literal, peor que la principal en ≥ 0.5 (~65 %) | 0.02 peor | ✘ |
| H7 | Sin profundidad −8 [−20, −3] | −0.07 [−0.14, −0.02] | ✘ |
| H7 | Menos de la mitad de la caída de DFormer-T (26.13) (~80 %) | 0.07 | ✔ |
| H8 | 10 % aleatoria −4 [−10, −1] | −0.01 [−0.03, +0.01] | ✘ |
| H8 | 30 % aleatoria −9 [−20, −3] | −0.03 [−0.06, +0.01] | ✘ |
| H8 | 50 % aleatoria −12 [−25, −5] | −0.06 [−0.10, −0.02] | ✘ |
| H8 | El 50 % aleatorio cuesta más que «sin» (~60 %) | −0.06 frente a −0.07 | ✘ |
| H9 | Regiones 0.25: −0.3 [−1.5, 0] | −0.01 [−0.03, +0.01] | ✔ |
| H9 | Regiones 0.5: −1 [−3, −0.2] | −0.01 [−0.03, +0.02] | ≈ |
| H9 | Regiones 0.75: −2.5 [−6, −0.8] | −0.05 [−0.08, −0.01] | ✘ |
| H9 | Regiones 1: −4 [−10, −1.5] | −0.04 [−0.08, 0.00] | ✘ |
| H10 | Ruido de 10 cm −2 [−5, −0.5] | −0.01 [−0.02, 0.00] | ✘ |
| H10 | Ruido de 20 cm −4 [−9, −1.5] | −0.02 [−0.04, 0.00] | ✘ |
| H10 | Ruido de 50 cm −8 [−16, −3] | −0.04 [−0.07, −0.01] | ✘ |
| H11 | DFormerv2-L − E11d, completa: +6.8 [+5.5, +8.0] | +6.67 [+5.40, +7.98] | ✔ |
| H11 | Por encima de E11d en completa, cruda, regiones 0.25-0.75 y ruido de 10 y 20 cm (~80 %) | en todas, con el IC sin el 0 | ✔ |
| H11 | Sin profundidad, por encima de E11d (~55 %) | +10.43 [+9.18, +11.77] | ✔ |
| H11 | 50 % aleatoria, por encima de E11d (~45 %) | +12.40 [+11.09, +13.75] | ✔ |
| H12 | Pierde menos que DFormer-T en al menos 10 de las 12 degradaciones (~75 %) | en las 12 | ✔ |
| H13 | ~7 puntos mejor con profundidad completa y más robusto que DFormer-T, porque la profundidad solo modula la atención; la ventaja sobre E11d se achica con la severidad y, sin profundidad o con muchos huecos, queda en un empate | La ventaja crece con la severidad (de +6.67 a +12.40): DFormerv2-L casi no usa la profundidad | ✘ |

**Balance:** 11 ✔, 1 ≈, 14 ✘ (26 predicciones con intervalo o umbral). No se dio ninguna de las señales que, según
`D11_claude.md`, harían cambiar de idea (sin profundidad −0.07, no más de 20; 10 % aleatorio −0.01, no peor que
−10.6; H1 se cumple). Todos los ✘ fallan en el mismo sentido: esperaba una red que usara la profundidad y perdiera unos
puntos al degradarla, y ninguna de las 12 degradaciones le cuesta más de 0.07.

## Qué se sostuvo y qué no

- **Se sostuvo el port y la comparación con profundidad completa** (H1-H4, H11). Con 5 escalas + volteo, sus archivos
  dan 58.41, el 58.4 publicado: es la evaluación que declara el artículo
  ([§4.1](https://arxiv.org/abs/2504.04701): «multi-scale (MS) flip inference strategies at scales
  {0.5,0.75,1,1.25,1.5}»). Yo había supuesto una escala + volteo por su archivo de configuración; con eso da 58.19,
  también dentro del criterio.
- **Falló todo lo que dependía de que la red usara la profundidad** (H5-H10, H13). Sin profundidad da 57.86; con
  la cruda, 57.91; con el 50 % aleatorio, 57.88; con ruido de 50 cm, 57.90.
- **Por qué: el peso de la profundidad en la atención nunca se entrenó.** En cada bloque, el sesgo es
  decay · (w0·|Δposición| + w1·|Δprofundidad|), y el artículo describe w0 y w1 como aprendibles («two learnable
  memories»). En el checkpoint de NYUv2 valen exactamente 1, su valor inicial, en los 45 bloques. El código de
  ajuste publicado no los entrena: `utils/train.py` (línea 207) arma el optimizador con `group_weight`
  (`utils/init_func.py`), que solo recoge pesos de capas lineales, convolucionales y de normalización; su rama
  `isinstance(m, nn.Parameter)` nunca se cumple, porque `module.modules()` devuelve módulos. Los `gamma` de
  layerscale, también parámetros sueltos, sí difieren de su valor inicial (1e-6 → ±0.3): deben venir del
  preentrenamiento en ImageNet (no se verificó, no tenemos ese checkpoint).
- **Con w1 = w0 = 1, la profundidad pesa poco.** La profundidad normalizada de una imagen abarca 1/0.28 = 3.57
  unidades entre su punto más cercano y el más lejano, y como el decay multiplica a los dos términos, ese salto
  máximo pesa en la atención lo mismo que 3.6 celdas de distancia (en la primera etapa, 14 píxeles). La profundidad
  sí llega a la red: sin ella, el mIoU por imagen se mueve más de 1 punto en el 17.7 % de las imágenes y más de 5 en
  el 1.5 %. Pero los cambios se compensan: −0.05 % de píxeles acertados.
- **Lo que no vi venir.** DFormerv2-L sin profundidad (57.86) supera a todos nuestros modelos con profundidad
  completa (E11d, 51.26). Su ventaja sobre nosotros es de color: frente a nuestro solo color, E1u (47.31), son
  +10.55.

## Qué no se probó

- Entrenar DFormerv2-L sin profundidad, o con w0 y w1 entrenables. La única ablación del artículo entrena
  DFormerv2-S con y sin el sesgo de profundidad: 53.5 solo con el de posición y 56.2 con los dos
  ([Tabla 3](https://arxiv.org/abs/2504.04701)). Aquí se mide otra cosa: quitar la profundidad al evaluar un
  DFormerv2-L ya entrenado. No se sabe cuánto de su 57.9 se debe a haber tenido la profundidad al entrenar o en el
  preentrenamiento RGB-D en ImageNet.
