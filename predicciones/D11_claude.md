# Predicciones de la IA (Claude) para D-11

**Registradas:** 2026-11-04, antes de pasar ninguna imagen por DFormerv2-L con sus pesos (la única pasada fue con
entradas aleatorias, para medir tiempo y memoria).
**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo; el equipo puede agregar la suya
antes de ver resultados.

**Qué se sabía:** todo D-01 a D-10. DFormerv2-L da 58.4 en NYUv2 con 95.5 M de parámetros
([Yin et al., CVPR 2025, Tabla 1](https://arxiv.org/abs/2504.04701)); su configuración de NYUv2 evalúa en una escala
con volteo (`local_configs/NYUDepthv2/DFormerv2_L.py`) y guarda checkpoints desde la época 250, como DFormer, así
que el publicado probablemente es el mejor en el test. DFormer-T (D-10): completa 51.56, cruda −4.90, sin
profundidad 25.43 (−26.13), 10 % aleatoria −10.62, 50 % −22.75, regiones 1.0 −10.08, ruido de 50 cm −13.19; con
sus archivos, una escala + volteo 51.67 y 5 escalas + volteo 52.28. E11d: completa 51.26, cruda 50.41, sin 47.43,
50 % aleatoria 45.48, ruido de 50 cm 47.43.

**D-11** = DFormerv2-L con sus pesos de NYUv2, solo inferencia, en las 13 condiciones de nuestro protocolo, igual
que D-10 (`tools/evaluar_dformer.py --modelo v2L`). Su entrada es la de DFormer (color BGR; profundidad a 8 bits
con `Greys_r`, normalizada con 0.48 y 0.28), con las mismas dos codificaciones («validos», principal, y «literal»).

Cifras: mIoU en el test (654 imágenes), una escala sin volteo salvo donde se dice; entre corchetes, intervalo de
~80 %. Las diferencias son respecto de DFormerv2-L con la profundidad completa, en el mismo protocolo.

## Por qué

- En DFormerv2 la profundidad no entra como imagen: el tallo y los bloques son de color, y la profundidad solo
  suma a la atención un sesgo w1 · decay · |d_i − d_j| (decay < 0). Lejos en profundidad, menos atención.
- **Sin profundidad** (toda en 0, una constante) ese término vale 0 y queda solo el sesgo de posición: la red ve
  una atención «sin bordes de profundidad», no una entrada fuera de distribución. Espero una caída mucho menor que
  la de DFormer-T, que multiplicaba el color por la profundidad en cada bloque.
- **Con huecos y ruido** el sesgo se llena de |Δd| falsos (un hueco en 0 está «lejos» de todo su entorno). La
  interpolación bilineal a 1/4 ... 1/32 promedia en parte los huecos sueltos, así que espero menos fragilidad que
  DFormer-T, pero no inmunidad: el 50 % aleatorio debería costar más que no tener profundidad.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| H1 | Validación del port: sus archivos de test, una escala + volteo (su configuración) | 58.4 [57.9, 58.7]. Si queda fuera de 58.4 ± 0.5, no se reporta ninguna condición hasta encontrar la diferencia |
| H2 | Sus archivos, 5 escalas + volteo | 58.8 [58.2, 59.4] |
| H3 | Completa con nuestros datos, una escala sin volteo (el protocolo de nuestras tablas) | 58.1 [57.4, 58.6] |
| H4 | Variación por la NMF de su cabeza (3 semillas, completa) | rango ≤ 0.2 (~80 %) |
| H5 | Cruda (huecos reales del sensor) | −3 [−7, −1] |
| H6 | Cruda con la codificación literal | −4 [−9, −1.5]; peor que la principal en ≥ 0.5 (~65 %) |
| H7 | Sin profundidad | −8 [−20, −3]; menos de la mitad de la caída de DFormer-T (26.13) (~80 %) |
| H8 | Huecos aleatorios del 10 / 30 / 50 % | −4 [−10, −1] / −9 [−20, −3] / −12 [−25, −5]; el 50 % cuesta más que «sin» (~60 %) |
| H9 | Regiones de severidad 0.25 / 0.5 / 0.75 / 1 | −0.3 [−1.5, 0] / −1 [−3, −0.2] / −2.5 [−6, −0.8] / −4 [−10, −1.5] |
| H10 | Ruido de 10 / 20 / 50 cm | −2 [−5, −0.5] / −4 [−9, −1.5] / −8 [−16, −3] |
| H11 | DFormerv2-L − E11d, remuestreo pareado de imágenes | completa +6.8 [+5.5, +8.0]; por encima de E11d en completa, cruda, regiones 0.25-0.75 y ruido de 10 y 20 cm (~80 %); sin profundidad, por encima de E11d (~55 %); 50 % aleatoria, por encima (~45 %) |
| H12 | DFormerv2-L − DFormer-T, en cada una de las 12 condiciones degradadas | DFormerv2-L pierde menos que DFormer-T respecto de su propia completa en al menos 10 de las 12 (~75 %) |
| H13 | Conclusión | DFormerv2-L es ~7 puntos mejor con profundidad completa y más robusto que DFormer-T porque la profundidad solo modula la atención; la ventaja sobre E11d se achica con la severidad y, sin profundidad o con muchos huecos, queda en un empate. Apoya la lectura de D-10: la robustez depende de dónde entra la profundidad y de cómo se entrena, no del tamaño |

Me haría cambiar de idea: sin profundidad pierde más de 20 (meter la profundidad solo en la atención no protege; la
lectura de D-10 sobre «dónde entra» quedaría debilitada), o el 10 % aleatorio cuesta más que en DFormer-T (−10.6),
o H1 no se cumple tras revisar el port.
