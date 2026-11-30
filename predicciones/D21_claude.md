# Predicciones de la IA (Claude) para D-21

**Registradas:** 2026-11-14, antes de entrenar E1aS y antes de correr los dos diagnósticos.

**Quién:** Claude (Anthropic). Si el equipo da la suya, irá en `predicciones/D21_equipo.md`.

**Qué se sabía:** todo D-01 a D-20 y los diagnósticos después de D-20. En particular:
- **E11daS:** completa 58.51, cruda 57.73, sin profundidad 57.31; validación 56.14 con lr 1e-3; media de las 21
  condiciones del color degradado 51.02 con la completa, 50.30 con la cruda y 47.80 sin profundidad.
- **E11daSr:** cruda 58.39, sin 57.50; media de las 21 con la cruda, 50.95.
- **Con EfficientViT-B1,** el modelo entrenado solo con color y el RGB-D evaluado sin profundidad coinciden: E1u
  47.31 y E11d sin profundidad 47.43.
- **Por clase,** la profundidad aporta algo menos en las clases con más borde: +1.02 frente a +1.39 en E11daS y +3.61
  frente a +4.45 en E11da (Spearman −0.22 y −0.21).
- **Varias escalas y volteo** dieron +0.78 a DFormer-T (D-10) y +0.48 a DFormerv2-L (D-11).

Cifras: mIoU en el test, media de 3 semillas. Entre corchetes, intervalo de ~80 %.

## Por qué

- **E1aS va a quedar donde E11daS sin profundidad.** Pasó con el B1. Entrenar solo con color deja toda la capacidad
  para el color, pero E11daS ya casi no depende de la profundidad, así que hay poco que recuperar.
- **Con el color degradado, E1aS se parece a E11daS sin profundidad** (47.80 de media), no a E11daS con ella. Ahí la
  profundidad sí paga.
- **La profundidad ayuda más en el interior que en el borde.** Entra en 1/8 o más grueso, y cerca del borde la
  etiqueta misma es menos fiable. En el borde ayuda menos, pero no perjudica.
- **Donde el sensor no mide, la cruda no puede ayudar.** Con la completa sí, porque el relleno trae información de
  los vecinos. Entrenar con la cruda (E11daSr) debería quitar el daño en los huecos.
- **Ampliar la entrada ayuda un poco.** El modelo entrenó con escalas de 1 a 1.5, así que ×1.2 está en el centro de
  lo que vio; ×1.4 ya recorta contexto por objeto y deja la profundidad más lejos de su escala de entrenamiento.

## Predicciones

**P1 · E1aS**

| # | Qué | Predicción |
|---|---|---|
| S1 | lr elegida | 1e-3 (~60 %), 3e-4 (~25 %), 3e-3 (~15 %) |
| S1 | Validación con la elegida | 55.8 [54.5, 57.0] |
| S2 | E1aS en el test | 57.4 [56.3, 58.4] |
| S3 | E11daS − E1aS con la completa | +1.1 [+0.2, +2.0]; «aporta» (~60 %) |
| S3 | E11daS − E1aS con la cruda | +0.3 [−0.6, +1.2]; «aporta» (~25 %) |
| S3 | E11daS sin profundidad − E1aS | −0.1 [−0.9, +0.7]; «perjudica» (~15 %) |
| S4 | E11daSr − E1aS con la cruda | +1.0 [+0.1, +1.9]; «aporta» (~55 %) |
| S5 | Media de las 21 con el color degradado, E1aS | 48.2 [46.3, 50.0] |
| S5 | Δ21, E11daS con la completa − E1aS | +2.8 [+1.2, +4.5]; «aporta» (~90 %) |
| S5 | Δ21, E11daSr con la cruda − E1aS | +2.7 [+1.1, +4.4]; «aporta» (~90 %) |
| S6 | La peor de las 21 en E1aS (E11daS sin profundidad: 23.5) | 24 [20, 28] |
| S7 | Paso 3 de la cola | 2 h 15 min [1 h 55, 2 h 50] |

**P2 · Borde o interior, medida o hueco** (mIoU dentro del grupo; aporte = con profundidad − sin)

| # | Qué | E11daS | E11da | E11daSr |
|---|---|---|---|---|
| B1 | mIoU sin profundidad en el borde | 38 [32, 45] | 30 [24, 37] | como E11daS, ±1.5 |
| B1 | mIoU sin profundidad en el interior | 64 [60, 68] | 53 [49, 57] | como E11daS, ±1.5 |
| B2 | Aporte de la completa en el borde | +0.7 [0.0, +1.5] | +2.8 [+1.6, +4.0] | — |
| B2 | Aporte de la completa en el interior | +1.4 [+0.6, +2.3] | +4.6 [+3.4, +5.8] | — |
| B3 | Contraste interior − borde (completa; con la cruda en E11daSr) | +0.7 [−0.2, +1.6]; IC sin el 0 (~45 %) | +1.8 [+0.4, +3.2]; IC sin el 0 (~75 %) | +0.5 [−0.4, +1.4] |
| B4 | Aporte de la cruda donde hay medida | +0.9 [+0.2, +1.7] | +3.6 [+2.4, +4.8] | +1.1 [+0.3, +1.9] |
| B4 | Aporte de la cruda en los huecos | −0.6 [−1.8, +0.5] | +0.8 [−0.8, +2.4] | +0.4 [−0.6, +1.4] |
| B5 | Contraste medida − hueco con la cruda | +1.5 [+0.2, +2.9]; IC sin el 0 (~70 %) | +2.8 [+1.0, +4.6] | +0.7 [−0.5, +1.9] |
| B6 | En ningún grupo la profundidad perjudica con el IC sin el 0, salvo la cruda en los huecos | sí (~70 %) | sí (~85 %) | sí (~80 %) |

**P3 · Resolución** (variante − ×1.0)

| # | Qué | E11daS, completa | E11daSr, cruda |
|---|---|---|---|
| R1 | ×1.2 | +0.5 [−0.2, +1.2] | +0.4 [−0.3, +1.1] |
| R1 | ×1.4 | +0.2 [−0.9, +1.2] | 0.0 [−1.1, +1.0] |
| R2 | ×1.0 con volteo | +0.4 [+0.1, +0.7] | +0.4 [+0.1, +0.7] |
| R3 | Las 3 escalas | +0.9 [+0.3, +1.6] | +0.8 [+0.2, +1.5] |
| R4 | Sin profundidad, ×1.2 | +0.6 [−0.1, +1.3] | +0.6 [−0.1, +1.3] |
| R5 | El aporte de la profundidad baja al ampliar (×1.4 frente a ×1.0) | sí (~60 %) | sí (~60 %) |

| # | Qué | Predicción |
|---|---|---|
| R6 | Alguna escala sola gana más de 1 punto con el IC sin el 0 | No (~75 %) |
| R7 | Las dos comprobaciones (suma de grupos y ×1.0) reproducen lo guardado, exactas | Sí (~90 %) |
| R8 | Pasos 1 y 2 de la cola | 35 min [25, 55] |

**Señales que me harían cambiar de idea:**
- **E1aS por encima de E11daS con la completa.** Entonces la rama de profundidad estorba al color aun con el
  dropout, y con este codificador sobra para el color limpio.
- **La profundidad ayuda más en el borde que en el interior.** La idea de fusionar lejos de los bordes iría al revés:
  convendría llevar la profundidad a más resolución.
- **×1.2 gana más de 1.5 puntos.** La rejilla de tokens es el límite principal, antes que la cabeza.
