# Predicciones para D-19: resultado

Contraste de `predicciones/D19_claude.md` y `predicciones/D19_ampliacion_claude.md` (registradas el 2026-11-13, antes
de pasar ninguna imagen por los codificadores con sus pesos) con lo medido (`tools/cola_d19.sh`; registro en
`runs/rgbd/cola_d19.log`). La cola corrió por partes:
- paso 1 (E11daS), el 2026-11-13 de 13:38 a 16:21;
- pasos 6 y 7 (E11daSc y E11daSu), de 20:23 a 23:30;
- pasos 2 a 5 (E11daB2, tablas, color degradado y criterio), el 2026-11-14 de 00:11 a 04:42.

Analizado el 2026-11-14. El equipo no dio predicción. Las predicciones originales no se tocan. Las cifras salen de
`runs/rgbd/criterio_d19.txt`, `criterio_d19_color.txt`, `criterio_d19_ajuste.txt` y `runs/rgbd/d19/analisis_d19.json`.

Leyenda:
- ✔ dentro del intervalo, o lo más probable según la predicción;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto;
- — no se puede decidir.

Cifras: mIoU en el test, media de 3 semillas. Las predicciones daban intervalos de ~80 %.

## E11daS (DINOv3 ViT-S/16)

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | lr: 3e-4 (~45 %), 1e-3 (~40 %) | 1e-3 | — |
| H1 | Validación 52.3 [49.0, 55.5] | 56.14 | ✘ |
| H2 | Completa 55.8 [52.5, 59.0] | 58.51 | ✔ |
| H2 | Completa − E11da +3.9 [+0.6, +7.1]; «aporta» (~85 %) | +6.64, «aporta» | ✔ |
| H3 | Sin profundidad 53.0 [50.0, 56.0] | 57.31 | ✘ |
| H4 | A +2.8 [+1.2, +4.4]; «aporta» (~92 %) | +1.20, «aporta» | ✔ |
| H4 | A − A de E11da −1.2 [−2.8, +0.4]; «aporta menos» (~50 %) | −2.83, «aporta menos» | ≈ |
| H5 | Cruda 55.0 [51.7, 58.3] | 57.73 | ✔ |
| H5 | No «perjudica» con la cruda (~95 %) | «aporta» (+6.81) | ✔ |
| H6 | 50 % aleatoria 51.0 [47.5, 54.5] | 56.38 | ✘ |
| H6 | Bajo su «sin» (~80 %) | sí: 56.38 frente a 57.31 | ✔ |
| H6 | Ruido de 50 cm 52.6 [49.3, 55.9] | 57.01 | ✘ |
| H7 | Media de las 21: 47.3 [43.0, 51.5] | 51.02 | ✔ |
| H7 | Δ21 +6.9 [+2.5, +11.0]; «aporta» (~90 %) | +10.58, «aporta» | ✔ |
| H7 | La peor de las 21: 24 [14, 34] | 31.28 (movimiento fuerte) | ✔ |
| H8 | DD media 3.2 [1.2, 5.5]; «aporta más» en 5 o más (~65 %) | 1.92; en 5 de 7 | ✔ |
| H9 | Desviación entre semillas 0.35 [0.1, 0.8] | 0.65 | ✔ |
| H11 | Pico de memoria al entrenar 3.0 GB [2.4, 4.0] | 2.36-2.44 GB | ✔ |

## E11daB2 (control)

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | lr: 1e-3 (~50 %), 3e-3 (~30 %), 3e-4 (~20 %) | 3e-4 (barrió 4, con 1e-4) | ✘ |
| H1 | Validación 50.4 [48.6, 52.2] | 52.35 | ≈ |
| H2 | Completa 53.9 [52.2, 55.6] | 50.60 (53.00 / 52.16 / 46.63) | ✘ |
| H2 | Completa − E11da +2.0 [+0.3, +3.7]; «aporta» (~80 %) | −1.27, «no concluyente» | ✘ |
| H3 | Sin profundidad 50.3 [48.7, 51.9] | 46.18 | ✘ |
| H4 | A +3.6 [+2.4, +4.8]; «aporta» (~98 %) | +4.41, «aporta» | ✔ |
| H4 | A − A de E11da −0.4 [−1.6, +0.8]; «no concluyente» o «no cambia» (~65 %) | +0.38, «no concluyente» | ✔ |
| H5 | Cruda 53.0 [51.3, 54.7] | 49.78 | ✘ |
| H5 | No «perjudica» con la cruda (~95 %) | «no concluyente» (−1.14) | ✔ |
| H6 | 50 % aleatoria 47.8 [45.5, 50.1] | 45.18 | ✘ |
| H6 | Bajo su «sin» (~85 %) | sí: 45.18 frente a 46.18 | ✔ |
| H6 | Ruido de 50 cm 49.8 [48.0, 51.6] | 46.55 | ✘ |
| H7 | Media de las 21: 42.7 [40.5, 45.0] | 36.22 | ✘ |
| H7 | Δ21 +2.3 [0.0, +4.6]; «aporta» (~75 %) | −4.23, «perjudica» | ✘ |
| H7 | La peor de las 21: 17 [12, 23] | 2.97 (ruido fuerte) | ✘ |
| H8 | DD media 4.5 [3.0, 6.0]; «aporta más» en 5 o más (~85 %) | 3.58; en las 7 | ✔ |
| H9 | Desviación entre semillas 0.3 [0.1, 0.7] | 3.46 | ✘ |
| H11 | Pico de memoria al entrenar 2.6 GB [2.2, 3.3] | 2.46-2.64 GB | ✔ |

## Entre los dos y la cola

| # | Predicción | Medido | |
|---|---|---|---|
| H2 | E11daS − E11daB2, completa: +1.9 [−1.7, +5.5]; «aporta» (~60 %) | +7.91, «aporta» | ✘ |
| H7 | Δ21, E11daS − E11daB2: +4.6 [0.0, +9.0] | +14.80 | ✘ |
| H10 | La compuerta pasa (~90 %), error bajo 1e-4 (~80 %) | pasa; 7e-7 a 2e-6 | ✔ |
| H11 | GFLOPs 105 [100, 110] y 46 [43, 49] | 105.21 y 45.88 | ✔ |
| H11 | Latencia en la 4060: 31 ms [27, 38] y 30 ms [27, 35] | 24.6 y 26.0 ms | ✘ |
| H11 | Segundos por paso: 0.27 [0.22, 0.36] y 0.23 [0.20, 0.29] | 0.28 y 0.26 | ✔ |
| H11 | Cola entera 6.3 h [5.3, 8.0] | 7 h 14 min (pasos 1 a 5) | ✔ |
| H12 | Candidata: E11daS (~57 %) | E11daS | ✔ |
| H13 | Los dos mejoran a E11da, el ViT-S más | solo el ViT-S mejora; el B2 no | ✘ |
| H13 | La profundidad sigue aportando con el ViT-S, pero menos (+2.8) | sigue, +1.20 | ✔ |
| H13 | El ViT-S resiste mucho mejor el color degradado | sí: cae 7.49 frente a 11.43 | ✔ |

## Ampliación (variante − E11daS)

| # | Predicción | Medido | |
|---|---|---|---|
| A1 | E11daSc, completa: −1.6 [−3.6, +0.2]; «perjudica» (~60 %) | −2.79, «perjudica» | ✔ |
| A2 | E11daSc, cruda: −1.6 [−3.6, +0.2] | −3.30 | ✔ |
| A3 | E11daSc, 50 % aleatoria: −1.0 [−3.0, +1.0] | −7.62 | ✘ |
| A4 | E11daSc, sin: −1.2 [−3.2, +0.5] | −2.96 | ✔ |
| A5 | E11daSc, aporte de la profundidad: 0.4 menos [−0.6, +1.4] | 0.18 más (1.38 frente a 1.20) | ✔ |
| A6 | E11daSc, pico de memoria 1.9 GB [1.6, 2.3] | 2.05-2.13 GB | ✔ |
| A1 | E11daSu, completa: +0.3 [−0.4, +1.0]; «aporta» (~25 %) | +0.35, «no concluyente» | ✔ |
| A2 | E11daSu, cruda: −0.5 [−1.4, +0.3]; «perjudica» (~30 %) | +0.06, «no aporta» | ✔ |
| A3 | E11daSu, 50 % aleatoria: −1.0 [−2.6, +0.4] | −0.13 | ✔ |
| A4 | E11daSu, sin: +0.2 [−0.4, +0.8] | +0.60, «aporta» | ✔ |
| A5 | E11daSu, aporte de la profundidad: 0.1 más [−0.5, +0.7] | 0.24 menos (0.96) | ✔ |
| A6 | E11daSu, pico de memoria 2.6 GB [2.3, 3.2] | 2.52-2.67 GB | ✔ |
| A7 | E11daSu no reemplaza a E11daS (~80 %) | no reemplaza | ✔ |
| A8 | E11daSc no «perjudica»: se prefiere congelado (~35 %) | «perjudica» en las 5 | ✔ |
| A9 | Las 6 corridas, 3.0 h [2.6, 3.5] | 3 h 05 min | ✔ |

## Balance

- **E11daS: 12 de 17 dentro**, una fuera por 0.03 y cuatro fallos, todos en el mismo sentido: subestimé el color de
  DINOv3. Esperaba 53 sin profundidad y dio 57.31. De ahí salen también la validación, el 50 % aleatorio y el ruido
  de 50 cm. Escalé desde M2H-MX con la cifra de ADE20K y le resté 3 puntos por la receta; la receta no los costó.
- **E11daB2: 6 de 18.** Esperaba +2.0 sobre E11da y dio −1.27. Dos cosas que no preví:
  - una de las tres semillas no convergió (pérdida final 0.47 frente a 0.21; 46.63 de mIoU), y la lr elegida fue la
    más baja de mi lista;
  - con el color degradado es más frágil que el B1, sobre todo al ruido (2.97 con ruido fuerte), incluso en las dos
    semillas que entrenaron bien (Δ21 −1.49 y −2.86).
- **Ampliación: 14 de 15.** El fallo es el 50 % aleatorio de E11daSc (−7.62 frente a −1.0): congelar DINOv3 no solo
  cuesta precisión, también quita la tolerancia a la profundidad degradada.
- **Lo que cambia mi idea, según las señales que registré:** «A de E11daS de 1 punto o menos» casi se cumple (1.20,
  y 0.42 con la cruda). Con el color limpio, los rasgos de DINOv3 ya traen casi toda la geometría que daba la rama
  de profundidad.
