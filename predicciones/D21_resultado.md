# Predicciones para D-21: resultado

Contraste de `predicciones/D21_claude.md` (registradas el 2026-11-14, antes de correr nada) con lo medido
(`tools/cola_d21.sh`; registro en `runs/rgbd/cola_d21.log`). La cola corrió el 2026-11-14 de 15:59 a 19:30:
- diagnósticos de bordes y de resolución, de 15:59 a 16:20;
- E1aS, de 16:20 a 19:08;
- color degradado de E1aS y análisis, de 19:09 a 19:30.

Analizado el 2026-11-15. El equipo no dio predicción. Las predicciones originales no se tocan. Las cifras salen de
`runs/rgbd/criterio_d21_profundidad.txt`, `runs/rgbd/criterio_d21_color.txt` y `runs/rgbd/diagnostico_d21.txt`.

Leyenda:
- ✔ dentro del intervalo, o lo más probable según la predicción;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto.

Cifras: mIoU en el test, media de 3 semillas. Las predicciones daban intervalos de ~80 %.

## P1 · E1aS

| # | Predicción | Medido | |
|---|---|---|---|
| S1 | lr: 1e-3 (~60 %), 3e-4 (~25 %), 3e-3 (~15 %) | 1e-2, tras barrer 5 | ✘ |
| S1 | Validación 55.8 [54.5, 57.0] | 55.13 | ✔ |
| S2 | E1aS en el test: 57.4 [56.3, 58.4] | 55.95 | ✘ |
| S3 | E11daS − E1aS, completa: +1.1 [+0.2, +2.0]; «aporta» (~60 %) | +2.56, «aporta» | ✘ (el veredicto, ✔) |
| S3 | E11daS − E1aS, cruda: +0.3 [−0.6, +1.2]; «aporta» (~25 %) | +1.78, «aporta» | ✘ |
| S3 | E11daS sin profundidad − E1aS: −0.1 [−0.9, +0.7]; «perjudica» (~15 %) | +1.36, «aporta» | ✘ |
| S4 | E11daSr − E1aS, cruda: +1.0 [+0.1, +1.9]; «aporta» (~55 %) | +2.44, «aporta» | ✘ (el veredicto, ✔) |
| S5 | Media de las 21 de E1aS: 48.2 [46.3, 50.0] | 46.79 | ✔ |
| S5 | Δ21, E11daS con la completa: +2.8 [+1.2, +4.5]; «aporta» (~90 %) | +4.23, «aporta» | ✔ |
| S5 | Δ21, E11daSr con la cruda: +2.7 [+1.1, +4.4]; «aporta» (~90 %) | +4.17, «aporta» | ✔ |
| S6 | La peor de las 21 en E1aS: 24 [20, 28] | 23.00 | ✔ |
| S7 | Paso 3 de la cola: 2 h 15 min [1 h 55, 2 h 50] | 2 h 48 min | ✔ |

## P2 · Borde o interior, medida o hueco

| # | Predicción | Medido | |
|---|---|---|---|
| B1 | mIoU sin profundidad en el borde: E11daS 38 [32, 45]; E11da 30 [24, 37]; E11daSr como E11daS | 44.23; 35.76; 44.27 | ✔ ✔ ✔ |
| B1 | Ídem en el interior: E11daS 64 [60, 68]; E11da 53 [49, 57]; E11daSr como E11daS | 61.10; 51.16; 61.35 | ✔ ✔ ✔ |
| B2 | Aporte de la completa en el borde: E11daS +0.7 [0.0, +1.5]; E11da +2.8 [+1.6, +4.0] | +1.53; +3.34 | ≈ ✔ |
| B2 | Ídem en el interior: E11daS +1.4 [+0.6, +2.3]; E11da +4.6 [+3.4, +5.8] | +1.09; +4.25 | ✔ ✔ |
| B3 | Contraste interior − borde, E11daS: +0.7 [−0.2, +1.6] | −0.44 [−0.81, −0.01] | ✘ |
| B3 | Ídem, E11da: +1.8 [+0.4, +3.2]; IC sin el 0 (~75 %) | +0.90 [+0.38, +1.46] | ✔ |
| B3 | Ídem, E11daSr con la cruda: +0.5 [−0.4, +1.4] | −0.66 [−1.00, −0.24] | ✘ |
| B4 | Aporte de la cruda con medida: E11daS +0.9 [+0.2, +1.7]; E11da +3.6 [+2.4, +4.8]; E11daSr +1.1 [+0.3, +1.9] | +0.80; +4.04; +1.15 | ✔ ✔ ✔ |
| B4 | Ídem en los huecos: E11daS −0.6 [−1.8, +0.5]; E11da +0.8 [−0.8, +2.4]; E11daSr +0.4 [−0.6, +1.4] | −0.47; +0.80; +0.32 | ✔ ✔ ✔ |
| B5 | Contraste medida − hueco con la cruda: E11daS +1.5 [+0.2, +2.9]; E11da +2.8 [+1.0, +4.6]; E11daSr +0.7 [−0.5, +1.9] | +1.27; +3.24; +0.83 | ✔ ✔ ✔ |
| B6 | En ningún grupo la profundidad perjudica con el IC sin el 0, salvo quizá la cruda en los huecos (los tres modelos) | en ninguno, tampoco en los huecos | ✔ ✔ ✔ |

## P3 · Resolución

| # | Predicción | Medido | |
|---|---|---|---|
| R1 | ×1.2: E11daS completa +0.5 [−0.2, +1.2]; E11daSr cruda +0.4 [−0.3, +1.1] | +0.06; +0.16 | ✔ ✔ |
| R1 | ×1.4: +0.2 [−0.9, +1.2]; 0.0 [−1.1, +1.0] | −0.33; −0.30 | ✔ ✔ |
| R2 | Volteo: +0.4 [+0.1, +0.7] en los dos | +0.34; +0.45 | ✔ ✔ |
| R3 | Las 3 escalas: +0.9 [+0.3, +1.6]; +0.8 [+0.2, +1.5] | +0.65; +0.67 | ✔ ✔ |
| R4 | Sin profundidad, ×1.2: +0.6 [−0.1, +1.3] en los dos | −0.01; −0.08 | ✔ ✔ |
| R5 | El aporte de la profundidad baja al ampliar (~60 %), en los dos | sube: de 1.20 a 1.70 y de 0.89 a 1.21 | ✘ ✘ |
| R6 | Ninguna escala sola gana más de 1 punto (~75 %) | ninguna | ✔ |
| R7 | Las dos comprobaciones reproducen lo guardado, exactas (~90 %) | sí, en las 15 corridas | ✔ |
| R8 | Pasos 1 y 2 de la cola: 35 min [25, 55] | 21 min | ✘ |

## Balance

- **40 de 52 dentro, 1 fuera por 0.03 y 11 fallos.** Por bloque: P1, 6 de 12; P2, 22 de 25; P3, 12 de 15.
- **Los seis fallos de P1 son uno solo: esperaba que E1aS quedara donde E11daS sin profundidad** (57.4), como pasó
  con EfficientViT-B1 (E1u 47.31 y E11d sin profundidad 47.43). Quedó 1.36 por debajo. De ahí salen los tres
  contrastes con el color limpio, que subestimé en 1.4 a 1.5 puntos, y la lr. Acerté los veredictos («aporta») y lo
  del color degradado.
  - Mi argumento era «E11daS ya casi no depende de la profundidad, así que hay poco que recuperar». Confundía lo que
    se pierde al quitar la profundidad con lo que aporta: parte de su efecto ocurre al entrenar.
  - Era la primera señal que registré para cambiar de idea, pero en el sentido contrario: escribí «E1aS por encima de
    E11daS» y salió claramente por debajo.
- **En P2 fallé el signo del contraste interior − borde en los dos modelos con DINOv3.** Extrapolé de E11da, donde sí
  acerté (+0.90), y de la correlación por clase (−0.22), que no era significativa. Con DINOv3 la profundidad ayuda
  tanto o más en el borde. Es la segunda señal que registré: «convendría llevar la profundidad a más resolución».
- **En P3 acerté las magnitudes y fallé una dirección:** al ampliar, el aporte de la profundidad sube, porque el
  modelo sin profundidad es el que más pierde.
- **Lo demás salió como esperaba:** dónde mide el sensor importa más que el borde, el volteo y las tres escalas dan
  lo que dieron en los DFormer, y ninguna escala sola gana un punto.
