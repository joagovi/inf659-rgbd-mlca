# Predicciones para D-14: resultado

Contraste de `predicciones/D14_claude.md` (registradas el 2026-11-06, antes de pasar ninguna imagen por la red con
sus pesos) con lo medido ese mismo día, de 07:46 a 09:15 (`tools/evaluar_geminifusion.py`; salidas y registro en
`runs/externos/`, `d14.log`). Analizado el 2026-11-07. El equipo no dio predicción. Las predicciones originales no
se tocan. ✔ dentro del intervalo; ✘ fuera, o con el sentido del efecto equivocado; ≈ fuera por menos de 0.3 con el
sentido correcto. Caídas: frente a la completa de GeminiFusion en nuestro protocolo (57.66), salida «ens»; entre
corchetes, IC 95 % por remuestreo pareado de imágenes (B = 2000).

## La de la IA

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | Su test reconstruido, su evaluación, «ens»: 60.2 [60.0, 60.4]; criterio del port 60.2 ± 0.5 | 60.33: el port pasa el criterio | ✔ |
| H2 | Rama de color en su test: 59.6 [58.5, 60.3] | 60.02 | ✔ |
| H2 | Rama de profundidad en su test: 59.3 [58.0, 60.2] | 59.98 | ✔ |
| H2 | «ens» por encima de las dos ramas (~80 %) | 60.33 frente a 60.02 y 59.98 | ✔ |
| H3 | Cruda con nuestros datos y nuestro protocolo: 59.8 [59.0, 60.5] | 59.64 | ✔ |
| H4 | Completa − cruda: −0.6 [−1.8, +0.4] | −1.98 [−2.56, −1.40] | ≈ |
| H4 | La cruda por encima (~70 %) | sí | ✔ |
| H5 | Sin profundidad: −9 [−20, −3], o sea ~50 [39, 56] | −3.79 [−4.77, −2.92]: 53.87 | ✔ |
| H5 | Por encima de DFormer-T (25.43) (~90 %) | 53.87 | ✔ |
| H5 | Por debajo de E11d (47.43) (~35 %) | no, como era más probable según la predicción: +6.43 [+5.10, +7.79] | ✔ |
| H6 | 10 % aleatoria: −2.5 [−7, −0.5] | −3.25 [−4.20, −2.37] | ✔ |
| H6 | 30 % aleatoria: −6 [−14, −2] | −7.56 [−8.66, −6.53] | ✔ |
| H6 | 50 % aleatoria: −9 [−20, −3] | −8.42 [−9.59, −7.38] | ✔ |
| H6 | El 50 % cuesta tanto o más que «sin» (~50 %) | −8.42 frente a −3.79 | ✔ |
| H7 | Regiones 0.25: −0.2 [−1, +0.3] | −0.17 [−0.34, −0.01] | ✔ |
| H7 | Regiones 0.5: −0.6 [−2, 0] | −0.26 [−0.56, +0.01] | ✔ |
| H7 | Regiones 0.75: −1.5 [−4, −0.3] | −0.32 [−0.74, +0.13] | ✔ |
| H7 | Regiones 1: −3 [−7, −1] | −0.73 [−1.28, −0.17] | ≈ |
| H8 | Ruido de 10 cm: −1.5 [−4, −0.3] | −4.76 [−5.73, −3.88] | ✘ |
| H8 | Ruido de 20 cm: −3 [−8, −1] | −6.58 [−7.59, −5.63] | ✔ |
| H8 | Ruido de 50 cm: −7 [−15, −2.5] | −8.37 [−9.50, −7.33] | ✔ |
| H9 | GeminiFusion − E11d, completa: +8.0 [+6.5, +9.5] | +6.40 [+5.10, +7.69] | ≈ |
| H9 | GeminiFusion − E11d, cruda: +9.4 [+7.8, +11.0] | +9.23 [+8.02, +10.50] | ✔ |
| H9 | Por encima de E11d en completa, cruda, regiones 0.25-0.75 y ruido de 10 y 20 cm (~85 %) | en las 13 condiciones, con el IC sin el 0 | ✔ |
| H10 | GeminiFusion − DFormerv2-L, completa: +1.3 [+0.1, +2.5] | −0.27 [−1.36, +0.77] | ✘ |
| H10 | GeminiFusion − DFormerv2-L, cruda: +1.9 [+0.7, +3.1] | +1.74 [+0.66, +2.80] | ✔ |
| H10 | Por encima de DFormerv2-L en las dos (~80 %) | solo con la cruda; con la completa, empate | ✘ |
| H10 | Por debajo de DFormerv2-L sin profundidad y con el 50 % aleatorio (~85 %) | −3.99 [−5.09, −2.92] y −8.64 [−9.82, −7.53] | ✔ |
| H11 | Aporte de la profundidad (cruda − sin): +10 [+3, +21] | +5.77 [+4.87, +6.78] | ✔ |
| H11 | Mayor que el de E11d (+2.98) y que el de DFormerv2-L (+0.05) (~85 %) | sí | ✔ |
| H12 | Costo: 1.5 h [1.2, 2.0] | 1 h 29 min (validación 17 min; 13 condiciones 71 min) | ✔ |
| H12 | Pico de memoria ≤ 3.5 GB en la GPU (~90 %) | no se registró | — |
| H13 | Con la profundidad del sensor, el mejor maestro disponible: ~2 puntos sobre DFormerv2-L y ~9 sobre E11d; sin profundidad o con huecos sueltos, por debajo de DFormerv2-L | +1.74 y +9.23 con la cruda; por debajo de DFormerv2-L sin profundidad, con huecos sueltos y con ruido | ✔ |
| H13 | Destilar con dos maestros según haya profundidad o no: GeminiFusion con ella, DFormerv2-L sin ella, o la media | Razonamiento equivocado, corregido el 2026-11-06 en D-15: al destilar, el maestro ve siempre la entrada limpia | ✘ |

**Balance:** 26 ✔, 3 ≈, 4 ✘ (33 predicciones con intervalo o umbral; el pico de memoria no se registró). No se dio
ninguna de las señales que, según `D14_claude.md`, harían cambiar de idea: H1 se cumple; sin profundidad pierde 3.79,
no menos de 2; la completa queda 1.98 por debajo de la cruda, no por encima; con la cruda supera a DFormerv2-L.

## Qué se sostuvo y qué no

- **Se sostuvo el port y todo lo que dependía de la profundidad cruda** (H1-H3, H9 y H10 con la cruda, H11). Con su
  test reconstruido desde nuestro .mat da 60.33, el 60.2 publicado. Las ramas por separado dan 60.02 (color) y 59.98
  (profundidad), y su promedio suma 0.3 sobre la mejor. Con nuestros datos y la cruda pierde 0.69 (59.64).
  Probablemente por la geometría: su recorte de 468×625 estirado frente a nuestro cuadro de 480×640, y su profundidad
  desfasada hasta ~8 píxeles del color, la nuestra alineada. No se aisló.
- **Con la cruda es el mejor modelo medido en nuestro protocolo:** +1.74 [+0.66, +2.80] sobre DFormerv2-L, +9.23
  sobre E11d y +8.25 [+7.06, +9.55] sobre E11r, el nuestro entrenado con la cruda.
- **Con la rellenada pierde 2 puntos (H4 ≈).** Se entrenó con la cruda, y para él la rellenada es un cambio de
  entrada. Esperaba −0.6 y fueron −1.98 [−2.56, −1.40]: con la rellenada empata con DFormerv2-L (−0.27 [−1.36, +0.77]).
  Es el patrón de D-08, donde E11d pierde 0.85 con la cruda y E11r 0.76 con la rellenada, pero más fuerte, porque
  GeminiFusion usa más la profundidad.
- **Usa la profundidad más que cualquier otro modelo medido, y por eso es el más frágil.** La profundidad le suma
  +5.77 [+4.87, +6.78] (cruda − sin); a E11d, +2.98, y a DFormerv2-L, +0.05. Pero el ruido y los huecos sueltos le
  cuestan más que quedarse sin ella:
  - con ruido de 10 cm da 52.90, por debajo de «sin» (53.87; diferencia +0.97 [+0.04, +1.89]);
  - con el 30 % aleatorio, 50.10, 3.77 [2.85, 4.74] por debajo de «sin».

  E11d, en cambio, con ruido de 10 cm sigue por encima de su «sin» (50.04 frente a 47.43).
- **Lo que no vi venir: el ruido de 10 cm (H8 ✘).** Esperaba −1.5 y fueron −4.76 [−5.73, −3.88].
  - Una lectura posible, no comprobada: la profundidad entra como imagen por el mismo Swin-L que el color, en parches
    de 4×4. Un ruido gaussiano independiente por píxel es una textura de alta frecuencia que nunca vio, porque los
    huecos de la cruda son regiones contiguas, no ruido.
  - En la misma línea, los rectángulos casi no le cuestan: de −0.17 a −0.73 frente a la completa. Con severidad 1,
    menos de lo predicho (H7 ≈).
- **Frente a DFormerv2-L (H10):**
  - gana solo con la cruda;
  - empata con la completa y con los rectángulos;
  - pierde sin profundidad (−3.99), con huecos sueltos (−3.52 a −8.64) y con ruido (−5.02 a −8.60), porque
    DFormerv2-L casi no usa la profundidad (D-11).
- **Frente a E11d (H9):** por encima en las 13 condiciones, con el IC sin el 0. La menor diferencia es con ruido de
  50 cm (+1.87 [+0.48, +3.20]). La brecha se achica con el ruido y los huecos sueltos, al revés que con DFormerv2-L.
- **La segunda parte de H13 se retira: los dos maestros.** La predicción razonaba como si el maestro tuviera que
  funcionar con la profundidad degradada. Al destilar no es así: el maestro ve la entrada limpia (para GeminiFusion,
  la cruda: 59.64) y las degradaciones solo las recibe el alumno. Su fragilidad no lo descarta como maestro. Si un
  segundo maestro aporta se decide por la calidad de las etiquetas, no por la robustez. Es la H6 de D-15: el promedio
  de las probabilidades de GeminiFusion con la cruda y M2H-MX-L, frente a M2H-MX-L solo.

## Qué no se probó

- El pico de memoria en la GPU, que no se registró (H12).
- Un solo checkpoint, elegido mirando el test (~60 evaluaciones): su 60.2 y nuestras cifras lo favorecen un poco. El
  IC remuestrea imágenes, sin la variación entre entrenamientos.
- Su profundidad desfasada como en su entrenamiento: en nuestro protocolo va alineada, y eso podría explicar parte de
  los 0.69 perdidos.
- Otra codificación de «sin profundidad»: se probó toda en 0, su convención de huecos, y no una constante como la
  profundidad media.
- El ruido real del sensor. El del protocolo es gaussiano e independiente por píxel (D-02, provisional); el de una
  cámara estéreo crece con la distancia y está correlacionado en el espacio. Esta sensibilidad no dice cuánto perdería
  con el ruido real de la D455.
- Comparaciones con la misma precisión: GeminiFusion se evaluó en fp32 y los nuestros en bf16.
- Nada de esto habla de los surcos: es NYUv2. Tampoco es un modelo para el robot (369 M, ~0.48 s por imagen en la
  4060).
