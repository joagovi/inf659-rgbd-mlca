# Predicciones de la IA (Claude) para D-14

**Registradas:** 2026-11-06, antes de pasar ninguna imagen por GeminiFusion con sus pesos. Los pesos solo se cargaron
(prueba de carga estricta); el tiempo y la memoria se midieron con pesos aleatorios.
**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo; el equipo puede agregar la suya
antes de ver resultados.

**Qué se sabía:** todo D-01 a D-13 y lo que muestra su código (D-14 en `DECISIONES.md`).
- GeminiFusion Swin-L-384 publica 60.2 en NYUv2 (README del repositorio): una escala sin volteo, en su test de
  468×625 estirado a 480×672. Su checkpoint es el mejor de ~60 evaluaciones en el test.
- Se entrenó con la profundidad **cruda** (× 5000 / 255, con 0 en los huecos), desalineada unos píxeles en los bordes.
- Tiene 369.2 M de parámetros. La mezcla final es el promedio de las dos ramas: alpha nunca se entrenó.
- DFormerv2-L (D-11): completa 57.93, cruda 57.91, sin profundidad 57.86; no usa la profundidad.
- DFormer-T (D-10, entrenado con la rellenada): completa 51.56, cruda 46.66, sin 25.43, 50 % aleatoria 28.81.
- E11d: completa 51.26, cruda 50.41, 50 % aleatoria 45.48, regiones 1.0 48.31, sin 47.43, ruido de 50 cm 47.43.
  E11r (entrenado con la cruda): completa 50.63, cruda 51.39.
- En DeLiVER, un GeminiFusion entrenado con la profundidad completa baja de 66.93 a 44.42 con el 25 % de la
  profundidad en 0, y a 15.8 sin ella ([Liao et al.](https://arxiv.org/abs/2503.18445)).

Cifras: mIoU en el test (654 imágenes), salida «ens», una escala sin volteo; entre corchetes, intervalo de ~80 %.
Las diferencias son respecto de la completa de GeminiFusion en nuestro protocolo, salvo donde se dice.

## Por qué

- **Los huecos en 0 son parte de su entrenamiento.** Con la cruda vio en cada imagen un ~20-25 % de píxeles en 0, en
  regiones contiguas: bordes, superficies oscuras o lejanas, el marco del Kinect. Las degradaciones con regiones se
  parecen a eso; los huecos sueltos al azar y el ruido, no.
- **Sin profundidad, la rama de profundidad recibe una constante,** como si un hueco cubriera la imagen. En cada
  bloque sus tokens atienden a los de color, así que esa rama no queda vacía. Espero una caída grande, pero lejos del
  colapso de DFormer-T, que nunca vio huecos.
- **Con huecos sueltos al azar,** casi todos los parches de 4×4 del tallo mezclan valores con ceros. En su
  entrenamiento eso solo pasa en los bordes de los huecos, así que espero que sea la degradación que más le cueste.
- **Su ventaja sobre E11d es sobre todo de color, como la de DFormerv2-L,** pero GeminiFusion sí usa la profundidad:
  la mete como imagen y la fusiona en los 24 bloques.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| H1 | Validación del port: su test reconstruido, su evaluación, «ens» | 60.2 [60.0, 60.4]. Si queda fuera de 60.2 ± 0.5, no se reporta ninguna condición hasta encontrar la diferencia |
| H2 | Las dos ramas en su test | color 59.6 [58.5, 60.3], profundidad 59.3 [58.0, 60.2]; «ens» por encima de las dos (~80 %) |
| H3 | Cruda con nuestros datos y nuestro protocolo (480×640 alineado, bilineal) | 59.8 [59.0, 60.5] |
| H4 | Completa − cruda, en nuestro protocolo | −0.6 [−1.8, +0.4]; la cruda por encima (~70 %) |
| H5 | Sin profundidad | −9 [−20, −3], o sea ~50 [39, 56]; por encima de DFormer-T (25.43) (~90 %); por debajo de E11d (47.43) (~35 %) |
| H6 | Huecos aleatorios del 10 / 30 / 50 % | −2.5 [−7, −0.5] / −6 [−14, −2] / −9 [−20, −3]; el 50 % cuesta tanto o más que «sin» (~50 %) |
| H7 | Regiones de severidad 0.25 / 0.5 / 0.75 / 1 | −0.2 [−1, +0.3] / −0.6 [−2, 0] / −1.5 [−4, −0.3] / −3 [−7, −1] |
| H8 | Ruido de 10 / 20 / 50 cm | −1.5 [−4, −0.3] / −3 [−8, −1] / −7 [−15, −2.5] |
| H9 | GeminiFusion − E11d, remuestreo pareado | completa +8.0 [+6.5, +9.5], cruda +9.4 [+7.8, +11.0]; por encima de E11d en completa, cruda, regiones 0.25-0.75 y ruido de 10 y 20 cm (~85 %) |
| H10 | GeminiFusion − DFormerv2-L, remuestreo pareado | completa +1.3 [+0.1, +2.5], cruda +1.9 [+0.7, +3.1]; por encima en las dos (~80 %); por debajo sin profundidad y con el 50 % aleatorio (~85 %) |
| H11 | Aporte de la profundidad (cruda − sin) | +10 [+3, +21]; mayor que el de E11d (+2.98) y que el de DFormerv2-L (+0.05) (~85 %) |
| H12 | Costo | 1.5 h [1.2, 2.0] en total; pico de memoria ≤ 3.5 GB en la GPU (~90 %) |
| H13 | Conclusión | Con la profundidad del sensor, GeminiFusion es el mejor maestro disponible: ~2 puntos sobre DFormerv2-L y ~9 sobre E11d. Pero depende de la profundidad: sin ella o con huecos sueltos cae por debajo de DFormerv2-L. Para destilar hacia un alumno que tiene que funcionar con y sin profundidad, conviene usar los dos maestros: GeminiFusion cuando hay profundidad y DFormerv2-L cuando falta, o la media de sus probabilidades |

Me haría cambiar de idea:
- H1 no se cumple tras revisar el port.
- Sin profundidad pierde menos de 2 puntos: usaría la profundidad tan poco como DFormerv2-L.
- La completa supera a la cruda por más de 1 punto: habría aprendido a tratar los ceros como ruido, no como «sin
  dato».
- No supera a DFormerv2-L con la cruda: entonces el maestro es DFormerv2-L, que además no depende de la
  profundidad.
