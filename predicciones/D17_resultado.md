# Predicciones para D-17: resultado

Contraste de `predicciones/D17_claude.md` (registradas el 2026-11-08, antes de pasar ninguna imagen degradada por los
modelos) con lo medido (`tools/cola_d17.sh`; registro en `runs/rgbd/cola_d17.log`).
- La condición limpia, que era la comprobación, se evaluó el 2026-11-08 y tardó 9.6 min.
- Las 21 condiciones degradadas corrieron del 2026-11-08 a las 23:42 al 2026-11-09 a las 00:28: 45 min.

Analizado el 2026-11-09. El equipo no dio predicción. Las predicciones originales no se tocan. Hay cifras que no
salen de `evaluar_color_d17.py --analizar`: el rescate, la comparación con solo profundidad y el desglose por clase.
Las calcula `tools/diagnostico_d17.py` (`runs/rgbd/diagnostico_d17.json`). Son exploratorias: no estaban en el
criterio registrado.

Leyenda:
- ✔ dentro del intervalo;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto;
- — no se puede decidir.

Cifras: mIoU, media de 3 semillas. DD = [completa − sin](color degradado) − [completa − sin](color limpio). IC por
remuestreo pareado de imágenes (B = 4000). Las predicciones daban intervalos de ~80 %.

## La de la IA

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | Con el color limpio, los 9 por_imagen.npz de E11d idénticos y E1u a < 0.02 (~90 %) | 9 de 9 idénticos; E1u igual (diferencia 0.0000) | ✔ |
| H2 | Caída de E11d sin profundidad, severidad media: oscuro 6 [2, 12] | 4.62 | ✔ |
| H2 | ruido 20 [10, 32] | 27.18 | ✔ |
| H2 | poca_luz 26 [14, 38] | 25.47 | ✔ |
| H2 | brillo 5 [1.5, 11] | 5.68 | ✔ |
| H2 | contraste 12 [5, 24] | 17.64 | ✔ |
| H2 | movimiento 14 [6, 25] | 28.43 | ✘ |
| H2 | sombras 3 [1, 6] | 2.86 | ✔ |
| H3 | DD de la completa, severidad media: oscuro +1.5 [+0.3, +3.5] | +1.34 | ✔ |
| H3 | ruido +4 [+1, +8] | +5.80 | ✔ |
| H3 | poca_luz +5 [+1.5, +10] | +5.24 | ✔ |
| H3 | brillo +1.0 [−0.2, +2.5] | +1.79 | ✔ |
| H3 | contraste +3 [+0.8, +7] | +4.53 | ✔ |
| H3 | movimiento +3 [+0.8, +6] | +6.64 | ✘ |
| H3 | sombras +0.6 [−0.1, +1.8] | +0.74 | ✔ |
| H4 | «Aporta más» en 4 a 6 de 7; brillo y sombras, «no concluyente» | 7 de 7 «aporta más», también brillo y sombras | ✘ |
| H4 | Ningún «aporta menos» (~85 %) | ninguno | ✔ |
| H5 | DD positiva en 7 de 7 (~70 %) | 7 de 7 | ✔ |
| H5 | En al menos 6 de 7 (~90 %) | 7 | ✔ |
| H6 | DD(fuerte) > DD(leve) en al menos 5 de 7 | 7 de 7 | ✔ |
| H6 | DD(fuerte) ≥ DD(media) solo en 3 a 5 de 7 | 3 (oscuro, brillo y sombras); baja en ruido, poca_luz, contraste y movimiento | ✔ |
| H7 | La peor de las 21 condiciones, con la completa: 18 [8, 30] | 11.41 (contraste fuerte) | ✔ |
| H7 | Por debajo de E0d, 31.06 (~75 %) | sí; en 7 de las 21 queda por debajo o empata (ver abajo) | ✔ |
| H8 | DD de la cruda (cruda − sin) con el mismo signo que la de la completa, en las 7 | 7 de 7 | ✔ |
| H8 | Tamaño ≈ 0.8 × el de la completa [0.5, 1.1] | 1.00 en conjunto (suma de las 7); por degradación, de 0.71 (contraste) a 1.13 (ruido) | ✔ |
| H9 | E1u frente a E11d sin profundidad: caídas a menos de 2 puntos en al menos 5 de 7 | 7 de 7; la mayor diferencia, 0.62 (ruido) | ✔ |
| H10 | Se justifica D-18 (E11d con aumento de color) (~80 %) | sí, con la regla de `DECISIONES.md` | ✔ |

**Balance:** 24 ✔ y 3 ✘ en 27 predicciones decidibles.
- De los 14 intervalos de H2 y H3, 12 contienen el valor medido. Con intervalos de ~80 % se esperaban unos 11.
- **Los dos ✘ de movimiento tienen la misma causa: subestimé el desenfoque.** Los parámetros de ImageNet-C, escalados
  de 224 a 480 px, dan en la severidad media un radio de 32 px y una σ de 17 px. Es la degradación que más tumba la
  media: 28.4 puntos sin profundidad, más que el ruido (27.2).
- **H4 falló por la precisión, no por el efecto.** Con 654 imágenes pareadas y 3 semillas, el IC de Holm de la DD
  mide entre ±0.3 y ±1.0. Hasta la DD de sombras (+0.74) excluye el 0, y las 3 semillas van en el mismo sentido.
  Supuse que los efectos de menos de un punto quedarían «no concluyentes».
- **La razón que di para la cruda estaba mal.** Esperaba que aportara algo menos que la completa, por sus huecos.
  Aporta lo mismo: con ruido, poca luz o movimiento, la cruda y la completa casi empatan. Con ruido medio dan 29.81 y
  29.89; con el color limpio, 50.41 y 51.26.
- De las señales que, según `D17_claude.md`, harían cambiar de idea, no se dio ninguna: la DD es positiva en todas y
  ninguna sale «aporta menos».

## Qué se sostuvo y qué no

- **La profundidad aporta más cuando el color empeora, en las 7 degradaciones (severidad media, Holm sobre 7):**

  | degradación | caída sin profundidad | DD | IC (Holm) | semillas |
  |---|---|---|---|---|
  | oscuro | 4.62 | +1.34 | [+0.69, +2.07] | +1.48 / +1.30 / +1.25 |
  | ruido | 27.18 | +5.80 | [+4.76, +6.82] | +6.02 / +6.41 / +4.97 |
  | poca_luz | 25.47 | +5.24 | [+4.20, +6.24] | +5.34 / +5.92 / +4.47 |
  | brillo | 5.68 | +1.79 | [+1.18, +2.44] | +1.92 / +1.86 / +1.60 |
  | contraste | 17.64 | +4.53 | [+3.65, +5.41] | +5.11 / +4.62 / +3.85 |
  | movimiento | 28.43 | +6.64 | [+5.65, +7.64] | +7.29 / +6.82 / +5.80 |
  | sombras | 2.86 | +0.74 | [+0.40, +1.07] | +0.61 / +0.91 / +0.69 |

  Las 7 salen «aporta más», con p de Holm < 0.001: ninguno de los 4000 remuestreos cruza el 0. El aporte de la
  profundidad (completa − sin) pasa de 3.83 con el color limpio a entre 4.57 (sombras) y 10.46 (movimiento).
- **Rescata una parte estable de lo que pierde el color (H2, H3 y el «Por qué»).** Con severidad leve y media, la DD
  es el 21-35 % de la caída sin profundidad, en las 7 degradaciones. Lo había anticipado como 0.2-0.3 × la caída.
  - En la severidad fuerte sigue así para oscuro, brillo y sombras (23, 27 y 30 %).
  - Para las degradaciones que destruyen la imagen, baja: ruido 13 %, poca luz 13 %, contraste 8 % y movimiento 14 %.
    Es lo que hace que la DD deje de crecer de media a fuerte (H6).
  - Con ruido medio, la completa conserva el 58 % de su mIoU limpio; sin profundidad, el 43 %.
- **Pero E11d no sabe quedarse solo con la profundidad (H7).** Se compara con los modelos solo de profundidad, que
  no miran el color: E0d con la completa (31.06) y E0dr con la cruda (30.60). Remuestreo pareado de imágenes, media de
  3 semillas de cada uno, IC 95 %.

  | color | E11d completa − E0d | E11d cruda − E0dr |
  |---|---|---|
  | ruido medio | −1.17 [−2.38, +0.04] | −0.79 [−1.93, +0.42] |
  | poca luz media | −0.02 [−1.17, +1.14] | −0.03 [−1.20, +1.18] |
  | movimiento medio | −1.59 [−2.76, −0.42] | −1.44 [−2.65, −0.22] |
  | ruido fuerte | −14.42 [−15.55, −13.25] | −13.87 [−15.03, −12.68] |
  | poca luz fuerte | −11.74 [−12.96, −10.50] | −11.39 [−12.58, −10.15] |
  | contraste fuerte | −19.65 [−20.69, −18.52] | −19.87 [−20.91, −18.74] |
  | movimiento fuerte | −11.21 [−12.38, −10.03] | −10.74 [−11.92, −9.51] |

  - En 5 de las 21 condiciones queda por debajo, con el IC sin el 0, y en 2 empata. En las otras 14 queda por encima.
  - Con el color destruido, un modelo entrenado solo con la profundidad lo haría mejor: hasta 19.7 puntos más.
  - Es lo que esperaba: E11d se entrenó con el color siempre limpio, y el dropout quitaba la profundidad, nunca el
    color. Sus rasgos de color degradados siguen sumando, y tapan lo que la profundidad sí distingue.
- **Por clase, la profundidad rescata lo que ella sola sabe segmentar.** Se toma la DD por clase, media de las 7
  degradaciones con severidad media.
  - Es positiva en 37 de 40 clases (mediana +3.10).
  - Sigue a la IoU de E0d por clase: Spearman +0.84 (p < 0.001, 10 000 permutaciones).
  - Por tercios de la IoU de E0d (10.5 / 27.9 / 53.0), la DD media es +1.12 / +3.06 / +6.76.
  - No sigue al aporte con el color limpio: Spearman +0.22 (p = 0.18).
  - Las mayores son persona +10.1, lavabo +9.5, inodoro +9.2, encimera +8.3, silla +7.8 y suelo +7.1. El suelo pasa
    de 88.1 / 83.4 (completa / sin) con el color limpio a 82.7 / 71.0 con las degradaciones medias.
  - Las únicas negativas son bolso −1.2, estantes −0.6 y pizarra blanca −0.2: clases que la profundidad sola casi no
    segmenta (IoU de E0d < 10).
  - Para el robot, sugiere que la profundidad ayudará donde la clase la define la geometría, como el surco frente a la
    cama. Es una hipótesis: aquí son interiores de NYUv2.
- **El modo sin profundidad de E11d se comporta como un modelo solo de color (H9).** Las caídas de E11d sin
  profundidad y de E1u difieren a lo más en 0.62 puntos (ruido). Comparado con E1u, el aumento del aporte (E11d
  completa − E1u, descriptivo) es casi el mismo: de +1.10 (sombras) a +7.06 (movimiento) en la severidad media. La DD
  no sale de un modo «sin» debilitado.
- **No depende de la colorización de la completa (H8).** La completa se rellenó con la colorización de Levin et al.,
  que usa la imagen en color limpia (D-09). Podría llevar algo de ese color al test degradado. La cruda no lleva nada,
  y su DD es la misma: 1.00 veces la de la completa en conjunto.
- **Cuadra con la literatura.** Con γ = 2 (oscuro medio), E11d con la completa pierde 3.28. Está dentro de lo que
  pierden los RGB-D en [Bui y Alexis (2024)](https://arxiv.org/abs/2409.15117): de 2.4 a 3.6. Ellos no miden ningún
  modelo sin profundidad. El mismo E11d sin profundidad pierde 4.62, y E1u 4.64.
- **Lo exploratorio de antes de las predicciones va en el mismo sentido.** Por quintos de brillo del test limpio, el
  aporte era +1.04 [−0.49, +2.81] mayor en el más oscuro. Con el oscurecimiento sintético, la DD es +0.54 / +1.34 /
  +2.78 en las tres severidades.
- **Costo.** Cada condición del color tardó 1.7-1.9 min en evaluar las 6 corridas, más 6-47 s en degradar las 654
  imágenes. Las 21 degradadas tardaron 45 min. Estimé ~3.5 h a partir de la condición limpia, que tardó 9.6 min. En
  adelante, la estimación sale de al menos dos condiciones.

## Qué no se probó

- **La profundidad siempre limpia.** Es el caso favorable: falla el color y la profundidad no. En el campo, algunas
  de estas degradaciones también tocan la profundidad del D455. El movimiento desenfoca el par estéreo, y el sol
  directo puede lavar el patrón infrarrojo que proyecta, aunque el estéreo sigue funcionando con la textura de la
  escena. En la oscuridad, el estéreo activo sigue midiendo.
- **Degradaciones sintéticas sobre NYUv2 (interiores, 40 clases).** Nada de esto habla todavía de surcos.
- **Severidades.** El desenfoque de movimiento medio (radio de 32 px) es fuerte para una cámara de obturador global
  con luz de día.
- **Solo E11d y E1u.** No se evaluó E11r (entrenado con la cruda), ni DFormer, GeminiFusion o M2H-MX-L. Con M2H-MX-L
  (solo color, 66.05) se vería si un modelo de color mucho más grande resiste mejor que E11d con profundidad. Con
  0.64 s por imagen, serían ~2.5 h.
- **Entrenar para el color degradado** (aumento de color, dropout del color): es D-18.
