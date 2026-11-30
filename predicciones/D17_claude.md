# Predicciones de la IA (Claude) para D-17

**Registradas:** 2026-11-08, antes de pasar ninguna imagen degradada por los modelos. Las únicas imágenes degradadas
que se vieron fueron dos hojas de muestra, sin modelos, para revisar que las severidades fueran razonables.

**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo. Si el equipo da la suya, irá en
`predicciones/D17_equipo.md`.

**Qué se sabía:** todo D-01 a D-16.
- E11d, media de 3 semillas:
  - completa 51.26;
  - cruda 50.41;
  - sin profundidad 47.43;
  - aporte de la profundidad (completa − sin): 3.83.
- E1u (solo color): 47.31.
- E0d, solo profundidad con DeFM congelado (D-09): 31.06.
- Ningún modelo vio aumento de color al entrenar (solo escala, recorte y volteo). EfficientViT-B1 se preentrenó en
  ImageNet y ADE20K.
- **Exploratorio, ya visto** con los por_imagen.npz de D-07: por quintos de brillo del test, el aporte de la
  profundidad va de +4.41 en el más oscuro a +3.37 en el más claro. La diferencia es +1.04 [−0.49, +2.81].
- **Literatura:**
  - [Bui y Alexis (2024)](https://arxiv.org/abs/2409.15117) oscurecen NYUv2 con γ = 2. Los RGB-D pierden 2.4-3.6
    puntos (CMX 54.1 → 50.6; DFormer-L 57.2 → 53.6), pero no evalúan ningún modelo solo de color.
  - En DeLiVER (sintético, con profundidad ideal), con subexposición un RGB-D da 58.71 y un modelo solo de color,
    37.44 ([CMNeXt](https://arxiv.org/abs/2303.01480)). Son modelos distintos.

**D-17** = los modelos ya entrenados, sobre el test con el color degradado. Son 7 degradaciones con 3 severidades
cada una, y la profundidad no cambia (ver `DECISIONES.md`). Cifras: mIoU, media de 3 semillas. «Caída» es el mIoU
con el color limpio menos el mIoU con el degradado. DD es el aporte de la profundidad con el color degradado menos el
aporte con el limpio. Entre corchetes, intervalo de ~80 %.

## Por qué

- **La suma de E11d deja que la profundidad desempate.** Cuando el color pierde confianza en un píxel, el término de
  la profundidad, que no cambia, pesa más en la decisión. Por eso espero DD > 0 casi siempre. Espero además que crezca
  con lo que cae el color: DD ≈ 0.2-0.3 × la caída de «sin».
- **Pero E11d no sabe quedarse solo con la profundidad.**
  - Se entrenó con el color siempre limpio; el dropout quitaba la profundidad, nunca el color.
  - Con el color destruido, sus rasgos de color no se anulan: siguen sumando rasgos equivocados.
  - Por eso espero que, con el color destruido, E11d quede por debajo de lo que logra la profundidad sola (E0d, 31.06),
    y que en lo más fuerte DD pueda dejar de crecer.
- **Las degradaciones que más destruyen información** (ruido, poca luz, contraste, movimiento) deberían dar las DD
  mayores. Oscurecer sin ruido y saturar los claros conservan buena parte de la imagen. Las sombras afectan a menos de
  un tercio de ella.
- **La cruda debería seguir el mismo patrón, algo más débil,** porque tiene huecos donde la profundidad no ayuda.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| H1 | Con el color limpio, ¿se reproduce lo guardado? | Los 9 por_imagen.npz de E11d idénticos y E1u a < 0.02 (~90 %) |
| H2 | Caída de E11d sin profundidad, severidad media | oscuro 6 [2, 12]; ruido 20 [10, 32]; poca_luz 26 [14, 38]; brillo 5 [1.5, 11]; contraste 12 [5, 24]; movimiento 14 [6, 25]; sombras 3 [1, 6] |
| H3 | DD de la completa, severidad media | oscuro +1.5 [+0.3, +3.5]; ruido +4 [+1, +8]; poca_luz +5 [+1.5, +10]; brillo +1.0 [−0.2, +2.5]; contraste +3 [+0.8, +7]; movimiento +3 [+0.8, +6]; sombras +0.6 [−0.1, +1.8] |
| H4 | Veredictos de la familia principal (Holm sobre 7) | «aporta más» en 4 a 6 de 7: ruido, poca_luz, contraste y movimiento seguro; oscuro quizá; brillo y sombras «no concluyente». Ningún «aporta menos» (~85 %) |
| H5 | DD positiva (estimación puntual), severidad media | En 7 de 7 (~70 %); en al menos 6 (~90 %) |
| H6 | Severidad | DD(fuerte) > DD(leve) en al menos 5 de 7. DD(fuerte) ≥ DD(media) solo en 3 a 5 de 7: en lo más fuerte puede dejar de crecer |
| H7 | E11d con la completa en la peor condición (la más baja de las 21) | Por debajo de E0d (31.06): 18 [8, 30] (~75 % de que quede bajo 31.06) |
| H8 | DD de la cruda (cruda − sin) frente a la de la completa, media | Mismo signo en las 7. Tamaño ≈ 0.8 × el de la completa [0.5, 1.1] |
| H9 | E1u frente a E11d sin profundidad, severidad media | Caídas parecidas: diferencia de menos de 2 puntos en al menos 5 de 7 |
| H10 | Lo que se desprende | Se justifica D-18 (E11d con aumento de color) (~80 %) |
