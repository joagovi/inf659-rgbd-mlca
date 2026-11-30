# Predicciones de la IA (Claude) para D-23

**Registradas:** 2026-11-20, antes de escribir el código de las variantes y antes de correr nada.

**Quién:** Claude (Anthropic). Si el equipo da la suya, irá en `predicciones/D23_equipo.md`.

**Qué se sabía:** todo D-01 a D-22. En particular:
- **En la validación (D-22):** la base E11daS da 56.14 / 55.69 / 55.64 con las semillas 0 / 1 / 2 (desviación 0.28).
  E11daSe da 57.98 (+1.84) y E11daSp 56.91 (+0.77), los dos con la semilla 0. Los dos entrenan peor (pérdida final
  0.180 y 0.224 frente a 0.122) y validan mejor.
- **En el test:** E11daS 58.51 ± 0.65 con la completa, 57.73 con la cruda y 57.31 sin profundidad; con el color
  degradado, 51.02 de media en las 21 condiciones. E11daSr: 58.39 con la cruda.
- **La validación tiene 128 imágenes** y la pizarra, en una sola, mueve el mIoU hasta ±0.6.

Cifras: mIoU. Entre corchetes, intervalo de ~80 %.

## Por qué

- **Lo ganado en una validación chica suele encogerse en el test.** La escala se eligió por ser la mayor de siete
  ganancias medidas con una semilla, y parte de eso es suerte. Espero que conserve cerca de la mitad.
- **Los dos cambios regularizan lo mismo:** el ajuste de más del camino del color. Juntos deberían sumar menos que por
  separado, y el drop path ya estaba en el borde.
- **La escala amplia muestra los objetos en tamaños que el test casi no tiene** (sobre todo por debajo de 1). Eso
  puede costar algo con la completa y ayudar con el color degradado, que también cambia lo que se ve.
- **Entrenar con la cruda** dio +0.66 con la cruda en D-20. No veo por qué la escala lo cambiaría.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| C1 | E11daSep en la validación, semilla 0 | 58.2 [57.3, 59.1] |
| C2 | E11daSe en la validación, semilla 1 (la base con la semilla 1: 55.69) | 57.1 [56.2, 58.0] |
| C3 | Δ = media de (E11daSep − E11daSe) en las semillas 0 y 1 | +0.1 [−0.6, +0.8] |
| C4 | La ganadora | E11daSe (~65 %), E11daSep (~35 %) |
| C5 | G en el test, con la completa (E11daS: 58.51) | 59.3 [58.5, 60.1] |
| C6 | G − E11daS con la completa, «aporta» con Holm sobre 5 | ~50 % |
| C7 | G con la cruda (E11daS: 57.73) | 58.5 [57.6, 59.4] |
| C8 | G sin profundidad (E11daS: 57.31) | 58.0 [57.0, 58.9] |
| C9 | Δ21, G − E11daS | +0.7 [−0.3, +1.7] |
| C10 | G «perjudica» en alguna de las cuatro condiciones de la regla | ~10 % |
| C11 | G reemplaza a E11daS con la regla registrada | ~45 % |
| C12 | En el test, el cambio del IoU es mayor en las 20 clases menos frecuentes que en las 20 más frecuentes | sí (~65 %) |
| C13 | La pérdida final de entrenamiento de G es mayor que la de E11daS en las 3 semillas | sí (~90 %) |
| C14 | Gr con la cruda (E11daSr: 58.39) | 59.1 [58.2, 60.0] |
| C15 | Gr reemplaza a E11daSr con la regla registrada | ~40 % |
| C16 | Minutos de entrenamiento por corrida del test (E11daS: 27.3-27.6) | 27.5 [26, 30] |
| C17 | Pasos 0 a 5 de la cola | 3 h 35 min [3 h 15, 4 h 10] |

**Señales que me harían cambiar de idea:**
- **G pierde frente a E11daS con la completa.** La escala amplia ayuda solo en las escenas de la validación, y el
  cribado de D-22 con 128 imágenes no sirve para elegir recetas: habría que cribar con más imágenes o con más semillas.
- **E11daSep gana a E11daSe por más de 1 punto.** Los dos regularizadores no se pisan, y conviene probar un drop path
  mayor o en más capas.
- **G sube más de 1.5 puntos con la completa.** El modelo con ViT-S estaba más lejos de su techo de lo que creía, y la
  receta merece un barrido antes de pasar al ViT-B.
