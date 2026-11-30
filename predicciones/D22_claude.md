# Predicciones de la IA (Claude) para D-22

**Registradas:** 2026-11-15, antes de escribir el código de las variantes y antes de correr nada.

**Quién:** Claude (Anthropic). Si el equipo da la suya, irá en `predicciones/D22_equipo.md`.

**Qué se sabía:** todo D-01 a D-21. En particular:
- **La base:** E11daS en la validación con lr 1e-3 y semilla 0, 56.14 (55.55 y 56.08 con las otras dos lr). En el
  test, 58.51 ± 0.65 entre semillas.
- **D-21:** el modelo de solo color ajusta más el entrenamiento (pérdida 0.077 frente a 0.125) y generaliza peor.
  Ampliar la entrada no ayuda. El volteo y las tres escalas al evaluar dan +0.34 y +0.65.
- **La brecha con M2H-MX-L** es de 10.1 puntos de IoU en las 20 clases menos frecuentes y de 5.0 en las otras 20.
- **La cabeza** tiene 0.147 M de parámetros y 64 canales.

Cifras: mIoU en la validación por escenas, con la profundidad completa. Ganancia = brazo − base con la semilla 0.
Entre corchetes, intervalo de ~80 %. «Pasa»: llega al umbral registrado (0.7 o la desviación de la base).

## Por qué

- **Ningún cambio de receta suele dar más de un punto por sí solo** sobre un modelo ya ajustado, y una sola corrida
  de validación tiene un ruido de ese orden. Espero pocas señales claras.
- **LoRA y Lovász son las que más margen tienen.** LoRA deja adaptar las 9 capas congeladas con pocos parámetros
  (lo que hace M2H-MX). Lovász optimiza algo más cercano al mIoU y pesa las clases chicas sin distorsionar las
  grandes.
- **Escala amplia:** ayuda a regularizar, pero con escalas menores que 1 los objetos quedan más chicos de lo que se
  ven al evaluar, y D-21 mostró que el modelo es sensible a la escala. Puede salir para cualquiera de los dos lados.
- **Pesos por clase:** suben las clases poco frecuentes y bajan algo las grandes; en el mIoU quedan cerca de cero.
- **Drop path y media móvil:** efectos chicos. Solo se ajustan tres capas, y la tasa de aprendizaje ya baja hasta
  cero al final, que es lo que la media móvil imita.
- **Cabeza ancha:** más capacidad, pero pierde el preentrenamiento en ADE20K y suma parámetros nuevos con 675
  imágenes. No sé de qué lado cae.

## Predicciones

| # | Brazo | Ganancia | «Pasa» |
|---|---|---|---|
| C1 | E11daSe (escala 0.5 a 2.0) | +0.3 [−0.8, +1.4] | ~25 % |
| C2 | E11daSp (drop path 0.1) | +0.2 [−0.5, +0.9] | ~15 % |
| C3 | E11daSm (media móvil) | +0.1 [−0.2, +0.5] | ~5 % |
| C4 | E11daSw (pesos por clase) | +0.2 [−0.8, +1.1] | ~20 % |
| C5 | E11daSv (Lovász) | +0.5 [−0.4, +1.4] | ~35 % |
| C6 | E11daSl (LoRA) | +0.6 [−0.8, +2.0] | ~40 % |
| C7 | E11daSh (cabeza ancha) | +0.1 [−1.1, +1.2] | ~20 % |

| # | Qué | Predicción |
|---|---|---|
| C8 | Desviación de las tres corridas de la base en la validación | 0.6 [0.3, 1.0] |
| C9 | Cuántos brazos pasan | ninguno (~25 %), uno (~35 %), dos (~25 %), tres o más (~15 %) |
| C10 | El mejor brazo | LoRA (~30 %), Lovász (~25 %), escala (~15 %), otro (~30 %) |
| C11 | E11daSm sin promediar repite la base: diferencia menor que 0.3 en valor absoluto | sí (~60 %) |
| C12 | E11daSw: IoU medio de las 20 clases menos frecuentes | +0.8 [−0.5, +2.0] |
| C13 | E11daSw: IoU medio de las 20 clases más frecuentes | −0.3 [−1.2, +0.5] |
| C14 | Pérdida final de entrenamiento de E11daSp y E11daSe, mayor que la de la base (0.122) | sí en los dos (~85 %) |
| C15 | Pico de memoria de E11daSl (la base: 2.36 GB) | 5.0 GB [3.5, 7.0] |
| C16 | Minutos de entrenamiento de E11daSl (la base: 23.0) | 36 [28, 48] |
| C17 | Las 9 corridas | 3 h 45 min [3 h 20, 4 h 30] |

**Señales que me harían cambiar de idea:**
- **Tres o más brazos pasan.** El modelo estaba lejos de su techo con esta receta, y conviene barrer valores, no
  solo combinar.
- **La base varía más de 1 punto entre semillas en la validación.** Una corrida por brazo no alcanza para cribar:
  habría que usar dos semillas o cribar con el test de D-06 de otra forma.
- **LoRA pierde más de 1 punto.** Tocar las capas congeladas daña lo que DINOv3 trae, y refuerza dejarlas fijas
  también en el ViT-B.
