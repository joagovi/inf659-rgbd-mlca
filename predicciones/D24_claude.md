# Predicciones de la IA (Claude) para D-24

**Registradas:** 2026-11-20, antes de escribir el código de las variantes y antes de pasar ninguna imagen por el ViT-B
con sus pesos.

**Quién:** Claude (Anthropic). Si el equipo da la suya, irá en `predicciones/D24_equipo.md`.

**Qué se sabía:** todo D-01 a D-23. En particular:
- **E11daS:** 58.51 ± 0.65 con la completa, 57.73 con la cruda y 57.31 sin profundidad. El aporte de la profundidad,
  A = completa − sin, es +1.20. Con el color degradado da 51.02 de media. En la validación, con la semilla 0, da 55.55,
  56.14 y 56.08 con lr de 3e-4, 1e-3 y 3e-3.
- **E11daSer:** 59.16 con la cruda, 58.53 con la completa y 57.77 sin profundidad; 51.85 con el color degradado y la
  cruda.
- **DINOv3 congelado con una cabeza lineal** (tarjeta de timm), mIoU en ADE20K: 47.0 el ViT-S, 51.8 el ViT-B y 54.9 el
  ViT-L.
- **Otros modelos:** SAK pasa de 54.30 con un ViT-S a 59.93 con un ViT-B en NYUv2. M2H-MX-L (ViT-L, cuatro tareas)
  da 66.05 con nuestro protocolo.
- **D-21 y D-22:** al camino del color le sobra ajuste. Lo que regulariza ayuda, y lo que añade capacidad no: la
  cabeza ancha dio −0.57, y LoRA −0.49 de media.

Cifras: mIoU en el test, salvo que se diga otra cosa. Entre corchetes, intervalo de ~80 %.

## Por qué

- **De ViT-S a ViT-B, ADE20K sube +4.8 con una cabeza lineal.** Aquí la cabeza es estrecha (64 canales), se ajusta
  solo un cuarto de las capas y hay 795 imágenes. Espero que llegue algo más de la mitad.
- **El ViT-B tiene cuatro veces más parámetros que ajustar:** 21.3 M frente a 5.3 M. Eso empuja hacia el sobreajuste
  que ya veían D-21 y D-22. Por eso no espero los +5.6 de SAK.
- **Con un color mejor, la profundidad tiene menos que aportar:** pasó de +4.03 con el B1 a +1.20 con el ViT-S. Espero
  que siga bajando. Pero con 3 semillas cuesta detectar la diferencia entre dos aportes chicos.
- **Los DINOv3 grandes resisten mejor el color dañado:** en ImageNet-R pasan de 60.4 a 76.7. Espero que con el color
  degradado ganen más que con el limpio.
- **Un modelo mayor suele preferir una lr algo menor al ajustar.**

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| C1 | La lr elegida para E11daB | 1e-3 (~50 %), 3e-4 (~40 %), otra (~10 %) |
| C2 | E11daB en la validación con la lr elegida (E11daS: 56.14) | 58.4 [56.9, 59.9] |
| C3 | E11daB con la completa (E11daS: 58.51) | 61.2 [59.7, 62.7] |
| C4 | E11daB − E11daS con la completa, «aporta» (Holm sobre 5) | ~80 % |
| C5 | E11daB con la cruda (E11daS: 57.73) | 60.5 [59.0, 62.0] |
| C6 | E11daB sin profundidad (E11daS: 57.31) | 60.3 [58.8, 61.8] |
| C7 | A de E11daB = completa − sin (E11daS: +1.20) | +0.9 [+0.3, +1.5] |
| C8 | A de E11daB «aporta» | ~55 % |
| C9 | A de E11daB − A de E11daS | −0.3 [−0.9, +0.3]; «aporta menos», ~15 % |
| C10 | Δ21: E11daB − E11daS con el color degradado y la completa (E11daS: 51.02) | +3.6 [+2.0, +5.2] |
| C11 | Δ21 mayor que la ganancia con el color limpio | sí (~65 %) |
| C12 | Las 20 clases menos frecuentes ganan más que las 20 más frecuentes | sí (~70 %) |
| C13 | E11daB «perjudica» en alguna de las 5 condiciones | ~5 % |
| C14 | Pérdida final de entrenamiento de E11daB menor que la de E11daS (0.124 a 0.128) en las 3 semillas | sí (~80 %) |
| C15 | E11daBer con la cruda (E11daSer: 59.16) | 61.6 [60.1, 63.1] |
| C16 | E11daBer − E11daSer con la cruda, «aporta» (Holm sobre 5) | ~75 % |
| C17 | Segundos por paso de entrenamiento (E11daS: 0.28) | 0.70 [0.55, 0.90] |
| C18 | Pico de memoria al entrenar (E11daS: 2.31 a 2.40 GB) | 4.0 GB [3.0, 5.5] |
| C19 | Pasos 0 a 3 de la cola | 6 h 50 min [5 h 30, 8 h 30] |

**Señales que me harían cambiar de idea:**
- **E11daB gana a E11daS por menos de 1 punto.** El límite no es el tamaño del extractor: es la cabeza, la receta o
  los datos. Antes que un ViT-L, convendría probar con el ViT-B una cabeza más ancha o más regularización.
- **Gana por más de 4 puntos.** El techo está lejos, y vale la pena probar el ViT-L de timm o correr D-13.
- **La lr elegida es 3e-3 o mayor.** El modelo mayor necesita adaptarse más, y ajustar más capas podría rendir.
- **A de E11daB queda por debajo de 0.3.** Con un color así, la profundidad solo aporta robustez.
