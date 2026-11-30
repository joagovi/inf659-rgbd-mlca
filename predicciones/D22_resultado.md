# Predicciones para D-22: resultado

Contraste de `predicciones/D22_claude.md` (registradas el 2026-11-15, antes de escribir el código y de correr nada)
con lo medido (`tools/cola_d22.sh`; registro en `runs/rgbd/cola_d22.log`):
- los 7 brazos y la base con las semillas 1 y 2, el 2026-11-15 de 17:38 a 21:23;
- los dos «dudosos» con la semilla 1, el 2026-11-17 de 10:40 a 11:36.

Analizado el 2026-11-18. El equipo no dio predicción. Las predicciones originales no se tocan. Las cifras salen de
`runs/rgbd/cribado_d22.txt` y `runs/rgbd/cribado_d22.json`.

Leyenda:
- ✔ dentro del intervalo, o lo más probable según la predicción;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto.

Cifras: mIoU en la validación por escenas, con la profundidad completa. Ganancia = brazo − base con la semilla 0.
Las predicciones daban intervalos de ~80 %.

| # | Predicción | Medido | |
|---|---|---|---|
| C1 | E11daSe (escala): +0.3 [−0.8, +1.4]; pasa (~25 %) | +1.84, pasa | ✘ |
| C2 | E11daSp (drop path): +0.2 [−0.5, +0.9]; pasa (~15 %) | +0.77, pasa | ✔ (la cifra) |
| C3 | E11daSm (media móvil): +0.1 [−0.2, +0.5]; pasa (~5 %) | +0.39; con la semilla 1, +0.11 (media +0.25); no pasa | ✔ |
| C4 | E11daSw (pesos por clase): +0.2 [−0.8, +1.1]; pasa (~20 %) | −0.92, no pasa | ✘ |
| C5 | E11daSv (Lovász): +0.5 [−0.4, +1.4]; pasa (~35 %) | −1.19, no pasa | ✘ |
| C6 | E11daSl (LoRA): +0.6 [−0.8, +2.0]; pasa (~40 %) | +0.43; con la semilla 1, −1.40 (media −0.49); no pasa | ✔ |
| C7 | E11daSh (cabeza ancha): +0.1 [−1.1, +1.2]; pasa (~20 %) | −0.57, no pasa | ✔ |
| C8 | Desviación de las tres corridas de la base: 0.6 [0.3, 1.0] | 0.28 | ≈ |
| C9 | Cuántos pasan: ninguno (~25 %), uno (~35 %), dos (~25 %), tres o más (~15 %) | dos | ✘ |
| C10 | El mejor: LoRA (~30 %), Lovász (~25 %), escala (~15 %), otro (~30 %) | la escala | ✘ |
| C11 | E11daSm sin promediar repite la base (diferencia menor que 0.3; ~60 %) | −0.03; con la semilla 1, +0.01 | ✔ |
| C12 | E11daSw, 20 clases menos frecuentes: +0.8 [−0.5, +2.0] | −1.38 | ✘ |
| C13 | E11daSw, 20 clases más frecuentes: −0.3 [−1.2, +0.5] | −0.47 | ✔ |
| C14 | Pérdida final de E11daSp y E11daSe mayor que la de la base, 0.122 (~85 %) | 0.224 y 0.180 | ✔ |
| C15 | Pico de memoria de E11daSl: 5.0 GB [3.5, 7.0] | 3.23 GB | ≈ |
| C16 | Minutos de E11daSl: 36 [28, 48] | 31.3 | ✔ |
| C17 | Las 9 corridas: 3 h 45 min [3 h 20, 4 h 30] | 3 h 44 min | ✔ |

## Balance

- **9 de 17 dentro, 2 fuera por menos de 0.3 y 6 fallos.**
- **Aposté por los cambios equivocados.** Esperaba lo mejor de LoRA y de Lovász (que más pasaran, ~40 % y ~35 %), y
  lo menos de la escala amplia (~15 % de ser la mejor). Salió al revés: ganaron los dos regularizadores simples, y
  Lovász y los pesos por clase perdieron, también en las clases raras, que es donde debían ayudar.
  - D-21 ya decía que el camino del color ajusta de más (pérdida de 0.077 sin profundidad). Le di menos peso del que
    tenía.
  - Con la escala argumenté que el modelo era sensible al tamaño de los objetos (D-21, ×1.4). Ese resultado era al
    evaluar, no al entrenar: verlos de muchos tamaños al entrenar es justo lo que lo hace menos sensible.
- **El ruido de la base es la mitad de lo previsto** (0.28 frente a 0.6). Con una semilla, el cribado separa mejor de
  lo que suponía. Pero una sola clase, la pizarra, está en una imagen de las 128 de la validación y mueve el mIoU hasta
  ±0.6; lo de LoRA con la semilla 0 era eso.
- **Señales registradas para cambiar de idea:**
  - «LoRA pierde más de 1 punto»: pasó con la semilla 1 (−1.40), no con la 0. Refuerza dejar fijas las capas 1 a 9 en
    el ViT-B.
  - «La base varía más de 1 punto»: no.
  - «Tres o más pasan»: no; pasan dos, así que se combinan y no hace falta barrer valores todavía.
