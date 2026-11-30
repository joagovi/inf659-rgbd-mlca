# Predicciones para D-23: resultado

Contraste de `predicciones/D23_claude.md` (registradas el 2026-11-20, antes de escribir el código y de correr nada)
con lo medido en los pasos 0 a 5 de `tools/cola_d23.sh`, el 2026-11-20 de 10:19 a 14:05 (registro en
`runs/rgbd/cola_d23.log`).

Analizado el 2026-11-20. El equipo no dio predicción. Las predicciones originales no se tocan. Las cifras salen de:
- `runs/rgbd/eleccion_d23.txt`;
- `runs/rgbd/criterio_d23_profundidad.txt`;
- `runs/rgbd/criterio_d23.txt`;
- los `resultado.json` de cada corrida.

C14 y C15 son del paso 3 (E11daSer) y se contrastarán cuando termine.

Leyenda:
- ✔ dentro del intervalo, o lo más probable según la predicción;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto;
- — probabilidad de 50 %, sin lado.

Las predicciones daban intervalos de ~80 %.

| # | Predicción | Medido | |
|---|---|---|---|
| C1 | E11daSep, validación, semilla 0: 58.2 [57.3, 59.1] | 57.83 | ✔ |
| C2 | E11daSe, validación, semilla 1: 57.1 [56.2, 58.0] | 56.97 | ✔ |
| C3 | Δ = E11daSep − E11daSe: +0.1 [−0.6, +0.8] | +0.23 | ✔ |
| C4 | La ganadora: E11daSe (~65 %) | E11daSe | ✔ |
| C5 | G con la completa: 59.3 [58.5, 60.1] | 59.38 | ✔ |
| C6 | G − E11daS con la completa, «aporta» (~50 %) | no concluyente (semilla 1: −0.09) | — |
| C7 | G con la cruda: 58.5 [57.6, 59.4] | 58.61 | ✔ |
| C8 | G sin profundidad: 58.0 [57.0, 58.9] | 57.79 | ✔ |
| C9 | Δ21: +0.7 [−0.3, +1.7] | +0.81 | ✔ |
| C10 | G «perjudica» en alguna de las cuatro condiciones de la regla (~10 %) | en ninguna | ✔ |
| C11 | G reemplaza a E11daS (~45 %) | no | ✔ |
| C12 | Las 20 clases menos frecuentes cambian más que las 20 más frecuentes (~65 %) | +1.25 frente a +0.50 | ✔ |
| C13 | Pérdida final de G mayor que la de E11daS en las 3 semillas (~90 %) | 0.180 / 0.184 / 0.190 frente a 0.124 / 0.124 / 0.128 | ✔ |
| C14 | Gr con la cruda: 59.1 [58.2, 60.0] | pendiente (paso 3) | |
| C15 | Gr reemplaza a E11daSr (~40 %) | pendiente (paso 3) | |
| C16 | Minutos por corrida del test: 27.5 [26, 30] | 27.63 / 27.47 / 27.45 | ✔ |
| C17 | Pasos 0 a 5: 3 h 35 min [3 h 15, 4 h 10] | 3 h 46 min | ✔ |

## Balance

- **14 de 15 dentro y una a cara o cruz (C6); C14 y C15, pendientes.**
- **Las 9 cifras con intervalo cayeron dentro.** Con intervalos de ~80 % se esperaban unas 7. Puede ser suerte, o que
  los intervalos fueran algo anchos.
- **Acerté que la validación exagera:** predije que se conservaría cerca de la mitad, y se conservó el 56 % (+1.56 →
  +0.88). Pero no anticipé de dónde saldría la mitad de lo que queda: de la pizarra, una clase en 21 imágenes cuyo IoU
  en E11daS varía 23 puntos entre semillas.
- **C6 y C11 salieron por el criterio de las semillas, no por el tamaño del efecto.** El IC con Holm excluye el 0;
  falló el mismo signo en las 3 semillas, por 0.09. Al predecir no separé esas dos condiciones.
- **Señales registradas para cambiar de idea:** no se dio ninguna. G no pierde frente a E11daS, E11daSep no gana por
  más de 1 punto (+0.23) y G no sube más de 1.5 (+0.88).

## Paso 3 (E11daSer), añadido el 2026-11-20

Medido de 14:57 a 17:29 (`runs/lanzar_local_d23.sh 6 8`). Las cifras salen de `runs/rgbd/criterio_d23r_profundidad.txt`,
`runs/rgbd/criterio_d23r.txt` y los `resultado.json` de cada corrida. Lo de arriba no se toca: las filas C14 y C15
de la tabla quedaron como «pendiente» y se contrastan aquí.

| # | Predicción | Medido | |
|---|---|---|---|
| C14 | Gr con la cruda: 59.1 [58.2, 60.0] | 59.16 (E11daSer) | ✔ |
| C15 | Gr reemplaza a E11daSr (~40 %) | sí: aporta con la cruda (+0.77) y en Δ21 (+0.90); sin profundidad, no aporta (+0.27) | ✘ |

- **Total de D-23: 15 de 17 dentro, una a cara o cruz (C6) y un fallo (C15).**
- **C15 falló por el mismo motivo por el que C6 quedó a cara o cruz:** al predecir no separé el tamaño del efecto de
  la estabilidad entre semillas. Esperaba ~+0.7 con la cruda, y la cifra acertó (C14). Pero di menos de 50 % a que las
  3 semillas fueran a favor, y fueron.
- **Las dos variantes con la escala ganaron casi lo mismo a su base** (+0.88 y +0.77). Lo que separó los veredictos
  fue la base: E11daS con la semilla 0 quedó baja, y la pizarra varía mucho en E11daS y en E11daSr. Eso no se puede
  predecir de antemano. La lección es dar probabilidades de «aporta» más cercanas a la de un efecto positivo en 3 de 3
  semillas: con ~+0.8 de efecto y ~0.6 de desviación entre semillas, cerca de 60-75 %.
