# Predicciones para D-24: resultado

Contraste de `predicciones/D24_claude.md` (registradas el 2026-11-20, antes de escribir el código y de pasar ninguna
imagen por el ViT-B con sus pesos) con lo medido en los pasos 0 a 5 de `tools/cola_d24.sh`, el 2026-11-21 de 08:55 a
14:14 (registro en `runs/rgbd/cola_d24.log`).

Analizado el 2026-11-21. El equipo no dio predicción. Las predicciones originales no se tocan. Las cifras salen de:
- `runs/rgbd/criterio_d24.txt`, `runs/rgbd/criterio_d24_profundidad.txt` y `runs/rgbd/criterio_d24_color.txt`;
- `runs/rgbd/d24/analisis_d24_E11daB.json`;
- `runs/coste/cronometro_d24.json` y `runs/coste/coste_cuda_bf16_d24_sin_pesos.json`;
- los `resultado.json` de cada corrida.

C15 y C16 son de E11daBer (pasos 6 a 8) y se contrastarán cuando terminen.

Leyenda:
- ✔ dentro del intervalo, o lo más probable según la predicción;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto;
- — probabilidad de 50 %, sin lado.

Las predicciones daban intervalos de ~80 %.

| # | Predicción | Medido | |
|---|---|---|---|
| C1 | La lr elegida: 1e-3 (~50 %) | 1e-3 | ✔ |
| C2 | Validación con la lr elegida: 58.4 [56.9, 59.9] | 62.26 | ✘ |
| C3 | E11daB con la completa: 61.2 [59.7, 62.7] | 64.28 | ✘ |
| C4 | E11daB − E11daS con la completa, «aporta» (~80 %) | aporta (+5.77) | ✔ |
| C5 | E11daB con la cruda: 60.5 [59.0, 62.0] | 63.99 | ✘ |
| C6 | E11daB sin profundidad: 60.3 [58.8, 61.8] | 64.14 | ✘ |
| C7 | A de E11daB: +0.9 [+0.3, +1.5] | +0.15 | ✘ |
| C8 | A de E11daB «aporta» (~55 %) | no aporta | ✘ |
| C9 | A de E11daB − A de E11daS: −0.3 [−0.9, +0.3]; «aporta menos», ~15 % | −1.06; aporta menos | ✘ |
| C10 | Δ21: +3.6 [+2.0, +5.2] | +6.43 | ✘ |
| C11 | Δ21 mayor que la ganancia con el color limpio (~65 %) | +6.43 frente a +5.77 | ✔ |
| C12 | Las 20 clases menos frecuentes ganan más (~70 %) | +7.01 frente a +4.53 | ✔ |
| C13 | E11daB «perjudica» en alguna de las 5 condiciones (~5 %) | en ninguna | ✔ |
| C14 | Pérdida final menor que la de E11daS en las 3 semillas (~80 %) | 0.068 / 0.069 / 0.069 frente a 0.124 / 0.124 / 0.128 | ✔ |
| C15 | E11daBer con la cruda: 61.6 [60.1, 63.1] | pendiente (paso 6) | |
| C16 | E11daBer − E11daSer con la cruda, «aporta» (~75 %) | pendiente (paso 8) | |
| C17 | Segundos por paso: 0.70 [0.55, 0.90] | 0.47 (cronómetro) y 0.48 (corridas) | ✘ |
| C18 | Pico de memoria al entrenar: 4.0 GB [3.0, 5.5] | 3.30 GB | ✔ |
| C19 | Pasos 0 a 3: 6 h 50 min [5 h 30, 8 h 30] | 4 h 43 min | ✘ |

**7 de 17 dentro y 10 fuera.** Los fallos van todos en el mismo sentido:
- **La ganancia del ViT-B quedó muy por encima de lo previsto.** Fue +5.77 con la completa, contra +2.7 predichos, y
  +6.43 con el color degradado, contra +3.6. La IA esperaba que el sobreajuste se comiera parte de la ganancia, como
  en D-21 y D-22, y no pasó. La cifra queda cerca de los +5.6 de SAK, que la IA había descartado.
- **El aporte de la profundidad bajó más de lo previsto.** Fue +0.15 frente a +0.9. La IA daba solo un ~15 % a que
  la diferencia de aportes saliera significativa.
- **El costo quedó por debajo de lo previsto.** Fue 0.47 s por paso contra 0.70: la estimación escaló con los FLOPs,
  y la GPU no los paga en proporción.

**Se cumplen dos de las señales que la IA había puesto como motivo para cambiar de idea:**
- **E11daB gana por más de 4 puntos.** El techo de la receta está lejos, y vale la pena probar un extractor mayor:
  el ViT-L de timm o D-13.
- **A de E11daB queda por debajo de 0.3.** Con un color así, la profundidad solo aportaría robustez. Falta medir esa
  robustez con el ViT-B: el paso 4 evaluó el color degradado solo con la completa, no sin profundidad.

## Pasos 6 a 8 (E11daBer)

Medido el 2026-11-21 de 16:24 a 19:39 y analizado el mismo día. Las cifras salen de `runs/rgbd/criterio_d24r.txt`,
`runs/rgbd/criterio_d24r_profundidad.txt`, `runs/rgbd/criterio_d24r_color.txt` y
`runs/rgbd/d24/analisis_d24_E11daBer.json`.

| # | Predicción | Medido | |
|---|---|---|---|
| C15 | E11daBer con la cruda: 61.6 [60.1, 63.1] | 63.98 | ✘ |
| C16 | E11daBer − E11daSer con la cruda, «aporta» (~75 %) | aporta (+4.82) | ✔ |

**En total, 8 de 19 dentro y 11 fuera.** C15 falla en el mismo sentido que los demás: la IA subestimó la ganancia del
ViT-B.
