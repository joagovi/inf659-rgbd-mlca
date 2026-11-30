# Predicciones para D-25: resultado

Contraste de `predicciones/D25_claude.md` (registradas el 2026-11-21, antes de escribir el código y de pasar ninguna
imagen por la red) con lo medido en los pasos 0 a 6 de `tools/cola_d25.sh`, del 2026-11-21 a las 22:01 al
2026-11-22 a las 03:37 (registro en `runs/rgbd/cola_d25.log`).

Analizado el 2026-11-22. El equipo no dio predicción (`predicciones/D25_equipo.md` sigue vacío). Las predicciones
originales no se tocan. Las cifras salen de:
- `runs/rgbd/criterio_d25_p1.txt`, `runs/rgbd/criterio_d25_profundidad.txt`, `runs/rgbd/criterio_d25.txt` y
  `runs/rgbd/criterio_d25_color.txt`;
- `runs/rgbd/d25/analisis_d25_E11daB.json` y `runs/rgbd/d25/analisis_d25_E1aB.json`;
- los `resultado.json` de cada corrida y los tiempos del registro.

Leyenda:
- ✔ dentro del intervalo, o lo más probable según la predicción;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto;
- dos marcas: la primera es la cifra y la segunda, el veredicto.

Las predicciones daban intervalos de ~80 %.

| # | Predicción | Medido | |
|---|---|---|---|
| | **P1 · E11daB con el color degradado** | | |
| C1 | E11daB sin profundidad, media de las 21: 55.8 [54.6, 57.0] | 56.27 | ✔ |
| C2 | A21: +1.6 [+0.6, +2.8] | +1.17 [+0.78, +1.55] | ✔ |
| C3 | A21 «aporta» (~70 %) | aporta | ✔ |
| C4 | DD21: +1.45 [+0.45, +2.65] | +1.03 [+0.75, +1.33] | ✔ |
| C5 | DD21 «aporta más» (~65 %) | aporta más | ✔ |
| C6 | A21 con la cruda: +1.3 [+0.3, +2.5] | +0.82 | ✔ |
| C7 | A21 de E11daB − A21 de E11daS, con la completa: −1.6 [−2.6, −0.6] | −2.04 | ✔ |
| C8 | Mayor A en ruido, poca luz o movimiento fuerte (~75 %) | ruido fuerte (+4.14) | ✔ |
| C9 | E11daB sin profundidad, la peor de las 21: 29.5 [25.0, 33.0] | 31.06 | ✔ |
| C10 | Duración de P1: 1 h [50 min, 1 h 15] | 1 h 01 min | ✔ |
| | **P2 · E1aB, solo color con el ViT-B** | | |
| C11 | La lr elegida: 1e-2 o mayor (~40 %), 3e-3 (~35 %), 1e-3 o menor (~25 %) | 1e-3 | ✘ |
| C12 | E1aB en la validación: 61.4 [60.2, 62.6] | 61.10 | ✔ |
| C13 | E1aB en el test: 63.3 [62.1, 64.4] | 64.06 | ✔ |
| C14 | E11daB − E1aB con la completa: +1.0 [+0.1, +2.0]; «aporta», ~55 % | +0.22; no aporta | ✔ ✘ |
| C15 | E11daB − E1aB con la cruda: +0.7 [−0.3, +1.7]; «aporta», ~40 % | −0.06; no aporta | ✔ ✔ |
| C16 | E11daB sin profundidad − E1aB: +0.85 [0.0, +1.8]; «aporta», ~45 % | +0.08; no aporta | ✔ ✔ |
| C17 | E11daBer − E1aB con la cruda: +0.7 [−0.3, +1.7]; «aporta», ~40 % | −0.08; no aporta | ✔ ✔ |
| C18 | E1aB con el color degradado, media de las 21: 55.0 [53.6, 56.4] | 56.35 | ✔ |
| C19 | Δ21, E11daB con la completa − E1aB: +2.4 [+1.2, +3.8]; «aporta», ~85 % | +1.10; aporta | ≈ ✔ |
| C20 | E1aB − GeminiFusion con la cruda: +3.7 [+2.4, +4.9]; «supera», ~95 % | +4.42; supera | ✔ ✔ |
| C21 | E1aB − M2H-MX-L: −2.7 [−4.0, −1.4] | −1.99 | ✔ |
| C22 | Segundos por paso de E1aB: 0.40 [0.35, 0.45]; minutos por corrida del test: 41 [37, 46] | 0.44; 43.2 | ✔ |
| C23 | Toda la cola: 5 h 10 min [4 h 30, 6 h 30] | 5 h 36 min | ✔ |

**20 de 23 dentro.** De las otras tres:
- **C11 fuera:** la lr quedó en 1e-3, la opción a la que la IA daba menos probabilidad. La IA esperaba una
  validación casi plana, como la de E1aS, y no lo fue: de 58.75 a 61.10.
- **C14:** la cifra cae dentro, pero el veredicto quedó del lado menos probable.
- **C19 casi dentro:** +1.10 frente a un intervalo que empezaba en +1.2.

**Los fallos van en el mismo sentido:** la IA sobrestimó lo que la profundidad le suma al ViT-B. Supuso que el efecto
de entrenar con profundidad sobre el camino del color se mantendría en algo más de la mitad del medido con el ViT-S
(+1.36), y desapareció: E11daB sin profundidad − E1aB = +0.08.

**Se cumple una de las señales que la IA había puesto como motivo para cambiar de idea:** E1aB queda a menos de 0.3
de E11daB sin profundidad. Con el ViT-B, E11daB evaluado sin profundidad ya equivale a un modelo de solo color. Las
otras dos no se cumplen: A21 aporta, y E1aB no queda sobre E11daB.
