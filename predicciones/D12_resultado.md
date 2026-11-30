# Predicciones para D-12: resultado

Contraste de `predicciones/D12_claude.md` (registradas el 2026-11-04, antes de correr ninguna prueba con E11du) con lo
medido el 2026-11-05, de 00:10 a 02:01 (`tools/cola_d12.sh`; registro en `runs/rgbd/cola_d12.log`, criterio en
`runs/rgbd/criterio_d12.txt`). El equipo no dio predicción. Las predicciones originales no se tocan. ✔ dentro del
intervalo; ✘ fuera, o con el sentido del efecto equivocado; ≈ fuera por menos de 0.3 con el sentido correcto.
Diferencias E11du − E11d, media de 3 semillas; entre corchetes, IC 95 % por remuestreo pareado de imágenes.

## La de la IA

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | lr elegida 1e-3, como E11d (~60 %) | 1e-3 (47.81 / 48.57 / 47.07 con 3e-4 / 1e-3 / 3e-3) | ✔ |
| H1 | Validación con esa lr: 48.3 [47.6, 49.0] | 48.57 | ✔ |
| H2 | Completa +0.8 [−0.2, +1.8] | +0.43 [+0.06, +0.83] | ✔ |
| H2 | «Aporta» con el criterio de D-06 (~50 %) | aporta (p de Holm 0.046) | ✔ |
| H3 | Cruda +0.5 [−0.5, +1.5] | −0.64 [−1.04, −0.26] | ✘ |
| H3 | Gana menos que en completa (~65 %) | pierde (−0.64 frente a +0.43) | ✔ |
| H4 | 50 % aleatoria +0.3 [−1.0, +1.5] | −1.14 [−1.57, −0.71] | ✘ |
| H5 | Regiones +0.5 [−0.5, +1.5] | −0.13 [−0.50, +0.23] | ✔ |
| H6 | Sin profundidad 0 [−0.6, +0.5] | +0.31 [+0.08, +0.55] | ✔ |
| H6 | «No concluyente» (~80 %) | aporta (p de Holm 0.035) | ✘ |
| H7 | Ruido de 50 cm 0 [−1.5, +1.0] | −2.14 [−2.57, −1.70] | ✘ |
| H8 | Ninguna condición sale «perjudica» (~80 %) | cruda y 50 % aleatoria, «perjudica» | ✘ |
| H9 | 18.5 min por corrida en el test [17.5, 20] | 18.5 / 18.5 / 18.6 | ✔ |
| H10 | Mejora pequeña con profundidad, menor de 1.5, sin cambiar la robustez; E11du reemplaza a E11d solo si completa y cruda salen «aporta» | Mejora pequeña en completa (+0.43), pero la robustez empeora: pierde en 8 de las 11 condiciones con profundidad degradada. No reemplaza a E11d | ✘ |

**Balance:** 8 ✔, 0 ≈, 6 ✘ (14 predicciones con intervalo o umbral). **Se dio una de las señales que, según
`D12_claude.md`, harían cambiar de idea:** la cruda baja más de 0.5 (−0.64), es decir, la etapa ajustada se
sobreajusta a la rellenada.

## Qué se sostuvo y qué no

- **Se sostuvo** lo que pasa con la profundidad rellenada: una mejora pequeña (+0.43, «aporta»), con la misma lr
  que E11d y un tiempo por corrida un 7 % mayor.
- **Falló** que la robustez no cambiara. Con la profundidad del sensor y con cualquier degradación severa, E11du
  queda por debajo de E11d, y la pérdida crece con la severidad: ruido de 10 / 20 / 50 cm −0.57 / −1.36 / −2.14;
  huecos del 30 / 50 % −1.02 / −1.14; regiones 0.75 / 1.0 −0.71 / −1.08. Empata con el 10 % de huecos y con
  regiones leves.
- **Lo que no vi venir:** sin profundidad mejora (+0.31): 47.74, ahora por encima de solo color (E1u, 47.31). El
  dropout de modalidad entrena justo ese caso (profundidad en cero), y la etapa ajustada se adapta a él.
- **Por qué, como interpretación (no se probó).** Ajustar DeFM con la rellenada (densa, sin huecos ni ruido, y con
  bordes que vienen del color por la colorización de Levin et al.) especializa sus rasgos en esa profundidad: le
  sirve cuando la entrada se le parece y le estorba cuando trae huecos o ruido. Como el ruido y los huecos aleatorios
  se agregan sobre la rellenada, lo que muestran es la especialización en una profundidad limpia, no en los bordes
  del color. En solo profundidad (D-09), ajustar DeFM ayudaba también en la cruda (+3.68): sin color, cualquier
  mejora de esos rasgos se nota; en la fusión, el color ya cubre buena parte de lo que aportan y queda su
  fragilidad.
