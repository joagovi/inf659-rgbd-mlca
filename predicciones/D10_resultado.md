# Predicciones para D-10: resultado

Contraste de `predicciones/D10_claude.md` (registradas el 2026-11-03, antes de pasar ninguna imagen por la red con
sus pesos) con lo medido ese mismo día (`tools/evaluar_dformer.py`; salidas y registro en `runs/externos/`). El
equipo no dio predicción. Las predicciones originales no se tocan. ✔ dentro del intervalo; ✘ fuera, o con el sentido
del efecto equivocado; ≈ fuera por menos de 0.3 con el sentido correcto. Caídas: frente a la completa de DFormer-T
(51.56), con la codificación principal («validos») salvo en H6.

## La de la IA

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | Sus archivos, 5 escalas + volteo: 51.8 [51.4, 52.0]; criterio del port 51.8 ± 0.5 | 52.28: el port pasa el criterio | ≈ |
| H2 | Nuestros datos, 5 escalas + volteo: 51.6 [51.0, 52.0] | 52.34 | ✘ |
| H3 | Nuestros datos, una escala sin volteo: 50.4 [49.2, 51.4] | 51.56 | ≈ |
| H4 | Rango por la semilla de la NMF ≤ 0.2 (~80 %) | 0.14 (51.56 / 51.46 / 51.42) | ✔ |
| H5 | Cruda −6 [−12, −2.5] | −4.90 | ✔ |
| H6 | Cruda con la codificación literal −9 [−16, −4] | −6.84 | ✔ |
| H6 | La literal, peor que la principal en ≥ 1 (~75 %) | 1.94 peor | ✔ |
| H7 | Sin profundidad 30 [18, 40] | 25.43 | ✔ |
| H8 | 10 % aleatoria −5 [−12, −1.5] | −10.62 | ✔ |
| H8 | 30 % aleatoria −14 [−25, −6] | −18.78 | ✔ |
| H8 | 50 % aleatoria −20 [−32, −10] | −22.75 | ✔ |
| H9 | Regiones 0.25: −2 [−5, −0.5] | −0.41 | ≈ |
| H9 | Regiones 0.5: −4 [−9, −1.5] | −1.80 | ✔ |
| H9 | Regiones 0.75: −6 [−12, −2.5] | −5.22 | ✔ |
| H9 | Regiones 1: −8 [−15, −3] | −10.08 | ✔ |
| H10 | Ruido de 10 cm −3 [−7, −1] | −5.85 | ✔ |
| H10 | Ruido de 20 cm −7 [−13, −3] | −8.67 | ✔ |
| H10 | Ruido de 50 cm −14 [−22, −7] | −13.19 | ✔ |
| H11 | DFormer-T − E11d completa −0.9 [−2.2, +0.4] | +0.30 [−1.07, +1.66] | ✔ |
| H11 | Por debajo de E11d en las 12 degradadas (~85 %) | en 11; en regiones 0.25, +0.07 | ✘ |
| H11 | IC sin el 0 en al menos 10 de las 12 (~75 %) | en 10 (no en regiones 0.25 ni 0.5) | ✔ |
| H11 | Cruda −6, sin −17, 50 % aleatoria −15, ruido de 50 cm −11 (sin intervalo) | −3.76, −22.00, −16.67, −9.05 | — |
| H12 | Sin profundidad, por debajo de E1 (44.99) (~90 %) | 25.43 | ✔ |
| H13 | Empatan con profundidad completa; los separa la robustez, que viene de cómo se entrena y dónde entra la profundidad, no del tamaño | Se cumple (ver abajo) | ✔ |

**Balance:** 18 ✔, 3 ≈, 2 ✘ (23 predicciones con intervalo o umbral). No se dio ninguna de las señales que, según
`D10_claude.md`, harían cambiar de idea (cruda −4.90, no menos de 2; sin profundidad −26.13, no menos de 5; H1 se
cumple).

## Qué se sostuvo y qué no

- **Se sostuvo lo central.** Con profundidad completa empatan (+0.30, IC [−1.07, +1.66]). Con cualquier degradación
  salvo regiones leves, DFormer-T queda por debajo, y la brecha crece con la severidad: −9.42 con el 10 % aleatorio,
  −16.67 con el 50 %, −22.00 sin profundidad.
- **Subestimé su rendimiento limpio** (H1-H3). Esperaba perder ~1 punto entre el port y nuestra cadena de datos, y no
  se perdió nada: sus archivos dan 52.28 y los nuestros 52.34. Su 51.8 publicado coincide con una escala y volteo
  (51.67), la configuración que publican para T.
- **Subestimé la caída con huecos dispersos pequeños.** El intervalo la cubría, pero la cifra central no: −10.6 con el
  10 % aleatorio (esperaba −5). Es el patrón de la red de solo profundidad de D-09 (−12.9).
- **Lo que no vi venir.** Con la cruda (46.66), DFormer-T queda por debajo de nuestro solo color (E1u, 47.31): con el
  Kinect tal cual, ignorar la profundidad rinde más que dársela. Sin profundidad (25.43) rinde menos que nuestra red
  de solo profundidad (E0d, 31.06).
- **Contexto ya medido (D-06 y D-07).** Nuestra suma sin dropout (E11) también se rompe sin profundidad: 15.75, peor
  que DFormer-T (25.43). Con huecos dispersos aguanta más (10 %: 48.48 frente a 40.94; 50 %: 33.39 frente a 28.81).
  La caída sin profundidad es la de cualquier RGB-D entrenado sin profundidad faltante. La sensibilidad a los huecos
  pequeños parece venir de dónde entra la profundidad: en los 13 bloques de DFormer, frente a 4 puntos en E11. Esto
  último es una interpretación, no se probó.
