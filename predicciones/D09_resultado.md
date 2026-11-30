# Predicciones para D-09: resultado

Contraste de `predicciones/D09_claude.md` (registradas el 2026-11-03, antes de lanzar `tools/cola_d09.sh`) con lo
medido ese mismo día. Test, media de 3 semillas; criterio con Holm de `tools/criterio_d06.py`
(`runs/rgbd/criterio_d09.txt`). El equipo no dio predicción. Las predicciones originales no se tocan. ✔ dentro del
intervalo; ✘ fuera, o con el sentido del efecto equivocado; ≈ fuera por menos de 0.3 con el sentido correcto.

Recordatorio: no eran del todo ciegas (al cronometrar 249 pasos de validación se vio E0d 22.97 y E0du 26.11).

## La de la IA

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | E0d completa 31 [27, 35] | 31.06 | ✔ |
| H1 | Acierto por píxel de E0d ~60 % [55, 65] | 62.1 % | ✔ |
| H2 | E0d − E1 −14 [−18, −10] | −13.93 | ✔ |
| H3 | E0du − E0d completa +3 [+1, +5], «aporta» | +4.76, «aporta» | ✔ |
| H4 | E0du − E1u −13 [−18, −9] | −11.49 | ✔ |
| H5 | E0d cruda − completa −9 [−14, −5] | −9.74 | ✔ |
| H6 | E0dr − E0d cruda +4 [+1.5, +7], «aporta» | +9.28, «aporta» | ✘ (el sentido, bien) |
| H6 | E0dr − E0d completa −1 [−2.5, 0] | −5.40, «perjudica» | ✘ (el sentido, bien) |
| H7 | E0dr con la cruda 26 [21, 31] | 30.60 | ✔ |
| H8 | E0d 10 % aleatoria −3 [−6, −1] | −12.93 | ✘ |
| H8 | E0d 50 % aleatoria ≤ 15 (~75 %) | 1.63 | ✔ |
| H8 | E0d regiones −6 [−10, −3] | −7.57 | ✔ |
| H8 | E0d ruido de 10 cm −2 [−4, −0.5] | −10.65 | ✘ |
| H8 | E0d ruido de 50 cm −15 [−22, −8] | −25.87 | ✘ |
| H9 | Sin profundidad < 3 en las tres | 0.54 / 0.43 / 0.45 | ✔ |
| H10 | E0d supera a E1 en a lo sumo 3 clases (~75 %) | 1 («pillow», 39.1 frente a 38.7) | ✔ |
| H10 | Al menos 8 clases con IoU < 5 | 3 («bag» 2.6, «whiteboard» 4.4, «box» 4.5) | ✘ |
| H11 | lr de E0d: 3e-3 o 1e-3 | 1e-2 | ✘ |
| H11 | lr de E0dr: 3e-3 o 1e-3 | 3e-4 | ✘ |
| H11 | lr de E0du: 1e-3 | 3e-3 | ✘ |
| H12 | La profundidad sola reconoce la estructura y no los objetos planos; ~14 bajo el color; muy sobre el sondeo lineal de DeFM; con los huecos del sensor, lo que más ayuda es entrenar con ellos | Se cumple (ver abajo) | ✔ |

**Balance:** 12 ✔, 9 ✘ (21 predicciones). No se dio ninguna de las dos señales que, según `D09_claude.md`, harían
cambiar de idea (E0d ≥ 40; E0du − E0d ≤ 0).

## Qué se sostuvo y qué no

- **Se sostuvo el nivel.** La profundidad sola da 31.06, unos dos tercios del color (H1, H2, H4). Ajustar la última
  etapa de DeFM aporta (H3), y sin profundidad no queda nada (H9).
- **Se sostuvo lo de la estructura.** En 12 clases con volumen (piso, pared, techo, cama, sofá, silla, mesa,
  inodoro, bañera, mueble, encimera, mesa de noche), E0d llega a 53.8 de IoU medio frente a 62.0 del color (87 %).
  En 12 planas (cuadro, pizarra, papel, libros, televisor, toalla, persiana, cortina, espejo, ventana, ropa,
  alfombra), llega a 20.1 frente a 41.3 (49 %).
- **Falló la fragilidad, por mucho.** Esperaba que, sin color que compense, los huecos y el ruido pesaran más que en
  la suma, pero no tanto. Con un 10 % de huecos dispersos E0d pierde 12.9 (esperaba 3), y con 10 cm de ruido 10.7
  (esperaba 2). En las mismas condiciones E11d pierde 0.89 y 1.22.
- **Falló el tamaño de entrenar con la cruda** (H6). La red de solo profundidad se especializa en el patrón de
  huecos mucho más que la suma: +9.28 en la cruda y −5.40 con la rellenada, frente a +0.98 y −0.63 de E11r − E11d
  (D-08).
- **Falló cuántas clases quedaban en cero** (H10). Las planas no caen a 0: quedan en ~20.
- **La cautela de la colorización no se vio en los números.** E0dr con la cruda (30.60) rinde casi lo mismo que E0d
  con la rellenada (31.06). Por grupos, también: planas 19.6 frente a 20.1; con volumen 53.7 frente a 53.8. Lo que
  reconoce sale del sensor, no de bordes del color filtrados por el relleno de Levin et al.
- **Las lr** (H11): fallé las tres. El barrido de E0d fue casi plano (de 29.59 a 30.82).
