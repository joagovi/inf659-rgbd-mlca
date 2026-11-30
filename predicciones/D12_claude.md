# Predicciones de la IA (Claude) para D-12

**Registradas:** 2026-11-04, antes de lanzar `tools/cola_d12.sh` y de correr ninguna prueba con E11du (ni siquiera
las de humo).
**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo; si el equipo da la suya, irá en
`predicciones/D12_equipo.md`.

**Qué se sabía:** todo D-01 a D-11. E11d (media de 3 semillas): completa 51.26, cruda 50.41, 50 % aleatoria 45.48,
regiones 50.57, sin profundidad 47.43, ruido de 50 cm 47.43; por semilla, completa 50.97 / 51.17 / 51.65. Validación
por escenas de E11d: 47.02 / 47.76 / 47.61 con lr 3e-4 / 1e-3 / 3e-3 (elegida 1e-3). Solo profundidad (D-09): ajustar
la última etapa de DeFM sube E0d de 31.06 a 35.82 (+4.76), en las 3 semillas; con la cruda, de 21.31 a 25.00. La
profundidad le suma a E11d +3.95 sobre solo color (E1u 47.31).

**D-12** = E11du: E11d con la última etapa del ResNet de DeFM (`layer4`, 8.39 M) también ajustada, con la lr 10
veces menor, como la del color (ver `DECISIONES.md`). Entrena ~12.5 M en lugar de 4.1 M; en inferencia es la misma
red, con el mismo costo.

Cifras: mIoU en el test, media de 3 semillas; diferencias E11du − E11d; entre corchetes, intervalo de ~80 %.

## Por qué

- En solo profundidad, ajustar DeFM rindió mucho porque la cabeza no tenía otra fuente: los rasgos de DeFM eran
  todo. En la fusión el color ya resuelve casi todo y la profundidad aporta ~4 puntos; aunque los rasgos de
  profundidad mejoren tanto como en E0du, solo una parte llega a la segmentación final.
- Lo que la red puede ganar es que DeFM aprenda lo que el color no ve (bordes de muebles contra la pared, el piso
  frente a la alfombra). Lo que puede perder es que la etapa ajustada se especialice en la rellenada, que lleva
  bordes del color (colorización de Levin et al.): esa ganancia no se traslada a la cruda.
- Sin profundidad la entrada de DeFM es constante; ajustar `layer4` cambia ese vector constante, pero el dropout
  (30 %) entrena también ese caso, así que espero el mismo resultado que E11d.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| H1 | lr elegida en la validación | 1e-3, como E11d (~60 %); validación con esa lr: 48.3 [47.6, 49.0] |
| H2 | Completa | +0.8 [−0.2, +1.8]; «aporta» con el criterio de D-06 (~50 %) |
| H3 | Cruda | +0.5 [−0.5, +1.5]; gana menos que en completa (~65 %) |
| H4 | 50 % aleatoria | +0.3 [−1.0, +1.5] |
| H5 | Regiones | +0.5 [−0.5, +1.5] |
| H6 | Sin profundidad | 0 [−0.6, +0.5]; «no concluyente» (~80 %) |
| H7 | Ruido de 50 cm | 0 [−1.5, +1.0] |
| H8 | Ninguna condición sale «perjudica» con el criterio de D-06 | ~80 % |
| H9 | Tiempo por corrida en el test | 18.5 min [17.5, 20] (E11d: 17.4) |
| H10 | Conclusión | Ajustar DeFM dentro de E11d da una mejora pequeña con profundidad, menor de 1.5 puntos, y no cambia la robustez. El cuello de botella de la fusión no son los rasgos de DeFM congelados sino el color y el tamaño de la red. Si se confirma, E11du reemplaza a E11d solo si la mejora en completa y en cruda sale «aporta»; el costo en la Jetson es el mismo |

Me haría cambiar de idea: la mejora en completa supera +2 (los rasgos congelados de DeFM sí eran un cuello de
botella), o la cruda baja más de 0.5 (la etapa ajustada se sobreajusta a la rellenada).
