# EXTRACTO de las predicciones de la IA (Claude) para D-18: solo E11da

> **Esto es un extracto, no el archivo completo.** D-18 probó tres variantes de E11d; el artículo usa una, E11da (aumento
> fotométrico del color), que es la primera fila de su tabla 2. Las otras dos son de una tesis en curso y no se publican. El texto y
> las cifras son los del original; en la tabla, cada fila se separó por variante y se dejó la de E11da. Lo omitido se marca con […].
> Original: commit local `726914a` (2026-11-09 03:26), antes de entrenar. Resultados: `a21bad2` (2026-11-11 04:57).

**Registradas:** 2026-11-09, antes de entrenar ninguna de las tres variantes. Antes se pasaron las pruebas en CPU con datos sintéticos. La prueba de humo en la GPU (5 pasos) y el cronometraje vienen después de este registro.

**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo. […] El equipo no dio la suya.

## Por qué

- **El aumento enseña colores distintos, no imágenes rotas.** Cubre brillo, contraste, saturación y tono, con
  intensidades menores que las de D-17. Espero que ayude en oscuro, brillo y contraste, más con severidad media y
  fuerte, y poco en ruido, movimiento y sombras.

[…]

## Predicciones y resultado

| # | Qué | Predicción para E11da | Medido | |
|---|---|---|---|---|
| H2 | Color limpio, completa, E11da − E11d | +0.1 [−0.6, +0.8] | +0.61 | ✔ |
| H2 | «Perjudica» en la guarda con la completa | ~10 % | no | ✔ |
| H3 | Δ21 (principal) | +1.5 [+0.4, +3.0] | +2.34 | ✔ |
| H3 | Veredicto «aporta» | ~75 % | aporta | ✔ |
| H5 | Aumento, severidad media: degradaciones vistas en familia (oscuro, brillo, contraste) | +2.3 [+0.8, +4.5] | +1.83 | ✔ |
| H5 | ídem, no vistas (ruido, movimiento, sombras) | +0.7 [−0.3, +1.8] | +2.78 | ✘ |
| H5 | Más en las vistas que en las no vistas | ~85 % | menos: +1.83 frente a +2.78 | ✘ |
| H9 | La peor de las 21, completa; E11d 11.41 | 14 [10, 22] | 15.26 | ✔ |
| H10 | Aporte de la profundidad con el color degradado (DD de D-17), media de las 7 con severidad media; E11d 3.73 | 3.0 [1.8, 4.2] | 4.67 | ✘ |
| H10 | DD de E11da, «aporta más» (Holm sobre 7) | en al menos 5 de 7 (~75 %) | 7 de 7 | ✔ |
| H11 | Qué reemplaza a E11d | E11da, ~20 % […] | E11da | ✘ |

[…]
