# Predicciones de la IA (Claude) para D-19

**Registradas:** 2026-11-13, antes de pasar ninguna imagen por DINOv3 ViT-S/16 o por EfficientViT-B2 con sus pesos, y
antes de escribir el código de las variantes. Hasta aquí:
- del archivo de pesos de timm solo se leyó la cabecera (nombres y formas de los tensores);
- se contaron parámetros de EfficientViT-B1 y B2 con pesos aleatorios, en CPU.

La compuerta de la conversión, las pruebas y la medida de costo vienen después de este registro.

**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo. Si el equipo da la suya, irá en
`predicciones/D19_equipo.md`.

**Qué se sabía:** todo D-01 a D-18 y la auditoría del 2026-11-10.
- **E11da**, la línea base (media de 3 semillas): completa 51.87, cruda 50.91, 50 % aleatoria 45.30, sin profundidad
  47.84, ruido de 50 cm 47.26. Aporte de la profundidad, +4.03. Con el color degradado, la media de las 21
  condiciones es 40.44 y la peor, 15.26.
- **Validación por escenas de E11d:** 47.02 / 47.76 / 47.61 con lr 3e-4 / 1e-3 / 3e-3. En el test da unos 3.5 puntos
  más que en la validación.
- **Solo color con EfficientViT-B1:** E1 (congelado) 44.99; E1u (con la última etapa ajustada) 47.31.
- **ADE20K:** EfficientViT-B1 42.84 y B2 45.94, modelos ajustados enteros. DINOv3 ViT-S/16 47.0 y ViT-L/16 54.9,
  congelados y con una cabeza lineal.
- **DINOv3 en NYUv2, solo color:** M2H-MX-L (ViT-L, LoRA, multitarea) 66.05 medido en D-15; M2H-MX-B (ViT-B) 61.80
  publicado. Con un ViT-S de otra procedencia, SAK publica 54.30 (32 M, todo el modelo ajustado, cuatro tareas).
- **La profundidad sobre un color fuerte:** en DFormerv2-L quitarla cuesta 0.07 (D-11); promediar M2H-MX-L con
  GeminiFusion suma +0.48 (D-15).
- **D-13:** para el ViT-L registré 56.5 [53, 60] el 2026-11-05, antes de D-15. No se corrió. Hoy esperaría más de un
  ViT-L; esa predicción no se toca.
- **Costo estimado en la auditoría:** unos 105 GFLOPs con el ViT-S y unos 46 con el B2, frente a 31.75 de E11d.

**D-19** = dos variantes de E11da que cambian solo el codificador de color (ver `DECISIONES.md`):
- **E11daS:** DINOv3 ViT-S/16. La cabeza del B1 lee sus capas 6, 9 y 12; se ajustan las capas 10 a 12.
- **E11daB2:** el control, EfficientViT-B2 con su cabeza.

Cifras: mIoU en el test, media de 3 semillas. A = completa − sin, el aporte de la profundidad. Δ21 = media de las 21
condiciones con el color degradado y la completa, variante − E11da. Entre corchetes, intervalo de ~80 %. En D-18
acerté 21 de 38: mis intervalos eran estrechos donde el mecanismo era nuevo, así que los del ViT-S van más anchos.

## Por qué

- **El color manda en NYUv2, y el ViT-S es mejor color que el B1.** Congelado y con una cabeza lineal ya da en
  ADE20K más que el B2 ajustado entero (47.0 frente a 45.94). Escalando M2H-MX por la cifra de ADE20K, un sistema
  completo con el ViT-S daría unos 56 en NYUv2. El nuestro pierde unos 3 puntos frente a eso: una sola tarea, cabeza
  estrecha y 9 de las 12 capas congeladas. Espero unos 53 sin profundidad.
- **El control sube menos.** De B1 a B2 hay 3.1 puntos en ADE20K. En NYUv2 las diferencias entre tamaños de una
  misma familia suelen ser algo menores. Espero unos 2.5 puntos sin profundidad.
- **Cuanto mejor el color, menos le queda a la profundidad.** Entre E11da (color de 47.8, aporte +4.03) y M2H-MX-L
  (color de 66, +0.5 al promediar con un RGB-D) hay unos 0.2 puntos de aporte menos por cada punto de color. Con un
  color de 53 quedan unos +2.8. Con el B2, casi lo de E11da.
- **La robustez a la profundidad degradada la da el dropout, no el codificador.** Espero el mismo patrón que en
  E11da: con el 50 % de huecos, por debajo de su propio «sin».
- **DINOv3 resiste mejor el color degradado.** Su preentrenamiento usa variaciones de color, desenfoque y escala de
  grises, y sus 9 capas congeladas no se tocan. El B2 es de la familia del B1 y debería caer como él.

## Predicciones

| # | Qué | E11daS (DINOv3 ViT-S/16) | E11daB2 (control) |
|---|---|---|---|
| H1 | lr elegida en la validación | 3e-4 (~45 %), 1e-3 (~40 %), otra (~15 %) | 1e-3 (~50 %), 3e-3 (~30 %), 3e-4 (~20 %) |
| H1 | Validación con la elegida | 52.3 [49.0, 55.5] | 50.4 [48.6, 52.2] |
| H2 | Completa | 55.8 [52.5, 59.0] | 53.9 [52.2, 55.6] |
| H2 | Completa, variante − E11da | +3.9 [+0.6, +7.1]; «aporta» (~85 %) | +2.0 [+0.3, +3.7]; «aporta» (~80 %) |
| H3 | Sin profundidad | 53.0 [50.0, 56.0] | 50.3 [48.7, 51.9] |
| H4 | Aporte de la profundidad, A | +2.8 [+1.2, +4.4]; «aporta» (~92 %) | +3.6 [+2.4, +4.8]; «aporta» (~98 %) |
| H4 | A menos el de E11da (+4.03) | −1.2 [−2.8, +0.4]: «aporta menos» (~50 %), «no concluyente» (~35 %) | −0.4 [−1.6, +0.8]: «no concluyente» o «no cambia» (~65 %) |
| H5 | Cruda | 55.0 [51.7, 58.3] | 53.0 [51.3, 54.7] |
| H5 | «Perjudica» con la cruda frente a E11da | no (~95 %) | no (~95 %) |
| H6 | 50 % aleatoria | 51.0 [47.5, 54.5]; bajo su «sin» (~80 %) | 47.8 [45.5, 50.1]; bajo su «sin» (~85 %) |
| H6 | Ruido de 50 cm | 52.6 [49.3, 55.9] | 49.8 [48.0, 51.6] |
| H7 | Media de las 21 con el color degradado | 47.3 [43.0, 51.5] | 42.7 [40.5, 45.0] |
| H7 | Δ21 | +6.9 [+2.5, +11.0]; «aporta» (~90 %) | +2.3 [0.0, +4.6]; «aporta» (~75 %) |
| H7 | La peor de las 21 (E11da: 15.26) | 24 [14, 34] | 17 [12, 23] |
| H8 | DD de D-17, media de las 7 con severidad media (E11da: 4.67) | 3.2 [1.2, 5.5]; «aporta más» en 5 o más (~65 %) | 4.5 [3.0, 6.0]; en 5 o más (~85 %) |
| H9 | Desviación entre semillas, completa | 0.35 [0.1, 0.8] | 0.3 [0.1, 0.7] |
| H11 | GFLOPs (E11d: 31.75) | 105 [100, 110] | 46 [43, 49] |
| H11 | Latencia en la 4060, bf16, lote 1 (E11d: 26.2 ms) | 31 ms [27, 38] | 30 ms [27, 35] |
| H11 | Segundos por paso de entrenamiento (E11d: 0.18) | 0.27 [0.22, 0.36] | 0.23 [0.20, 0.29] |
| H11 | Pico de memoria al entrenar (E11da: 2.1 GB) | 3.0 GB [2.4, 4.0] | 2.6 GB [2.2, 3.3] |

| # | Qué | Predicción |
|---|---|---|
| H2 | Completa, E11daS − E11daB2 | +1.9 [−1.7, +5.5]; «aporta» (~60 %), «perjudica» (~15 %) |
| H7 | Δ21, E11daS − E11daB2 | +4.6 [0.0, +9.0] |
| H10 | Compuerta de la conversión (tolerancia 1e-3) | Pasa (~90 %); error relativo máximo por debajo de 1e-4 (~80 %) |
| H11 | Cola entera | 6.3 h [5.3, 8.0] |
| H12 | Qué queda como candidata, con la regla de `DECISIONES.md` | E11daS (~57 %); E11daB2 (~27 %); ninguna (~16 %) |
| H13 | Conclusión | Los dos codificadores mejoran a E11da, y el ViT-S más que el B2: el preentrenamiento cuenta más allá del tamaño. La profundidad sigue aportando con el ViT-S, pero menos (unos +2.8 frente a +4.03). El ViT-S resiste mucho mejor el color degradado. Cuesta unas 3.3 veces los FLOPs de E11d, aunque en la 4060 la latencia sube poco, porque DeFM domina |

**Señales que me harían cambiar de idea:**
- **E11daS sin profundidad por debajo de 50.** Los rasgos de DINOv3 no pasan por la cabeza estrecha con solo tres
  capas ajustadas: el cuello de botella es la receta, no el extractor.
- **E11daB2 igual o mejor que E11daS con la completa.** A este tamaño, preentrenar con segmentación supervisada en
  ADE20K, que tiene clases de interiores, rinde tanto como DINOv3.
- **A de E11daS de 1 punto o menos.** Los rasgos de DINOv3 ya traen la geometría. Con el color limpio, la rama de
  profundidad no paga su costo.
- **La validación elige 1e-4 para E11daS.** Las capas del ViT piden una lr menor de la que da el factor 0.1.
- **La compuerta falla.** `transformers` y timm no calculan lo mismo con estos pesos. Habría que encontrar la
  diferencia antes de entrenar nada.
