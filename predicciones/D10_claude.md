# Predicciones de la IA (Claude) para D-10

**Registradas:** 2026-11-03, antes de pasar ninguna imagen por DFormer-T con sus pesos.
**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo (no hay predicción del equipo).

**Qué se sabía:** todos los resultados de D-01 a D-08 y lo que publica DFormer: DFormer-T da 51.8 en NYUv2
([Yin et al., ICLR 2024, Tabla 1](https://arxiv.org/abs/2309.09668)), con 5 escalas y volteo, y con el checkpoint
que su código guarda cuando mejora el mIoU del test (lo evalúa cada época desde la 250; el archivo es de la 368).
Sin profundidad, DFormer-B pasa de 55.6 a 35.2 según otro artículo
([ConD, Tabla I](https://arxiv.org/abs/2607.20326)), con una forma de quitarla que no conocemos. Antes de escribir esto se comprobó, sin pasar el modelo, que sus PNG de profundidad son la
rellenada pasada por `plt.imsave(cmap='Greys_r')` (coinciden con la nuestra a ±2 niveles; con la cruda, no) y que
sus etiquetas de test son las nuestras. Nuestro E11d: completa 51.26, cruda 50.41, sin 47.43, 50 % aleatoria
45.48, ruido de 50 cm 47.43. E11 (la misma suma, sin dropout): cruda 47.71, sin 15.75, 50 % aleatoria 33.39.

**D-10** = DFormer-T con sus pesos de NYUv2, solo inferencia, en las 13 condiciones de nuestro protocolo (ver
`DECISIONES.md`). Codificación principal de la profundidad: la suya (min-max por imagen a 8 bits con `Greys_r`),
con el mínimo y el máximo solo sobre los píxeles válidos y los huecos a 0, como hicimos con DeFM en D-01.
Variante «literal»: el mínimo y el máximo de toda la imagen, como hace `plt.imsave`.

Cifras: mIoU en el test (654 imágenes), una escala sin volteo salvo donde se dice; entre corchetes, intervalo de
~80 %. Las diferencias son respecto de DFormer-T con la profundidad completa, en el mismo protocolo.

## Por qué

- DFormer mete la profundidad en los 13 bloques: multiplica la mitad de los canales de color por una función de
  la profundidad (LEA) y la usa para las consultas de la atención global (GAA). Se entrenó 500 épocas solo con la
  rellenada, sin ninguna degradación. Un hueco en 0 le llega como «lo más cercano de la escena», no como «sin
  medida».
- Nuestra suma sin dropout (E11), con la profundidad entrando por un solo punto, ya pierde 3.4 con la cruda y
  35 sin profundidad. DFormer depende más de ella, así que espero caídas del mismo orden o mayores.
- Los huecos sueltos (aleatoria) son ruido impulsivo en una imagen de 8 bits: el tallo convolucional de la rama
  de profundidad no los promedia, y la compuerta multiplicativa los lleva al color.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| H1 | Validación del port: sus archivos de test y su protocolo (5 escalas + volteo) | 51.8 [51.4, 52.0]. Si queda fuera de 51.8 ± 0.5, no se reporta ninguna condición hasta encontrar la diferencia |
| H2 | Completa con nuestros datos, 5 escalas + volteo | 51.6 [51.0, 52.0] |
| H3 | Completa con nuestros datos, una escala sin volteo (el protocolo de nuestras tablas) | 50.4 [49.2, 51.4] |
| H4 | Variación por la inicialización aleatoria de la NMF de su cabeza (3 semillas, completa) | rango ≤ 0.2 (~80 %) |
| H5 | Cruda (huecos reales del sensor) | −6 [−12, −2.5] |
| H6 | Cruda con la codificación literal | −9 [−16, −4]; peor que la principal en ≥ 1 punto (~75 %) |
| H7 | Sin profundidad | queda en 30 [18, 40] |
| H8 | Huecos aleatorios del 10 / 30 / 50 % | −5 [−12, −1.5] / −14 [−25, −6] / −20 [−32, −10] |
| H9 | Regiones de severidad 0.25 / 0.5 / 0.75 / 1 | −2 [−5, −0.5] / −4 [−9, −1.5] / −6 [−12, −2.5] / −8 [−15, −3] |
| H10 | Ruido de 10 / 20 / 50 cm | −3 [−7, −1] / −7 [−13, −3] / −14 [−22, −7] |
| H11 | DFormer-T − E11d, remuestreo pareado de imágenes | completa −0.9 [−2.2, +0.4]; en las 12 condiciones degradadas DFormer-T queda por debajo (~85 %), y el IC excluye el 0 en al menos 10 (~75 %); cruda −6, sin −17, 50 % aleatoria −15, ruido de 50 cm −11 |
| H12 | DFormer-T sin profundidad frente a nuestro solo color (E1, 44.99) | por debajo (~90 %) |
| H13 | Conclusión | Con la profundidad completa, DFormer-T y E11d empatan en una escala (DFormer-T gana ~1 punto con su evaluación multiescala). Con cualquier degradación, DFormer-T cae bastante más: lo que nos separa no es la precisión sino la robustez, y viene de cómo se entrena y dónde entra la profundidad, no del tamaño |

Me haría cambiar de idea: DFormer-T pierde menos de 2 puntos con la cruda y menos de 5 sin profundidad (un
RGB-D estándar no sería tan frágil y la ventaja de E11d sería menor de lo que decimos), o H1 no se cumple tras
revisar el port (no habría comparación posible).
