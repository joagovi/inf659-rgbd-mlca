# Predicciones de la IA (Claude) para D-09

**Registradas:** 2026-11-03, antes de lanzar `tools/cola_d09.sh`.
**Quién:** Claude (Anthropic). Si el equipo da la suya, irá en `predicciones/D09_equipo.md`.

**Declaración: no son del todo ciegas.** Antes de escribirlas vi un resultado parcial, sin buscarlo: al cronometrar
249 pasos en la validación por escenas (con el calendario de lr completo comprimido en esos 249 pasos, de los 4 980
de una corrida de validación), E0d dio 22.97 y E0du 26.11 de mIoU. Las cifras de abajo ya lo tienen en cuenta.

**Qué se sabía:** todos los resultados de D-01 a D-08. Solo color: E1 44.99 (acierto por píxel 72.4 %) y E1u 47.31.
La suma sin dropout pierde, con la cruda, 4.2 (E2c, color congelado) y 3.4 (E11); con el 50 % aleatorio, ~17 (las
dos); con ruido de 50 cm, 8.3 (E2c) y 11.5 (E11). En la cruda falta el 32 % de los píxeles del cuadro (D-08). DeFM
ResNet-18 en sondeo lineal, solo profundidad: 19.85 en SUN RGB-D y 22.47 en ScanNet
([Patel et al., Tabla V](https://arxiv.org/abs/2601.18923)).

**D-09** = solo profundidad: DeFM (C3/P4/C5) → W (1×1) → la cabeza de EfficientViT, sin color (ver `DECISIONES.md`).
E0d: DeFM congelado, entrenado con la rellenada. E0dr: ídem, con la cruda. E0du: E0d con la última etapa del ResNet de
DeFM ajustada (lr × 0.1).

Cifras: mIoU en el test, media de 3 semillas; entre corchetes, intervalo de ~80 %.

## Por qué

- DeFM se preentrenó para robótica (geometría), no para las clases de un interior: en sondeo lineal da ~20 en SUN
  RGB-D. Con una cabeza multiescala entrenada y en NYUv2 (algo más fácil que SUN RGB-D), espero unos 10 puntos más,
  con el freno de tener solo 795 imágenes.
- La profundidad no ve lo plano: cuadros, papeles, toallas, alfombras, pizarras, televisores contra la pared. Esas
  clases quedan cerca de 0. Las estructurales (piso, pared, techo, cama, sofá, inodoro) se acercan al color.
- La rellenada no es solo profundidad: la colorización de Levin et al. propaga la profundidad guiándose por la imagen
  en gris, así que en las zonas rellenadas lleva bordes del color. La medida limpia es E0dr con la cruda.
- Sin color que compense, los huecos y el ruido pesan más que en la suma: donde falta la profundidad, la red solo
  tiene el contexto.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| H1 | E0d con profundidad completa | 31 [27, 35]; acierto por píxel ~60 % [55, 65] |
| H2 | E0d − E1 (solo profundidad frente a solo color) | −14 [−18, −10]: la profundidad sola rinde ~70 % de lo que rinde el color |
| H3 | E0du − E0d (ajustar la última etapa de DeFM) | completa +3 [+1, +5] («aporta», ~75 %) |
| H4 | E0du − E1u | −13 [−18, −9] |
| H5 | Huecos del sensor: E0d cruda − E0d completa | −9 [−14, −5] |
| H6 | E0dr − E0d (entrenar con la cruda) | cruda +4 [+1.5, +7] («aporta», ~80 %); completa −1 [−2.5, 0] |
| H7 | E0dr con la cruda (solo el sensor, nada del color) | 26 [21, 31] |
| H8 | Huecos aleatorios, regiones y ruido (E0d, diferencia con completa) | 10 % aleatoria −3 [−6, −1]; 50 % aleatoria: queda en ≤ 15 (~75 %); regiones −6 [−10, −3]; ruido de 10 cm −2 [−4, −0.5]; de 50 cm −15 [−22, −8] |
| H9 | Sin profundidad | < 3 en las tres (salida casi constante) |
| H10 | Por clase | E0d supera a E1 en a lo sumo 3 de las 40 clases (~75 %); al menos 8 clases con IoU < 5 |
| H11 | lr | E0d y E0dr: 3e-3 (~45 %) o 1e-3 (~40 %); E0du: 1e-3 (~50 %) |
| H12 | Conclusión | La profundidad sola reconoce la estructura de la escena, pero no los objetos planos: queda muy por debajo del color (~14 puntos) y bastante por encima del sondeo lineal de DeFM. Con los huecos del sensor, lo que más ayuda es entrenar con ellos |

Me haría cambiar de idea: E0d ≥ 40 (la profundidad sola casi alcanza al color), o E0du − E0d ≤ 0 (con 795 imágenes,
ajustar DeFM no ayuda).
