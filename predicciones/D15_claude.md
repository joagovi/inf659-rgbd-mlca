# Predicciones de la IA (Claude) para D-15

**Registradas:** 2026-11-06, antes de pasar ninguna imagen del test por M2H-MX-L con sus pesos. Los pesos solo se
cargaron (prueba de carga estricta); el tiempo y la memoria se midieron con pesos aleatorios.
**Quién:** Claude (Anthropic). Desde D-06 estas predicciones hacen de registro previo; el equipo puede agregar la suya
antes de ver resultados.

**Qué se sabía:** todo D-01 a D-14 y lo que muestra su código y su checkpoint (D-15 en `DECISIONES.md`).
- M2H-MX-L publica 65.60 en NYUDv2 (su tabla y su ficha de Hugging Face): DINOv3 ViT-L/16 con LoRA, solo color,
  entrenado 40 épocas con semántica, profundidad, normales y bordes. El nombre interno del checkpoint
  (`best_sem_mIoU__miou_0.656_rmse_0.380`) dice que es el mejor por mIoU en su validación, que es el test.
- Su test: los PNG del NYUD de ASTMT/MTMamba estirados a 480×640, una escala sin volteo, en fp16. Probablemente el
  recorte de 425×560 de Gupta et al.; no tenemos sus archivos.
- El port deja dos lecturas abiertas: la última capa de DINOv3 con o sin la LayerNorm final, y la suma doble o simple
  en la cabeza de bordes. La validación prueba las cuatro con cada recorte.
- GeminiFusion en nuestro protocolo (D-14): cruda 59.64, completa 57.66. DFormerv2-L (D-11): completa 57.93.
  E11d: completa 51.26, cruda 50.41, 50 % aleatoria 45.48, sin profundidad 47.43.
- DINOv3 ViT-B congelado con una capa lineal da 60.78 en NYUv2 ([DINOcular](https://arxiv.org/abs/2608.27226)).

Cifras: mIoU en el test (654 imágenes); entre corchetes, intervalo de ~80 %.

## Por qué

- **Su 65.6 es optimista, pero poco.** Es el mejor de muchas evaluaciones en el test; con 654 imágenes y un modelo
  estable (LoRA, EMA), la elección suma unas décimas.
- **Nuestro cuadro entero es otra geometría.** Entrenó con el recorte de 425×560 estirado: en nuestro protocolo ve
  los objetos un 12 % más chicos y el marco blanco del Kinect. GeminiFusion perdió 0.7 al pasar de su test a nuestros
  datos con su misma profundidad; un ViT preentrenado con escalas variadas debería perder parecido.
- **Al promedio le pesa la distancia entre los dos.** Con pesos iguales, el que acierta ~5 puntos menos arrastra al
  mejor tanto como lo corrige. GeminiFusion sí aporta errores distintos (ve la profundidad, otra arquitectura, otro
  preentrenamiento), así que espero poco efecto, de signo incierto.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| H1 | Validación del port: alguna variante en 65.6 ± 0.5 con el recorte de 425×560 | Sí (~70 %); la mejor da 65.4 [64.9, 65.9]. La adoptada: sin la LayerNorm final (~65 %, la conducta de `transformers` ≥ 4.57) y bordes dobles (~55 %). Entre las dos lecturas de bordes, menos de 0.3 de diferencia (~85 %) |
| H2 | Su variante adoptada con el cuadro entero | 0.6 [0.0, 1.5] por debajo del recorte de 425×560; si el cuadro entero quedara por encima, sus archivos no serían ese recorte |
| H3 | M2H-MX-L en nuestro protocolo (igual en las 13 condiciones) | 64.6 [63.5, 65.5] |
| H4 | M2H-MX-L − E11d, remuestreo pareado | completa +13.3 [+12.0, +14.5]; por encima en las 13 condiciones (~99 %); la mayor diferencia, con el 50 % aleatorio (+19) |
| H5 | M2H-MX-L − GeminiFusion y − DFormerv2-L | − GeminiFusion: cruda +5.0 [+3.5, +6.5], por encima en las 13 (~95 %); − DFormerv2-L: completa +6.7 [+5.2, +8.0] |
| H6 | Promedio de probabilidades (GeminiFusion con la cruda + M2H-MX-L) − M2H-MX-L solo | +0.2 [−0.8, +1.0]; por encima (~55 %); con el IC 95 % por encima de 0 (~25 %) |
| H7 | Costo | ~50 min [40, 70] en total; pico de memoria ≤ 4.5 GB en la GPU (~90 %) |
| H8 | Conclusión | M2H-MX-L es el mejor maestro disponible, por ~5 puntos sobre GeminiFusion y ~13 sobre E11d, y no depende de la profundidad. El segundo maestro (GeminiFusion) no se justifica (~75 %): se destila de M2H-MX-L solo. Lo que decide cuánto aporta es D-16, porque sus etiquetas sobre las 795 imágenes de entrenamiento casi coinciden con las nuestras |

Me haría cambiar de idea:
- Ninguna variante cae en 65.6 ± 0.5: el port o la reconstrucción de su test tienen otra diferencia, y no se reporta
  nada hasta encontrarla.
- En nuestro protocolo cae por debajo de 62: sería muy sensible a la geometría de entrada, y como maestro habría que
  darle nuestras imágenes recortadas y estiradas como en su entrenamiento.
- El promedio supera a M2H-MX-L solo con el IC por encima de 0: entonces vale probar los dos maestros en D-16.
