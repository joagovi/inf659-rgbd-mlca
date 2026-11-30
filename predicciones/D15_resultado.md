# Predicciones para D-15: resultado

Contraste de `predicciones/D15_claude.md` (registradas el 2026-11-06, antes de pasar ninguna imagen del test por
M2H-MX-L con sus pesos) con lo medido el 2026-11-07 (`tools/evaluar_m2hmx.py`; salidas y registro en `runs/externos/`,
`d15.log`).
- La validación y nuestro protocolo corrieron de 07:10 a 07:46.
- El promedio con GeminiFusion falló a las 07:47: Windows se quedó sin memoria virtual tras un reinicio, con el
  archivo de paginación todavía creciendo.
- El promedio y la comparación se relanzaron de 20:37 a 20:51.

Analizado el 2026-11-07. El equipo no dio predicción. Las predicciones originales no se tocan.

Leyenda:
- ✔ dentro del intervalo;
- ✘ fuera, o con el sentido del efecto equivocado;
- ≈ fuera por menos de 0.3, con el sentido correcto;
- — no se puede decidir.

Diferencias: remuestreo pareado de imágenes (B = 2000), IC 95 % entre corchetes. E11d y E11r: media de sus 3
semillas. Las predicciones daban intervalos de ~80 %.

## La de la IA

| # | Predicción | Medido | |
|---|---|---|---|
| H1 | Alguna variante en 65.6 ± 0.5 con el recorte de 425×560 (~70 %) | No: la mejor se pasa por 0.32. Por la regla fijada antes de correr, se adoptó el cuadro entero (66.05, a 0.45) | ✘ |
| H1 | La mejor con ese recorte: 65.4 [64.9, 65.9] | 66.42 | ✘ |
| H1 | La adoptada, sin la LayerNorm final (~65 %) | con ella: 66.42 frente a 59.33 sin ella | ✘ |
| H1 | La adoptada, con los bordes dobles (~55 %) | las dos lecturas dan lo mismo; la adoptada lleva «simple» por desempate | — |
| H1 | Entre las dos lecturas de bordes, menos de 0.3 (~85 %) | 0.00 en las cuatro variantes (y el mismo acierto) | ✔ |
| H2 | El cuadro entero, 0.6 [0.0, 1.5] por debajo del recorte | 0.37 por debajo (66.05 frente a 66.42) | ✔ |
| H3 | Nuestro protocolo: 64.6 [63.5, 65.5] | 66.05 | ✘ |
| H4 | M2H-MX-L − E11d, completa: +13.3 [+12.0, +14.5] | +14.79 [+13.26, +16.30] | ≈ |
| H4 | Por encima de E11d en las 13 condiciones (~99 %) | sí, con el IC sin el 0 en todas | ✔ |
| H4 | La mayor diferencia, con el 50 % aleatorio (+19) | sí: +20.57 [+18.96, +22.22] | ✔ |
| H5 | − GeminiFusion, cruda: +5.0 [+3.5, +6.5] | +6.41 [+5.02, +7.81] | ✔ |
| H5 | Por encima de GeminiFusion en las 13 (~95 %) | sí, con el IC sin el 0 en todas | ✔ |
| H5 | − DFormerv2-L, completa: +6.7 [+5.2, +8.0] | +8.11 [+6.71, +9.52] | ≈ |
| H6 | Promedio (GeminiFusion con la cruda + M2H-MX-L) − M2H-MX-L: +0.2 [−0.8, +1.0] | +0.48 [−0.18, +1.10] | ✔ |
| H6 | Por encima (~55 %) | sí, en la estimación puntual | ✔ |
| H6 | Con el IC 95 % por encima de 0 (~25 %) | no, como era más probable según la predicción | ✔ |
| H7 | Costo: ~50 min [40, 70] | 48 min (validación 27.8, protocolo 6.4, promedio 13.2, comparación 0.3), sin contar el relanzamiento | ✔ |
| H7 | Pico de memoria ≤ 4.5 GB en la GPU (~90 %) | 3.43 GB en la validación (lote 4) | ✔ |
| H8 | El mejor maestro, por ~5 puntos sobre GeminiFusion y ~13 sobre E11d | sí, por más: +6.41 sobre GeminiFusion con la cruda (su mejor condición) y +14.79 sobre E11d con la completa | ✔ |
| H8 | No depende de la profundidad | no la usa como entrada: el mismo 66.05 en las 13 condiciones | ✔ |
| H8 | El segundo maestro no se justifica; se destila de M2H-MX-L solo (~75 %) | el IC del promedio incluye el 0: un solo maestro | ✔ |
| H8 | Cuánto aporta lo decide D-16 | pendiente | — |

**Balance:** 14 ✔, 2 ≈ y 4 ✘ en 20 predicciones decidibles; 2 no se pueden decidir.
- Los cuatro ✘ y los dos ≈ van en el mismo sentido: el port da algo más de lo que esperaba.
- De las señales que, según `D15_claude.md`, harían cambiar de idea, no se dio ninguna:
  - Con el recorte de 425×560 ninguna variante quedó en 65.6 ± 0.5, pero porque la mejor se pasa por encima; el
    cuadro entero sí quedó dentro.
  - En nuestro protocolo no cae por debajo de 62.
  - El promedio no supera a M2H-MX-L con el IC por encima de 0.

## Qué se sostuvo y qué no

- **El port funciona y da algo más de lo publicado (H1-H3).**
  - Con el recorte de 425×560 da 66.42, y con el cuadro entero, 66.05, frente al 65.6 publicado.
  - Un error del port bajaría la cifra; aquí sube.
  - Lecturas posibles, no aisladas:
    - su evaluación en fp16 y la nuestra en fp32;
    - sus PNG del NYUD de ASTMT frente a nuestro .mat;
    - el estirado de cada uno.
  - Esperaba que nuestro cuadro entero le costara como a GeminiFusion (−0.7). Le cuesta 0.37 frente al recorte y
    queda 0.45 por encima de lo publicado: es el ✘ de H3.
- **La LayerNorm final vale 7 puntos (H1 ✘).**
  - Sin ella: 59.33 con el recorte y 58.14 con el cuadro entero.
  - Con ella: 66.42 y 66.05.
  - El checkpoint se entrenó leyendo la última capa de DINOv3 normalizada. Con `transformers` ≥ 4.57, que la
    devuelve sin normalizar, su código publicado perdería unos 7 puntos (deducido del port; no probado con su
    código). Vale la pena avisarles.
- **Cuál de las dos lecturas de la cabeza de bordes se use no cambia la segmentación.** Las dos (suma doble o
  simple) dan el mismo mIoU y el mismo acierto en las cuatro variantes, así que la MSCA que le falta al checkpoint no
  afecta a la semántica. No se midió cuánto aporta la corrección por bordes en sí.
- **Está por encima de todo lo medido, en las 13 condiciones (H4, H5).**
  - **Frente a E11d:** +14.79 con la completa, +15.64 con la cruda, +18.61 sin profundidad y +20.57 con el 50 %
    aleatorio.
  - **Frente a E11r,** nuestro mejor modelo con el sensor real: +14.66 [+13.17, +16.19] con la cruda.
  - **Frente a GeminiFusion:** +6.41 con su condición de entrenamiento (la cruda). Contra los RGB-D la brecha crece
    cuando la profundidad se degrada, porque M2H-MX-L no la mira.
  - **Frente a DFormerv2-L:** la brecha es casi constante (+8.11 a +8.19), porque ninguno de los dos usa de verdad la
    profundidad (D-11).
- **Un modelo de solo color supera por más de 6 puntos a todos los RGB-D medidos. No prueba que la profundidad
  sobre: cambian a la vez cuatro cosas.**
  - el preentrenamiento: DINOv3 sobre LVD-1689M, frente al EfficientViT-B1 de ADE20K de E11d;
  - el tamaño: 353 M, 21 veces los 16.7 M de E11d;
  - el decodificador: Mamba;
  - la supervisión: entrena con profundidad, normales y bordes como salidas.

  Es decir, sí usa la profundidad, pero solo como señal de entrenamiento, no como entrada: la idea de la cabeza
  auxiliar de la propuesta B del curso. D-13 (E11dino) aísla una de esas cuatro cosas: el codificador de color.
- **La ventaja es amplia, no de unas pocas clases** (IoU por clase con la completa, frente a la media de E11d; sin
  IC, y algunas clases salen en pocas imágenes).
  - Mediana por clase: +13.9.
  - Mayores ganancias:
    - pizarra blanca, +45.4 (47.6 → 93.0);
    - bolso, +26.2 (8.6 → 34.7);
    - televisor, +24.5;
    - caja, +23.9;
    - puerta, +23.7;
    - almohada, +23.2.
  - Menores: suelo +4.2 y pared +7.3.
  - Solo pierde en la cortina de ducha (−2.6).
  - E11d tiene 6 clases bajo 30 de IoU, y M2H-MX-L, 1.
- **Un solo maestro (H6 ✔).**
  - El promedio con GeminiFusion suma +0.48 [−0.18, +1.10] sobre M2H-MX-L solo. Con el IC que incluye el 0, y por la
    regla fijada antes de correr, D-16 destila solo de M2H-MX-L.
  - El promedio sí queda muy por encima de GeminiFusion (+6.89 [+5.88, +7.88]): la mezcla la lleva el mejor de los
    dos.

## Qué no se probó

- Su test con sus PNG originales, y en fp16: el exceso de 0.45-0.82 sobre lo publicado no se aisló.
- Un solo checkpoint, elegido mirando el test (su validación son las 654 del test): favorece un poco sus cifras. El IC
  remuestrea imágenes, sin la variación entre entrenamientos.
- La calidad de sus predicciones en las 795 imágenes de entrenamiento, que también usó para entrenar. Es lo que
  limita la destilación de D-16. En esas imágenes, el 17.6 % de los píxeles no tiene etiqueta: 7.8 puntos en el
  marco del Kinect y 9.8 dentro de la imagen.
- Cuánto aporta la corrección por bordes en sí: solo se compararon sus dos lecturas.
- El promedio con pesos distintos de mitad y mitad, o por clase: elegir los pesos pediría una validación aparte del
  test.
- Varias escalas y volteo: su evaluación y la nuestra usan una sola escala.
- Nada de esto habla de los surcos: M2H-MX-L conoce las 40 clases de interiores de NYUv2. Tampoco es un modelo para el
  robot: 353 M y 0.64 s por imagen en la 4060 (fp32, lote 4).
