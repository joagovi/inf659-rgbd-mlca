# Registro de decisiones, segunda parte (D-09 a D-25)

Continúa [`DECISIONES.md`](DECISIONES.md), que llega hasta D-08 y no se modificó. Es un resumen: para cada decisión dice qué
se preguntó, cuándo se registraron el diseño y las predicciones, la regla, la predicción principal, lo medido y dónde
comprobarlo. Las predicciones completas, tal como se escribieron, están en [`predicciones/`](predicciones/), y las cifras se
recalculan en los cuadernos [14](notebooks/14_fase_b_intervencion.ipynb) y [15](notebooks/15_fase_c_estres.ipynb).

**Quién escribió qué (uso de IA).** El código, los análisis y las predicciones numéricas de D-09 a D-25 se escribieron con
asistencia de IA (Claude, Anthropic); el equipo decidió qué se probaba y qué se adoptaba. El
equipo no registró predicciones propias en estas rondas. Las suyas son las de E1, E2, E4 y E5 (`DECISIONES.md`) y una de D-08
(`predicciones/D08_equipo.md`); ver [`predicciones/LEEME.md`](predicciones/LEEME.md).

**Trazabilidad.** Cada predicción se registró en un commit anterior a su resultado. Esos commits (las cifras de 7 caracteres)
están en la rama de trabajo local del equipo, que no se publica porque contiene un port de terceros sin permiso de
redistribución (M2H-MX); se citan con su fecha.

## Cómo se midió

- Test oficial de NYUv2 (654 imágenes), media de 3 semillas, una escala y sin volteo. La tasa de aprendizaje se elige en una
  validación por escenas del entrenamiento.
- Los intervalos son por remuestreo pareado de imágenes, al nivel de Holm cuando hay varias comparaciones.
- **Color degradado** (desde D-17): 7 degradaciones (oscuro, ruido, poca luz, brillo, contraste, movimiento y sombras), cada una
  en 3 intensidades. Solo se degrada el color. Δ21 es la diferencia en la media de las 21 condiciones.

| Veredicto | De D-06 (`tools/criterio_d06.py`) |
|---|---|
| «aporta» | la diferencia es mayor que 0, su intervalo excluye el 0, el signo se repite en las 3 semillas y la p de Holm es menor que 0.05 |
| «perjudica» | lo simétrico |
| «no aporta» | \|diferencia\| < 0.3 y el intervalo incluye el 0 |
| «no concluyente» | cualquier otro caso |

## Resumen

| Decisión | Qué prueba | Predicho | Medido | Qué se decidió |
|---|---|---|---|---|
| D-09 | la profundidad sola (E0d, E0du, E0dr) | E0d 31 [27, 35] | 31.06 | referencia; E0du 35.82 y, con la cruda, E0dr 30.60 |
| D-10 | DFormer-T en este protocolo | sin profundidad 30 [18, 40] | 25.43 | referencia publicada |
| D-11 | DFormerv2-L en este protocolo | sin profundidad −8 | −0.07 | referencia; casi no usa la profundidad |
| D-12 | ajustar la última etapa de DeFM (E11du) | completa +0.8 | +0.43, pero −0.64 con la cruda | no se adopta |
| D-14 | GeminiFusion en este protocolo | cruda 59.8 | 59.64 | referencia |
| D-15 | M2H-MX-L (solo color) en este protocolo | 64.6 | 66.05 | referencia |
| D-17 | E11d con el color degradado | «aporta más» en 4 a 6 de 7 | en las 7 | fija el protocolo del color |
| D-18 (E11da) | aumento fotométrico del color | Δ21 +1.5 | +2.34 | E11da reemplaza a E11d |
| D-19 | DINOv3 ViT-S/16 (E11daS); control EfficientViT-B2 | +3.9 | +6.64; B2, −1.27 no concluyente | E11daS |
| D-21 | solo color con ViT-S (E1aS) | E11daS − E1aS +1.1 | +2.56 | control |
| D-22 | siete cambios de receta, en validación | escala +0.3 | +1.84 (pasan dos) | se llevan dos al test |
| D-23 | la ganadora en el test (E11daSe) | 59.3 | 59.38, no concluyente | la cifra oficial sigue siendo E11daS |
| D-24 | DINOv3 ViT-B/16 (E11daB) | 61.2 | 64.28 | E11daB es el modelo final |
| D-25 | solo color con ViT-B (E1aB); color degradado | E11daB − E1aB +1.0 | +0.22, no aporta; Δ21 +1.10 y +0.74 | control |

## D-09 · La profundidad sola

- **Registro:** predicciones `418e127` (2026-11-03 05:56); resultados `1f6e0d6` (2026-11-03 13:18).
- **Pregunta:** qué logra DeFM solo, sin color. E0d: DeFM congelado y la cabeza; E0du: además ajusta su última etapa; E0dr: E0d entrenado
  con la cruda.
- **Medido:** E0d 31.06, E0du 35.82, E0dr 30.60 con la cruda. Muy frágiles: con el 50 % de huecos, E0d cae a 1.63. Las predicciones no eran
  del todo ciegas: al cronometrar 249 pasos se vio E0d 22.97 y E0du 26.11 en la validación (declarado en el archivo).
- **Dónde:** `runs/rgbd/criterio_d09.txt`.

## D-10 y D-11 · DFormer-T y DFormerv2-L en este protocolo (solo inferencia)

- **Registro:** predicciones `805019a` (2026-11-03 08:43) y `a5684fa` (2026-11-04 11:41); resultados `1f6e0d6` y `5e4fffd` (2026-11-05 00:14).
- **Código:** `src/dformer.py` y `src/dformerv2.py`, portados a PyTorch puro del commit e327300 de VCIP-RGBD/DFormer (MIT; su README pide
  uso no comercial). Antes de mirar las condiciones, cada port reproduce su cifra publicada (51.8 y 58.4, ± 0.5).
- **Medido:** DFormer-T 51.56 con la completa y 25.43 sin profundidad. DFormerv2-L 57.93 y 57.86: casi no usa la profundidad, porque en su
  checkpoint el peso de la profundidad en la atención quedó en su valor inicial.
- **Dónde:** `runs/externos/DFormer-T_validos/`, `runs/externos/DFormerv2-L_validos/` y sus `*_validacion.json`.

## D-12 · Ajustar también la última etapa de DeFM (E11du)

- **Registro:** predicciones `0de8090` (2026-11-04 16:08); resultados `39a0d0f` (2026-11-05 05:54).
- **Medido:** +0.43 [+0.01, +0.88] con la completa, −0.64 [−1.15, −0.16] con la cruda y −1.14 [−1.70, −0.60] con el 50 % de huecos. No se adopta.
- **Dónde:** `runs/rgbd/criterio_d12.txt`.

## D-14 · GeminiFusion Swin-L-384 en este protocolo (solo inferencia)

- **Registro:** predicciones `5dd962a` (2026-11-06 07:43); resultados `dbae11a` (2026-11-07 07:17).
- **Código:** `src/geminifusion.py`, portado del commit 1f102f6 de JiaDingCN/GeminiFusion (MIT). Su test, reconstruido desde el `.mat`, da 60.33
  (publica 60.2).
- **Medido:** 59.64 con la cruda (la de su entrenamiento), 57.66 con la rellenada y 53.87 sin profundidad. Con huecos sueltos o ruido rinde menos que
  sin profundidad.
- **Agregado el 2026-11-30:** las degradaciones aplicadas a la cruda (`tools/evaluar_geminifusion_cruda.py`): regiones 59.23, 50 % de huecos 51.01 y ruido
  de 50 cm 51.91. Comprueba las cifras de la sección 5.1 del artículo sobre el checkpoint oficial. Sin predicción previa: es una verificación.
- **Dónde:** `runs/externos/GeminiFusion-L384/` y `runs/externos/GeminiFusion-L384_sobre_cruda/`.

## D-15 · M2H-MX-L en este protocolo (solo inferencia)

- **Registro:** predicciones `9fe1540` (2026-11-06 09:44); resultados `e597fa6` (2026-11-07 21:07).
- **Medido:** 66.05, igual en las 13 condiciones (no usa la profundidad). Su test, reconstruido, da entre 66.05 y 66.42 (publica 65.6).
- **Código:** el port (`src/m2hmx.py`) **no se publica**: la licencia del original es «todos los derechos reservados», con uso académico. Sí se publican los
  resultados por imagen.
- **Dónde:** `runs/externos/M2H-MX-L/`.

## D-17 · E11d con el color degradado (solo evaluación): el protocolo

- **Registro:** predicciones `09e9ed5` (2026-11-08 21:20); resultados `5bd5775` (2026-11-09 02:06).
- **Regla** (`tools/evaluar_color_d17.py`): DD, el aporte de la profundidad (completa − sin) con cada color degradado menos el aporte con el limpio; severidad
  media y Holm sobre 7.
- **Predicho:** H4, «aporta más» en 4 a 6 de las 7; H7, en la peor condición E11d queda bajo el modelo de solo profundidad.
- **Medido:** «aporta más» en las 7, con DD entre +0.74 (sombras) y +6.64 (movimiento); en la peor (contraste fuerte) E11d cae a 11.41.
- **Dónde:** `runs/rgbd/criterio_d17.txt`.

## D-18 (solo E11da) · Aumento fotométrico del color

- **Registro:** predicciones `726914a` (2026-11-09 03:26); resultados `a21bad2` (2026-11-11 04:57).
- **Qué:** E11da es E11d con el aumento fotométrico de MMSegmentation. Es la primera fila de la tabla 2 del artículo y la base de D-19. Las otras dos variantes de
  D-18 prueban quitar el color al entrenar; son de una tesis en curso, no entran al artículo y no se publican aquí. El extracto está marcado como tal en
  `predicciones/D18_extracto_E11da.md`.
- **Predicho / medido:** con el color limpio +0.1 [−0.6, +0.8] / +0.61; Δ21 +1.5 [+0.4, +3.0] / +2.34.

## D-19 · DINOv3 ViT-S/16 como codificador de color (E11daS), con el control EfficientViT-B2 (E11daB2)

- **Registro:** predicciones `639ac9e` (2026-11-13 09:39); resultados `0d7a7c9` (2026-11-14 06:46).
- **Regla** (`tools/criterio_d19.py`): veredictos de D-06 con Holm sobre 3; para elegir candidata, además, que no «perjudique» con la cruda ni en Δ21.
- **Predicho:** H2, E11daS − E11da +3.9 [+0.6, +7.1], «aporta» (~85 %); H4, A (completa − sin) +2.8 [+1.2, +4.4].
- **Medido:** E11daS 58.51; E11daS − E11da +6.64 [+5.16, +8.22] → aporta; A +1.20 → aporta, menos que el +4.03 de E11da; Δ21 +10.58. E11daB2 − E11da −1.27,
  no concluyente.
- **Pesos de DINOv3:** los de timm, convertidos, con una compuerta que exige que la salida coincida con la de timm antes de entrenar
  (`tools/compuerta_dinov3_timm.py`, `src/referencias/`).
- **Dónde:** `runs/rgbd/criterio_d19*.txt`.

## D-21 · Solo color con el mismo DINOv3 ViT-S (E1aS)

- **Registro:** predicciones `736cd87` (2026-11-14 15:57); resultados `40d929b` (2026-11-15 12:30).
- **Predicho:** S2, E1aS 57.4 [56.3, 58.4]; S3, E11daS − E1aS +1.1 [+0.2, +2.0]; E11daS sin profundidad − E1aS −0.1.
- **Medido:** E1aS 55.95; E11daS − E1aS +2.56 con la completa y +1.78 con la cruda → aporta; E11daS sin profundidad − E1aS +1.36 → aporta: parte de lo que suma la
  profundidad se gana al entrenar con ella. Con el color degradado, Δ21 +4.23 (completa) y +3.51 (cruda).
- **Dónde:** `runs/rgbd/criterio_d21_profundidad.txt` y `criterio_d21_color.txt`.

## D-22 · Cribado de siete cambios de receta en la validación

- **Registro:** predicciones `c712e2d` (2026-11-15 13:21); resultados `6c9fcc7` (2026-11-18 10:47). El test no se usa.
- **Regla** (`tools/cribado_d22.py`): se acepta un cambio si mejora 0.7 o más (la desviación entre semillas de la base es 0.28); los dudosos se repiten con otra semilla.
- **Predicho / medido:** escala amplia +0.3 / **+1.84**; *drop path* +0.2 / **+0.77**; media móvil +0.1 / +0.39 (no pasa); pesos por clase +0.2 / −0.92; Lovász +0.5 / −1.19;
  LoRA +0.6 / +0.43 (con la otra semilla, −1.40); cabeza ancha +0.1 / −0.57.
- **Dónde:** `runs/rgbd/cribado_d22.txt`.

## D-23 · La escala amplia y el *drop path* juntos, y la ganadora en el test

- **Registro:** predicciones `57e075b` (2026-11-20 06:52); resultados `4c79db8` (2026-11-20 14:57) y `0d0fab8` (2026-11-20 18:28).
- **Predicho:** C4, gana la escala sola (~65 %); C5, 59.3 [58.5, 60.1].
- **Medido:** gana la escala sola (E11daSe): 59.38, +0.88 sobre E11daS → no concluyente (+1.62, −0.09 y +1.10 por semilla). La cifra oficial sigue siendo la de E11daS.
- **Dónde:** `runs/rgbd/eleccion_d23.txt` y `criterio_d23_profundidad.txt`.

## D-24 · DINOv3 ViT-B/16 en lugar del ViT-S (E11daB)

- **Registro:** predicciones `c19ec80` (2026-11-20 19:50); resultados `f1de23e` (2026-11-21 16:23) y `e342bdb` (2026-11-21 20:56).
- **Predicho:** C3, 61.2 [59.7, 62.7]; C7, A +0.9 [+0.3, +1.5]; C10, Δ21 +3.6 [+2.0, +5.2].
- **Medido:** E11daB 64.28, +5.77 [+4.25, +7.49] → aporta; A +0.15 → no aporta; Δ21 +6.43 [+5.44, +7.48]. Mejoran 39 de las 40 clases.
- **Dónde:** `runs/rgbd/criterio_d24*.txt`.

## D-25 · ¿Aporta la profundidad al ViT-B? Con el color limpio (E1aB) y con el color degradado

- **Registro:** predicciones `2dfdeab` (2026-11-21 21:38); resultados `02755fb` (2026-11-22 06:19).
- **Predicho:** C13, E1aB 63.3 [62.1, 64.4]; C14, E11daB − E1aB +1.0 [+0.1, +2.0], «aporta» (~55 %); C19, Δ21 +2.4 [+1.2, +3.8].
- **Medido:** E1aB 64.06; E11daB − E1aB +0.22 [−0.44, +0.91] → no aporta, y tampoco con la cruda ni sin profundidad; E1aB − GeminiFusion con la cruda +4.42 [+3.29, +5.63].
  Con el color degradado, E11daB − E1aB +1.10 [+0.69, +1.57] (completa) y +0.74 [+0.36, +1.15] (cruda) → aporta. El mismo E11daB con y sin profundidad da +1.17 y +0.82: es
  otro contraste.
- **Dónde:** `runs/rgbd/criterio_d25*.txt`.

## Fase A (2026-11-30)

No es una ablación. El campo receptivo, la proporción de la profundidad y las tres predicciones que cita el artículo son del equipo; `tools/fase_a.py` y el cuaderno
[13](notebooks/13_fase_a_diseccion.ipynb) los recalculan por separado y agregan lo que pedía el enunciado (tabla por bloque, características y mapas). Dos observaciones:
en DeFM la figura 2a muestra C4 (44 px) y el modelo lee P4 (121 px); y el veredicto de la predicción sobre el r90 depende de la escala a la que se refiera.

## Lo que no está aquí, y por qué

| Qué | Por qué |
|---|---|
| D-13 (DINOv3 ViT-L) | se preparó y no se corrió |
| D-16 (destilación desde M2H-MX-L) | no mejora y no entra al artículo; usa el port que no se publica |
| D-18, salvo E11da, y D-20 (quitar el color al entrenar) | parte de una tesis en curso; no entran al artículo |
| D-26 (otro extractor de profundidad) | lo mismo |
| SUN RGB-D y el ajuste fino de GeminiFusion | se hicieron fuera de este repositorio; por integrar por el equipo |

## Las predicciones, en conjunto

Fallaron en un sentido consistente: **subestimaron cuánto sube DINOv3** (+3.9 predicho y +6.64 medido en D-19; 61.2 y 64.28 en D-24) y **sobrestimaron lo que la profundidad le suma
al ViT-B** (+0.9 y +0.15 en D-24; +1.0 y +0.22 en D-25). Con el ViT-S fue al revés (+1.1 y +2.56 en D-21). El conteo por ronda está en el cuaderno 14, sección 6.
