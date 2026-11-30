# Cuadernos: qué abrir y en qué orden

Todos están ejecutados: se leen en GitHub sin instalar nada. Los de la entrega final están ordenados por las tres fases del enunciado; los del parcial quedan
como se entregaron y sirven para entender cada pieza.

## Entrega final

| Orden | Cuaderno | Fase | Qué mirar primero |
|---|---|---|---|
| 1 | [16_segmentaciones](16_segmentaciones.ipynb) | — | figuras 1 y 2: la base, el intermedio y el final en las mismas imágenes; luego el mapa de errores |
| 2 | [13_fase_a_diseccion](13_fase_a_diseccion.ipynb) | A | la tabla por bloque (sección 1), las salidas constantes de DeFM (4) y los mapas del campo receptivo (7) |
| 3 | [14_fase_b_intervencion](14_fase_b_intervencion.ipynb) | B | la tabla 1 y sus curvas (sección 2), el codificador de color (3) y el aporte de la profundidad (4) |
| 4 | [15_fase_c_estres](15_fase_c_estres.ipynb) | C | las 13 condiciones (sección 1), el color degradado (2), en qué falla el final (4) y lo que no funcionó (5) |

## Del parcial

| Cuaderno | Para qué sirve hoy | Versión final |
|---|---|---|
| [09_mlca_bloque](09_mlca_bloque.ipynb) | el bloque MLCA con datos sintéticos: sin profundidad sale exactamente el color, los huecos se excluyen y el costo es lineal | 13, para los modelos que reporta el artículo |
| [10_nyuv2_huecos](10_nyuv2_huecos.ipynb) | los huecos reales de NYUv2: cuántos, dónde y en qué clases (30.7 % del cuadro entero y 12.3 % del recorte estándar en el test) | sigue vigente |
| [11_e1_e2_nyuv2](11_e1_e2_nyuv2.ipynb) | los dos primeros experimentos, con su predicción | 14 |
| [12_resultados](12_resultados.ipynb) | D-06 a D-08 en detalle; su anexo D tiene las segmentaciones de entonces | 14, 15 y 16 |

## Qué cuaderno responde cada pregunta

| Pregunta | Cuaderno |
|---|---|
| ¿Cuánto cuesta cada bloque? ¿Por qué C3, P4 y C5 y no P3 y P5? | 13, secciones 1 y 4 |
| ¿Por qué la conv 1×1 empieza en cero y qué hace la máscara? | 09; `src/mlca.py` y `src/rgbd.py` |
| ¿Qué ve la red? ¿Usa la profundidad? | 13, secciones 5 a 9 |
| ¿Por qué la MLCA no ayuda? ¿De dónde viene la robustez? | 14, sección 2; 12, sección 6 |
| ¿De dónde viene la precisión? | 14, sección 3 |
| ¿Cuánto aporta la profundidad, y cuándo? | 14, sección 4; 15, sección 2 |
| ¿En qué falla? ¿Qué no funcionó? | 15, secciones 4 y 5; 16 |
| ¿Qué se predijo y qué salió? | 14, sección 6; [`predicciones/`](../predicciones/LEEME.md) |
