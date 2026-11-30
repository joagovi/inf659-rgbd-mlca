# Predicciones escritas antes de cada experimento

El enunciado (sección 8) pide escribir qué se espera antes de cada ablación, contrastarlo con el resultado e indicar dónde se usó
asistencia de IA. Aquí está cada predicción tal como se escribió y su contraste. Ninguna se editó después de ver el resultado.

## Quién las escribió

| Rondas | Quién | Dónde |
|---|---|---|
| E1, E2, E4 y E5 | el equipo | [`DECISIONES.md`](../DECISIONES.md), secciones «Predicciones de E1 y E2», «de E4» y «de E5» |
| D-03 a D-05 | nadie: se corrieron sin predicción, a pedido del equipo | — |
| D-06 y D-07 | la IA (Claude, Anthropic) | `D06_claude.md`, `D07_claude.md` |
| D-08 | la IA y, aparte, el equipo («Creería que empata a la suma») | `D08_claude.md`, `D08_equipo.md` |
| D-09 a D-12, D-14, D-15, D-17, D-19, D-21 a D-25 | la IA | `Dnn_claude.md` (y `D19_ampliacion_claude.md`) |
| D-18 | la IA; se publica un extracto, solo lo de E11da | `D18_extracto_E11da.md` |
| Fase A y SUN RGB-D | por completar por el equipo | [`EQUIPO.md`](EQUIPO.md) |

Los archivos `*_resultado.md` comparan cada predicción con lo medido: ✔ dentro del intervalo, ≈ en el borde, ✘ fuera. El conteo por ronda está en el
cuaderno [14](../notebooks/14_fase_b_intervencion.ipynb), sección 6, y el resumen de cada decisión, con la fecha y el commit de su registro, en
[`REGISTRO_D09_D25.md`](../REGISTRO_D09_D25.md).

## Lo que no está

D-13 se preparó y no se corrió. D-16, D-18 (salvo E11da), D-20 y D-26 no entran al artículo: prueban la destilación desde un modelo con licencia
restringida, quitar el color al entrenar y otro extractor de profundidad, y las tres últimas son parte de una tesis en curso.
