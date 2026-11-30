# Predicciones de la IA (Claude) para la ampliación de D-19

**Registradas:** 2026-11-13, antes de pasar ninguna imagen por DINOv3 ViT-S/16 con sus pesos y sin ningún resultado
de D-19. `predicciones/D19_claude.md` no se toca.

**Quién:** Claude (Anthropic). Si el equipo da la suya, irá en `predicciones/D19_equipo.md`.

**Qué se añade** (ver `DECISIONES.md`, D-19, ampliación), las dos con la lr de E11daS y pareadas con él por semilla:
- **E11daSc:** DINOv3 entero congelado.
- **E11daSu:** además, la última etapa de DeFM ajustada, como E11du.

**Qué se sabía:** lo de `D19_claude.md`, y:
- E1 (EfficientViT-B1 congelado) 44.99 frente a E1u (última etapa ajustada) 47.31: ajustar dio +2.3.
- D-12, E11du − E11d: completa +0.43, cruda −0.64, 50 % aleatoria −1.14, sin +0.31.

Cifras: mIoU en el test, media de 3 semillas, variante − E11daS. Entre corchetes, intervalo de ~80 %.

## Por qué

- **Congelar DINOv3 cuesta menos que congelar EfficientViT.** Sus rasgos ya sirven con una cabeza lineal, y aquí
  quedan los adaptadores y la cabeza para adaptarlos. Pero las capas 10 a 12 no aprenden a usar W'·P4, así que
  espero que pierda algo más con profundidad que sin ella.
- **Ajustar DeFM repite lo de D-12.** Gana un poco con la profundidad limpia y pierde con la degradada, porque la
  etapa ajustada se adapta a la profundidad rellenada del entrenamiento.

## Predicciones

| # | Qué | E11daSc (DINOv3 congelado) | E11daSu (DeFM ajustado) |
|---|---|---|---|
| A1 | Completa | −1.6 [−3.6, +0.2]; «perjudica» (~60 %) | +0.3 [−0.4, +1.0]; «aporta» (~25 %) |
| A2 | Cruda | −1.6 [−3.6, +0.2] | −0.5 [−1.4, +0.3]; «perjudica» (~30 %) |
| A3 | 50 % aleatoria | −1.0 [−3.0, +1.0] | −1.0 [−2.6, +0.4] |
| A4 | Sin profundidad | −1.2 [−3.2, +0.5] | +0.2 [−0.4, +0.8] |
| A5 | Aporte de la profundidad (completa − sin) | 0.4 menos [−0.6, +1.4] | 0.1 más [−0.5, +0.7] |
| A6 | Pico de memoria al entrenar (E11daS: 2.31 GB con pesos aleatorios) | 1.9 GB [1.6, 2.3] | 2.6 GB [2.3, 3.2] |

| # | Qué | Predicción |
|---|---|---|
| A7 | E11daSu reemplaza a E11daS (regla registrada) | No (~80 %) |
| A8 | E11daSc no «perjudica» ni con la completa ni con la cruda: se prefiere congelado | Sí (~35 %) |
| A9 | Las 6 corridas | 3.0 h [2.6, 3.5] |

**Señales que me harían cambiar de idea:**
- **E11daSc gana a E11daS.** Con 795 imágenes, ajustar tres capas del ViT sobreajusta, o la lr 0.1 es alta para él.
- **E11daSu «aporta» también con la cruda.** Con un color mejor, DeFM ajustado deja de sobreajustarse a la
  profundidad rellenada, al revés que en D-12.
