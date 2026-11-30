# Predicciones de la IA (Claude) para D-25

**Registradas:** 2026-11-21, antes de escribir el código de D-25 y antes de pasar ninguna imagen por la red.

**Quién:** Claude (Anthropic). Si el equipo da la suya, irá en `predicciones/D25_equipo.md`.

**Qué se sabía:** todo D-01 a D-24. En particular:
- **E11daB** (D-24): 64.28 con la completa, 63.99 con la cruda y 64.14 sin profundidad. Con el color degradado y la
  completa, 57.44 de media en las 21; la peor, 35.20 (ruido fuerte). En la validación, 62.26 con lr 1e-3.
- **E11daBer:** 63.98 con la cruda; con el color degradado y la cruda, 57.34 de media.
- **E11daS con el color degradado** (D-19), media de las 21: 51.02 con la completa, 50.30 con la cruda y 47.80 sin
  profundidad. A21 = +3.22 frente a +1.20 con el color limpio: DD21 = +2.02.
- **E1aS** (D-21): 55.95, 1.36 bajo E11daS sin profundidad y 2.56 bajo E11daS con la completa. Con el color
  degradado, 46.79 de media, 1.0 bajo E11daS sin profundidad. Su lr elegida fue 1e-2, tras quedar dos veces en el
  extremo, con una validación casi plana (de 53.67 a 55.13).
- **GeminiFusion:** 59.64 con la cruda. **M2H-MX-L** (DINOv3 ViT-L, solo color): 66.05.

Cifras: mIoU en el test, salvo que se diga otra cosa. Entre corchetes, intervalo de ~80 %.

## Por qué

- **Con el color degradado, la profundidad tiene más que aportar.** Pasó con el B1 y con el ViT-S. Pero el ViT-B
  resiste mejor el color dañado (D-24: gana +6.43 con el degradado y +5.77 con el limpio). Espero un A21 positivo
  pero menor que el del ViT-S: la mitad, más o menos.
- **Donde el color se destruye** (ruido, poca luz y movimiento fuertes), la profundidad es lo único que queda. Ahí
  espero el mayor aporte.
- **El efecto de entrenar con profundidad sobre el camino del color** fue +1.36 con el ViT-S. Con un color más fuerte
  tiene menos que corregir; espero algo más de la mitad.
- **E1aB tendría que quedar por encima de GeminiFusion:** E11daB sin profundidad ya le gana por 4.5, y el efecto de
  entrenar con profundidad no llega a tanto.

## Predicciones

| # | Qué | Predicción |
|---|---|---|
| | **P1 · E11daB con el color degradado** | |
| C1 | E11daB sin profundidad, media de las 21 | 55.8 [54.6, 57.0] |
| C2 | A21 = completa − sin, media de las 21 (E11daS: +3.22) | +1.6 [+0.6, +2.8] |
| C3 | A21 «aporta» (Holm sobre 2) | ~70 % |
| C4 | DD21 = A21 − A con el color limpio (E11daS: +2.02) | +1.45 [+0.45, +2.65] |
| C5 | DD21 «aporta más» | ~65 % |
| C6 | A21 con la cruda (cruda − sin; E11daS: +2.50) | +1.3 [+0.3, +2.5] |
| C7 | A21 de E11daB − A21 de E11daS, con la completa | −1.6 [−2.6, −0.6] |
| C8 | La condición del color con mayor A es ruido, poca luz o movimiento fuerte | ~75 % |
| C9 | E11daB sin profundidad, la peor de las 21 | 29.5 [25.0, 33.0] |
| C10 | Duración de P1 | 1 h [50 min, 1 h 15] |
| | **P2 · E1aB, solo color con el ViT-B** | |
| C11 | La lr elegida | 1e-2 o mayor (~40 %), 3e-3 (~35 %), 1e-3 o menor (~25 %) |
| C12 | E1aB en la validación con la lr elegida (E11daB: 62.26) | 61.4 [60.2, 62.6] |
| C13 | E1aB en el test | 63.3 [62.1, 64.4] |
| C14 | E11daB − E1aB con la completa | +1.0 [+0.1, +2.0]; «aporta», ~55 % |
| C15 | E11daB − E1aB con la cruda | +0.7 [−0.3, +1.7]; «aporta», ~40 % |
| C16 | E11daB sin profundidad − E1aB | +0.85 [0.0, +1.8]; «aporta», ~45 % |
| C17 | E11daBer − E1aB con la cruda | +0.7 [−0.3, +1.7]; «aporta», ~40 % |
| C18 | E1aB con el color degradado, media de las 21 | 55.0 [53.6, 56.4] |
| C19 | Δ21, E11daB con la completa − E1aB | +2.4 [+1.2, +3.8]; «aporta», ~85 % |
| C20 | E1aB − GeminiFusion con la cruda | +3.7 [+2.4, +4.9]; «supera», ~95 % |
| C21 | E1aB − M2H-MX-L | −2.7 [−4.0, −1.4] |
| C22 | Segundos por paso de E1aB; minutos por corrida del test | 0.40 [0.35, 0.45]; 41 [37, 46] |
| C23 | Toda la cola | 5 h 10 min [4 h 30, 6 h 30] |

**Señales que me harían cambiar de idea:**
- **A21 no aporta.** Con un color así, la profundidad no da robustez frente a las degradaciones de D-17. Para que
  vuelva a aportar haría falta un extractor de profundidad mejor (DeFM ViT-S/14) o degradaciones más duras.
- **E1aB queda a menos de 0.3 de E11daB sin profundidad.** El efecto de entrenar con profundidad desaparece con el
  ViT-B, y E11daB sin profundidad ya era la referencia de solo color.
- **E1aB queda sobre E11daB.** La rama de profundidad le cuesta al ViT-B incluso con el color limpio.
