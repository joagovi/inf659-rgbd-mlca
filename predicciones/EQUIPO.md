# Predicciones del equipo

Archivo para lo que predijo el equipo. No reemplaza ni edita los demás archivos de esta carpeta: las predicciones de la IA quedan como están.

**Regla:** en la primera tabla va solo lo que se pueda fechar antes del resultado (mensaje, documento, commit), con su fuente. Lo que no tenga esa prueba
va en la segunda, como lectura posterior, y no cuenta como predicción.

## 1. Escritas antes del resultado

| Experimento | Qué esperábamos | Por qué | Cuándo y dónde se escribió | Quién | Qué salió |
|---|---|---|---|---|---|
| E1 (solo color) | «será alrededor de 50 quizá 40 pero difícil más de 50» | «dado que son 40 clases y es one shot» | 2026-10-21, [`DECISIONES.md`](../DECISIONES.md) | el equipo | 44.99 ± 0.30 |
| E2 (suma, profundidad completa) | «con la profundidad creo que va subir unos 5 puntos» | no se escribió | 2026-10-21, `DECISIONES.md` | el equipo | +2.32 sobre E1 |
| E2 con 50 % de huecos | «2 a 3 puntos debe caer con 50 por ciento de huecos» | no se escribió | 2026-10-21, `DECISIONES.md` | el equipo | −3.42 |
| E4 (MLCA, profundidad completa) | «subirá entre 3 a 5 puntos con profundidad completa» | no se escribió | 2026-10-27, `DECISIONES.md` | el equipo | −2.07 frente a E2 |
| E4 sin profundidad | «en realidad va a salir mejor que E1 […]» | «el color llegará intacto, porque la máscara saca esos rasgos» | 2026-10-27, `DECISIONES.md` | el equipo | 0.78: la red colapsa |
| E5 (E4 + *dropout*) | «el dropout hace que todo se mantenga igual o caída y según E1 creo que caerá» (con dos aclaraciones del mismo día) | «dado los resultados anteriores» | 2026-10-28, `DECISIONES.md` | el equipo | 45.48 con la completa; no colapsa sin profundidad |
| D-08 (E4er frente a E11r) | «Creería que empata a la suma.» | no se escribió | 2026-11-02, [`D08_equipo.md`](D08_equipo.md) | el equipo | pierde en las cinco condiciones |
| ✍️ Fase A: r90 de DINOv3 1.5 veces más ancho | | | | | |
| ✍️ Fase A: la profundidad, menos de 0.1 de la norma | | | | | |
| ✍️ Fase A: el logit central mira menos profundidad que color | | | | | |
| ✍️ SUN RGB-D (8 predicciones) | | | | | |
| ✍️ | | | | | |

## 2. Lecturas posteriores (no son predicciones)

| Experimento | Qué pensábamos | Por qué | Quién |
|---|---|---|---|
| ✍️ | | | |
