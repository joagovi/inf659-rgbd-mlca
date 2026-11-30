# -*- coding: utf-8 -*-
"""Colores, rótulos y utilidades comunes de los cuadernos 13 a 16 (la versión de la entrega final).

Los tres modelos llevan siempre el mismo color, en todos los cuadernos: la base (E11) azul, el intermedio (E11daS) naranja y
el final (E11daB) verde agua; los de solo color, gris. La terna se validó para daltonismo (todas las parejas) sobre fondo
blanco; como el naranja y el verde agua tienen poco contraste con el blanco, las cifras van además en una tabla o rotuladas.

Uso de IA: escrito con asistencia de IA (Claude, Anthropic); ver `DECISIONES.md`.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BASE, INTERMEDIO, FINAL, GRIS = "#257de0", "#f47230", "#00b894", "#8a8984"
TINTA, TINTA2, EJE, REJILLA, FONDO = "#191919", "#52514e", "#c3c2b7", "#e6e5e1", "#ffffff"
ERROR, ACIERTO = "#ec4647", "#dcdbd6"
SUMA, MLCA = "#2a78d6", "#eb6834"                     # RQ1: los del cuaderno 12
COLOR = {"E11": BASE, "E11daS": INTERMEDIO, "E11daB": FINAL, "E1aB": GRIS, "E1aS": GRIS, "E1u": GRIS}
QUE = {"E11": "base (E11)", "E11daS": "intermedio (E11daS)", "E11daB": "final (E11daB)", "E1aB": "final, solo color (E1aB)"}
AZULES = LinearSegmentedColormap.from_list("azules", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#071f40"])
PALETA40 = np.vstack([plt.cm.tab20(np.arange(20))[:, :3], plt.cm.tab20b(np.arange(20))[:, :3]])


def usar():
    plt.rcParams.update({"figure.facecolor": FONDO, "axes.facecolor": FONDO, "axes.edgecolor": EJE, "axes.labelcolor": TINTA2,
                         "axes.titlecolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA,
                         "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "grid.color": REJILLA,
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 10.5,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
                         "lines.solid_capstyle": "round", "figure.dpi": 90})


def rejilla(ax, eje="y"):
    ax.grid(axis=eje, color=REJILLA, lw=0.8)
    ax.tick_params(length=0)


def pintar(clases, ignorar=255):
    """Mapa de clases 0..39 -> imagen; lo que no tiene etiqueta, en blanco."""
    img = PALETA40[np.clip(clases, 0, 39)]
    img[clases == ignorar] = 1.0
    return img


def pintar_error(pred, et, ignorar=255):
    """Gris claro donde acierta, rojo donde falla, blanco donde no hay etiqueta."""
    from matplotlib.colors import to_rgb
    img = np.ones(et.shape + (3,))
    ok = et != ignorar
    img[ok & (pred == et)] = to_rgb(ACIERTO)
    img[ok & (pred != et)] = to_rgb(ERROR)
    return img


def sin_ejes(ejes):
    for ax in np.ravel(ejes):
        ax.set_xticks([])
        ax.set_yticks([])
        for lado in ax.spines.values():
            lado.set_visible(False)
