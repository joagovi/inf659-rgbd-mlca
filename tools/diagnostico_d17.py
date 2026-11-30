# -*- coding: utf-8 -*-
"""D-17: cifras que no salen de `evaluar_color_d17.py --analizar`. Exploratorio: nada de esto estaba en el criterio
registrado.

- Rescate: qué parte de la caída por el color recupera la profundidad (DD / caída de E11d sin profundidad).
- Frente a solo profundidad: E11d con la completa − E0d, y E11d con la cruda − E0dr con la cruda, en cada condición
  del color. E0d y E0dr no miran el color: su resultado es el mismo en todas.
- Por clase: dónde crece el aporte de la profundidad con el color degradado (severidad media, media de las 7) y si
  sigue a lo que la profundidad sola segmenta bien (IoU de E0d por clase).

Uso: python tools/diagnostico_d17.py   → runs/rgbd/diagnostico_d17.json
"""
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import color_adverso as CA  # noqa: E402
import estadistica  # noqa: E402

RUNS = RAIZ / "runs" / "rgbd"
D17 = RUNS / "d17"
B = 2000
LIMPIO = "limpio"


def miou(i, u):
    return 100 * float(np.mean(i.sum(0) / np.maximum(u.sum(0), 1)))


def iou_clase(i, u):
    return 100 * i.sum(0) / np.maximum(u.sum(0), 1)


def miou_remuestreo(i, u, W):
    return 100 * np.mean((W @ i) / np.maximum(W @ u, 1), axis=1)


def rangos(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(a, b, n_perm=10000, semilla=0):
    """rho de Spearman y p bilateral por permutación."""
    ra, rb = rangos(np.asarray(a)), rangos(np.asarray(b))
    rho = float(np.corrcoef(ra, rb)[0, 1])
    rng = np.random.default_rng(semilla)
    perm = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(n_perm)])
    return rho, float((np.abs(perm) >= abs(rho)).mean())


def main():
    claves = [LIMPIO] + [k for _, _, k in CA.condiciones_color()]
    medias = [k for c, s, k in CA.condiciones_color() if s == "media"]

    e11d = estadistica.cargar(RUNS, "E11d")["carpetas"]
    e0d = estadistica.cargar(RUNS, "E0d")
    e0dr = estadistica.cargar(RUNS, "E0dr")
    clases = e0d["clases"]

    # Mismo orden de imágenes: D-17 reproduce los por_imagen.npz guardados de E11d (comprobacion_limpio.json).
    idx = [np.load(c / "por_imagen.npz")["indices"] for c in list(e11d) + e0d["carpetas"] + e0dr["carpetas"]]
    assert all(np.array_equal(idx[0], x) for x in idx[1:]), "las corridas no tienen las imágenes en el mismo orden"

    R = {}
    for s, c in enumerate(e11d):
        for k in claves:
            z = np.load(D17 / c.name / f"{k}.npz")
            for cond in ("completa", "cruda", "sin"):
                R[(s, k, cond)] = (z[f"{cond}_inter"].astype(np.float64), z[f"{cond}_union"].astype(np.float64))
    solo_prof = {}
    for nombre, info, cond in (("E0d", e0d, "completa"), ("E0dr", e0dr, "cruda")):
        solo_prof[nombre] = []
        for c in info["carpetas"]:
            z = np.load(c / "por_imagen.npz")
            solo_prof[nombre].append((z[f"{cond}_inter"].astype(np.float64), z[f"{cond}_union"].astype(np.float64)))

    n = R[(0, LIMPIO, "completa")][0].shape[0]
    W = np.random.default_rng(17).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)

    def m(k, cond):
        return float(np.mean([miou(*R[(s, k, cond)]) for s in range(3)]))

    out = {"n_imagenes": n, "B": B, "rescate": {}, "frente_a_solo_profundidad": {}, "por_clase": {}}

    # ---- rescate: DD / caída de «sin»
    for k in claves[1:]:
        caida_sin = m(LIMPIO, "sin") - m(k, "sin")
        fila = {"caida_sin": caida_sin}
        for cond in ("completa", "cruda"):
            dd = (m(k, cond) - m(k, "sin")) - (m(LIMPIO, cond) - m(LIMPIO, "sin"))
            fila[f"dd_{cond}"] = dd
            fila[f"rescate_{cond}"] = dd / caida_sin
            fila[f"conserva_{cond}"] = m(k, cond) / m(LIMPIO, cond)
        fila["conserva_sin"] = m(k, "sin") / m(LIMPIO, "sin")
        out["rescate"][k] = fila

    # ---- frente a solo profundidad (E0d con la completa, E0dr con la cruda), remuestreo pareado de imágenes
    ref = {nombre: (float(np.mean([miou(*x) for x in v])),
                    np.mean([miou_remuestreo(*x, W) for x in v], axis=0)) for nombre, v in solo_prof.items()}
    out["solo_profundidad"] = {nombre: v[0] for nombre, v in ref.items()}
    for k in claves:
        fila = {}
        for cond, nombre in (("completa", "E0d"), ("cruda", "E0dr")):
            boot = np.mean([miou_remuestreo(*R[(s, k, cond)], W) for s in range(3)], axis=0) - ref[nombre][1]
            fila[f"{cond}_menos_{nombre}"] = m(k, cond) - ref[nombre][0]
            fila[f"ic95_{cond}"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        out["frente_a_solo_profundidad"][k] = fila

    # ---- por clase
    def iou_c(k, cond):
        return np.mean([iou_clase(*R[(s, k, cond)]) for s in range(3)], axis=0)

    aporte_limpio = iou_c(LIMPIO, "completa") - iou_c(LIMPIO, "sin")
    dd_clase = np.mean([(iou_c(k, "completa") - iou_c(k, "sin")) - aporte_limpio for k in medias], axis=0)
    caida_clase = np.mean([iou_c(LIMPIO, "sin") - iou_c(k, "sin") for k in medias], axis=0)
    e0d_clase = np.mean([iou_clase(*x) for x in solo_prof["E0d"]], axis=0)
    rho_e0d, p_e0d = spearman(dd_clase, e0d_clase)
    rho_aporte, p_aporte = spearman(dd_clase, aporte_limpio)
    rho_caida, p_caida = spearman(dd_clase, caida_clase)
    orden = np.argsort(-dd_clase)
    out["por_clase"] = {
        "nota": "DD por clase: media de las 7 degradaciones con severidad media y de las 3 semillas",
        "spearman_dd_vs_E0d": {"rho": rho_e0d, "p_perm": p_e0d},
        "spearman_dd_vs_aporte_limpio": {"rho": rho_aporte, "p_perm": p_aporte},
        "spearman_dd_vs_caida_sin": {"rho": rho_caida, "p_perm": p_caida},
        "clases_dd_positiva": int((dd_clase > 0).sum()),
        "mediana_dd": float(np.median(dd_clase)),
        "tabla": [{"clase": clases[i], "dd_media": float(dd_clase[i]), "iou_E0d": float(e0d_clase[i]),
                   "aporte_limpio": float(aporte_limpio[i]), "caida_sin_media": float(caida_clase[i]),
                   "iou_completa_limpio": float(iou_c(LIMPIO, "completa")[i]),
                   "iou_sin_limpio": float(iou_c(LIMPIO, "sin")[i]),
                   "iou_completa_medias": float(np.mean([iou_c(k, "completa")[i] for k in medias])),
                   "iou_sin_medias": float(np.mean([iou_c(k, "sin")[i] for k in medias]))} for i in orden],
    }
    # terciles de E0d: DD media en las clases que la profundidad sola segmenta peor / regular / mejor
    t = np.quantile(e0d_clase, [1 / 3, 2 / 3])
    grupo = np.digitize(e0d_clase, t)
    out["por_clase"]["terciles_E0d"] = [{"iou_E0d_media": float(e0d_clase[grupo == g].mean()),
                                         "dd_media": float(dd_clase[grupo == g].mean()),
                                         "n": int((grupo == g).sum())} for g in range(3)]

    (RUNS / "diagnostico_d17.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- resumen en pantalla
    print(f"Solo profundidad: E0d (completa) {ref['E0d'][0]:.2f}; E0dr (cruda) {ref['E0dr'][0]:.2f}")
    print(f"{'color':<18}{'caída sin':>10}{'DD compl':>10}{'rescate':>9}{'DD cruda':>10}{'rescate':>9}"
          f"{'conserva c/s':>14}{'compl − E0d [IC 95 %]':>28}{'cruda − E0dr [IC 95 %]':>28}")
    for k in claves[1:]:
        r, f = out["rescate"][k], out["frente_a_solo_profundidad"][k]
        a, b = f["ic95_completa"], f["ic95_cruda"]
        print(f"{k:<18}{r['caida_sin']:>10.2f}{r['dd_completa']:>+10.2f}{100 * r['rescate_completa']:>8.0f}%"
              f"{r['dd_cruda']:>+10.2f}{100 * r['rescate_cruda']:>8.0f}%"
              f"{100 * r['conserva_completa']:>7.0f}/{100 * r['conserva_sin']:<5.0f}%"
              f"{f['completa_menos_E0d']:>+9.2f} [{a[0]:+6.2f}, {a[1]:+6.2f}]"
              f"{f['cruda_menos_E0dr']:>+9.2f} [{b[0]:+6.2f}, {b[1]:+6.2f}]")
    pc = out["por_clase"]
    print(f"\nPor clase (DD media de las 7 medias): positiva en {pc['clases_dd_positiva']} de {len(clases)}; "
          f"mediana {pc['mediana_dd']:+.2f}")
    print(f"  Spearman con IoU de E0d: {rho_e0d:+.2f} (p {p_e0d:.4f}); con el aporte limpio: {rho_aporte:+.2f} "
          f"(p {p_aporte:.4f}); con la caída sin profundidad: {rho_caida:+.2f} (p {p_caida:.4f})")
    for g in pc["terciles_E0d"]:
        print(f"  tercil E0d {g['iou_E0d_media']:5.1f}: DD media {g['dd_media']:+.2f} ({g['n']} clases)")
    print(f"  {'clase':<16}{'DD':>7}{'E0d':>7}{'aporte limpio':>15}{'compl/sin limpio':>18}{'compl/sin medias':>18}")
    for fila in pc["tabla"]:
        print(f"  {fila['clase']:<16}{fila['dd_media']:>+7.2f}{fila['iou_E0d']:>7.1f}{fila['aporte_limpio']:>+15.2f}"
              f"{fila['iou_completa_limpio']:>9.1f}/{fila['iou_sin_limpio']:<8.1f}"
              f"{fila['iou_completa_medias']:>9.1f}/{fila['iou_sin_medias']:<8.1f}")


if __name__ == "__main__":
    main()
