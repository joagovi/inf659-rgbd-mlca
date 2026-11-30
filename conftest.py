# -*- coding: utf-8 -*-
"""Deselecciona las pruebas de las herramientas que no se publican en esta rama: el análisis del color de D-20 y de D-23
(`tools/evaluar_color_d20.py` y `tools/evaluar_color_d23.py`; ver «Lo que no está aquí» en `REGISTRO_D09_D25.md`). Las pruebas no se
modificaron: aquí solo se nombran, cada una con el archivo que le falta. Todas las demás corren igual."""

FUERA = {
    "tests/test_d20.py::test_el_analisis_del_color_de_d20": "tools/evaluar_color_d20.py",
    "tests/test_d23.py::test_el_analisis_del_color_de_d23": "tools/evaluar_color_d23.py",
    "tests/test_d23.py::test_las_carpetas_del_color_y_las_clases_raras": "tools/evaluar_color_d23.py",
}


def pytest_report_header(config):
    return f"se deseleccionan {len(FUERA)} pruebas que usan herramientas que no se publican (ver conftest.py en la raíz)"


def pytest_collection_modifyitems(config, items):
    fuera = [it for it in items if it.nodeid in FUERA]
    if fuera:
        config.hook.pytest_deselected(items=fuera)
        items[:] = [it for it in items if it.nodeid not in FUERA]
