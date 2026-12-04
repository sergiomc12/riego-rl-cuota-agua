"""Pruebas del diagnostico: regla que mira solo la humedad y el clima.

Ejecutar desde la carpeta ``entrega``:  python -m pytest -q
"""
from dataclasses import replace

import numpy as np
import pytest

from riego_rl.diagnostico import brecha_sin_dia_ni_agua, politica_de_tabla, tabla_humedad_clima
from riego_rl.entorno import ParametrosRiego
from riego_rl.planificacion import Modelo

BASE = ParametrosRiego()


@pytest.fixture(scope="module")
def modelo():
    return Modelo(BASE)


def test_tabla_del_caso_base_es_la_que_describe_el_informe(modelo):
    tabla = tabla_humedad_clima(modelo)
    soleado, nublado, lluvioso = tabla.T.tolist()
    assert soleado == [2, 2, 2, 1, 0, 0, 0, 0]
    assert nublado == [2, 2, 1, 0, 0, 0, 0, 0]
    assert lluvioso == [1, 0, 0, 0, 0, 0, 0, 0]


def test_politica_de_tabla_nunca_riega_mas_que_el_agua_disponible(modelo):
    politica = politica_de_tabla(modelo, tabla_humedad_clima(modelo))
    assert np.array_equal(politica.sum(axis=1), np.ones(BASE.n_estados))
    for s in range(BASE.n_estados):
        agua = modelo.env.decodificar(s)[2]
        assert politica[s].argmax() <= agua


@pytest.mark.parametrize("cuota", [6, 14, 20])
def test_en_este_problema_el_dia_y_el_agua_casi_no_importan(cuota):
    assert 0 <= brecha_sin_dia_ni_agua(Modelo(replace(BASE, agua_inicial=cuota))) < 0.001
