"""Diagnostico: cuanta parte del estado necesita de verdad la politica optima.

Se construye una regla que mira solo la humedad y el clima (en cada combinacion,
la accion optima mas frecuente) y se compara con el optimo. Si casi no pierde
valor, el dia y el agua restante apenas importan en ese problema.

La regla usa el modelo, asi que NO es una linea base para los algoritmos. Este
modulo no interviene en el entrenamiento y por eso no forma parte de la huella
de la cache de resultados.
"""
from __future__ import annotations

import numpy as np

from .entorno import CLIMAS, N_ACCIONES
from .planificacion import Modelo

DOSIS_MAXIMA = N_ACCIONES - 1


def tabla_humedad_clima(modelo: Modelo) -> np.ndarray:
    """Accion optima mayoritaria por (humedad, clima). Forma: (humedad_max, 3).

    Los estados se ponderan por las visitas de la politica optima. Solo votan los
    que tienen agua para la dosis maxima, para que la falta de agua no cuente
    como preferencia por regar menos.
    """
    _, optima = modelo.iteracion_valor()
    acciones, peso = optima.argmax(axis=1), modelo.ocupacion(optima)
    votos = np.zeros((modelo.p.humedad_max, len(CLIMAS), N_ACCIONES))
    for s in range(modelo.p.n_estados):
        _, h, w, c = modelo.env.decodificar(s)
        if w >= DOSIS_MAXIMA:
            votos[h - 1, c, acciones[s]] += peso[s]
    return votos.argmax(axis=2)


def politica_de_tabla(modelo: Modelo, tabla: np.ndarray) -> np.ndarray:
    """Aplica la tabla a todos los estados, sin regar mas que el agua disponible."""
    politica = np.zeros((modelo.p.n_estados, N_ACCIONES))
    for s in range(modelo.p.n_estados):
        _, h, w, c = modelo.env.decodificar(s)
        politica[s, min(int(tabla[h - 1, c]), w)] = 1.0
    return politica


def brecha_sin_dia_ni_agua(modelo: Modelo) -> float:
    """Valor que se pierde, frente al optimo, al ignorar el dia y el agua restante."""
    _, optima = modelo.iteracion_valor()
    regla = politica_de_tabla(modelo, tabla_humedad_clima(modelo))
    return modelo.metricas(optima)["retorno"] - modelo.metricas(regla)["retorno"]
