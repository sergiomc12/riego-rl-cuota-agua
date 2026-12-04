"""Mide el costo de cómputo que reporta el artículo (un proceso, sin paralelismo).

Ejecutar desde la carpeta ``entrega``:  python articulo/medir_costo.py
"""
from __future__ import annotations

import platform
import sys
import time
import timeit
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riego_rl.algoritmos import (ALGORITMOS, NOMBRES, ConfigEntrenamiento,  # noqa: E402
                                 accion_greedy, entrenar)
from riego_rl.entorno import ParametrosRiego, RiegoEnv  # noqa: E402
from riego_rl.planificacion import Modelo  # noqa: E402

EPISODIOS = 300_000
ENTRENAMIENTOS_PROTOCOLO = 520


def main() -> None:
    parametros = ParametrosRiego()
    print(platform.processor(), platform.python_version())

    tiempos = []
    for algoritmo in ALGORITMOS:
        inicio = time.perf_counter()
        resultado = entrenar(RiegoEnv(parametros), ConfigEntrenamiento(algoritmo, episodios=EPISODIOS))
        segundos = time.perf_counter() - inicio
        tiempos.append(segundos)
        print(f"{NOMBRES[algoritmo]:18s} {segundos:7.1f} s  {resultado.pasos / 1e6:.2f} M transiciones")

    media = sum(tiempos) / len(tiempos)
    print(f"media por entrenamiento: {media:.1f} s")
    print(f"horas de un núcleo para {ENTRENAMIENTOS_PROTOCOLO} entrenamientos: "
          f"{media * ENTRENAMIENTOS_PROTOCOLO / 3600:.1f}")

    inicio = time.perf_counter()
    modelo = Modelo(parametros)
    _, optima = modelo.iteracion_valor()
    modelo.metricas(optima)
    print(f"modelo exacto + óptimo + métricas: {time.perf_counter() - inicio:.2f} s")

    # Una decisión de la política aprendida: argmax sobre las acciones factibles.
    valores = [1.0, 2.0, 3.0]
    veces = 1_000_000
    segundos = min(timeit.repeat(lambda: accion_greedy(valores, lambda: 0.5), number=veces, repeat=5))
    print(f"inferencia por decisión: {segundos / veces * 1e6:.2f} µs")


if __name__ == "__main__":
    main()
