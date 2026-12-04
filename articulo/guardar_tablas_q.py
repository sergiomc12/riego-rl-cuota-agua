"""Reentrena la semilla 0 y guarda las tablas Q en resultados/tablas_q_semilla0.npz.

Guarda la configuracion base (alfa 0.1) y la de tasa decreciente, para los cuatro
algoritmos. Antes de escribir comprueba que cada corrida reproduce el valor
guardado en la cache de resultados. Uso, desde la carpeta de entrega:

    python articulo/guardar_tablas_q.py

Cada tabla es un arreglo (5400, 3); las acciones no factibles quedan en NaN.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from riego_rl import experimentos as exp  # noqa: E402
from riego_rl.algoritmos import ALGORITMOS, ConfigEntrenamiento, entrenar  # noqa: E402
from riego_rl.entorno import RiegoEnv  # noqa: E402

CONFIGURACIONES = {"base": "0.1", "decreciente": "decreciente"}  # nombre -> variante de alfa


def entrenar_una(tarea: tuple[str, str]) -> tuple[str, np.ndarray, float]:
    """Devuelve (clave, tabla Q con NaN en lo no factible, valor de la greedy)."""
    nombre, algoritmo = tarea
    cambios = exp.VARIANTES_ALFA[CONFIGURACIONES[nombre]]
    cfg = ConfigEntrenamiento(algoritmo, semilla=0, **cambios)
    modelo = exp.obtener_modelo(exp.BASE)
    q = entrenar(RiegoEnv(exp.BASE), cfg).q
    tabla = np.full((exp.BASE.n_estados, max(map(len, q))), np.nan)
    for estado, fila in enumerate(q[:-1]):  # la ultima fila es el estado terminal
        tabla[estado, : len(fila)] = fila
    valor = modelo.metricas(modelo.politica_greedy(q))["retorno"]
    return f"{nombre}__{algoritmo}", tabla, valor


def main() -> None:
    guardados = exp.ejecutar_experimentos("completo", carpeta=RAIZ / "resultados")
    esperado = {
        f"{nombre}__{r['algoritmo']}": r["retorno"]
        for nombre, variante in CONFIGURACIONES.items()
        for r in guardados["e2_alfa"]
        if r["variante"] == variante and r["semilla"] == 0
    }
    tareas = [(nombre, a) for nombre in CONFIGURACIONES for a in ALGORITMOS]
    with ProcessPoolExecutor(max_workers=len(tareas)) as ejecutor:
        hechas = list(ejecutor.map(entrenar_una, tareas))

    for clave, _, valor in hechas:
        if abs(valor - esperado[clave]) > 1e-9:
            raise SystemExit(f"{clave}: V = {valor} no coincide con {esperado[clave]}")
        print(f"{clave:28s} V = {valor:.4f}  coincide con resultados/")

    destino = RAIZ / "resultados" / "tablas_q_semilla0.npz"
    np.savez_compressed(destino, **{clave: tabla for clave, tabla, _ in hechas})
    print("escrito:", destino.relative_to(RAIZ))


if __name__ == "__main__":
    main()
