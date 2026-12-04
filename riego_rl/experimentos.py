"""Protocolo experimental: definicion de corridas, ejecucion en paralelo y resumen."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .algoritmos import ALGORITMOS, ConfigEntrenamiento, entrenar
from .entorno import ParametrosRiego, RiegoEnv
from .planificacion import Modelo

BASE = ParametrosRiego()
MAX_PROCESOS = 20  # tope para no agotar memoria

MODOS = {  # presupuesto y numero de semillas
    "completo": {"episodios": 300_000, "semillas_e1": 20, "semillas": 10},
    "rapido": {"episodios": 30_000, "semillas_e1": 3, "semillas": 3},
}

VARIANTES_ALFA = {
    "0.02": {"alfa": 0.02}, "0.05": {"alfa": 0.05}, "0.1": {"alfa": 0.1},
    "0.3": {"alfa": 0.3},
    "decreciente": {"alfa": 0.02, "exponente_alfa": 0.6},
}
VARIANTES_EPSILON = {
    "1 a 0.05": {},
    "fijo 0.01": {"eps_inicial": 0.01, "eps_final": 0.01, "fraccion_decaimiento": 0.0},
    "fijo 0.1": {"eps_inicial": 0.1, "eps_final": 0.1, "fraccion_decaimiento": 0.0},
    "fijo 0.3": {"eps_inicial": 0.3, "eps_final": 0.3, "fraccion_decaimiento": 0.0},
}
VARIANTES_RUIDO = {nivel: replace(BASE, variabilidad=nivel) for nivel in ("baja", "base", "alta")}
VARIANTES_RECOMPENSA = {
    "base": BASE,
    "sin penalizacion": replace(BASE, penalizacion_muerte=0.0),
    # Solo importa llegar al final: sin senal diaria de crecimiento.
    "solo cosecha": replace(BASE, crecimiento=(0.0,) * 9, penalizacion_muerte=0.0,
                            premio_cosecha=10.0),
}


@dataclass(frozen=True)
class Corrida:
    variante: str
    parametros: ParametrosRiego
    cfg: ConfigEntrenamiento
    guardar_politica: bool = False

    def clave(self) -> str:
        """Identifica el aprendizaje (los checkpoints no lo modifican)."""
        cfg = replace(self.cfg, evaluaciones=0)
        return repr((self.parametros, cfg))


@lru_cache(maxsize=8)
def obtener_modelo(parametros: ParametrosRiego) -> Modelo:
    return Modelo(parametros)


def _evaluador(modelo: Modelo, algoritmo: str):
    """Valor real de la politica objetivo y diferencia con lo que estima Q."""
    on_policy = algoritmo in ("sarsa", "expected_sarsa")

    def evaluar(q, epsilon: float) -> dict:
        greedy = modelo.politica_greedy(q)
        v_greedy = modelo.valor_inicial(modelo.evaluar(greedy))
        objetivo = modelo.politica_epsilon(q, epsilon) if on_policy else greedy
        v_objetivo = modelo.valor_inicial(modelo.evaluar(objetivo)) if on_policy else v_greedy
        return {"v_greedy": v_greedy,
                "sesgo": modelo.estimacion_inicial(q, objetivo) - v_objetivo}

    return evaluar


def ejecutar_corrida(corrida: Corrida) -> dict:
    """Entrena una configuracion y la evalua de forma exacta."""
    modelo = obtener_modelo(corrida.parametros)
    evaluador = _evaluador(modelo, corrida.cfg.algoritmo)
    res = entrenar(RiegoEnv(corrida.parametros), corrida.cfg, evaluador)
    greedy = modelo.politica_greedy(res.q)
    exploratoria = modelo.politica_epsilon(res.q, corrida.cfg.eps_final)
    explorando = modelo.metricas(exploratoria)
    fisicas = modelo.metricas(greedy)
    on_policy = corrida.cfg.algoritmo in ("sarsa", "expected_sarsa")
    objetivo = exploratoria if on_policy else greedy  # politica que Q intenta valorar
    cola = max(1, len(res.muerte) // 10)  # ultimo 10 % del entrenamiento
    salida = {
        "algoritmo": corrida.cfg.algoritmo, "semilla": corrida.cfg.semilla,
        "variante": corrida.variante, "pasos": res.pasos,
        **fisicas,
        "acuerdo": modelo.acuerdo_con_optima(greedy),
        "retorno_eps": explorando["retorno"], "muerte_eps": explorando["muerte"],
        "retorno_entrenamiento": float(np.mean(res.retorno[-cola:])),
        "muerte_entrenamiento": float(np.mean(res.muerte[-cola:])),
        "sesgo": evaluador(res.q, corrida.cfg.eps_final)["sesgo"],
        "sesgo_visitados": modelo.sesgo_visitados(res.q, objetivo),
        "curva": {"episodios": res.episodios, "retorno": res.retorno, "muerte": res.muerte},
        "evaluaciones": res.evaluaciones,
    }
    if corrida.guardar_politica:
        # En los empates (estados sin visitar) se anota la accion menor.
        salida["politica"] = greedy.argmax(axis=1).tolist()
    return salida


def definir_experimentos(modo: str = "completo") -> dict[str, list[Corrida]]:
    ajustes = MODOS[modo]
    episodios = ajustes["episodios"]

    def corridas(variantes: dict, semillas: int, **fijos) -> list[Corrida]:
        lista = []
        for nombre, (parametros, cambios) in variantes.items():
            for algoritmo in ALGORITMOS:
                for semilla in range(semillas):
                    cfg = ConfigEntrenamiento(algoritmo, episodios=episodios,
                                              semilla=semilla, **cambios)
                    lista.append(Corrida(nombre, parametros, replace(cfg, **fijos),
                                         guardar_politica="evaluaciones" in fijos and semilla == 0))
        return lista

    n = ajustes["semillas"]
    return {
        "e1": corridas({"base": (BASE, {})}, ajustes["semillas_e1"], evaluaciones=30),
        "e2_alfa": corridas({k: (BASE, v) for k, v in VARIANTES_ALFA.items()}, n),
        "e2_epsilon": corridas({k: (BASE, v) for k, v in VARIANTES_EPSILON.items()}, n),
        "e3_ruido": corridas({k: (v, {}) for k, v in VARIANTES_RUIDO.items()}, n),
        "e3_recompensa": corridas({k: (v, {}) for k, v in VARIANTES_RECOMPENSA.items()}, n),
    }


def _huella(experimentos: dict) -> str:
    """Cambia si cambian las configuraciones o el codigo que afecta resultados."""
    carpeta = Path(__file__).parent
    h = hashlib.sha256()
    for nombre in ("entorno.py", "algoritmos.py", "planificacion.py", "experimentos.py"):
        h.update((carpeta / nombre).read_bytes().replace(b"\r\n", b"\n"))
    h.update(repr(experimentos).encode())
    return h.hexdigest()[:12]


def ejecutar_experimentos(modo: str = "completo", carpeta: str | Path = "resultados",
                          recalcular: bool = False, procesos: int | None = None) -> dict:
    """Devuelve {experimento: [resultados]}. Reutiliza la cache si sigue vigente."""
    experimentos = definir_experimentos(modo)
    archivo = Path(carpeta) / f"{modo}_{_huella(experimentos)}.json.gz"
    if archivo.exists() and not recalcular:
        with gzip.open(archivo, "rt", encoding="utf-8") as f:
            return json.load(f)

    unicas: dict[str, Corrida] = {}
    for lista in experimentos.values():
        for corrida in lista:
            unicas.setdefault(corrida.clave(), corrida)  # e1 primero: guarda curvas
    # Un hilo de algebra lineal por proceso: sin esto, en maquinas con muchos
    # nucleos OpenBLAS agota la memoria. Los hijos heredan estas variables.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    trabajadores = procesos or max(1, min((os.cpu_count() or 2) - 2, MAX_PROCESOS))
    with ProcessPoolExecutor(max_workers=trabajadores) as ejecutor:
        hechos = dict(zip(unicas, ejecutor.map(ejecutar_corrida, unicas.values())))

    resultados = {nombre: [{**hechos[c.clave()], "variante": c.variante} for c in lista]
                  for nombre, lista in experimentos.items()}
    _guardar(resultados, archivo)
    return resultados


def _guardar(resultados: dict, archivo: Path) -> None:
    """Escribe en un temporal y renombra: una interrupcion no deja la cache a medias."""
    archivo.parent.mkdir(parents=True, exist_ok=True)
    temporal = archivo.with_suffix(".tmp")
    with gzip.open(temporal, "wt", encoding="utf-8") as f:
        json.dump(resultados, f)
    os.replace(temporal, archivo)


# --- Resumen estadistico ------------------------------------------------------
def media_ic95(valores) -> tuple[float, float]:
    """Media y semiancho del intervalo de confianza del 95 % (t de Student)."""
    x = np.asarray(valores, dtype=float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    semiancho = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(semiancho)


def tabla(resultados: list[dict], metricas: list[str], por=("variante", "algoritmo")) -> pd.DataFrame:
    """Media e IC95 entre semillas de cada metrica, por variante y algoritmo."""
    datos = pd.DataFrame([{k: r[k] for k in (*por, *metricas)} for r in resultados])
    filas = []
    for claves, grupo in datos.groupby(list(por), sort=False):
        fila = dict(zip(por, claves))
        for m in metricas:
            fila[m], fila[f"{m}_ic"] = media_ic95(grupo[m])
        fila["n"] = len(grupo)
        filas.append(fila)
    return pd.DataFrame(filas)


def comparar_por_pares(resultados: list[dict], metrica: str,
                       pares: list[tuple[str, str]]) -> pd.DataFrame:
    """Diferencia de medias entre dos algoritmos (Welch, muestras independientes).

    El p ajustado usa Holm sobre los pares que se piden en la misma llamada.
    """
    if len({r["variante"] for r in resultados}) > 1:
        raise ValueError("comparar_por_pares espera los resultados de una sola variante")
    filas = []
    for a, b in pares:
        x = np.array([r[metrica] for r in resultados if r["algoritmo"] == a])
        y = np.array([r[metrica] for r in resultados if r["algoritmo"] == b])
        prueba = stats.ttest_ind(x, y, equal_var=False)
        ic = prueba.confidence_interval(0.95)
        filas.append({"comparacion": f"{a} - {b}", "diferencia": x.mean() - y.mean(),
                      "ic95_inf": ic.low, "ic95_sup": ic.high, "p_welch": prueba.pvalue})
    tabla_pares = pd.DataFrame(filas)
    tabla_pares["p_holm"] = ajuste_holm(tabla_pares["p_welch"])
    return tabla_pares


def ajuste_holm(p_valores) -> np.ndarray:
    """Valores p ajustados por Holm-Bonferroni (comparaciones multiples)."""
    p = np.asarray(p_valores, dtype=float)
    orden = np.argsort(p)
    escalonados = np.maximum.accumulate(p[orden] * np.arange(len(p), 0, -1))
    ajustados = np.empty_like(p)
    ajustados[orden] = np.minimum(escalonados, 1.0)
    return ajustados


def referencias(parametros: ParametrosRiego = BASE) -> pd.DataFrame:
    """Optimo exacto, mejor regla de umbral y politicas triviales."""
    modelo = obtener_modelo(parametros)
    _, optima = modelo.iteracion_valor()
    umbral, dosis, regla = modelo.mejor_umbral()
    nunca = np.zeros_like(optima)
    nunca[:, 0] = 1.0
    politicas = {"optima (PD)": optima, f"umbral h<={umbral}, {dosis} u.": regla,
                 "aleatoria": modelo.politica_aleatoria(), "nunca regar": nunca}
    return pd.DataFrame([{"politica": k, **modelo.metricas(v),
                          "acuerdo": modelo.acuerdo_con_optima(v)} for k, v in politicas.items()])
