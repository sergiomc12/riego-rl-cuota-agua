"""Planificacion exacta con el modelo conocido (Unidad III del curso).

Sirve SOLO para evaluar: da el optimo V*, el valor exacto de cualquier politica y
sus metricas fisicas, sin ruido de muestreo. Los algoritmos de aprendizaje no
importan este modulo.

Una politica es una matriz ``pi`` de forma (n_estados, 3) con probabilidades; las
acciones no factibles tienen probabilidad 0.
"""
from __future__ import annotations

import numpy as np

from .entorno import N_ACCIONES, ParametrosRiego, RiegoEnv

TOLERANCIA_EMPATE = 1e-9


class Modelo:
    """Dinamica completa en arreglos (estado, accion, resultado)."""

    def __init__(self, parametros: ParametrosRiego):
        self.p = parametros
        self.env = RiegoEnv(parametros)
        n = parametros.n_estados
        lista = [[self.env.transiciones(s, a) if a < self.env.n_acciones(s) else []
                  for a in range(N_ACCIONES)] for s in range(n)]
        k = max(len(salidas) for fila in lista for salidas in fila)
        self.prob = np.zeros((n, N_ACCIONES, k))
        self.rec = np.zeros((n, N_ACCIONES, k))
        self.sig = np.full((n, N_ACCIONES, k), n, dtype=np.int64)
        self.humedad = np.full((n, N_ACCIONES, k), -1, dtype=np.int64)
        self.factible = np.zeros((n, N_ACCIONES), dtype=bool)
        for s, fila in enumerate(lista):
            for a, salidas in enumerate(fila):
                self.factible[s, a] = bool(salidas)
                for j, (prob, rec, sig, hum) in enumerate(salidas):
                    self.prob[s, a, j], self.rec[s, a, j] = prob, rec
                    self.sig[s, a, j], self.humedad[s, a, j] = sig, hum
        self._estados_por_dia = n // parametros.dias
        self.clima_inicial = parametros.distribucion_clima()
        self.estados_iniciales = [
            self.env.codificar(0, parametros.humedad_inicial, parametros.agua_inicial, c)
            for c in range(len(self.clima_inicial))]

    def _dia(self, t: int) -> slice:
        return slice(t * self._estados_por_dia, (t + 1) * self._estados_por_dia)

    def _q_del_dia(self, t: int, v: np.ndarray) -> np.ndarray:
        d = self._dia(t)
        return (self.prob[d] * (self.rec[d] + v[self.sig[d]])).sum(axis=2)

    def iteracion_valor(self) -> tuple[np.ndarray, np.ndarray]:
        """Induccion hacia atras: devuelve (V*, politica optima determinista)."""
        v = np.zeros(self.p.n_estados + 1)
        politica = np.zeros((self.p.n_estados, N_ACCIONES))
        for t in reversed(range(self.p.dias)):
            d = self._dia(t)
            q = np.where(self.factible[d], self._q_del_dia(t, v), -np.inf)
            v[d] = q.max(axis=1)
            politica[d][np.arange(len(q)), q.argmax(axis=1)] = 1.0
        return v, politica

    def q_optima(self) -> np.ndarray:
        v, _ = self.iteracion_valor()
        q = (self.prob * (self.rec + v[self.sig])).sum(axis=2)
        return np.where(self.factible, q, -np.inf)

    def evaluar(self, politica: np.ndarray) -> np.ndarray:
        """V^pi exacta por la ecuacion de expectativa de Bellman."""
        v = np.zeros(self.p.n_estados + 1)
        for t in reversed(range(self.p.dias)):
            v[self._dia(t)] = (politica[self._dia(t)] * self._q_del_dia(t, v)).sum(axis=1)
        return v

    def valor_inicial(self, v: np.ndarray) -> float:
        return float(np.dot(self.clima_inicial, v[self.estados_iniciales]))

    def ocupacion(self, politica: np.ndarray) -> np.ndarray:
        """Probabilidad de visitar cada estado en un episodio siguiendo la politica."""
        d = np.zeros(self.p.n_estados + 1)
        d[self.estados_iniciales] = self.clima_inicial
        for t in range(self.p.dias):
            dia = self._dia(t)
            flujo = d[dia, None, None] * politica[dia, :, None] * self.prob[dia]
            np.add.at(d, self.sig[dia], flujo)
        return d[:-1]

    def metricas(self, politica: np.ndarray) -> dict[str, float]:
        """Retorno, prob. de marchitez, agua usada y dias en banda optima (exactos)."""
        d = self.ocupacion(politica)
        flujo = d[:, None, None] * politica[:, :, None] * self.prob
        minimo, maximo = self.p.banda_optima
        en_banda = (self.humedad >= minimo) & (self.humedad <= maximo)
        agua = (d[:, None] * politica * np.arange(N_ACCIONES)).sum()
        return {
            "retorno": float((flujo * self.rec).sum()),
            "muerte": float(flujo[self.humedad == 0].sum()),
            "agua": float(agua),
            "dias_banda": float(flujo[en_banda].sum()),
        }

    # --- Politicas de referencia ----------------------------------------------
    def politica_aleatoria(self) -> np.ndarray:
        return self.factible / self.factible.sum(axis=1, keepdims=True)

    def politica_umbral(self, umbral: int, dosis: int) -> np.ndarray:
        """Regla de campo: si no llueve y humedad <= umbral, regar ``dosis``."""
        politica = np.zeros((self.p.n_estados, N_ACCIONES))
        for s in range(self.p.n_estados):
            _, h, w, c = self.env.decodificar(s)
            riego = min(dosis, w) if h <= umbral and c != 2 else 0
            politica[s, riego] = 1.0
        return politica

    def mejor_umbral(self) -> tuple[int, int, np.ndarray]:
        """Mejor regla de umbral, elegida conociendo el modelo (referencia exigente)."""
        candidatas = [(u, d, self.politica_umbral(u, d)) for u in range(1, 6) for d in (1, 2)]
        return max(candidatas, key=lambda c: self.valor_inicial(self.evaluar(c[2])))

    # --- Politicas derivadas de una tabla Q aprendida --------------------------
    def _matriz(self, q: list[list[float]]) -> np.ndarray:
        matriz = np.full((self.p.n_estados, N_ACCIONES), -np.inf)
        for s in range(self.p.n_estados):
            matriz[s, :len(q[s])] = q[s]
        return matriz

    def politica_greedy(self, q: list[list[float]]) -> np.ndarray:
        """Greedy con empates repartidos (un estado nunca visitado queda uniforme)."""
        matriz = self._matriz(q)
        mejores = matriz >= matriz.max(axis=1, keepdims=True) - TOLERANCIA_EMPATE
        return mejores / mejores.sum(axis=1, keepdims=True)

    def politica_epsilon(self, q: list[list[float]], epsilon: float) -> np.ndarray:
        return (1 - epsilon) * self.politica_greedy(q) + epsilon * self.politica_aleatoria()

    def _valores_estimados(self, q: list[list[float]], politica: np.ndarray) -> np.ndarray:
        matriz = np.where(self.factible, self._matriz(q), 0.0)
        return (politica * matriz).sum(axis=1)

    def estimacion_inicial(self, q: list[list[float]], politica: np.ndarray) -> float:
        """Valor que la tabla Q 'cree' que obtiene la politica desde el inicio."""
        return self.valor_inicial(np.append(self._valores_estimados(q, politica), 0.0))

    def sesgo_visitados(self, q: list[list[float]], politica: np.ndarray) -> float:
        """Media de (estimado - V^pi) en los estados que la politica visita."""
        diferencia = self._valores_estimados(q, politica) - self.evaluar(politica)[:-1]
        peso = self.ocupacion(politica)
        return float((peso * diferencia).sum() / peso.sum())

    def acuerdo_con_optima(self, politica: np.ndarray) -> float:
        """Fraccion de acciones optimas, ponderada por los estados que visita el optimo."""
        q = self.q_optima()
        es_optima = q >= q.max(axis=1, keepdims=True) - TOLERANCIA_EMPATE
        _, optima = self.iteracion_valor()
        peso = self.ocupacion(optima)
        return float((peso * (politica * es_optima).sum(axis=1)).sum() / peso.sum())
