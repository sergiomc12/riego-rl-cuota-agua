"""Entorno propio (API Gymnasium): riego diario de una parcela con cuota de agua.

Estado  s = (t, h, w, c): dia, humedad del suelo, agua disponible, clima del dia.
Accion  a en {0, 1, 2}: unidades de riego (nunca mas que el agua disponible).

El simulador (``step``) es lo unico que usan los agentes. El metodo
``transiciones`` enumera la dinamica completa y solo lo usa la planificacion
exacta, que sirve como referencia de evaluacion.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

CLIMAS = ("soleado", "nublado", "lluvioso")
N_ACCIONES = 3

# Cambio de humedad (lluvia - evapotranspiracion) segun el clima: ((delta, prob), ...).
# Los tres niveles tienen la MISMA media por clima y distinta varianza.
VARIABILIDAD = {
    "baja": (((-2, 0.6), (-1, 0.4)),
             ((-1, 0.7), (0, 0.3)),
             ((1, 0.3), (2, 0.7))),
    "base": (((-3, 0.1), (-2, 0.5), (-1, 0.3), (0, 0.1)),
             ((-2, 0.1), (-1, 0.6), (0, 0.2), (1, 0.1)),
             ((1, 0.5), (2, 0.3), (3, 0.2))),
    "alta": (((-3, 0.3), (-2, 0.2), (-1, 0.3), (0, 0.2)),
             ((-2, 0.2), (-1, 0.4), (0, 0.3), (1, 0.1)),
             ((0, 0.4), (1, 0.2), (2, 0.1), (3, 0.1), (5, 0.2))),
}


@dataclass(frozen=True)
class ParametrosRiego:
    """Parametros ilustrativos (no calibrados con datos de un cultivo real)."""

    dias: int = 15
    humedad_max: int = 8
    humedad_inicial: int = 4
    agua_inicial: int = 14
    floracion: tuple[int, int] = (5, 10)   # dias [inicio, fin) de mayor sensibilidad
    peso_floracion: float = 2.0
    # Recompensa por la humedad al final del dia, indice = humedad (0 se trata aparte).
    crecimiento: tuple[float, ...] = (0.0, -0.5, 0.3, 1.0, 1.0, 1.0, 0.3, -0.5, -0.5)
    banda_optima: tuple[int, int] = (3, 5)
    costo_agua: float = 0.1
    penalizacion_muerte: float = 10.0
    premio_cosecha: float = 0.0
    variabilidad: str = "base"
    matriz_clima: tuple[tuple[float, ...], ...] = (
        (0.7, 0.2, 0.1),
        (0.3, 0.4, 0.3),
        (0.3, 0.4, 0.3),
    )

    @property
    def n_estados(self) -> int:
        """Estados no terminales. El indice ``n_estados`` es el terminal."""
        return self.dias * self.humedad_max * (self.agua_inicial + 1) * len(CLIMAS)

    @property
    def deltas(self) -> tuple:
        return VARIABILIDAD[self.variabilidad]

    def distribucion_clima(self) -> np.ndarray:
        """Distribucion estacionaria de la cadena de clima (clima del primer dia)."""
        return np.linalg.matrix_power(np.array(self.matriz_clima), 200)[0]


class RiegoEnv(gym.Env):
    """MDP episodico de horizonte finito con acciones restringidas por el agua."""

    metadata = {"render_modes": []}

    def __init__(self, parametros: ParametrosRiego | None = None):
        super().__init__()
        self.p = parametros or ParametrosRiego()
        self.observation_space = spaces.Discrete(self.p.n_estados + 1)
        self.action_space = spaces.Discrete(N_ACCIONES)
        self._acum_clima = np.cumsum(self.p.distribucion_clima()).tolist()
        self._acum_transicion = [np.cumsum(f).tolist() for f in self.p.matriz_clima]
        self._acum_delta = [
            (np.cumsum([prob for _, prob in filas]).tolist(), [d for d, _ in filas])
            for filas in self.p.deltas
        ]
        self._estado = (0, self.p.humedad_inicial, self.p.agua_inicial, 0)

    # --- Representacion del estado ---------------------------------------------
    def codificar(self, t: int, h: int, w: int, c: int) -> int:
        return ((t * self.p.humedad_max + h - 1) * (self.p.agua_inicial + 1) + w) * len(CLIMAS) + c

    def decodificar(self, indice: int) -> tuple[int, int, int, int]:
        resto, c = divmod(indice, len(CLIMAS))
        resto, w = divmod(resto, self.p.agua_inicial + 1)
        t, h = divmod(resto, self.p.humedad_max)
        return t, h + 1, w, c

    def n_acciones(self, indice: int) -> int:
        """Acciones factibles en el estado: 0..min(2, agua disponible)."""
        _, _, w, _ = self.decodificar(indice)
        return min(N_ACCIONES - 1, w) + 1

    # --- Reglas fisicas compartidas por el simulador y el modelo ---------------
    def _nueva_humedad(self, h: int, riego: int, delta: int) -> int:
        return min(self.p.humedad_max, max(0, h + riego + delta))

    def _recompensa(self, t: int, h_nueva: int, riego: int) -> float:
        costo = self.p.costo_agua * riego
        if h_nueva == 0:
            return -self.p.penalizacion_muerte - costo
        inicio, fin = self.p.floracion
        peso = self.p.peso_floracion if inicio <= t < fin else 1.0
        premio = self.p.premio_cosecha if t == self.p.dias - 1 else 0.0
        return peso * self.p.crecimiento[h_nueva] + premio - costo

    # --- API Gymnasium ---------------------------------------------------------
    def _sortear(self, acumulada: list[float]) -> int:
        u = self.np_random.random()
        for i, limite in enumerate(acumulada):
            if u < limite:
                return i
        return len(acumulada) - 1

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._estado = (0, self.p.humedad_inicial, self.p.agua_inicial,
                        self._sortear(self._acum_clima))
        return self.codificar(*self._estado), {}

    def fijar_estado(self, indice: int) -> None:
        """Coloca el entorno en un estado concreto (pruebas y demostraciones)."""
        self._estado = self.decodificar(indice)

    def step(self, accion: int):
        if not 0 <= accion < N_ACCIONES:
            raise ValueError(f"accion fuera del espacio: {accion}")
        t, h, w, c = self._estado
        riego = min(int(accion), w)  # la valvula no entrega agua que no hay
        acumulada, valores = self._acum_delta[c]
        h_nueva = self._nueva_humedad(h, riego, valores[self._sortear(acumulada)])
        recompensa = self._recompensa(t, h_nueva, riego)
        marchito = h_nueva == 0
        terminado = marchito or t + 1 == self.p.dias
        info = {"marchito": marchito, "riego": riego, "humedad": h_nueva, "clima": c}
        if terminado:
            return self.p.n_estados, recompensa, True, False, info
        self._estado = (t + 1, h_nueva, w - riego, self._sortear(self._acum_transicion[c]))
        return self.codificar(*self._estado), recompensa, False, False, info

    # --- Modelo exacto (solo planificacion y evaluacion) -----------------------
    def transiciones(self, indice: int, accion: int) -> list[tuple[float, float, int, int]]:
        """Lista de (probabilidad, recompensa, estado siguiente, humedad nueva)."""
        t, h, w, c = self.decodificar(indice)
        riego = min(accion, w)
        salidas = []
        for delta, p_delta in self.p.deltas[c]:
            h_nueva = self._nueva_humedad(h, riego, delta)
            recompensa = self._recompensa(t, h_nueva, riego)
            if h_nueva == 0 or t + 1 == self.p.dias:
                salidas.append((p_delta, recompensa, self.p.n_estados, h_nueva))
                continue
            for c2, p_clima in enumerate(self.p.matriz_clima[c]):
                siguiente = self.codificar(t + 1, h_nueva, w - riego, c2)
                salidas.append((p_delta * p_clima, recompensa, siguiente, h_nueva))
        return salidas
