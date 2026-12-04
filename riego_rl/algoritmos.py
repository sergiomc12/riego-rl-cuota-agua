"""Control tabular model-free: SARSA, Expected SARSA, Q-learning y Double Q-learning.

Implementacion propia (sin librerias de RL). El agente solo usa ``reset``,
``step`` y ``n_acciones``; nunca ve las probabilidades de transicion.

Representacion: ``q[s]`` es una lista con un valor por accion FACTIBLE en s, de
modo que el enmascaramiento de acciones queda implicito. ``q[n_estados]`` es el
estado terminal y vale 0.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .entorno import RiegoEnv

ALGORITMOS = ("sarsa", "expected_sarsa", "q_learning", "double_q")
NOMBRES = {"sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
           "q_learning": "Q-learning", "double_q": "Double Q-learning"}
Tabla = list[list[float]]


@dataclass(frozen=True)
class ConfigEntrenamiento:
    algoritmo: str
    episodios: int = 300_000          # presupuesto de interaccion
    alfa: float = 0.1                 # tasa de aprendizaje (o su piso si hay decaimiento)
    exponente_alfa: float = 0.0       # 0 = constante; >0: max(alfa, n(s,a)^-exponente)
    gamma: float = 1.0                # horizonte finito: no hace falta descontar
    eps_inicial: float = 1.0
    eps_final: float = 0.05
    fraccion_decaimiento: float = 0.6  # 0 = epsilon constante igual a eps_final
    q_inicial: float = 0.0
    semilla: int = 0
    bloques: int = 100                # puntos de la curva de entrenamiento
    evaluaciones: int = 0             # checkpoints en los que se llama al evaluador

    def __post_init__(self):
        if self.algoritmo not in ALGORITMOS:
            raise ValueError(f"algoritmo desconocido: {self.algoritmo}")
        if self.episodios < 1 or not 0 < self.alfa <= 1:
            raise ValueError("episodios debe ser >= 1 y alfa estar en (0, 1]")
        if not 0 <= self.eps_final <= self.eps_inicial <= 1:
            raise ValueError("se requiere 0 <= eps_final <= eps_inicial <= 1")


@dataclass
class ResultadoEntrenamiento:
    q: Tabla                                  # en Double Q es (QA + QB) / 2
    episodios: list[int] = field(default_factory=list)
    retorno: list[float] = field(default_factory=list)   # medio por bloque, CON exploracion
    muerte: list[float] = field(default_factory=list)    # fraccion marchita por bloque
    evaluaciones: list[dict] = field(default_factory=list)
    pasos: int = 0                            # transiciones consumidas


def epsilon_en(episodio: int, cfg: ConfigEntrenamiento) -> float:
    """Decaimiento lineal de eps_inicial a eps_final y despues constante."""
    if cfg.fraccion_decaimiento <= 0:
        return cfg.eps_final
    avance = episodio / (cfg.fraccion_decaimiento * cfg.episodios)
    return max(cfg.eps_final, cfg.eps_inicial - (cfg.eps_inicial - cfg.eps_final) * avance)


# --- Seleccion de acciones ---------------------------------------------------
def accion_greedy(valores: list[float], azar: Callable[[], float]) -> int:
    """argmax con desempate aleatorio (evita sesgar hacia 'no regar' al inicio)."""
    maximo = max(valores)
    if valores.count(maximo) == 1:
        return valores.index(maximo)
    empatadas = [a for a, v in enumerate(valores) if v == maximo]
    return empatadas[int(azar() * len(empatadas))]


def accion_epsilon_greedy(valores: list[float], epsilon: float,
                          azar: Callable[[], float]) -> int:
    """Con probabilidad epsilon explora entre las factibles; si no, explota."""
    if azar() < epsilon:
        return int(azar() * len(valores))
    return accion_greedy(valores, azar)


# --- Objetivos TD -------------------------------------------------------------
def objetivo_sarsa(r: float, gamma: float, q_s2: list[float], a2: int) -> float:
    """On-policy: usa la accion A' que de verdad se va a ejecutar."""
    return r + gamma * q_s2[a2]


def objetivo_expected_sarsa(r: float, gamma: float, q_s2: list[float],
                            epsilon: float) -> float:
    """Esperanza de Q(S', .) bajo la politica epsilon-greedy (sin sortear A')."""
    esperado = epsilon * sum(q_s2) / len(q_s2) + (1 - epsilon) * max(q_s2)
    return r + gamma * esperado


def objetivo_q_learning(r: float, gamma: float, q_s2: list[float]) -> float:
    """Off-policy: usa la mejor accion estimada en S', se ejecute o no."""
    return r + gamma * max(q_s2)


def paso_double_q(selecciona: Tabla, evalua: Tabla, s: int, a: int, r: float, s2: int,
                  alfa: float, gamma: float, azar: Callable[[], float]) -> None:
    """Actualiza ``selecciona``: elige a* con ella y la valora con ``evalua``."""
    mejor = accion_greedy(selecciona[s2], azar)
    objetivo = r + gamma * evalua[s2][mejor]
    selecciona[s][a] += alfa * (objetivo - selecciona[s][a])


# --- Bucle de entrenamiento ---------------------------------------------------
def _tabla_inicial(env: RiegoEnv, valor: float) -> Tabla:
    tabla = [[valor] * env.n_acciones(s) for s in range(env.p.n_estados)]
    return tabla + [[0.0]]  # terminal: siempre 0


def _promedio(qa: Tabla, qb: Tabla) -> Tabla:
    return [[(x + y) / 2 for x, y in zip(fa, fb)] for fa, fb in zip(qa, qb)]


def entrenar(env: RiegoEnv, cfg: ConfigEntrenamiento,
             evaluador: Callable[[Tabla, float], dict] | None = None) -> ResultadoEntrenamiento:
    """Entrena y devuelve la tabla Q y las curvas.

    ``evaluador(q, epsilon)`` es externo al agente (usa el modelo exacto solo
    para medir) y no modifica el aprendizaje.
    """
    azar = random.Random(cfg.semilla).random
    terminal = env.p.n_estados
    doble = cfg.algoritmo == "double_q"
    qa = _tabla_inicial(env, cfg.q_inicial)
    qb = _tabla_inicial(env, cfg.q_inicial) if doble else None
    visitas_a = [[0] * len(f) for f in qa]
    visitas_b = [[0] * len(f) for f in qa] if doble else None

    def valores_conducta(s: int) -> list[float]:
        return [x + y for x, y in zip(qa[s], qb[s])] if doble else qa[s]

    def tasa(visitas: list[list[int]], s: int, a: int) -> float:
        if cfg.exponente_alfa <= 0:
            return cfg.alfa
        visitas[s][a] += 1
        return max(cfg.alfa, visitas[s][a] ** -cfg.exponente_alfa)

    res = ResultadoEntrenamiento(q=qa)
    tam_bloque = max(1, cfg.episodios // cfg.bloques)
    cada_eval = max(1, cfg.episodios // cfg.evaluaciones) if cfg.evaluaciones else 0
    suma_retorno, suma_muerte, en_bloque = 0.0, 0, 0
    env.reset(seed=cfg.semilla)  # fija el generador del entorno una sola vez

    for episodio in range(cfg.episodios):
        epsilon = epsilon_en(episodio, cfg)
        s, _ = env.reset()
        a = accion_epsilon_greedy(valores_conducta(s), epsilon, azar)
        terminado, retorno = False, 0.0
        while not terminado:
            s2, r, terminado, _, info = env.step(a)
            retorno += r
            res.pasos += 1
            a2 = None
            if cfg.algoritmo == "sarsa":
                # A' se elige ANTES de actualizar y es la que luego se ejecuta.
                if s2 != terminal:
                    a2 = accion_epsilon_greedy(qa[s2], epsilon, azar)
                objetivo = objetivo_sarsa(r, cfg.gamma, qa[s2], a2 or 0)
                qa[s][a] += tasa(visitas_a, s, a) * (objetivo - qa[s][a])
            elif cfg.algoritmo == "expected_sarsa":
                objetivo = objetivo_expected_sarsa(r, cfg.gamma, qa[s2], epsilon)
                qa[s][a] += tasa(visitas_a, s, a) * (objetivo - qa[s][a])
            elif cfg.algoritmo == "q_learning":
                objetivo = objetivo_q_learning(r, cfg.gamma, qa[s2])
                qa[s][a] += tasa(visitas_a, s, a) * (objetivo - qa[s][a])
            else:  # double_q: una moneda decide que tabla aprende en este paso
                sel, eva, vis = (qa, qb, visitas_a) if azar() < 0.5 else (qb, qa, visitas_b)
                paso_double_q(sel, eva, s, a, r, s2, tasa(vis, s, a), cfg.gamma, azar)
            if s2 != terminal:
                if a2 is None:
                    a2 = accion_epsilon_greedy(valores_conducta(s2), epsilon, azar)
                s, a = s2, a2

        suma_retorno += retorno
        suma_muerte += info["marchito"]
        en_bloque += 1
        hechos = episodio + 1
        if hechos % tam_bloque == 0 or hechos == cfg.episodios:
            res.episodios.append(hechos)
            res.retorno.append(suma_retorno / en_bloque)
            res.muerte.append(suma_muerte / en_bloque)
            suma_retorno, suma_muerte, en_bloque = 0.0, 0, 0
        if evaluador and cada_eval and hechos % cada_eval == 0:
            actual = _promedio(qa, qb) if doble else qa
            res.evaluaciones.append({"episodio": hechos, **evaluador(actual, epsilon)})

    res.q = _promedio(qa, qb) if doble else qa
    return res
