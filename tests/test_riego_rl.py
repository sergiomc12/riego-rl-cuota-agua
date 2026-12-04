"""Pruebas del entorno, la planificacion exacta y las reglas de actualizacion.

Ejecutar desde la carpeta ``entrega``:  python -m pytest -q
"""
import random

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from riego_rl.algoritmos import (
    ConfigEntrenamiento,
    accion_greedy,
    entrenar,
    epsilon_en,
    objetivo_expected_sarsa,
    objetivo_q_learning,
    objetivo_sarsa,
    paso_double_q,
)
from riego_rl.entorno import ParametrosRiego, RiegoEnv
from riego_rl.planificacion import Modelo

BASE = ParametrosRiego()


@pytest.fixture(scope="module")
def modelo():
    return Modelo(BASE)


class TestEntorno:
    def test_codificar_y_decodificar_son_inversas(self):
        env = RiegoEnv(BASE)
        for indice in range(BASE.n_estados):
            assert env.codificar(*env.decodificar(indice)) == indice

    def test_cumple_la_api_de_gymnasium(self):
        check_env(RiegoEnv(BASE), skip_render_check=True)

    def test_probabilidades_de_cada_estado_accion_suman_uno(self):
        env = RiegoEnv(BASE)
        for indice in range(0, BASE.n_estados, 37):
            for accion in range(env.n_acciones(indice)):
                total = sum(p for p, *_ in env.transiciones(indice, accion))
                assert total == pytest.approx(1.0)

    def test_sin_agua_solo_se_puede_no_regar(self):
        env = RiegoEnv(BASE)
        indice = env.codificar(0, 4, 0, 0)
        assert env.n_acciones(indice) == 1

    def test_humedad_cero_termina_y_penaliza(self):
        env = RiegoEnv(BASE)
        env.reset(seed=0)
        env.fijar_estado(env.codificar(3, 1, 0, 0))  # soleado: siempre pierde humedad
        _, recompensa, terminado, _, info = env.step(0)
        assert terminado and info["marchito"]
        assert recompensa == pytest.approx(-BASE.penalizacion_muerte)

    def test_ultimo_dia_termina_la_temporada(self):
        env = RiegoEnv(BASE)
        env.reset(seed=0)
        env.fijar_estado(env.codificar(BASE.dias - 1, 6, 2, 1))
        siguiente, _, terminado, _, info = env.step(0)
        assert terminado and not info["marchito"]
        assert siguiente == BASE.n_estados

    def test_misma_semilla_misma_trayectoria(self):
        def trayectoria(semilla):
            env = RiegoEnv(BASE)
            estado, _ = env.reset(seed=semilla)
            recorrido = [estado]
            terminado = False
            while not terminado:
                estado, _, terminado, _, _ = env.step(0)
                recorrido.append(estado)
            return recorrido

        assert trayectoria(5) == trayectoria(5)

    def test_accion_fuera_del_espacio_falla(self):
        env = RiegoEnv(BASE)
        env.reset(seed=0)
        with pytest.raises(ValueError):
            env.step(3)


class TestPlanificacion:
    def test_optimo_domina_a_las_referencias(self, modelo):
        _, politica = modelo.iteracion_valor()
        optimo = modelo.metricas(politica)["retorno"]
        for referencia in (modelo.politica_aleatoria(), modelo.politica_umbral(3, 2)):
            assert optimo >= modelo.metricas(referencia)["retorno"]

    def test_evaluar_politica_optima_reproduce_v_estrella(self, modelo):
        v_estrella, politica = modelo.iteracion_valor()
        np.testing.assert_allclose(modelo.evaluar(politica), v_estrella, atol=1e-9)

    def test_metricas_hacia_delante_igualan_evaluacion_hacia_atras(self, modelo):
        politica = modelo.politica_aleatoria()
        hacia_atras = modelo.valor_inicial(modelo.evaluar(politica))
        assert modelo.metricas(politica)["retorno"] == pytest.approx(hacia_atras)

    def test_modelo_coincide_con_simulacion_del_entorno(self, modelo):
        """El simulador (step) y el modelo exacto se escriben por separado."""
        politica = modelo.politica_umbral(3, 2)
        exacto = modelo.metricas(politica)
        env = RiegoEnv(BASE)
        retornos, muertes = [], 0
        estado, _ = env.reset(seed=123)
        for _ in range(20_000):
            total, terminado = 0.0, False
            while not terminado:
                estado, r, terminado, _, info = env.step(int(politica[estado].argmax()))
                total += r
            retornos.append(total)
            muertes += info["marchito"]
            estado, _ = env.reset()
        error_estandar = np.std(retornos) / np.sqrt(len(retornos))
        assert abs(np.mean(retornos) - exacto["retorno"]) < 4 * error_estandar
        assert muertes / len(retornos) == pytest.approx(exacto["muerte"], abs=0.015)


class TestReglasDeActualizacion:
    q_siguiente = [1.0, 4.0, 2.5]

    def test_objetivo_q_learning_usa_el_maximo(self):
        assert objetivo_q_learning(1.0, 0.9, self.q_siguiente) == pytest.approx(4.6)

    def test_objetivo_sarsa_usa_la_accion_elegida(self):
        assert objetivo_sarsa(1.0, 0.9, self.q_siguiente, 2) == pytest.approx(3.25)

    def test_objetivo_expected_sarsa_pondera_por_la_politica(self):
        esperado = 1.0 + 1.0 * (0.3 * 2.5 + 0.7 * 4.0)
        assert objetivo_expected_sarsa(1.0, 1.0, self.q_siguiente, 0.3) == pytest.approx(esperado)

    def test_expected_sarsa_con_epsilon_cero_es_q_learning(self):
        assert objetivo_expected_sarsa(0.5, 1.0, self.q_siguiente, 0.0) == pytest.approx(
            objetivo_q_learning(0.5, 1.0, self.q_siguiente))

    def test_double_q_selecciona_con_una_tabla_y_evalua_con_la_otra(self):
        selecciona = [[0.0], [1.0, 5.0]]
        evalua = [[0.0], [7.0, 2.0]]
        paso_double_q(selecciona, evalua, s=0, a=0, r=1.0, s2=1, alfa=0.5, gamma=1.0,
                      azar=random.Random(0).random)
        assert selecciona[0][0] == pytest.approx(0.5 * (1.0 + 2.0))
        assert evalua[0][0] == 0.0

    def test_accion_greedy_desempata_al_azar(self):
        azar = random.Random(0).random
        elegidas = {accion_greedy([2.0, 2.0, 1.0], azar) for _ in range(200)}
        assert elegidas == {0, 1}

    def test_epsilon_decrece_linealmente_y_se_estabiliza(self):
        cfg = ConfigEntrenamiento("q_learning", episodios=1000, eps_inicial=1.0,
                                  eps_final=0.1, fraccion_decaimiento=0.5)
        assert epsilon_en(0, cfg) == pytest.approx(1.0)
        assert epsilon_en(250, cfg) == pytest.approx(0.55)
        assert epsilon_en(900, cfg) == pytest.approx(0.1)


class TestEntrenamiento:
    @pytest.mark.parametrize("algoritmo", ["sarsa", "expected_sarsa", "q_learning", "double_q"])
    def test_aprende_mejor_que_el_azar(self, modelo, algoritmo):
        cfg = ConfigEntrenamiento(algoritmo, episodios=20_000, semilla=1)
        resultado = entrenar(RiegoEnv(BASE), cfg)
        aprendido = modelo.metricas(modelo.politica_greedy(resultado.q))["retorno"]
        azar = modelo.metricas(modelo.politica_aleatoria())["retorno"]
        assert aprendido > azar + 5.0

    def test_es_reproducible_con_la_misma_semilla(self):
        cfg = ConfigEntrenamiento("double_q", episodios=2_000, semilla=7)
        primero = entrenar(RiegoEnv(BASE), cfg)
        segundo = entrenar(RiegoEnv(BASE), cfg)
        assert primero.q == segundo.q

    def test_algoritmo_desconocido_falla(self):
        with pytest.raises(ValueError):
            ConfigEntrenamiento("dqn")


def test_ajuste_holm_es_monotono_y_no_baja_los_p():
    from riego_rl.experimentos import ajuste_holm

    p = [0.04, 0.001, 0.03, 0.5]
    assert ajuste_holm(p) == pytest.approx([0.09, 0.004, 0.09, 0.5])


def test_comparar_por_pares_rechaza_mezclar_variantes():
    from riego_rl.experimentos import comparar_por_pares

    filas = [{"algoritmo": "sarsa", "variante": v, "retorno": 1.0} for v in ("a", "b")]
    with pytest.raises(ValueError):
        comparar_por_pares(filas, "retorno", [("sarsa", "sarsa")])
