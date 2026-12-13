"""Tests de los agentes. Ejecutar desde la raiz del proyecto con:  python -m pytest"""

import numpy as np
import pytest

from blackjack_conteo import BlackjackConteoEnv
from blackjack_conteo.agentes import DoubleQLearning, QLearning, Sarsa
from blackjack_conteo.epsilon_greedy import EpsilonGreedyGeom

# Un estado de la fase de juego: (fase, suma, crupier, as, intervalo, apuesta, puede_doblar)
S = (1, 12, 10, 0, 2, 0, 0)
S_SIG = (1, 15, 10, 0, 2, 0, 0)  # puede_doblar = 0 -> 2 acciones validas


def entorno():
    env = BlackjackConteoEnv()
    env.reset(seed=0)
    return env


def test_qlearning_estado_final_usa_solo_la_recompensa():
    ag = QLearning(entorno(), {"alpha": 0.5})
    ag.actualizar_tabla_q(S, 1, S_SIG, recompensa=-2.0, hecho=True)
    assert ag.tabla_q[S + (1,)] == pytest.approx(-1.0)  # 0 + 0.5 * (-2 - 0)


def test_qlearning_usa_el_maximo_del_estado_siguiente():
    ag = QLearning(entorno(), {"alpha": 1.0})
    ag.tabla_q[S_SIG][:2] = [3.0, 5.0]
    ag.tabla_q[S_SIG][2] = 99.0  # accion no valida en S_SIG (no puede doblar): debe ignorarse
    ag.actualizar_tabla_q(S, 0, S_SIG, recompensa=0.0, hecho=False)
    assert ag.tabla_q[S + (0,)] == pytest.approx(5.0)


def test_parametros_por_defecto_como_en_la_practica():
    ag = QLearning(entorno())  # params={} -> valores por defecto con params.get()
    assert (ag.alpha, ag.gamma, ag.epsilon_max, ag.epsilon_min) == (0.01, 1.0, 1.0, 0.01)


def test_double_q_una_tabla_elige_y_la_otra_valora():
    ag = DoubleQLearning(entorno(), {"alpha": 1.0})
    ag.qa[S_SIG][:2] = [10.0, 0.0]  # para QA lo mejor es la accion 0
    ag.qb[S_SIG][:2] = [1.0, 5.0]  # para QB lo mejor es la accion 1
    ag.tabla_q = ag.qa + ag.qb
    ag.actualizar_tabla_q(S, 0, S_SIG, recompensa=0.0, hecho=False)

    if ag.qa[S + (0,)] != 0.0:
        # Se actualizo QA: QA elige la accion 0, QB la valora -> 1 (no 10, que seria el maximo de QA)
        assert ag.qa[S + (0,)] == pytest.approx(1.0) and ag.qb[S + (0,)] == 0.0
    else:
        # Se actualizo QB: QB elige la accion 1, QA la valora -> 0 (no 5, que seria el maximo de QB)
        assert ag.qb[S + (0,)] == pytest.approx(0.0) and ag.qa[S + (0,)] == 0.0


def test_double_q_la_suma_siempre_coincide():
    ag = DoubleQLearning(entorno(), {"alpha": 0.1, "semilla": 1})
    ag.entrenar(300, tam_bloque=100, mostrar_barra=False)
    assert np.allclose(ag.tabla_q, ag.qa + ag.qb)
    assert np.any(ag.qa != ag.qb)  # aprenden de manos distintas


def test_double_q_actualiza_cada_tabla_mas_o_menos_la_mitad():
    ag = DoubleQLearning(entorno(), {"alpha": 1.0, "semilla": 3})
    veces_a = 0
    for _ in range(2000):
        antes = ag.qa[S + (1,)]
        ag.actualizar_tabla_q(S, 1, S_SIG, recompensa=antes + 1.0, hecho=True)
        veces_a += ag.qa[S + (1,)] != antes
    assert 900 < veces_a < 1100


def test_entrenar_devuelve_curva_y_epsilons():
    ag = QLearning(entorno(), {"semilla": 4})
    curva, epsilons = ag.entrenar(1000, tam_bloque=250, mostrar_barra=False)
    assert len(curva) == len(epsilons) == 4
    assert epsilons == sorted(epsilons, reverse=True)  # epsilon solo baja


def test_misma_semilla_mismo_agente():
    def entrenar(semilla):
        ag = DoubleQLearning(entorno(), {"semilla": semilla})
        ag.entrenar(500, tam_bloque=100, mostrar_barra=False)
        return ag.tabla_q

    assert np.array_equal(entrenar(5), entrenar(5))


@pytest.mark.parametrize("clase", [QLearning, DoubleQLearning, Sarsa])
def test_guardar_y_leer_modelo(tmp_path, clase):
    ag = clase(entorno(), {"semilla": 2})
    ag.entrenar(200, tam_bloque=100, mostrar_barra=False)
    ag.guardar_modelo(tmp_path / "q.npz")
    otro = clase(entorno())
    otro.leer_modelo(tmp_path / "q.npz")
    # allclose y no array_equal: en Double Q la suma se acumula paso a paso y al leer
    # se recalcula como QA + QB, lo que difiere en errores de redondeo (~1e-16)
    assert np.allclose(otro.tabla_q, ag.tabla_q)


def test_alpha_fijo_por_defecto_como_en_las_practicas():
    ag = QLearning(entorno(), {"alpha": 0.03})
    ag.entrenar(500, tam_bloque=100, mostrar_barra=False)
    assert ag.alpha == 0.03


def test_alpha_decreciente_solo_si_se_pide():
    ag = QLearning(entorno(), {"alpha": 0.03, "alpha_min": 0.001, "alpha_percentage": 0.5})
    ag.entrenar(1000, tam_bloque=100, mostrar_barra=False)
    assert ag.alpha == pytest.approx(0.001)  # llega al minimo a mitad y ahi se queda


def test_epsilon_geometrico_llega_al_minimo_en_el_porcentaje_indicado():
    eg = EpsilonGreedyGeom(epsilon_max=1.0, epsilon_min=0.01, total_episodes=1000, percentage_target=0.5)
    for _ in range(500):
        eg.step()
    assert eg.epsilon == pytest.approx(0.01)
    for _ in range(500):
        eg.step()
    assert eg.epsilon == pytest.approx(0.01)  # no baja del minimo


# ----------------------------------------------------------------------
# SARSA (Tema 6): objetivo r + gamma * Q(s', a') con a' la accion que se va a ejecutar
# ----------------------------------------------------------------------
def test_sarsa_usa_la_accion_siguiente_y_no_el_maximo():
    ag = Sarsa(entorno(), {"alpha": 1.0})
    ag.tabla_q[S_SIG][:2] = [3.0, 5.0]
    ag.actualizar_tabla_q(S, 0, S_SIG, recompensa=0.0, hecho=False, accion_sig=0)
    assert ag.tabla_q[S + (0,)] == pytest.approx(3.0)  # Q(s', a'=0) = 3; Q-learning daria 5


def test_sarsa_estado_final_usa_solo_la_recompensa():
    ag = Sarsa(entorno(), {"alpha": 0.5})
    ag.actualizar_tabla_q(S, 1, S_SIG, recompensa=-2.0, hecho=True)
    assert ag.tabla_q[S + (1,)] == pytest.approx(-1.0)


def test_sarsa_ejecuta_la_misma_accion_con_la_que_actualizo():
    """La a' usada en el objetivo debe ser exactamente la accion que se ejecuta en el paso siguiente."""
    class SarsaEspia(Sarsa):
        def actualizar_tabla_q(self, estado, accion, estado_sig, recompensa, hecho, accion_sig=None):
            registro.append(("actualiza", accion, accion_sig, hecho))
            super().actualizar_tabla_q(estado, accion, estado_sig, recompensa, hecho, accion_sig)

    registro = []
    ag = SarsaEspia(entorno(), {"semilla": 7})
    ag.entrenar(300, tam_bloque=100, mostrar_barra=False)
    for previo, actual in zip(registro[:-1], registro[1:]):
        if not previo[3]:  # la mano seguia: la accion ejecutada despues es la a' de antes
            assert actual[1] == previo[2]
        assert (previo[2] is None) == previo[3]  # a' solo existe si la mano sigue


def test_sarsa_misma_semilla_mismo_agente():
    def entrenar(semilla):
        ag = Sarsa(entorno(), {"semilla": semilla})
        ag.entrenar(500, tam_bloque=100, mostrar_barra=False)
        return ag.tabla_q

    assert np.array_equal(entrenar(5), entrenar(5))
