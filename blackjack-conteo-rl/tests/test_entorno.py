"""Tests del entorno. Ejecutar desde la raiz del proyecto con:  python -m pytest"""

import numpy as np
import pytest

from blackjack_conteo.entorno import (
    DOBLAR,
    FASE_APUESTA,
    FASE_JUEGO,
    PEDIR,
    PLANTARSE,
    UNA_BARAJA,
    BlackjackConteoEnv,
    valor_hilo,
)

RELLENO = [8] * 100  # cartas de valor 0 en Hi-Lo para que no afecten al contador


def entorno_con_cartas(cartas, **kwargs):
    """Crea el entorno y coloca las cartas en el orden indicado.
    Orden de reparto: jugador, crupier visible, jugador, crupier oculta, y luego las siguientes."""
    env = BlackjackConteoEnv(**kwargs)
    env.reset(seed=0)
    env.zapato = np.array(list(cartas) + RELLENO, dtype=np.int64)
    env.pos = 0
    env.contador = 0
    return env


def test_una_baraja_completa_suma_cero_en_hilo():
    assert len(UNA_BARAJA) == 52
    assert sum(valor_hilo(c) for c in UNA_BARAJA) == 0


def test_composicion_del_zapato():
    env = BlackjackConteoEnv(n_barajas=6)
    env.reset(seed=1)
    assert len(env.zapato) == 312
    assert np.sum(env.zapato == 1) == 24  # ases
    assert np.sum(env.zapato == 10) == 96  # dieces y figuras


def test_misma_semilla_mismo_resultado():
    def jugar(semilla):
        env = BlackjackConteoEnv()
        env.reset(seed=semilla)
        historial = []
        for _ in range(200):
            env.reset()
            obs, r, fin, _, _ = env.step(0)
            while not fin:
                obs, r, fin, _, _ = env.step(PEDIR if obs[1] < 17 else PLANTARSE)
            historial.append(r)
        return historial

    assert jugar(7) == jugar(7)
    assert jugar(7) != jugar(8)


def test_ganar_paga_la_apuesta():
    # Jugador 10 + 9 = 19. Crupier 10 + 7 = 17.
    env = entorno_con_cartas([10, 10, 9, 7])
    obs, r, fin, _, _ = env.step(3)  # apuesta 8 unidades
    assert obs[:4] == (FASE_JUEGO, 19, 10, 0) and r == 0.0 and not fin
    _, r, fin, _, _ = env.step(PLANTARSE)
    assert fin and r == 8.0


def test_la_apuesta_forma_parte_del_estado():
    # Misma mano con apuestas distintas -> estados distintos (si no, no seria Markov).
    obs_1 = entorno_con_cartas([10, 10, 9, 7]).step(0)[0]
    obs_8 = entorno_con_cartas([10, 10, 9, 7]).step(3)[0]
    assert obs_1[:5] == obs_8[:5]
    assert (obs_1[5], obs_8[5]) == (0, 3)


def test_doblar_dobla_la_apuesta_y_da_una_carta():
    # Jugador 6 + 5 = 11, dobla y recibe un 10 -> 21. Crupier 10 + 7 = 17.
    env = entorno_con_cartas([6, 10, 5, 7, 10])
    obs, _, _, _, info = env.step(1)  # apuesta 2
    assert obs[6] == 1 and DOBLAR in info["acciones_validas"]
    obs, r, fin, _, _ = env.step(DOBLAR)
    assert fin and len(env.jugador) == 3 and r == 4.0  # gana el doble de 2


def test_doblar_y_perder_pierde_el_doble():
    # Jugador 6 + 5 = 11, dobla y recibe un 2 -> 13. Crupier 10 + 9 = 19.
    env = entorno_con_cartas([6, 10, 5, 9, 2])
    env.step(0)  # apuesta 1
    _, r, fin, _, _ = env.step(DOBLAR)
    assert fin and r == -2.0


def test_no_se_puede_doblar_despues_de_pedir():
    env = entorno_con_cartas([2, 10, 3, 7, 4])
    env.step(0)
    obs, _, fin, _, info = env.step(PEDIR)
    assert not fin and obs[6] == 0 and DOBLAR not in info["acciones_validas"]
    with pytest.raises(ValueError):
        env.step(DOBLAR)


def test_pasarse_pierde_la_apuesta():
    # Jugador 10 + 6 = 16, pide un 10 y se pasa.
    env = entorno_con_cartas([10, 9, 6, 8, 10])
    env.step(1)  # apuesta 2
    _, r, fin, _, _ = env.step(PEDIR)
    assert fin and r == -2.0


def test_blackjack_natural_paga_3_a_2():
    env = entorno_con_cartas([1, 9, 10, 8])
    _, r, fin, _, _ = env.step(2)  # apuesta 4
    assert fin and r == 6.0


def test_natural_del_crupier_gana_al_momento():
    env = entorno_con_cartas([10, 1, 9, 10])
    _, r, fin, _, _ = env.step(0)
    assert fin and r == -1.0


def test_carta_oculta_no_cuenta_hasta_revelarse():
    # Jugador 2 + 3 (+2), crupier visible 4 (+1), oculta 5 (+1, aun no se ve).
    env = entorno_con_cartas([2, 4, 3, 5])
    _, _, _, _, info = env.step(0)
    assert info["contador_continuo"] == 3
    # Jugador 5, se planta. Crupier 4+5 = 9, pide 8 (0) -> 17. Al revelar la oculta: +1.
    _, _, fin, _, info = env.step(PLANTARSE)
    assert fin and info["contador_continuo"] == 4


def test_contador_real_divide_por_barajas_no_vistas():
    env = BlackjackConteoEnv(n_barajas=6)
    env.reset(seed=0)
    env.contador = 6
    env.pos = 312 - 156  # quedan 3 barajas
    assert env.contador_real() == pytest.approx(2.0)
    assert env.intervalo_contador() == 4  # intervalo [2, 3)


def test_intervalos_del_contador():
    env = BlackjackConteoEnv()
    env.reset(seed=0)
    assert env.n_intervalos == 8
    casos = {-7.0: 0, -1.5: 0, -0.5: 1, 0.0: 2, 2.33: 4, 4.99: 6, 5.0: 7, 12.0: 7}
    for contador_real, intervalo in casos.items():
        assert int(np.digitize(contador_real, env.limites_contador)) == intervalo


def test_se_baraja_al_pasar_la_penetracion():
    env = BlackjackConteoEnv(n_barajas=1, penetracion=0.5)
    env.reset(seed=0)
    env.pos = 26
    env.contador = 5
    obs, info = env.reset()
    assert env.pos == 0 and info["contador_continuo"] == 0 and obs[0] == FASE_APUESTA


def test_el_zapato_se_conserva_entre_manos():
    env = BlackjackConteoEnv()
    env.reset(seed=0)
    env.step(0)
    pos_tras_mano = env.pos
    env.reset()
    assert env.pos == pos_tras_mano > 0


def test_accion_no_valida_en_fase_de_juego():
    env = entorno_con_cartas([10, 10, 9, 7])
    env.step(0)
    with pytest.raises(ValueError):
        env.step(3)


def test_observaciones_dentro_del_espacio():
    env = BlackjackConteoEnv()
    obs, _ = env.reset(seed=3)
    for _ in range(2000):
        assert env.observation_space.contains(obs)
        obs, _, fin, _, info = env.step(int(env.np_random.integers(4)))
        while not fin:
            assert env.observation_space.contains(obs)
            obs, _, fin, _, info = env.step(int(env.np_random.choice(info["acciones_validas"])))
        obs, _ = env.reset()
