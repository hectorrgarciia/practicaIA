"""Tests de la evaluacion, las metricas y los intervalos del barrido."""

import numpy as np
import pytest

from blackjack_conteo import BlackjackConteoEnv
from blackjack_conteo.baselines import EstrategiaBasica
from blackjack_conteo.entorno import limites_para_intervalos
from blackjack_conteo.evaluacion import jugar, manos_hasta_umbral, metricas, peor_racha


def test_peor_racha():
    # saldo: 1, 3, 0, -2, 2 -> mejor momento 3, peor despues -2 -> caida de 5
    assert peor_racha(np.array([1, 2, -3, -2, 4])) == 5
    assert peor_racha(np.array([1, 1, 1])) == 0


def test_metricas_basicas():
    partida = {"recompensas": np.array([2.0, -1.0, 0.0, -1.0]), "apuestas": np.array([2.0, 1.0, 1.0, 1.0]),
               "intervalos": np.zeros(4)}
    m = metricas(partida)
    assert m["ganancia_media"] == 0.0
    assert m["ganancia_por_100_apostadas"] == 0.0
    assert (m["tasa_victorias"], m["tasa_empates"], m["tasa_derrotas"]) == (0.25, 0.25, 0.5)
    assert m["apuesta_media"] == pytest.approx(1.25)


def test_manos_hasta_umbral():
    curva = np.array([-1.0, -0.5, -0.1, -0.02, -0.01, -0.01])
    # media movil de 3: -0.533, -0.207, -0.043, -0.013 -> primera >= -0.05 es la 3a ventana (bloques 3-5)
    assert manos_hasta_umbral(curva, tam_bloque=100, umbral=-0.05) == 500
    assert manos_hasta_umbral(curva, tam_bloque=100, umbral=1.0) is None


def test_jugar_registra_apuestas_e_intervalos():
    env = BlackjackConteoEnv()
    env.reset(seed=0)
    partida = jugar(EstrategiaBasica().politica, env, 200, mostrar_barra=False)
    assert np.all(partida["apuestas"] == 1)
    assert partida["intervalos"].min() >= 0 and partida["intervalos"].max() < env.n_intervalos


def test_limites_para_intervalos():
    assert limites_para_intervalos(8) == [-1, 0, 1, 2, 3, 4, 5]  # los de por defecto
    assert limites_para_intervalos(1) == []  # ablation: sin contador
    for n in [2, 4, 6, 10, 12]:
        assert len(limites_para_intervalos(n)) + 1 == n


def test_entorno_sin_contador():
    env = BlackjackConteoEnv(limites_contador=[])
    obs, _ = env.reset(seed=0)
    assert env.n_intervalos == 1 and obs[4] == 0
