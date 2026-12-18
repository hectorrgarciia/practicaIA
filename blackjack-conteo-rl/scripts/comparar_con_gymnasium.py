"""
Comprueba que nuestro entorno juega igual que Blackjack-v1 de Gymnasium.

Jugamos muchas manos con la misma estrategia fija en los dos entornos
(apostar siempre 1 y pedir carta hasta llegar a 17, como el crupier)
y comparamos la recompensa media por mano.

Uso (desde la raiz del proyecto):  python scripts/comparar_con_gymnasium.py
"""

import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blackjack_conteo import BlackjackConteoEnv  # noqa: E402

N_MANOS = 500_000
SEMILLA = 0


def estrategia(obs_suma):
    return 1 if obs_suma < 17 else 0  # 1 = pedir, 0 = plantarse


def jugar_gymnasium(**kwargs):
    # Ojo: Blackjack-v1 se registra con sab=True, que IGNORA natural=True.
    # Para el pago 3:2 hay que pasar sab=False y natural=True.
    env = gym.make("Blackjack-v1", **kwargs)
    env.reset(seed=SEMILLA)
    recompensas = np.empty(N_MANOS)
    for i in range(N_MANOS):
        obs, _ = env.reset()
        fin = False
        while not fin:
            obs, r, fin, _, _ = env.step(estrategia(obs[0]))
        recompensas[i] = r
    return recompensas


def jugar_nuestro(n_barajas, pago_natural=1.5):
    env = BlackjackConteoEnv(n_barajas=n_barajas, pago_natural=pago_natural)
    env.reset(seed=SEMILLA)
    recompensas = np.empty(N_MANOS)
    for i in range(N_MANOS):
        env.reset()
        obs, r, fin, _, _ = env.step(0)  # apuesta 1 unidad
        while not fin:
            obs, r, fin, _, _ = env.step(estrategia(obs[1]))
        recompensas[i] = r
    return recompensas


def resumen(nombre, r, t):
    print(f"{nombre:<45} media = {r.mean():+.4f} (desv. tipica {r.std():.3f})   ({t:.1f} s)")


if __name__ == "__main__":
    print(f"{N_MANOS} manos por entorno, estrategia: pedir hasta 17, apuesta 1\n")
    for nombre, f in [
        ("Gymnasium por defecto (sab=True, natural 1:1)", lambda: jugar_gymnasium()),
        ("Gymnasium sab=False, natural=True (3:2)", lambda: jugar_gymnasium(sab=False, natural=True)),
        ("Nuestro entorno, 4 barajas (el del trabajo)", lambda: jugar_nuestro(4)),
        ("Nuestro entorno, 6 barajas", lambda: jugar_nuestro(6)),
        ("Nuestro entorno, 100 barajas (casi infinita)", lambda: jugar_nuestro(100)),
        ("Nuestro entorno, 100 barajas, natural 1:1", lambda: jugar_nuestro(100, 1.0)),
    ]:
        t0 = time.perf_counter()
        r = f()
        resumen(nombre, r, time.perf_counter() - t0)
