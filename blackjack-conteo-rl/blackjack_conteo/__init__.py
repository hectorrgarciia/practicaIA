from gymnasium.envs.registration import register

from .entorno import BlackjackConteoEnv, valor_hilo

register(id="BlackjackConteo-v0", entry_point="blackjack_conteo.entorno:BlackjackConteoEnv")

__all__ = ["BlackjackConteoEnv", "valor_hilo"]
