"""
Clase para gestionar la exploracion/explotacion epsilon-voraz.

Adaptada de libAI/epsilon_greedy.py de las practicas (EpsilonGreedy y
EpsilonGreedyGeom), con un unico cambio: el azar sale de un generador con
semilla (rng) en vez de random.uniform, para que los experimentos sean
reproducibles como pide la guia del trabajo.
"""

import numpy as np


class EpsilonGreedy:
    """Clase base (como en la practica)."""

    def __init__(self, epsilon_max, epsilon_min, total_episodes, percentage_target, rng=None):
        self.epsilon_max = epsilon_max
        self.epsilon_min = epsilon_min
        self.epsilon = epsilon_max
        self.total_episodes = total_episodes
        # numero de episodios (manos) hasta llegar a epsilon_min
        self.target_episodes = max(1.0, percentage_target * total_episodes)
        self.rng = rng if rng is not None else np.random.default_rng()

    def random_action(self) -> bool:
        """True -> explorar (accion al azar). False -> explotar (la mejor segun la tabla)."""
        return self.rng.random() < self.epsilon

    def reset(self):
        self.epsilon = self.epsilon_max


class EpsilonGreedyGeom(EpsilonGreedy):
    """Decaimiento geometrico: en cada episodio epsilon se multiplica por epsilon_decay,
    de modo que pasa de epsilon_max a epsilon_min en target_episodes episodios."""

    def __init__(self, epsilon_max, epsilon_min, total_episodes, percentage_target, rng=None):
        super().__init__(epsilon_max, epsilon_min, total_episodes, percentage_target, rng)
        self.epsilon_decay = np.power(epsilon_min / epsilon_max, 1.0 / self.target_episodes)

    def step(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
