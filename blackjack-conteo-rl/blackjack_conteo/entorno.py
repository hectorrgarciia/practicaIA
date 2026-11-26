"""
Entorno de Blackjack con zapato finito y conteo de cartas (sistema Hi-Lo).

Parte de Blackjack-v1 de Gymnasium y reutiliza sus funciones de reglas
(suma de la mano, as usable, pasarse, comparar puntuaciones). Lo nuevo:

1. Zapato finito de `n_barajas` barajas que se conserva entre manos y se
   vuelve a barajar al consumir la fraccion `penetracion` del zapato.
2. Antes de cada mano, el agente elige cuanto apostar.
3. La observacion incluye el contador real (Hi-Lo) agrupado en intervalos.
4. Se puede doblar: con las dos primeras cartas, se dobla la apuesta,
   se recibe exactamente una carta mas y se planta.

Cada episodio es UNA mano y tiene dos fases:
    - Fase de apuesta (fase = 0): accion = indice de la apuesta en `apuestas`.
    - Fase de juego   (fase = 1): accion 0 = plantarse, 1 = pedir carta,
      2 = doblar (solo con las dos primeras cartas).

Observacion: (fase, suma_jugador, carta_visible_crupier, as_usable,
              intervalo_contador, indice_apuesta, puede_doblar)
En la fase de apuesta todavia no hay cartas ni apuesta, asi que esos valores son 0.
La apuesta y si se puede doblar tienen que estar en el estado de la fase de
juego: la recompensa y las acciones posibles dependen de ellas, y sin ellas
el estado no cumpliria la propiedad de Markov.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Reglas copiadas de Gymnasium: mismas funciones, mismo comportamiento.
from gymnasium.envs.toy_text.blackjack import (
    cmp,
    is_bust,
    is_natural,
    score,
    sum_hand,
    usable_ace,
)

# Una baraja: cada palo tiene As(1), 2..9 y cuatro cartas que valen 10 (10, J, Q, K).
UNA_BARAJA = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10] * 4  # 52 cartas

FASE_APUESTA = 0
FASE_JUEGO = 1
PLANTARSE = 0
PEDIR = 1
DOBLAR = 2


def valor_hilo(carta: int) -> int:
    """Valor de una carta en el sistema Hi-Lo: 2-6 -> +1, 7-9 -> 0, 10/figura/As -> -1."""
    if 2 <= carta <= 6:
        return 1
    if 7 <= carta <= 9:
        return 0
    return -1


def limites_para_intervalos(n_intervalos: int) -> list[float]:
    """Limites para np.digitize que reparten el contador real en n_intervalos.

    Siempre se separan los extremos (<-1 y >=5) y el tramo de -1 a 5 se divide
    en partes iguales. Con 8 intervalos salen los limites por defecto
    (-1, 0, 1, 2, 3, 4, 5). Con 1 intervalo no hay limites: el agente no ve el
    contador (se usa en el ablation study).
    """
    if n_intervalos < 1:
        raise ValueError("n_intervalos debe ser >= 1")
    if n_intervalos == 1:
        return []
    if n_intervalos == 2:
        return [1.0]  # solo "contador bajo" y "contador alto"
    return [round(float(x), 3) for x in np.linspace(-1, 5, n_intervalos - 1)]


class BlackjackConteoEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        n_barajas: int = 4,
        penetracion: float = 0.75,
        apuestas: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        limites_contador: tuple[float, ...] = (-1, 0, 1, 2, 3, 4, 5),
        pago_natural: float = 1.5,
        render_mode: str | None = None,
    ):
        if n_barajas < 1:
            raise ValueError("n_barajas debe ser >= 1")
        if not 0 < penetracion <= 0.9:
            raise ValueError("penetracion debe estar en (0, 0.9]")
        if len(apuestas) < 1 or min(apuestas) <= 0:
            raise ValueError("apuestas debe contener valores positivos")
        if list(limites_contador) != sorted(limites_contador):
            raise ValueError("limites_contador debe estar ordenado de menor a mayor")

        self.n_barajas = n_barajas
        self.penetracion = penetracion
        self.apuestas = tuple(apuestas)
        # Con los limites por defecto salen 8 intervalos:
        # <-1 (es decir <=-2), [-1,0), [0,1), [1,2), [2,3), [3,4), [4,5), >=5
        self.limites_contador = np.asarray(limites_contador, dtype=float)
        self.n_intervalos = len(self.limites_contador) + 1
        self.pago_natural = pago_natural
        self.render_mode = render_mode

        # Un solo espacio de acciones para las dos fases. Cuantas acciones
        # son validas en cada fase se indica en info["acciones_validas"].
        self.action_space = spaces.Discrete(max(len(self.apuestas), 3))
        self.observation_space = spaces.Tuple(
            (
                spaces.Discrete(2),  # fase
                spaces.Discrete(32),  # suma del jugador (hasta 31 si se pasa)
                spaces.Discrete(11),  # carta visible del crupier (1-10)
                spaces.Discrete(2),  # as usable
                spaces.Discrete(self.n_intervalos),  # intervalo del contador real
                spaces.Discrete(len(self.apuestas)),  # indice de la apuesta hecha
                spaces.Discrete(2),  # puede doblar (solo con las dos primeras cartas)
            )
        )

        self.zapato: np.ndarray | None = None
        self.pos = 0  # indice de la siguiente carta del zapato
        self.contador = 0  # contador continuo Hi-Lo (solo cartas vistas)
        self.fase = FASE_APUESTA
        self.apuesta = 0
        self.indice_apuesta = 0
        self.jugador: list[int] = []
        self.crupier: list[int] = []
        self.oculta_revelada = True
        self.mano_terminada = False

    # ------------------------------------------------------------------
    # Zapato y conteo
    # ------------------------------------------------------------------
    def _barajar(self) -> None:
        """Crea un zapato nuevo, lo baraja y pone el contador a cero."""
        cartas = np.array(UNA_BARAJA * self.n_barajas, dtype=np.int64)
        self.zapato = self.np_random.permutation(cartas)
        self.pos = 0
        self.contador = 0

    def _toca_barajar(self) -> bool:
        return self.pos >= self.penetracion * len(self.zapato)

    def _sacar(self, visible: bool = True) -> int:
        """Saca la siguiente carta. Solo las cartas vistas cambian el contador."""
        if self.pos >= len(self.zapato):
            # Solo puede pasar con muy pocas barajas: se empieza un zapato nuevo.
            self._barajar()
        carta = int(self.zapato[self.pos])
        self.pos += 1
        if visible:
            self.contador += valor_hilo(carta)
        return carta

    def _revelar_oculta(self) -> None:
        if not self.oculta_revelada:
            self.contador += valor_hilo(self.crupier[1])
            self.oculta_revelada = True

    def contador_real(self) -> float:
        """Contador continuo / barajas que el jugador todavia no ha visto."""
        no_vistas = len(self.zapato) - self.pos + (0 if self.oculta_revelada else 1)
        if no_vistas == 0:
            return 0.0
        return self.contador / (no_vistas / 52)

    def intervalo_contador(self) -> int:
        """Agrupa el contador real en un intervalo (igual que en la practica 7)."""
        return int(np.digitize(self.contador_real(), self.limites_contador))

    # ------------------------------------------------------------------
    # API de Gymnasium
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        """Empieza una mano nueva. El zapato se conserva entre manos.

        Pasa `seed` solo en el primer reset: con semilla se baraja un zapato
        nuevo, como en cualquier entorno de Gymnasium.
        """
        super().reset(seed=seed)
        if seed is not None or self.zapato is None or self._toca_barajar():
            self._barajar()
        self.fase = FASE_APUESTA
        self.apuesta = 0
        self.indice_apuesta = 0
        self.jugador = []
        self.crupier = []
        self.oculta_revelada = True
        self.mano_terminada = False
        return self._obs(), self._info()

    def step(self, action):
        if self.mano_terminada:
            raise RuntimeError("La mano ha terminado: llama a reset()")
        action = int(action)

        if self.fase == FASE_APUESTA:
            if not 0 <= action < len(self.apuestas):
                raise ValueError(f"Apuesta no valida: {action}")
            self.apuesta = self.apuestas[action]
            self.indice_apuesta = action
            # Reparto como en el casino: jugador, crupier (visible), jugador, crupier (oculta)
            self.jugador = [self._sacar()]
            self.crupier = [self._sacar()]
            self.jugador.append(self._sacar())
            self.crupier.append(self._sacar(visible=False))
            self.oculta_revelada = False
            self.fase = FASE_JUEGO

            # Los blackjacks naturales se resuelven al momento.
            natural_j = is_natural(self.jugador)
            natural_c = is_natural(self.crupier)
            if natural_j and natural_c:
                return self._terminar(0.0)
            if natural_j:
                return self._terminar(self.pago_natural)
            if natural_c:
                return self._terminar(-1.0)
            return self._obs(), 0.0, False, False, self._info()

        # Fase de juego: misma logica que Blackjack-v1 de Gymnasium, mas doblar.
        if action not in self._acciones_validas():
            raise ValueError(f"Accion no valida en la fase de juego: {action}")
        if action == PEDIR:
            self.jugador.append(self._sacar())
            if is_bust(self.jugador):
                return self._terminar(-1.0)
            return self._obs(), 0.0, False, False, self._info()
        if action == DOBLAR:
            # Se dobla la apuesta, se recibe UNA carta y despues se planta.
            self.apuesta *= 2
            self.jugador.append(self._sacar())
            if is_bust(self.jugador):
                return self._terminar(-1.0)

        # Plantarse (o despues de doblar): el crupier descubre su carta y pide hasta tener 17 o mas.
        self._revelar_oculta()
        while sum_hand(self.crupier) < 17:
            self.crupier.append(self._sacar())
        return self._terminar(cmp(score(self.jugador), score(self.crupier)))

    def _terminar(self, resultado: float):
        """Cierra la mano. `resultado` va en unidades de apuesta (+1, -1, 0, +1.5)."""
        self._revelar_oculta()  # al acabar la mano todos ven la carta oculta
        self.mano_terminada = True
        recompensa = float(resultado * self.apuesta)
        return self._obs(), recompensa, True, False, self._info()

    def _obs(self):
        if self.fase == FASE_APUESTA:
            return (FASE_APUESTA, 0, 0, 0, self.intervalo_contador(), 0, 0)
        return (
            FASE_JUEGO,
            sum_hand(self.jugador),
            self.crupier[0],
            usable_ace(self.jugador),
            self.intervalo_contador(),
            self.indice_apuesta,
            int(len(self.jugador) == 2),
        )

    def _acciones_validas(self) -> list[int]:
        if self.fase == FASE_APUESTA:
            return list(range(len(self.apuestas)))
        if len(self.jugador) == 2:
            return [PLANTARSE, PEDIR, DOBLAR]
        return [PLANTARSE, PEDIR]

    def _info(self) -> dict:
        return {
            "acciones_validas": self._acciones_validas(),
            "contador_continuo": self.contador,
            "contador_real": self.contador_real(),
            "cartas_restantes": len(self.zapato) - self.pos,
            "apuesta": self.apuesta,
        }

    def render(self):
        if self.render_mode != "ansi":
            return None
        if self.fase == FASE_APUESTA:
            return f"[Apuesta] contador real = {self.contador_real():+.2f}"
        crupier = [str(c) for c in self.crupier]
        if not self.oculta_revelada:
            crupier[1] = "?"
        return (
            f"Jugador {self.jugador} (= {sum_hand(self.jugador)}) | "
            f"Crupier [{', '.join(crupier)}] | apuesta {self.apuesta} | "
            f"contador real {self.contador_real():+.2f}"
        )
