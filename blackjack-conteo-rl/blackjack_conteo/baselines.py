"""
Agentes de referencia (baselines). No aprenden: siguen reglas fijas.

- AgenteAleatorio: apuesta y juega al azar entre las acciones validas.
- EstrategiaBasica: apuesta siempre el minimo y juega la estrategia basica.
- ContadorHiLo: estrategia basica + apuesta segun el contador real (la "rampa").
- ContadorHiLoTodoONada: estrategia basica + apuesta 1 o 32 segun el contador.

Estrategia basica para 4-8 barajas, el crupier se planta en 17 (S17),
sin dividir. Fuente: tablas estandar de estrategia basica (p. ej. Wizard of
Odds, "4-Deck to 8-Deck Blackjack Strategy"; Thorp, "Beat the Dealer", 1966).
"""

from __future__ import annotations

import numpy as np

from .entorno import DOBLAR, FASE_APUESTA, PEDIR, PLANTARSE
from .evaluacion import jugar

P, H, D = PLANTARSE, PEDIR, DOBLAR
DS = "DS"  # doblar si se puede; si no, plantarse


def _jugada_dura(suma: int, crupier: int):
    """Mano sin as usable. crupier: 1 = As, 2..10."""
    if suma >= 17:
        return P
    if suma >= 13:
        return P if 2 <= crupier <= 6 else H
    if suma == 12:
        return P if 4 <= crupier <= 6 else H
    if suma == 11:
        return H if crupier == 1 else D
    if suma == 10:
        return D if 2 <= crupier <= 9 else H
    if suma == 9:
        return D if 3 <= crupier <= 6 else H
    return H


def _jugada_blanda(suma: int, crupier: int):
    """Mano con as usable (el as cuenta 11). suma entre 12 y 21."""
    if suma >= 19:
        return P
    if suma == 18:
        if 3 <= crupier <= 6:
            return DS
        return P if crupier in (2, 7, 8) else H
    if suma == 17:
        return D if 3 <= crupier <= 6 else H
    if suma in (15, 16):
        return D if 4 <= crupier <= 6 else H
    if suma in (13, 14):
        return D if 5 <= crupier <= 6 else H
    return H  # blando 12 (As + As, sin dividir)


def estrategia_basica(estado) -> int:
    """Accion de la estrategia basica para un estado de la fase de juego."""
    _, suma, crupier, as_usable, _, _, puede_doblar = estado
    jugada = _jugada_blanda(suma, crupier) if as_usable else _jugada_dura(suma, crupier)
    if jugada == DS:
        return D if puede_doblar else P
    if jugada == D and not puede_doblar:
        return H
    return jugada


class _Baseline:
    """Parte comun: evaluar jugando n manos (no aprenden, asi que no hay entrenar)."""

    def accion(self, estado, info) -> int:
        raise NotImplementedError

    def politica(self, estado, info) -> int:
        """Mismo formato que la politica de los agentes (lo usa evaluacion.jugar)."""
        return self.accion(estado, info)

    def evaluar(self, entorno, total_manos: int, descripcion="Evaluando", posicion=0,
                mostrar_barra=True) -> np.ndarray:
        """Juega total_manos y devuelve la recompensa de cada mano (como test() de la practica)."""
        return jugar(self.politica, entorno, total_manos, descripcion, posicion, mostrar_barra)["recompensas"]


class AgenteAleatorio(_Baseline):
    def __init__(self, semilla: int = 0):
        self.rng = np.random.default_rng(semilla)

    def accion(self, estado, info) -> int:
        return int(self.rng.choice(info["acciones_validas"]))


class EstrategiaBasica(_Baseline):
    """Juega perfecto sin contar y apuesta siempre el minimo (indice 0)."""

    def accion(self, estado, info) -> int:
        if estado[0] == FASE_APUESTA:
            return 0
        return estrategia_basica(estado)


class ContadorHiLo(_Baseline):
    """Estrategia basica + rampa de apuestas: indice de apuesta segun el intervalo del contador.

    Con los intervalos por defecto (0: <=-2, 1: -1, 2: 0, 3: +1, 4: +2, 5: +3, 6: +4, 7: >=+5)
    y las apuestas por defecto (1, 2, 4, 8, 16, 32), la rampa por defecto apuesta
    1 hasta 0, 2 en +1, 4 en +2, 8 en +3, 16 en +4 y 32 desde +5.
    """

    def __init__(self, rampa=(0, 0, 0, 1, 2, 3, 4, 5)):
        self.rampa = rampa

    def accion(self, estado, info) -> int:
        if estado[0] == FASE_APUESTA:
            return self.rampa[estado[4]]
        return estrategia_basica(estado)


class ContadorHiLoTodoONada(ContadorHiLo):
    """Como ContadorHiLo, pero sin escalones: apuesta el minimo (1) con contador
    real +1 o menos y el maximo (32) desde +2, donde el jugador ya tiene ventaja.

    Es lo optimo si solo importa la ganancia media (saldo infinito, sin riesgo).
    """

    def __init__(self):
        super().__init__(rampa=(0, 0, 0, 0, 5, 5, 5, 5))
