"""
Evaluacion comun para agentes y baselines, y calculo de metricas.

Todos los jugadores (Q-learning, Double Q-learning y los baselines) se evaluan
con la MISMA funcion jugar(), asi la comparacion es en igualdad de condiciones.
Una "politica" es cualquier funcion politica(estado, info) -> accion.
"""

from __future__ import annotations

import numpy as np

from .entorno import FASE_APUESTA
from .progreso import avanzar, barra


def jugar(politica, entorno, total_manos: int, descripcion="Evaluando", posicion=0, mostrar_barra=True) -> dict:
    """Juega total_manos con la politica dada, SIN aprender.

    Devuelve, para cada mano: la recompensa, la apuesta inicial (antes de doblar)
    y el intervalo del contador en el momento de apostar.
    """
    recompensas = np.empty(total_manos)
    apuestas = np.empty(total_manos)
    intervalos = np.empty(total_manos, dtype=np.int16)
    with barra(total_manos, descripcion, posicion, mostrar_barra) as pbar:
        for mano in range(total_manos):
            estado, info = entorno.reset()
            intervalos[mano] = estado[4]
            terminado = False
            while not terminado:
                accion = politica(estado, info)
                if estado[0] == FASE_APUESTA:
                    apuestas[mano] = entorno.apuestas[accion]
                estado, recompensa, terminado, _, info = entorno.step(accion)
            recompensas[mano] = recompensa
            avanzar(pbar, mano, total_manos)
    return {"recompensas": recompensas, "apuestas": apuestas, "intervalos": intervalos}


def peor_racha(recompensas: np.ndarray) -> float:
    """Maxima caida del saldo acumulado (en unidades): lo maximo que llegas a ir perdiendo
    desde tu mejor momento. Mide el riesgo de la estrategia."""
    saldo = np.cumsum(recompensas)
    maximo_hasta_ahora = np.maximum.accumulate(np.concatenate([[0.0], saldo]))[1:]
    return float(np.max(maximo_hasta_ahora - saldo))


def metricas(partida: dict) -> dict:
    """Metricas de evaluacion (apartado 6.1 de la guia) a partir del resultado de jugar()."""
    r = partida["recompensas"]
    apuestas = partida["apuestas"]
    n = len(r)
    return {
        "manos": n,
        "ganancia_media": float(r.mean()),  # unidades por mano
        "desviacion": float(r.std()),
        "ic95": float(1.96 * r.std() / np.sqrt(n)),
        "ganancia_por_100_apostadas": float(100 * r.sum() / apuestas.sum()),
        "tasa_victorias": float(np.mean(r > 0)),  # % de manos ganadas ("tasa de exito")
        "tasa_empates": float(np.mean(r == 0)),
        "tasa_derrotas": float(np.mean(r < 0)),
        "apuesta_media": float(apuestas.mean()),
        "peor_racha": peor_racha(r),
    }


def manos_hasta_umbral(curva: np.ndarray, tam_bloque: int, umbral: float, ventana: int = 3):
    """Eficiencia de muestras: manos de entrenamiento hasta que la media movil de la curva
    de aprendizaje (ventana de `ventana` bloques) alcanza el umbral. None si no lo alcanza."""
    if len(curva) < ventana:
        return None
    media_movil = np.convolve(curva, np.ones(ventana) / ventana, mode="valid")
    indices = np.flatnonzero(media_movil >= umbral)
    if len(indices) == 0:
        return None
    return int((indices[0] + ventana) * tam_bloque)
