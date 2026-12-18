"""
Tabla 2 de la memoria: ganancia por mano en cada intervalo del contador real,
jugando SIEMPRE con la apuesta minima (1). Asi se mide solo lo bien que juega
cada jugador con cada contador, sin el efecto de la apuesta.

Mismas condiciones que la evaluacion final: 2 millones de manos por zapato de
evaluacion (semillas 20000-20004), politica voraz y sin aprender. Los agentes
usan la semilla de entrenamiento i con el zapato 20000 + i.

Uso (desde la raiz del proyecto):
    python scripts/tabla_intervalos.py

Guarda resultados/evaluacion_final/ganancia_por_intervalo.csv
"""

import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from blackjack_conteo import BlackjackConteoEnv  # noqa: E402
from blackjack_conteo.agentes import METODOS  # noqa: E402
from blackjack_conteo.baselines import EstrategiaBasica  # noqa: E402
from blackjack_conteo.entorno import FASE_APUESTA  # noqa: E402
from blackjack_conteo.evaluacion import jugar  # noqa: E402

MANOS = 2_000_000
SEMILLAS = [0, 1, 2, 3, 4]
JUGADORES = [
    ("Estrategia basica", None),
    ("Q-learning", "prueba_b_qlearning"),
    ("Double Q-learning", "prueba_b_double_qlearning"),
]
CONFIG_ENTORNO = "prueba_b_qlearning"  # el entorno del experimento principal (4 intervalos)


def leer_config(nombre):
    with open(RAIZ / "resultados" / nombre / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _tarea(args):
    etiqueta, experimento, semilla = args
    config = leer_config(experimento or CONFIG_ENTORNO)
    entorno = BlackjackConteoEnv(**config["entorno"])
    entorno.reset(seed=20000 + semilla)
    if experimento is None:
        jugador = EstrategiaBasica()
    else:
        jugador = METODOS[config.get("metodo", "qlearning")](entorno=entorno, params=config["agente"])
        jugador.leer_modelo(RAIZ / "resultados" / experimento / f"semilla_{semilla}" / "q.npz")

    def politica(estado, info):
        if estado[0] == FASE_APUESTA:
            return 0  # apuesta minima siempre
        return jugador.politica(estado, info)

    partida = jugar(politica, entorno, MANOS, mostrar_barra=False)
    return etiqueta, semilla, partida["intervalos"], partida["recompensas"], len(entorno.limites_contador) + 1


if __name__ == "__main__":
    tareas = [(e, x, s) for e, x in JUGADORES for s in SEMILLAS]
    with Pool(min(len(tareas), os.cpu_count() or 1)) as pool:
        salidas = pool.map(_tarea, tareas)

    n_int = salidas[0][4]
    filas = []
    for etiqueta, _ in JUGADORES:
        intervalos = np.concatenate([o[2] for o in salidas if o[0] == etiqueta])
        recompensas = np.concatenate([o[3] for o in salidas if o[0] == etiqueta])
        for i in range(n_int):
            m = intervalos == i
            filas.append({"jugador": etiqueta, "intervalo": i, "manos": int(m.sum()),
                          "porcentaje_manos": float(100 * m.mean()),
                          "ganancia_media": float(recompensas[m].mean())})
            print(f"{etiqueta:<20} intervalo {i}: {recompensas[m].mean():+.4f} por mano "
                  f"({100 * m.mean():.1f} % de las manos)")

    salida = RAIZ / "resultados" / "evaluacion_final" / "ganancia_por_intervalo.csv"
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"\nGuardado en {salida}")
