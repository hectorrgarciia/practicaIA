"""
¿Hace falta poder doblar para que contar cartas sirva de algo?

Juega la estrategia basica CON y SIN doblar (sin doblar: donde la tabla dice
doblar, pide; si dice "doblar o plantarse", se planta), siempre con apuesta
minima (1), y mide la ganancia por mano en cada intervalo del contador real.
Si sin doblar no se gana con ningun contador, subir la apuesta no sirve.

No entrena nada: es un jugador fijo. Mismas condiciones que la tabla 2
(scripts/tabla_intervalos.py): 4 intervalos, 2 millones de manos por zapato de
evaluacion (semillas 20000-20004).

Uso (desde la raiz del proyecto):
    python scripts/sin_doblar.py

Guarda resultados/sin_doblar/ganancia_por_intervalo.csv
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
from blackjack_conteo.baselines import estrategia_basica  # noqa: E402
from blackjack_conteo.entorno import FASE_APUESTA  # noqa: E402
from blackjack_conteo.evaluacion import jugar  # noqa: E402

MANOS = 2_000_000
SEMILLAS = [0, 1, 2, 3, 4]
JUGADORES = ["Estrategia basica (con doblar)", "Estrategia basica sin doblar"]


def _tarea(args):
    etiqueta, semilla = args
    with open(RAIZ / "configs" / "prueba_b_qlearning.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)  # el entorno del experimento principal (4 intervalos)
    entorno = BlackjackConteoEnv(**config["entorno"])
    entorno.reset(seed=20000 + semilla)
    sin_doblar = etiqueta.endswith("sin doblar")

    def politica(estado, info):
        if estado[0] == FASE_APUESTA:
            return 0  # apuesta minima siempre
        if sin_doblar:
            estado = estado[:6] + (0,)  # como si nunca se pudiera doblar
        return estrategia_basica(estado)

    partida = jugar(politica, entorno, MANOS, mostrar_barra=False)
    return etiqueta, partida["intervalos"], partida["recompensas"], len(entorno.limites_contador) + 1


if __name__ == "__main__":
    tareas = [(e, s) for e in JUGADORES for s in SEMILLAS]
    with Pool(min(len(tareas), os.cpu_count() or 1)) as pool:
        salidas = pool.map(_tarea, tareas)

    n_int = salidas[0][3]
    filas = []
    for etiqueta in JUGADORES:
        intervalos = np.concatenate([o[1] for o in salidas if o[0] == etiqueta])
        recompensas = np.concatenate([o[2] for o in salidas if o[0] == etiqueta])
        print(f"{etiqueta:<32} total: {recompensas.mean():+.4f} por mano")
        for i in range(n_int):
            m = intervalos == i
            filas.append({"jugador": etiqueta, "intervalo": i, "manos": int(m.sum()),
                          "porcentaje_manos": float(100 * m.mean()),
                          "ganancia_media": float(recompensas[m].mean())})
            print(f"    intervalo {i}: {recompensas[m].mean():+.4f} por mano ({100 * m.mean():.1f} % de las manos)")

    carpeta = RAIZ / "resultados" / "sin_doblar"
    carpeta.mkdir(parents=True, exist_ok=True)
    with open(carpeta / "ganancia_por_intervalo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"\nGuardado en {carpeta / 'ganancia_por_intervalo.csv'}")
