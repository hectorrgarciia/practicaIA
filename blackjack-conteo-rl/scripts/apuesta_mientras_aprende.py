"""
¿Por que SARSA pierde menos mientras aprende? Mide, DURANTE el entrenamiento,
cuanto apuesta cada metodo y cuanto pierde por unidad apostada
(apuesta inicial, sin lo que se anade al doblar).

Entrena cada metodo con la configuracion del experimento principal, pero con
2 millones de manos (el calendario de epsilon se ajusta a esa duracion) y
3 semillas, y registra la apuesta y la recompensa de cada mano.

Uso (desde la raiz del proyecto):
    python scripts/apuesta_mientras_aprende.py

Guarda resultados/apuesta_mientras_aprende/resumen.csv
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
sys.path.insert(0, str(RAIZ / "scripts"))
from blackjack_conteo.entorno import FASE_APUESTA  # noqa: E402
from entrenar import crear_agente  # noqa: E402

MANOS = 2_000_000
SEMILLAS = [0, 1, 2]
EXPERIMENTOS = [("Q-learning", "prueba_b_qlearning.yaml"),
                ("SARSA", "prueba_b_sarsa.yaml"),
                ("Double Q-learning", "prueba_b_double_qlearning.yaml")]


def _tarea(args):
    etiqueta, archivo, semilla = args
    with open(RAIZ / "configs" / archivo, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    entorno, agente = crear_agente(config, semilla)

    # Envolver step() para anotar la apuesta y la recompensa de cada mano
    apuestas, recompensas, apuesta_actual = [], [], [None]
    step_original = entorno.step

    def step(accion):
        if entorno.fase == FASE_APUESTA:
            apuesta_actual[0] = entorno.apuestas[accion]
        resultado = step_original(accion)
        if resultado[2]:  # fin de la mano
            apuestas.append(apuesta_actual[0])
            recompensas.append(resultado[1])
        return resultado

    entorno.step = step
    agente.entrenar(MANOS, 100_000, mostrar_barra=False)
    a, r = np.array(apuestas, dtype=float), np.array(recompensas)
    return {"metodo": etiqueta, "semilla": semilla, "manos": len(r),
            "apuesta_media": float(a.mean()), "ganancia_por_mano": float(r.mean()),
            "ganancia_por_unidad_apostada": float(r.sum() / a.sum())}


if __name__ == "__main__":
    tareas = [(e, a, s) for e, a in EXPERIMENTOS for s in SEMILLAS]
    with Pool(min(len(tareas), os.cpu_count() or 1)) as pool:
        filas = pool.map(_tarea, tareas)
    for f in filas:
        print(f"{f['metodo']:<18} semilla {f['semilla']}: apuesta media {f['apuesta_media']:.2f} | "
              f"ganancia por mano {f['ganancia_por_mano']:+.3f} | "
              f"por unidad apostada {f['ganancia_por_unidad_apostada']:+.3f}")
    salida = RAIZ / "resultados" / "apuesta_mientras_aprende"
    salida.mkdir(parents=True, exist_ok=True)
    with open(salida / "resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"\nGuardado en {salida / 'resumen.csv'}")
