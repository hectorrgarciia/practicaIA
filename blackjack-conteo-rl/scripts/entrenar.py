"""
Entrena un agente (Q-learning o Double Q-learning, segun `metodo` en el YAML)
una vez por cada semilla, y guarda todo lo necesario para la memoria.
Equivale a lunar_lander_train.py de la practica 7, pero con la configuracion en
un YAML y varias semillas.

Uso (desde la raiz del proyecto):
    python scripts/entrenar.py configs/qlearning.yaml

Que se guarda en resultados/<nombre>/:
    config.yaml                  copia de la configuracion usada
    semilla_<s>/curva.csv        curva de aprendizaje (recompensa media por bloque y epsilon)
    semilla_<s>/q.npy            la tabla Q aprendida
    resumen.json                 evaluacion voraz de cada semilla y la media de todas

Las semillas se entrenan en paralelo (una por nucleo del procesador).
"""

import argparse
import csv
import json
import os
import platform
import shutil
import sys
import time
from multiprocessing import Pool, RLock
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from blackjack_conteo import BlackjackConteoEnv  # noqa: E402
from blackjack_conteo.agentes import METODOS  # noqa: E402

DESPLAZAMIENTO_EVALUACION = 10_000  # semilla de evaluacion = semilla + 10.000 -> otro zapato


def crear_agente(config, semilla):
    """Crea el entorno de entrenamiento y el agente, los dos con la misma semilla."""
    entorno = BlackjackConteoEnv(**config["entorno"])
    entorno.reset(seed=semilla)
    params = dict(config["agente"], semilla=semilla)
    agente = METODOS[config.get("metodo", "qlearning")](entorno=entorno, params=params)
    return entorno, agente


def entrenar_y_evaluar(config, semilla, carpeta=None, posicion=0, mostrar_barra=True):
    """Entrena y evalua con UNA semilla. Si se da `carpeta`, guarda curva y tabla Q.
    Devuelve un diccionario con los resultados (lo usan tambien barrido.py)."""
    entorno, agente = crear_agente(config, semilla)

    # 1) Entrenar
    total_manos = config["entrenamiento"]["manos"]
    tam_bloque = config["entrenamiento"]["tam_bloque"]
    t0 = time.perf_counter()
    curva, epsilons = agente.entrenar(total_manos, tam_bloque, descripcion=f"Semilla {semilla} | entrenando",
                                      posicion=posicion, mostrar_barra=mostrar_barra)
    tiempo_entrenamiento = time.perf_counter() - t0

    if carpeta is not None:
        carpeta = Path(carpeta) / f"semilla_{semilla}"
        carpeta.mkdir(parents=True, exist_ok=True)
        with open(carpeta / "curva.csv", "w", newline="") as f:
            escritor = csv.writer(f)
            escritor.writerow(["manos", "recompensa_media", "epsilon"])
            for i, (recompensa, epsilon) in enumerate(zip(curva, epsilons)):
                escritor.writerow([(i + 1) * tam_bloque, recompensa, epsilon])
        agente.guardar_modelo(carpeta / "q.npy")

    # 2) Evaluar en modo voraz con OTRO zapato (semilla distinta) y sin aprender
    entorno_eval = BlackjackConteoEnv(**config["entorno"])
    entorno_eval.reset(seed=semilla + DESPLAZAMIENTO_EVALUACION)
    recompensas = agente.evaluar(config["evaluacion"]["manos"], entorno=entorno_eval,
                                 descripcion=f"Semilla {semilla} | evaluando ", posicion=posicion,
                                 mostrar_barra=mostrar_barra)

    return {
        "semilla": semilla,
        "evaluacion_media": float(recompensas.mean()),
        "evaluacion_desviacion": float(recompensas.std()),
        "evaluacion_ic95": float(1.96 * recompensas.std() / np.sqrt(len(recompensas))),
        "apuesta_por_intervalo": [entorno.apuestas[i] for i in agente.politica_apuesta()],
        "tiempo_entrenamiento_s": round(tiempo_entrenamiento, 1),
    }


def _tarea(args):
    config, semilla, carpeta, posicion = args
    return entrenar_y_evaluar(config, semilla, carpeta, posicion)


def hardware():
    return f"{platform.processor()} | {os.cpu_count()} nucleos logicos | {platform.system()} {platform.release()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="archivo YAML con la configuracion")
    parser.add_argument("--procesos", type=int, default=None, help="semillas en paralelo (por defecto: todas las que quepan)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    carpeta = RAIZ / "resultados" / config["nombre"]
    carpeta.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, carpeta / "config.yaml")

    semillas = config["semillas"]
    procesos = args.procesos or min(len(semillas), os.cpu_count() or 1)
    print(f"Experimento '{config['nombre']}' ({config.get('metodo', 'qlearning')}): {len(semillas)} semillas, "
          f"{config['entrenamiento']['manos']:,} manos cada una, {procesos} en paralelo...")

    t0 = time.perf_counter()
    # Una barra por semilla; el candado (lock) evita que los procesos escriban a la vez y se mezclen
    # las lineas. Tiene que ser un RLock de multiprocessing para que funcione en Windows.
    tareas = [(config, s, str(carpeta), i % procesos) for i, s in enumerate(semillas)]
    with Pool(procesos, initializer=tqdm.set_lock, initargs=(RLock(),)) as pool:
        resultados = pool.map(_tarea, tareas)
    print("\n" * procesos)  # dejar las barras arriba y escribir el resumen debajo
    tiempo_total = time.perf_counter() - t0

    medias = np.array([r["evaluacion_media"] for r in resultados])
    resumen = {
        "nombre": config["nombre"],
        "metodo": config.get("metodo", "qlearning"),
        "semillas": resultados,
        "media_entre_semillas": float(medias.mean()),
        "desviacion_entre_semillas": float(medias.std(ddof=1)) if len(medias) > 1 else 0.0,
        "tiempo_total_s": round(tiempo_total, 1),
        "hardware": hardware(),
    }
    with open(carpeta / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print(f"{'semilla':>8} {'ganancia/mano (voraz)':>24}   apuesta por intervalo del contador")
    for r in resultados:
        print(f"{r['semilla']:>8} {r['evaluacion_media']:>+15.4f} +- {r['evaluacion_ic95']:.4f}   {r['apuesta_por_intervalo']}")
    print(f"\nMedia entre semillas: {resumen['media_entre_semillas']:+.4f} "
          f"(desviacion {resumen['desviacion_entre_semillas']:.4f}) | tiempo total {tiempo_total:.0f} s")
    print(f"Resultados guardados en {carpeta}")


if __name__ == "__main__":
    main()
