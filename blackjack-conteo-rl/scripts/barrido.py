"""
Barrido de hiperparametros: alfa x numero de intervalos del contador real.

Misma idea que lunar_lander_train_opt.py de la practica 7 (alfa x gamma):
para cada casilla de la rejilla se entrena varias veces (una por semilla),
se evalua en modo voraz y se guarda la media en total_results[i][j]; al final
se dibuja un mapa de calor. Diferencias: se hace para los dos metodos, las
ejecuciones van en paralelo y se guardan los resultados en bruto (CSV).

Uso (desde la raiz del proyecto):
    python scripts/barrido.py configs/barrido.yaml

Que se guarda en resultados/<nombre>/:
    barrido.csv                       una fila por entrenamiento (metodo, alfa, intervalos, semilla, resultado)
    <metodo>_matriz.json              total_results: media entre semillas de cada casilla
    figuras/barrido_<metodo>.png/pdf  mapa de calor
"""

import argparse
import copy
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from blackjack_conteo.entorno import limites_para_intervalos  # noqa: E402
from blackjack_conteo.graficas import mapa_calor_barrido  # noqa: E402
from entrenar import entrenar_y_evaluar, hardware  # noqa: E402


def configuracion_casilla(config_base, barrido, metodo, alpha, n_intervalos):
    """La configuracion base con los dos hiperparametros de la casilla cambiados."""
    config = copy.deepcopy(config_base)
    config["metodo"] = metodo
    config["agente"]["alpha"] = alpha
    config["entorno"]["limites_contador"] = limites_para_intervalos(n_intervalos)
    config["entrenamiento"] = barrido["entrenamiento"]
    config["evaluacion"] = barrido["evaluacion"]
    return config


def _tarea(args):
    config, semilla, clave = args
    resultado = entrenar_y_evaluar(config, semilla, carpeta=None, mostrar_barra=False)
    return clave, resultado


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="archivo YAML del barrido")
    parser.add_argument("--procesos", type=int, default=None, help="entrenamientos en paralelo (por defecto: todos los nucleos)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        barrido = yaml.safe_load(f)
    with open(RAIZ / barrido["config_base"], encoding="utf-8") as f:
        config_base = yaml.safe_load(f)

    metodos, alphas, intervalos, semillas = (barrido["metodos"], barrido["alphas"],
                                             barrido["n_intervalos"], barrido["semillas"])
    carpeta = RAIZ / "resultados" / barrido["nombre"]
    (carpeta / "figuras").mkdir(parents=True, exist_ok=True)

    # Todas las ejecuciones de la rejilla (metodo x alfa x intervalos x semilla)
    tareas = []
    for metodo in metodos:
        for i, alpha in enumerate(alphas):
            for j, n in enumerate(intervalos):
                config = configuracion_casilla(config_base, barrido, metodo, alpha, n)
                for semilla in semillas:
                    tareas.append((config, semilla, (metodo, i, j)))

    procesos = args.procesos or os.cpu_count() or 1
    print(f"Barrido: {len(metodos)} metodos x {len(alphas)} alfas x {len(intervalos)} intervalos x "
          f"{len(semillas)} semillas = {len(tareas)} entrenamientos de "
          f"{barrido['entrenamiento']['manos']:,} manos, {procesos} en paralelo")

    # total_results como en la practica: una matriz por metodo con las medias de cada casilla
    resultados_casilla = {(m, i, j): [] for m in metodos for i in range(len(alphas)) for j in range(len(intervalos))}
    filas_csv = []
    pbar = tqdm(total=len(tareas), desc="Optimizacion (barrido)", colour="green", unit=" entrenamientos")
    with Pool(procesos) as pool:
        for (metodo, i, j), resultado in pool.imap_unordered(_tarea, tareas):
            resultados_casilla[(metodo, i, j)].append(resultado["evaluacion_media"])
            filas_csv.append([metodo, alphas[i], intervalos[j], resultado["semilla"], resultado["evaluacion_media"],
                              resultado["evaluacion_desviacion"], resultado["tiempo_entrenamiento_s"],
                              " ".join(map(str, resultado["apuesta_por_intervalo"]))])
            pbar.update(1)
    pbar.close()

    filas_csv.sort(key=lambda fila: (fila[0], fila[1], fila[2], fila[3]))
    with open(carpeta / "barrido.csv", "w", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(["metodo", "alpha", "n_intervalos", "semilla", "evaluacion_media", "evaluacion_desviacion",
                           "tiempo_entrenamiento_s", "apuesta_por_intervalo"])
        escritor.writerows(filas_csv)

    for metodo in metodos:
        total_results = np.array([[np.mean(resultados_casilla[(metodo, i, j)]) for j in range(len(intervalos))]
                                  for i in range(len(alphas))])
        with open(carpeta / f"{metodo}_matriz.json", "w", encoding="utf-8") as f:
            json.dump({"metodo": metodo, "alphas": alphas, "n_intervalos": intervalos, "semillas": semillas,
                       "total_results": total_results.tolist(), "hardware": hardware()}, f, indent=2)
        nombre = "Q-learning" if metodo == "qlearning" else "Double Q-learning"
        mapa_calor_barrido(total_results, alphas, intervalos,
                           f"{nombre}: ganancia en evaluacion (media de {len(semillas)} semillas)",
                           carpeta / "figuras" / f"barrido_{metodo}")
        i, j = np.unravel_index(np.argmax(total_results), total_results.shape)
        print(f"{nombre}: mejor casilla alfa = {alphas[i]}, intervalos = {intervalos[j]} "
              f"-> {total_results[i, j]:+.4f} por mano")
    print(f"Resultados guardados en {carpeta}")


if __name__ == "__main__":
    main()
