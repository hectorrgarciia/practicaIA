"""
Evaluacion final: carga los agentes entrenados (como lunar_lander_test.py de la
practica, que lee el modelo y llama a test()) y los compara con los baselines
en las MISMAS condiciones, calculando todas las metricas del apartado 6.1.

Uso (desde la raiz del proyecto), despues de entrenar los experimentos:
    python scripts/evaluar.py configs/evaluacion.yaml

Que se guarda en resultados/<nombre>/:
    metricas_por_semilla.csv   una fila por (jugador, semilla) con todas las metricas
    resumen.json               media entre semillas de cada metrica, por jugador
"""

import argparse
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
from blackjack_conteo import BlackjackConteoEnv  # noqa: E402
from blackjack_conteo.agentes import METODOS  # noqa: E402
from blackjack_conteo.baselines import (AgenteAleatorio, ContadorHiLo, ContadorHiLoTodoONada,  # noqa: E402
                                        EstrategiaBasica)
from blackjack_conteo.evaluacion import jugar, manos_hasta_umbral, metricas  # noqa: E402

BASELINES = {
    "aleatorio": ("Aleatorio", lambda semilla: AgenteAleatorio(semilla)),
    "estrategia_basica": ("Estrategia basica", lambda semilla: EstrategiaBasica()),
    "hilo_escalonado": ("Hi-Lo escalonado", lambda semilla: ContadorHiLo()),
    "hilo_todo_o_nada": ("Hi-Lo todo o nada", lambda semilla: ContadorHiLoTodoONada()),
}


def leer_config_experimento(nombre):
    with open(RAIZ / "resultados" / nombre / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _tarea(args):
    """Evalua UN jugador con UN zapato de evaluacion."""
    tipo, clave, etiqueta, config, semilla_agente, semilla_eval, manos = args
    entorno = BlackjackConteoEnv(**config["entorno"])
    entorno.reset(seed=semilla_eval)
    if tipo == "agente":
        jugador = METODOS[config.get("metodo", "qlearning")](entorno=entorno, params=config["agente"])
        jugador.leer_modelo(RAIZ / "resultados" / clave / f"semilla_{semilla_agente}" / "q.npz")
    else:
        jugador = BASELINES[clave][1](semilla_eval)
    partida = jugar(jugador.politica, entorno, manos, mostrar_barra=False)
    resultado = metricas(partida)
    resultado.update({"jugador": etiqueta, "tipo": tipo, "semilla_agente": semilla_agente,
                      "semilla_evaluacion": semilla_eval})
    return resultado


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="archivo YAML de la evaluacion")
    parser.add_argument("--procesos", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    carpeta = RAIZ / "resultados" / cfg["nombre"]
    carpeta.mkdir(parents=True, exist_ok=True)
    semillas_eval, manos = cfg["semillas_evaluacion"], cfg["manos"]

    # Tareas: cada semilla de cada agente con su zapato de evaluacion, y cada baseline con todos
    tareas, info_agentes = [], {}
    for exp in cfg["experimentos"]:
        config = leer_config_experimento(exp["nombre"])
        semillas = config["semillas"][: len(semillas_eval)]
        info_agentes[exp["etiqueta"]] = (exp["nombre"], config)
        for semilla_agente, semilla_eval in zip(semillas, semillas_eval):
            tareas.append(("agente", exp["nombre"], exp["etiqueta"], config, semilla_agente, semilla_eval, manos))
    # Entorno de los baselines: un YAML de configs/ o la carpeta de un experimento ya entrenado
    if str(cfg["entorno_baselines"]).endswith(".yaml"):
        with open(RAIZ / cfg["entorno_baselines"], encoding="utf-8") as f:
            config_baselines = yaml.safe_load(f)
    else:
        config_baselines = leer_config_experimento(cfg["entorno_baselines"])
    for clave in cfg["baselines"]:
        for semilla_eval in semillas_eval:
            tareas.append(("baseline", clave, BASELINES[clave][0], config_baselines, None, semilla_eval, manos))

    procesos = args.procesos or os.cpu_count() or 1
    print(f"Evaluacion final: {len(tareas)} evaluaciones de {manos:,} manos, {procesos} en paralelo")
    filas = []
    with Pool(procesos) as pool:
        for resultado in tqdm(pool.imap_unordered(_tarea, tareas), total=len(tareas),
                              desc="Evaluando", colour="green", unit=" evaluaciones"):
            filas.append(resultado)

    columnas = ["jugador", "tipo", "semilla_agente", "semilla_evaluacion", "manos", "ganancia_media", "desviacion",
                "ganancia_por_100_apostadas", "tasa_victorias", "tasa_empates", "tasa_derrotas",
                "apuesta_media", "peor_racha"]
    filas.sort(key=lambda f: (f["tipo"], f["jugador"], f["semilla_evaluacion"]))
    with open(carpeta / "metricas_por_semilla.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)

    # Resumen por jugador: media entre semillas (y desviacion entre semillas de la ganancia)
    orden = [e["etiqueta"] for e in cfg["experimentos"]] + [BASELINES[c][0] for c in cfg["baselines"]]
    resumen = {}
    for jugador in orden:
        suyas = [f for f in filas if f["jugador"] == jugador]
        ganancias = np.array([f["ganancia_media"] for f in suyas])
        r = {clave: float(np.mean([f[clave] for f in suyas])) for clave in columnas[5:]}
        r["ganancia_desviacion_entre_semillas"] = float(ganancias.std(ddof=1)) if len(ganancias) > 1 else 0.0
        r["semillas"] = len(suyas)
        r["tipo"] = suyas[0]["tipo"]
        if jugador in info_agentes:  # coste y eficiencia de muestras: solo los agentes que aprenden
            nombre, config = info_agentes[jugador]
            with open(RAIZ / "resultados" / nombre / "resumen.json", encoding="utf-8") as f:
                resumen_entrenamiento = json.load(f)
            r["tiempo_entrenamiento_s"] = float(np.mean([s["tiempo_entrenamiento_s"]
                                                         for s in resumen_entrenamiento["semillas"]]))
            r["hardware"] = resumen_entrenamiento["hardware"]
            manos_umbral, ganancia_entrenando = [], []
            for s in config["semillas"]:
                datos = np.genfromtxt(RAIZ / "resultados" / nombre / f"semilla_{s}" / "curva.csv",
                                      delimiter=",", names=True)
                curva = np.atleast_1d(datos["recompensa_media"])
                manos_umbral.append(manos_hasta_umbral(curva, config["entrenamiento"]["tam_bloque"],
                                                       cfg["umbral_eficiencia"]))
                ganancia_entrenando.append(float(curva.mean()))  # todos los bloques tienen las mismas manos
            alcanzadas = [m for m in manos_umbral if m is not None]
            r["manos_hasta_umbral"] = float(np.mean(alcanzadas)) if alcanzadas else None
            r["semillas_que_alcanzan_umbral"] = f"{len(alcanzadas)}/{len(manos_umbral)}"
            # Lo que gana MIENTRAS aprende (explorando): aqui se ve la diferencia on-policy / off-policy
            r["ganancia_media_entrenando"] = float(np.mean(ganancia_entrenando))
        resumen[jugador] = r
    with open(carpeta / "resumen.json", "w", encoding="utf-8") as f:
        json.dump({"umbral_eficiencia": cfg["umbral_eficiencia"], "manos_por_semilla": manos,
                   "jugadores": resumen}, f, indent=2, ensure_ascii=False)

    print(f"\n{'Jugador':<36} {'ganancia/mano':>15} {'por 100 apost.':>15} {'% gana':>7} "
          f"{'apuesta media':>14} {'peor racha':>11}")
    for jugador in orden:
        r = resumen[jugador]
        print(f"{jugador:<36} {r['ganancia_media']:>+8.4f} ±{r['ganancia_desviacion_entre_semillas']:.4f} "
              f"{r['ganancia_por_100_apostadas']:>+14.2f} {100 * r['tasa_victorias']:>6.1f}% "
              f"{r['apuesta_media']:>14.2f} {r['peor_racha']:>11.0f}")
    print(f"\nResultados guardados en {carpeta}")


if __name__ == "__main__":
    main()
