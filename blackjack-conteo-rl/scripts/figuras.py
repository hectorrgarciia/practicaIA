"""
Genera todas las figuras y la tabla final de la memoria (apartado 6.2 de la guia)
a partir de los resultados guardados. No entrena ni simula nada.
(En la practica esto lo hacian plot_results() y plot_results_html.py.)

Uso (desde la raiz del proyecto), despues de entrenar.py, barrido.py y evaluar.py:
    python scripts/figuras.py configs/evaluacion.yaml

Que se guarda en figuras/ (PNG para ver y PDF para LaTeX). Numeracion de la memoria:
    curvas_aprendizaje        figura 1: curvas de los 3 metodos + baselines
    tabla_final.md / .tex     tabla 1: todas las metricas de evaluacion
    barrido_<metodo>          figura 2: mapa de calor del barrido de cada metodo
    politica_apuesta          figura 3: apuesta elegida segun el contador
    politica_juego_<metodo>   figura 4 (anexo): como juega el agente frente a la estrategia basica
    comparacion_alfa          figura 5 (anexo): alfa fijo frente a alfa decreciente
    ablation                  figura 6 (anexo): Q-learning con y sin contador
La tabla 2 (ganancia por intervalo del contador) la hace scripts/tabla_intervalos.py.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from blackjack_conteo import BlackjackConteoEnv  # noqa: E402
from blackjack_conteo.agentes import METODOS  # noqa: E402
from blackjack_conteo.baselines import ContadorHiLo, ContadorHiLoTodoONada, estrategia_basica  # noqa: E402
from blackjack_conteo.entorno import FASE_JUEGO, limites_para_intervalos  # noqa: E402
from blackjack_conteo.graficas import (NOMBRES_METODOS, comparacion_alfa, curvas_aprendizaje, mapa_calor_barrido,  # noqa: E402
                                       politica_apuesta, politica_juego)

FIGURAS = RAIZ / "figuras"
CARTAS_CRUPIER = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]  # el As (1) al final, como en las tablas de estrategia basica
ETIQUETAS_CRUPIER = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
SUMAS_DURAS = list(range(20, 4, -1))  # 20 arriba, 5 abajo
SUMAS_BLANDAS = list(range(20, 12, -1))  # A+9 ... A+2


def leer_yaml(ruta):
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cargar_agentes(nombre):
    """Carga los agentes entrenados de todas las semillas de un experimento."""
    config = leer_yaml(RAIZ / "resultados" / nombre / "config.yaml")
    entorno = BlackjackConteoEnv(**config["entorno"])
    agentes = []
    for s in config["semillas"]:
        ruta = RAIZ / "resultados" / nombre / f"semilla_{s}" / "q.npz"
        if ruta.exists():
            agente = METODOS[config.get("metodo", "qlearning")](entorno=entorno, params=config["agente"])
            agente.leer_modelo(ruta)
            agentes.append(agente)
    return config, entorno, agentes


def leer_curvas(nombre, config):
    filas = []
    for s in config["semillas"]:
        datos = np.genfromtxt(RAIZ / "resultados" / nombre / f"semilla_{s}" / "curva.csv", delimiter=",", names=True)
        filas.append(np.atleast_1d(datos["recompensa_media"]))
        manos = np.atleast_1d(datos["manos"])
    largo = min(len(f) for f in filas)
    return manos[:largo], np.array([f[:largo] for f in filas])


def etiquetas_intervalos(limites):
    """Texto de cada intervalo del contador: '<-1', '[-1,0)', ..., '>=5'."""
    if len(limites) == 0:
        return ["todos"]
    def num(x):
        return f"{x:g}"
    etiquetas = [f"<{num(limites[0])}"]
    etiquetas += [f"[{num(a)},{num(b)})" for a, b in zip(limites[:-1], limites[1:])]
    etiquetas.append(f"≥{num(limites[-1])}")
    return etiquetas


def tabla_juego(politica, sumas, as_usable, intervalo):
    """Matriz filas = suma del jugador, columnas = carta del crupier, con la accion elegida
    en la primera decision (puede doblar) apostando el minimo."""
    tabla = np.zeros((len(sumas), len(CARTAS_CRUPIER)), dtype=int)
    for i, suma in enumerate(sumas):
        for j, carta in enumerate(CARTAS_CRUPIER):
            tabla[i, j] = politica((FASE_JUEGO, suma, carta, as_usable, intervalo, 0, 1))
    return tabla


def voto_mayoritario(agentes, sumas, as_usable, intervalo):
    """Accion mas elegida entre las semillas en cada casilla (mas robusto que una sola semilla)."""
    tablas = np.array([tabla_juego(a.accion_voraz, sumas, as_usable, intervalo) for a in agentes])
    return np.apply_along_axis(lambda v: np.bincount(v, minlength=3).argmax(), 0, tablas)


def coincidencia_basica(agente, intervalo):
    """% de casillas (manos duras y blandas, primera decision, apuesta minima) en las que
    el agente elige lo mismo que la estrategia basica."""
    iguales = [np.mean(tabla_juego(agente.accion_voraz, sumas, as_usable, intervalo)
                       == tabla_juego(estrategia_basica, sumas, as_usable, intervalo))
               * len(sumas) for sumas, as_usable in ((SUMAS_DURAS, 0), (SUMAS_BLANDAS, 1))]
    return 100 * sum(iguales) / (len(SUMAS_DURAS) + len(SUMAS_BLANDAS))


def formato_manos(n):
    return f"{n / 1e6:.2f} M" if n >= 100_000 else f"{n:,.0f}"


def escribir_tabla_final(resumen, ruta):
    columnas = [("Ganancia/mano", lambda r: f"{r['ganancia_media']:+.4f} ± {r['ganancia_desviacion_entre_semillas']:.4f}"),
                ("Por 100 de apuesta inicial", lambda r: f"{r['ganancia_por_100_apostadas']:+.2f}"),
                ("% manos ganadas", lambda r: f"{100 * r['tasa_victorias']:.1f}"),
                ("Apuesta media", lambda r: f"{r['apuesta_media']:.2f}"),
                ("Peor racha", lambda r: f"{r['peor_racha']:.0f}"),
                ("Ganancia/mano entrenando", lambda r: f"{r['ganancia_media_entrenando']:+.3f}"
                 if "ganancia_media_entrenando" in r else "—"),
                ("Manos hasta umbral", lambda r: "—" if r.get("manos_hasta_umbral") is None
                 else f"{formato_manos(r['manos_hasta_umbral'])} ({r['semillas_que_alcanzan_umbral']})"),
                ("Tiempo entr. (s)", lambda r: f"{r['tiempo_entrenamiento_s']:.0f}" if "tiempo_entrenamiento_s" in r else "—")]
    jugadores = resumen["jugadores"]
    # Markdown (para leer)
    lineas = ["| Jugador | " + " | ".join(c for c, _ in columnas) + " |",
              "|---|" + "---|" * len(columnas)]
    for nombre, r in jugadores.items():
        lineas.append(f"| {nombre} | " + " | ".join(f(r) for _, f in columnas) + " |")
    lineas.append("")
    lineas.append(f"Ganancia en unidades por mano: media ± desviacion entre {next(iter(jugadores.values()))['semillas']} "
                  f"semillas, {resumen['manos_por_semilla']:,} manos de evaluacion voraz por semilla. "
                  f"Umbral de eficiencia: {resumen['umbral_eficiencia']} por mano. "
                  f"'Ganancia/mano entrenando' = media de toda la curva de aprendizaje (jugando con exploracion).")
    ruta.with_suffix(".md").write_text("\n".join(lineas), encoding="utf-8")
    # LaTeX (para la memoria; necesita \usepackage{booktabs})
    tex = ["\\begin{tabular}{l" + "r" * len(columnas) + "}", "\\toprule",
           "Jugador & " + " & ".join(c for c, _ in columnas) + " \\\\", "\\midrule"]
    for nombre, r in jugadores.items():
        tex.append(f"{nombre} & " + " & ".join(f(r).replace('±', '$\\pm$').replace('%', '\\%')
                                               for _, f in columnas) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    ruta.with_suffix(".tex").write_text("\n".join(tex), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="configs/evaluacion.yaml (dice que experimentos dibujar)")
    args = parser.parse_args()
    cfg = leer_yaml(args.config)
    FIGURAS.mkdir(exist_ok=True)

    ruta_resumen = RAIZ / "resultados" / cfg["nombre"] / "resumen.json"
    resumen = json.loads(ruta_resumen.read_text(encoding="utf-8")) if ruta_resumen.exists() else None
    if resumen is None:
        print("Aviso: no hay evaluacion final (scripts/evaluar.py); se dibuja sin lineas de baselines ni tabla.")

    experimentos = cfg["experimentos"]
    principales = [e for e in experimentos if not e.get("ablation", False)]
    ablaciones = [e for e in experimentos if e.get("ablation", False)]

    # 1) Curvas de aprendizaje de los dos metodos + baselines (lineas horizontales)
    curvas = {}
    for exp in principales:
        config = leer_yaml(RAIZ / "resultados" / exp["nombre"] / "config.yaml")
        curvas[exp["etiqueta"]] = leer_curvas(exp["nombre"], config)
    referencias = {}
    if resumen:
        for nombre in ["Estrategia basica", "Hi-Lo escalonado", "Hi-Lo todo o nada"]:
            if nombre in resumen["jugadores"]:
                referencias[nombre] = resumen["jugadores"][nombre]["ganancia_media"]
    curvas_aprendizaje(curvas, referencias, FIGURAS / "curvas_aprendizaje")
    print("figura: curvas_aprendizaje")

    # Extra: ablation (con y sin contador)
    for exp in ablaciones:
        config = leer_yaml(RAIZ / "resultados" / exp["nombre"] / "config.yaml")
        base = next((e for e in principales if e["etiqueta"] == "Q-learning"), None)
        datos = {exp["etiqueta"]: leer_curvas(exp["nombre"], config)}
        if base:
            datos = {"Q-learning": curvas["Q-learning"], **datos}
        curvas_aprendizaje(datos, {}, FIGURAS / "ablation")
        print("figura: ablation")

    # 2) Mapas de calor del barrido (si existe)
    # resultados/barrido/ (Q-learning y Double Q-learning) y resultados/barrido_sarsa/ (SARSA)
    for ruta in sorted((RAIZ / "resultados").glob("barrido*/*_matriz.json")):
        m = json.loads(ruta.read_text(encoding="utf-8"))
        nombre = NOMBRES_METODOS[m["metodo"]]
        mapa_calor_barrido(m["total_results"], m["alphas"], m["n_intervalos"],
                           f"{nombre}: ganancia en evaluacion (media de {len(m['semillas'])} semillas)",
                           FIGURAS / f"barrido_{m['metodo']}")
        print(f"figura: barrido_{m['metodo']}")

    # 3) Tabla final
    if resumen:
        escribir_tabla_final(resumen, FIGURAS / "tabla_final")
        print("tabla: tabla_final.md / tabla_final.tex")

    # 4a) Politica de apuesta aprendida frente a los dos Hi-Lo.
    # Eje comun: los 8 intervalos finos de los Hi-Lo. Si el agente usa intervalos mas gruesos
    # (p. ej. 4), cada intervalo fino toma la apuesta del intervalo grueso que lo contiene.
    finos = limites_para_intervalos(8)
    representantes = [finos[0] - 0.5] + [(a + b) / 2 for a, b in zip(finos[:-1], finos[1:])] + [finos[-1] + 0.5]
    etiquetas = etiquetas_intervalos(finos)
    apuestas = {}
    for exp in principales:
        config, entorno, agentes = cargar_agentes(exp["nombre"])
        if agentes:
            grueso = [int(np.digitize(x, entorno.limites_contador)) for x in representantes]
            apuestas[exp["etiqueta"]] = [[entorno.apuestas[a.politica_apuesta()[g]] for g in grueso] for a in agentes]
            apuestas_juego = entorno.apuestas
    if apuestas:
        apuestas["Hi-Lo escalonado"] = [[apuestas_juego[k] for k in ContadorHiLo().rampa]]
        apuestas["Hi-Lo todo o nada"] = [[apuestas_juego[k] for k in ContadorHiLoTodoONada().rampa]]
        politica_apuesta(apuestas, etiquetas, FIGURAS / "politica_apuesta", "Apuesta elegida segun el contador real")
        print("figura: politica_apuesta")

    # 4b) Politica de juego frente a la estrategia basica (contador neutro, apuesta minima)
    for exp in principales:
        config, entorno, agentes = cargar_agentes(exp["nombre"])
        if not agentes:
            continue
        intervalo_neutro = int(np.digitize(0.0, entorno.limites_contador))
        basica = lambda estado: estrategia_basica(estado)  # noqa: E731
        tablas = {
            f"{exp['etiqueta']} - manos duras": voto_mayoritario(agentes, SUMAS_DURAS, 0, intervalo_neutro),
            "Estrategia basica - manos duras": tabla_juego(basica, SUMAS_DURAS, 0, intervalo_neutro),
            f"{exp['etiqueta']} - manos blandas (con As)": voto_mayoritario(agentes, SUMAS_BLANDAS, 1, intervalo_neutro),
            "Estrategia basica - manos blandas (con As)": tabla_juego(basica, SUMAS_BLANDAS, 1, intervalo_neutro),
        }
        filas = {k: [str(s) for s in (SUMAS_DURAS if "duras" in k else SUMAS_BLANDAS)] for k in tablas}
        metodo = config.get("metodo", "qlearning")
        politica_juego(tablas, filas, ETIQUETAS_CRUPIER, FIGURAS / f"politica_juego_{metodo}",
                       f"{exp['etiqueta']}: primera decision con contador neutro y apuesta minima "
                       f"(voto de {len(agentes)} semillas)")
        print(f"figura: politica_juego_{metodo}")

    # Extra: alfa fijo frente a alfa decreciente (prueba complementaria; solo si existe)
    curvas_alfa, evaluaciones_alfa, coincidencias_alfa = {}, {}, {}
    for par in cfg.get("comparacion_alfa", []):
        for variante in ("fijo", "decreciente"):
            nombre = par[variante]
            if not (RAIZ / "resultados" / nombre / "resumen.json").exists():
                continue
            config, entorno, agentes = cargar_agentes(nombre)
            clave = (par["etiqueta"], variante)
            curvas_alfa[clave] = leer_curvas(nombre, config)
            datos = json.loads((RAIZ / "resultados" / nombre / "resumen.json").read_text(encoding="utf-8"))
            evaluaciones_alfa[clave] = [s["evaluacion_media"] for s in datos["semillas"]]
            neutro = int(np.digitize(0.0, entorno.limites_contador))
            coincidencias_alfa[clave] = [coincidencia_basica(a, neutro) for a in agentes]
    if any(variante == "decreciente" for _, variante in curvas_alfa):
        referencia = resumen["jugadores"]["Estrategia basica"]["ganancia_media"] if resumen else None
        comparacion_alfa(curvas_alfa, evaluaciones_alfa, coincidencias_alfa, referencia,
                         FIGURAS / "comparacion_alfa")
        print("figura: comparacion_alfa")

    print(f"\nFiguras guardadas en {FIGURAS}")


if __name__ == "__main__":
    main()
