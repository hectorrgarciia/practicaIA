"""
Funciones para dibujar las figuras de la memoria (matplotlib, como en las practicas).

Criterios: titulo y ejes con unidades, leyenda que dice que es cada curva y
cuantas semillas hay (apartado 6.3 de la guia), colores fijos por metodo y
fondo blanco para que se impriman bien en el PDF.
"""

from __future__ import annotations

import re

import matplotlib
import matplotlib.text

matplotlib.use("Agg")  # dibujar a archivo sin abrir ventanas
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

# Colores fijos: cada metodo tiene siempre el mismo color en todas las figuras
COLORES = {
    "Q-learning": "#257de0",
    "Double Q-learning": "#f47230",
    "SARSA": "#8e5bd8",
    "Hi-Lo escalonado": "#00b894",
    "Hi-Lo todo o nada": "#4a4a4a",  # gris oscuro: que no se confunda con Double Q-learning
}
# Nombre legible de cada metodo (clave de METODOS en agentes.py)
NOMBRES_METODOS = {"qlearning": "Q-learning", "double_qlearning": "Double Q-learning", "sarsa": "SARSA"}
TINTA = "#191919"
TINTA_SECUNDARIA = "#666666"
REJILLA = "#e7e7e7"
EJE = "#c2c2c2"
# Escala secuencial de un solo tono (azul claro -> oscuro) para los mapas de calor
AZULES = LinearSegmentedColormap.from_list(
    "azules", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 10,
    "axes.edgecolor": EJE,
    "axes.labelcolor": TINTA_SECUNDARIA,
    "axes.titlecolor": TINTA,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TINTA_SECUNDARIA,
    "ytick.color": TINTA_SECUNDARIA,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


# En el codigo y en los CSV los textos van sin tildes; en las figuras se ponen al guardar
TILDES = {"basica": "básica", "Basica": "Básica", "evaluacion": "evaluación", "Numero": "Número",
          "movil": "móvil", "desviacion": "desviación", "decision": "decisión", "segun": "según",
          "linea": "línea", "politica": "política", "Politica": "Política", "minima": "mínima"}


def _poner_tildes(fig):
    for texto in fig.findobj(matplotlib.text.Text):
        contenido = texto.get_text()
        nuevo = re.sub(r"\b(" + "|".join(TILDES) + r")\b", lambda m: TILDES[m.group(1)], contenido)
        if nuevo != contenido:
            texto.set_text(nuevo)


def _guardar(fig, ruta):
    """Guarda en PNG (para ver) y PDF (para LaTeX)."""
    _poner_tildes(fig)
    fig.savefig(ruta.with_suffix(".png"))
    fig.savefig(ruta.with_suffix(".pdf"))
    plt.close(fig)


def _rejilla(ax):
    ax.grid(axis="y", color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------
# 1) Curvas de aprendizaje (figura obligatoria 1)
# ----------------------------------------------------------------------
ESTILOS_REFERENCIA = ["--", ":", "-."]  # un tipo de linea por baseline (no dependen del color)


def curvas_aprendizaje(curvas: dict, referencias: dict, ruta, ventana: int = 3):
    """curvas: {nombre: (manos, matriz semillas x bloques)}.
    referencias: {nombre: valor} lineas horizontales de los baselines (evaluacion voraz).
    Dibuja la media entre semillas (suavizada) con una banda de +-1 desviacion.
    Panel izquierdo: todo el entrenamiento. Panel derecho: zoom en la segunda mitad,
    donde se ve si el agente llega al nivel de los baselines."""
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    valores_finales = []
    for nombre, (manos, matriz) in curvas.items():
        matriz = np.asarray(matriz)
        manos = np.asarray(manos)
        if ventana > 1 and matriz.shape[1] >= ventana:
            nucleo = np.ones(ventana) / ventana
            matriz = np.array([np.convolve(f, nucleo, mode="valid") for f in matriz])
            manos = manos[ventana - 1:]
        media, desv = matriz.mean(axis=0), matriz.std(axis=0)
        color = COLORES.get(nombre, TINTA)
        mitad = len(manos) // 2
        valores_finales.extend([(media - desv)[mitad:].min(), (media + desv)[mitad:].max()])
        for eje, desde in ((ax, 0), (zoom, mitad)):
            eje.plot(manos[desde:] / 1e6, media[desde:], color=color, linewidth=1.8,
                     label=f"{nombre} ({matriz.shape[0]} semillas)")
            eje.fill_between(manos[desde:] / 1e6, (media - desv)[desde:], (media + desv)[desde:],
                             color=color, alpha=0.15, linewidth=0)
    for k, (nombre, valor) in enumerate(referencias.items()):
        for eje in (ax, zoom):
            eje.axhline(valor, color=TINTA_SECUNDARIA, linewidth=1.1,
                        linestyle=ESTILOS_REFERENCIA[k % len(ESTILOS_REFERENCIA)],
                        label=f"{nombre} (baseline, evaluacion voraz)")
        valores_finales.append(valor)
    if valores_finales:  # el zoom abarca el final de las curvas y todos los baselines
        bajo, alto = min(valores_finales), max(valores_finales)
        margen = 0.15 * (alto - bajo) or 0.05
        zoom.set_ylim(bajo - margen, alto + margen)
    for eje in (ax, zoom):
        eje.axhline(0, color=EJE, linewidth=0.8)
        eje.set_xlabel("Manos de entrenamiento (millones)")
        _rejilla(eje)
    ax.set_ylabel("Ganancia media por mano (unidades)")
    ax.set_title("Todo el entrenamiento")
    zoom.set_title("Zoom: segunda mitad")
    zoom.legend(loc="lower right", fontsize=8)
    fig.suptitle("Curva de aprendizaje (media movil de 3 bloques; banda = ±1 desviacion entre semillas)",
                 fontsize=11, color=TINTA)
    fig.tight_layout()
    _guardar(fig, ruta)


# ----------------------------------------------------------------------
# 2) Mapa de calor del barrido (figura obligatoria 2), como en la practica 7
# ----------------------------------------------------------------------
def mapa_calor_barrido(matriz, alphas, n_intervalos, titulo, ruta):
    """matriz[i][j] = ganancia media en evaluacion con alphas[i] y n_intervalos[j]."""
    matriz = np.asarray(matriz)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    # Escala de color recortada en -0,10: si no, la mandan las casillas muy malas de alfa = 0,001
    # y las casillas buenas se ven todas iguales. Los valores exactos van escritos en cada casilla.
    minimo_color = max(np.nanmin(matriz), -0.10)
    im = ax.imshow(np.maximum(matriz, minimo_color), cmap=AZULES, aspect="auto",
                   vmin=minimo_color, vmax=np.nanmax(matriz))
    ax.set_yticks(range(len(alphas)), labels=[f"{a:g}" for a in alphas])
    ax.set_xticks(range(len(n_intervalos)), labels=[str(n) for n in n_intervalos])
    ax.spines[:].set_visible(False)
    umbral = minimo_color + 0.6 * (np.nanmax(matriz) - minimo_color)
    for i in range(len(alphas)):
        for j in range(len(n_intervalos)):
            valor = matriz[i, j]
            ax.text(j, i, f"{valor:+.3f}", ha="center", va="center", fontsize=11,
                    color="white" if valor >= umbral else TINTA)
    barra = fig.colorbar(im, ax=ax, extend="min" if np.nanmin(matriz) < minimo_color else "neither")
    barra.set_label("Ganancia media por mano (unidades)")
    ax.tick_params(labelsize=11)
    barra.outline.set_visible(False)
    ax.set_title(titulo)
    ax.set_xlabel("Numero de intervalos del contador real")
    ax.set_ylabel("Tasa de aprendizaje α")
    _guardar(fig, ruta)


# ----------------------------------------------------------------------
# 3) Politica de apuesta aprendida (figura obligatoria 4, parte 1)
# ----------------------------------------------------------------------
def politica_apuesta(apuestas: dict, etiquetas_intervalos, ruta, titulo):
    """apuestas: {nombre: matriz semillas x intervalos} con la apuesta (en unidades) elegida.
    Para los agentes se dibuja la mediana entre semillas y cada semilla como un punto."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(etiquetas_intervalos))
    marcadores = ["o", "s", "^", "D"]
    for k, (nombre, matriz) in enumerate(apuestas.items()):
        matriz = np.atleast_2d(np.asarray(matriz, dtype=float))
        color = COLORES.get(nombre, TINTA)
        desplazamiento = (k - (len(apuestas) - 1) / 2) * 0.12  # para que no se tapen
        if matriz.shape[0] > 1:
            for fila in matriz:
                ax.scatter(x + desplazamiento, fila, color=color, alpha=0.6, s=28, linewidths=0, zorder=4)
            etiqueta = f"{nombre} (mediana de {matriz.shape[0]} semillas)"
        else:
            etiqueta = nombre
        mediana = np.median(matriz, axis=0)
        ax.plot(x + desplazamiento, mediana, color=color, linewidth=1.8,
                marker=marcadores[k % len(marcadores)], markersize=6, label=etiqueta)
        # Si alguna semilla se separa de la mediana, se senala con una flecha
        if matriz.shape[0] > 1:
            for j in range(len(x)):
                distintas = matriz[:, j] != mediana[j]
                if distintas.any():
                    n = int(distintas.sum())
                    ax.annotate(f"{n} semilla{'s' if n > 1 else ''} de {nombre}\napuesta {matriz[distintas, j].max():.0f}",
                                xy=(x[j] + desplazamiento, matriz[distintas, j].max()),
                                xytext=(x[j] - 0.9, 2.6),
                                color=color, fontsize=9, ha="center",
                                arrowprops=dict(arrowstyle="->", color=color, linewidth=1.2))
    ax.set_yscale("log", base=2)
    ax.set_yticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
    ax.set_xticks(x, labels=etiquetas_intervalos)
    ax.set_xlabel("Contador real (intervalo)")
    ax.set_ylabel("Apuesta elegida (unidades, escala log)")
    ax.set_title(titulo)
    _rejilla(ax)
    ax.legend(loc="upper left")
    _guardar(fig, ruta)


# ----------------------------------------------------------------------
# 4) Politica de juego frente a la estrategia basica (figura obligatoria 4, parte 2)
# ----------------------------------------------------------------------
LETRAS = {0: "P", 1: "H", 2: "D"}  # Plantarse, pedir (Hit), Doblar
COLORES_JUGADA = ListedColormap(["#257de0", "#f47230", "#00b894"])


def politica_juego(tablas: dict, sumas_filas: dict, cartas_crupier, ruta, titulo):
    """tablas: {nombre_panel: matriz filas x columnas con la accion (0, 1, 2)}.
    sumas_filas: {nombre_panel: etiquetas de las filas}. Los paneles se dibujan en
    una rejilla de 2 columnas; las casillas donde el agente se separa de la
    estrategia basica (panel siguiente) se recuadran."""
    nombres = list(tablas)
    filas_fig = (len(nombres) + 1) // 2
    fig, ejes = plt.subplots(filas_fig, 2, figsize=(9, 4.3 * filas_fig), squeeze=False)
    for k, nombre in enumerate(nombres):
        ax = ejes[k // 2][k % 2]
        tabla = np.asarray(tablas[nombre])
        ax.imshow(tabla, cmap=COLORES_JUGADA, vmin=0, vmax=2, aspect="auto")
        for i in range(tabla.shape[0]):
            for j in range(tabla.shape[1]):
                ax.text(j, i, LETRAS[int(tabla[i, j])], ha="center", va="center", fontsize=8, color="white")
        # Recuadrar diferencias con el panel de la derecha (estrategia basica)
        if k % 2 == 0 and k + 1 < len(nombres):
            referencia = np.asarray(tablas[nombres[k + 1]])
            for i, j in zip(*np.nonzero(tabla != referencia)):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TINTA, linewidth=1.6))
            acuerdo = 100 * np.mean(tabla == referencia)
            nombre = f"{nombre}\n(coincide en el {acuerdo:.0f} %)"
        ax.set_title(nombre, fontsize=10)
        ax.set_xticks(range(len(cartas_crupier)), labels=cartas_crupier)
        ax.set_yticks(range(tabla.shape[0]), labels=sumas_filas[nombres[k]])
        ax.set_xlabel("Carta visible del crupier")
        ax.set_ylabel("Suma del jugador")
        ax.spines[:].set_visible(False)
    for k in range(len(nombres), filas_fig * 2):
        ejes[k // 2][k % 2].set_visible(False)
    fig.suptitle(titulo + "\nP = plantarse, H = pedir, D = doblar. Recuadro = distinto de la estrategia basica",
                 fontsize=11, color=TINTA)
    fig.tight_layout()
    _guardar(fig, ruta)


# ----------------------------------------------------------------------
# 5) Extra: alfa fijo frente a alfa decreciente (prueba complementaria, no vista en clase)
# ----------------------------------------------------------------------
def comparacion_alfa(curvas: dict, evaluaciones: dict, coincidencias: dict, referencia, ruta, ventana: int = 3):
    """curvas: {(metodo, variante): (manos, matriz semillas x bloques)}, variante = "fijo" o "decreciente".
    evaluaciones / coincidencias: {(metodo, variante): lista con un valor por semilla}.
    referencia: ganancia de la estrategia basica (linea horizontal).
    Linea continua = alfa decreciente; discontinua = alfa fijo. El color es el del metodo."""
    estilos = {"fijo": "--", "decreciente": "-"}
    nombres_variante = {"fijo": "α fijo", "decreciente": "α decreciente"}
    fig, (ax, ev, co) = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.6, 1, 1]})

    # a) Curvas de aprendizaje (zoom en la zona donde se separan)
    duracion = {}
    for (metodo, variante), (manos, matriz) in curvas.items():
        matriz, manos = np.asarray(matriz), np.asarray(manos)
        if ventana > 1 and matriz.shape[1] >= ventana:
            nucleo = np.ones(ventana) / ventana
            matriz = np.array([np.convolve(f, nucleo, mode="valid") for f in matriz])
            manos = manos[ventana - 1:]
        # Eje X en % del entrenamiento: las dos variantes duran distinto (20 M y 60 M manos),
        # pero en las dos epsilon baja hasta el 80 % del entrenamiento
        ax.plot(100 * manos / manos[-1], matriz.mean(axis=0), color=COLORES.get(metodo, TINTA), linewidth=1.8,
                linestyle=estilos[variante],
                label=f"{metodo}, {nombres_variante[variante]}")
        duracion[variante] = manos[-1] / 1e6
    if referencia is not None:
        ax.axhline(referencia, color=TINTA_SECUNDARIA, linewidth=1.1, linestyle=":", label="Estrategia basica")
    ax.set_ylim(-0.08, 0.005)
    ax.set_xlabel("Entrenamiento completado (%)")
    ax.set_ylabel("Ganancia media por mano (unidades)")
    ax.set_title("a) Curva de aprendizaje (media de semillas)\n"
                 + ", ".join(f"{nombres_variante[v]}: {m:.0f} M manos" for v, m in duracion.items()), fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    _rejilla(ax)

    # b) Ganancia en evaluacion voraz y c) coincidencia con la estrategia basica
    metodos = list(dict.fromkeys(m for m, _ in evaluaciones))
    for eje, datos, titulo, etiqueta_y in (
            (ev, evaluaciones, "b) Ganancia en evaluacion voraz", "Ganancia media por mano (unidades)"),
            (co, coincidencias, "c) Casillas iguales a la estrategia basica", "Casillas que coinciden (%)")):
        for i, metodo in enumerate(metodos):
            for j, variante in enumerate(["fijo", "decreciente"]):
                valores = np.asarray(datos.get((metodo, variante), []), dtype=float)
                if len(valores) == 0:
                    continue
                x = i + (j - 0.5) * 0.36
                eje.bar(x, valores.mean(), width=0.32, color=COLORES.get(metodo, TINTA),
                        alpha=0.45 if variante == "fijo" else 1.0,
                        hatch="//" if variante == "fijo" else None, edgecolor="white")
                eje.errorbar(x, valores.mean(), yerr=valores.std(), color=TINTA, capsize=3, linewidth=1)
                if eje is ev:  # debajo de la linea de error (las barras son negativas)
                    eje.text(x, valores.mean() - valores.std() - 0.0005, f"{valores.mean():.3f}",
                             ha="center", va="top", fontsize=8, color=TINTA)
                else:  # encima de la linea de error
                    eje.text(x, valores.mean() + valores.std() + 1.5, f"{valores.mean():.0f} %",
                             ha="center", va="bottom", fontsize=8, color=TINTA)
        eje.set_xticks(range(len(metodos)), labels=metodos)
        eje.set_title(titulo)
        eje.set_ylabel(etiqueta_y)
        _rejilla(eje)
    if referencia is not None:
        ev.axhline(referencia, color=TINTA_SECUNDARIA, linewidth=1.1, linestyle=":")
    ev.axhline(0, color=EJE, linewidth=0.8)
    bajo = min(np.mean(v) - np.std(v) for v in evaluaciones.values() if len(v))
    ev.set_ylim(bajo - 0.004, 0.001)  # sitio para las etiquetas de debajo de las barras
    co.set_ylim(0, 105)
    fig.suptitle("Prueba complementaria: α fijo (0,03) frente a α decreciente (0,03 → 0,001)\n"
                 "Barras: rayada = α fijo (experimento principal), lisa = α decreciente; "
                 "linea de error = ±1 desviacion entre semillas; punteada = estrategia basica",
                 fontsize=10, color=TINTA)
    fig.tight_layout()
    _guardar(fig, ruta)
