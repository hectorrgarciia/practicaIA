# ¿Puede un agente aprender a explotar el conteo de cartas en el Blackjack?

Trabajo de la asignatura **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, Universidad Miguel Hernández, curso 2026/27).

Un agente de aprendizaje por refuerzo aprende, sin que nadie le diga las reglas, a **jugar** al Blackjack (pedir, plantarse o doblar) y a **decidir cuánto apostar según el contador de cartas Hi-Lo**, con el objetivo de maximizar el beneficio. Se comparan dos métodos tabulares, **Q-learning** y **Double Q-learning**, con varios jugadores de referencia (baselines).

Todo el código está en la carpeta [`blackjack-conteo-rl/`](blackjack-conteo-rl/).

---

## El problema

El entorno parte de `Blackjack-v1` de [Gymnasium](https://gymnasium.farama.org/) y **reutiliza sus reglas** (suma de la mano, as usable, crupier que se planta en 17). Como `Blackjack-v1` reparte con una baraja infinita y no permite contar cartas, se adapta con cuatro cambios:

1. **Zapato finito de 4 barajas** que se conserva entre manos y se baraja al consumir el 75 %.
2. **Apuesta antes de cada mano:** 1, 2, 4, 8, 16 o 32 unidades (la mínima es 1).
3. **Doblar** con las dos primeras cartas (sin doblar, contar cartas no da ventaja).
4. **Contador real Hi-Lo** (contador ÷ barajas que quedan) en la observación, agrupado en intervalos.

### Formulación como MDP

| Elemento | Definición |
|---|---|
| Estado | Fase de apuesta: intervalo del contador real. Fase de juego: (suma del jugador, carta visible del crupier, as usable, intervalo del contador, apuesta hecha, si puede doblar) |
| Acciones | Fase de apuesta: 1, 2, 4, 8, 16 o 32 unidades. Fase de juego: plantarse, pedir o doblar |
| Recompensa | 0 en los pasos intermedios; al acabar la mano ± apuesta (×1,5 con blackjack natural, ×2 si se dobla) |
| γ | 1 (la mano dura pocos pasos y el objetivo es el dinero total) |
| Fin de episodio | Al resolverse la mano. El zapato se conserva entre episodios |

## Métodos

| Jugador | Tipo | Descripción |
|---|---|---|
| **Q-learning** | Aprende | Q-learning tabular (visto en clase) |
| **Double Q-learning** | Aprende | Dos tablas Q: una elige la mejor acción y la otra la valora, para reducir la sobreestimación de Q-learning (van Hasselt, 2010). No visto en clase |
| Q-learning sin contador | Aprende | *Ablation study*: el mismo Q-learning sin ver el contador |
| Aleatorio | Baseline | Apuesta y juega al azar |
| Estrategia básica | Baseline | Juega con la estrategia básica publicada y apuesta siempre 1 |
| Hi-Lo escalonado | Baseline | Estrategia básica + apuesta creciente con el contador (1, 2, 4, …, 32) |
| Hi-Lo todo o nada | Baseline | Estrategia básica + apuesta 1 o 32 según el contador |

Los agentes siguen la estructura de las prácticas de la asignatura (`QLearningD` y `libAI/epsilon_greedy.py` de la práctica 7): parámetros en un diccionario, exploración ε-voraz con decaimiento geométrico, `entrenar()` / `evaluar()` y guardar/leer el modelo.

---

## Instalación

Requiere **Python 3.12**. Desde la carpeta `blackjack-conteo-rl/`:

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Comprobar que todo funciona (pruebas automáticas del entorno, los agentes y las métricas):

```bash
python -m pytest
```

## Reproducir los experimentos

Todos los experimentos se configuran con archivos YAML en `configs/` (hiperparámetros, número de manos y semillas). Las semillas están fijadas, así que los resultados son reproducibles.

**Todo de una vez** (Windows, PowerShell):

```powershell
.\ejecutar_todo.ps1
```

**Paso a paso** (cualquier sistema):

```bash
# 1) Entrenar los dos métodos y el ablation (5 semillas cada uno)
python scripts/entrenar.py configs/qlearning.yaml
python scripts/entrenar.py configs/double_qlearning.yaml
python scripts/entrenar.py configs/ablation_sin_contador.yaml

# 2) Barrido de hiperparámetros: α × número de intervalos del contador (los dos métodos)
python scripts/barrido.py configs/barrido.yaml

# 3) Evaluación final de todos los jugadores en las mismas condiciones (modo voraz, ε = 0)
python scripts/evaluar.py configs/evaluacion.yaml

# 4) Figuras y tabla final
python scripts/figuras.py configs/evaluacion.yaml
```

| Paso | Qué genera |
|---|---|
| `entrenar.py` | `resultados/<experimento>/`: curva de aprendizaje (`curva.csv`) y tabla Q (`q.npz`) de cada semilla, y `resumen.json` |
| `barrido.py` | `resultados/barrido/`: `barrido.csv` con cada entrenamiento y la matriz de cada método |
| `evaluar.py` | `resultados/evaluacion_final/`: `metricas_por_semilla.csv` y `resumen.json` |
| `figuras.py` | `figuras/`: curvas de aprendizaje, mapas de calor del barrido, política de apuesta, política de juego, ablation y tabla final (`.md` y `.tex`) |

Otros scripts:

- `python scripts/jugar.py`: jugar tú mismo en la terminal (con `--ocultar-contador` para practicar contando).
- `python scripts/comparar_con_gymnasium.py`: comprueba que el entorno juega igual que `Blackjack-v1` con la misma estrategia.

### Coste y hardware

Solo CPU (los métodos son tabulares; no hace falta GPU). Probado en un portátil con Intel Core i7-13620H (16 hilos) y 32 GB de RAM, Windows 11. Las semillas se entrenan en paralelo, una por núcleo. Tiempo estimado del experimento completo: alrededor de una hora (los tiempos medidos de cada entrenamiento se guardan en los `resumen.json`).

---

## Estructura del proyecto

```
blackjack-conteo-rl/
├── blackjack_conteo/        # el núcleo
│   ├── entorno.py           # BlackjackConteoEnv (zapato, apuesta, doblar, contador Hi-Lo)
│   ├── agentes.py           # QLearning y DoubleQLearning
│   ├── epsilon_greedy.py    # EpsilonGreedyGeom (como en libAI de las prácticas)
│   ├── baselines.py         # aleatorio, estrategia básica y los dos Hi-Lo
│   ├── evaluacion.py        # jugar() común a todos y métricas
│   ├── graficas.py          # funciones de las figuras (matplotlib)
│   └── progreso.py          # barras de progreso (tqdm)
├── scripts/                 # lo que se ejecuta (ver arriba)
├── configs/                 # configuración de cada experimento (YAML)
├── tests/                   # pruebas automáticas (pytest)
├── resultados/              # resultados en bruto (CSV/JSON) y modelos entrenados
├── figuras/                 # figuras de la memoria
├── requirements.txt         # dependencias con versiones exactas
└── ejecutar_todo.ps1        # reproduce todos los experimentos
```

## Métricas

En evaluación (política voraz, ε = 0, con zapatos distintos a los de entrenamiento): ganancia media por mano (media ± desviación típica entre semillas), ganancia por cada 100 unidades apostadas, porcentaje de manos ganadas, apuesta media, peor racha (máxima caída del saldo), manos de entrenamiento hasta alcanzar un umbral fijado de antemano y tiempo de entrenamiento.

## Referencias

- Sutton, R. S. y Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2.ª ed.). MIT Press.
- van Hasselt, H. (2010). Double Q-learning. *Advances in Neural Information Processing Systems 23*.
- Thorp, E. O. (1966). *Beat the Dealer* (ed. revisada). Vintage Books.
- Towers, M. et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. [gymnasium.farama.org](https://gymnasium.farama.org/)
