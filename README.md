# ¿Puede un agente aprender a contar cartas en el Blackjack?

Trabajo de la asignatura **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, Universidad Miguel Hernández, curso 2026/27).

Un agente de aprendizaje por refuerzo aprende, sin que nadie le diga las reglas, a **jugar** al Blackjack (pedir, plantarse o doblar) y a **decidir cuánto apostar según el contador de cartas Hi-Lo**, con el objetivo de maximizar el beneficio. Se comparan tres métodos tabulares, **Q-learning**, **Double Q-learning** y **SARSA**, con varios jugadores de referencia (baselines).

Todo el código está en la carpeta [`blackjack-conteo-rl/`](blackjack-conteo-rl/).

La memoria del trabajo (PDF) está en [`blackjack-conteo-rl/memoria/memoria.pdf`](blackjack-conteo-rl/memoria/memoria.pdf).

---

## El problema

El entorno parte de `Blackjack-v1` de [Gymnasium](https://gymnasium.farama.org/) y **reutiliza sus reglas** (suma de la mano, as usable, crupier que se planta en 17). `Blackjack-v1` reparte con una baraja infinita y no permite contar cartas, así que se adapta con cuatro cambios:

1. **Zapato finito de 4 barajas**, que se conserva entre manos y se baraja al consumir el 75 %.
2. **Apuesta antes de cada mano:** 1, 2, 4, 8, 16 o 32 unidades. La mínima es 1.
3. **Doblar** con las dos primeras cartas. Sin doblar, contar cartas casi no da ventaja: con contador ≥ 5 la estrategia básica gana +0,020 por mano doblando y solo +0,004 sin doblar (`scripts/sin_doblar.py`).
4. **Contador real Hi-Lo** (contador ÷ barajas que quedan) en la observación, agrupado en intervalos.

### Formulación como MDP

| Elemento | Definición |
|---|---|
| Estado | Fase de apuesta: intervalo del contador real. Fase de juego: suma del jugador, carta visible del crupier, as usable, intervalo del contador, apuesta hecha y si puede doblar |
| Acciones | Fase de apuesta: 1, 2, 4, 8, 16 o 32 unidades. Fase de juego: plantarse, pedir o doblar |
| Recompensa | 0 en los pasos intermedios. Al acabar la mano, ± la apuesta (×1,5 con blackjack natural, ×2 si se dobla) |
| γ | 1 (la mano dura pocos pasos y el objetivo es el dinero total) |
| Fin de episodio | Al resolverse la mano. El zapato se conserva entre episodios |

## Métodos

| Jugador | Tipo | Descripción |
|---|---|---|
| **Q-learning** | Aprende | Q-learning tabular (visto en clase) |
| **Double Q-learning** | Aprende | Dos tablas Q: una elige la mejor acción y la otra la valora, para reducir la sobreestimación de Q-learning (van Hasselt, 2010). No visto en clase |
| **SARSA** | Aprende | Control on-policy (visto en clase): el objetivo usa la acción que de verdad se va a ejecutar, no la mejor. Comparación sugerida por el profesor |
| Q-learning sin contador | Aprende | *Ablation study*: el mismo Q-learning, pero sin ver el contador |
| Aleatorio | Baseline | Apuesta y juega al azar |
| Estrategia básica | Baseline | Juega con la estrategia básica publicada y apuesta siempre 1 |
| Hi-Lo escalonado | Baseline | Estrategia básica + apuesta creciente con el contador (1, 2, 4, …, 32) |
| Hi-Lo todo o nada | Baseline | Estrategia básica + apuesta 1 o 32 según el contador |

Los agentes siguen la estructura de las prácticas de la asignatura (`QLearningD` y `libAI/epsilon_greedy.py` de la práctica 7): parámetros en un diccionario, exploración ε-voraz con decaimiento geométrico, `entrenar()` / `evaluar()` y guardar y leer el modelo.

---

## Resultados principales

Configuración principal (llamada **"configuración B"**). α y el número de intervalos salen del barrido: α = 0,03 con 4 intervalos es la mejor casilla en Double Q-learning y SARSA, y en Q-learning queda casi empatada con α = 0,01 y 6 intervalos (−0,030 frente a −0,029, dentro del ruido), así que se usa la misma para los tres. El 80 % de ε y los 20 M de manos se fijaron antes del experimento (el barrido usó el 50 % y 2 M):

- α = 0,03 fijo; γ = 1.
- ε baja de 1 a 0,01 durante el 80 % del entrenamiento.
- Contador real en 4 intervalos.
- 20 millones de manos de entrenamiento, 5 semillas.

Evaluación voraz (ε = 0) de 2 millones de manos por semilla, con zapatos distintos a los de entrenamiento:

| Jugador | Ganancia por mano (media ± desv. entre semillas) | Por cada 100 unidades de apuesta inicial | Apuesta media | Ganancia por mano mientras aprende |
|---|---|---|---|---|
| Hi-Lo todo o nada | +0,038 ± 0,006 | +0,57 | 6,63 | — |
| Hi-Lo escalonado | +0,025 ± 0,005 | +0,74 | 3,37 | — |
| Estrategia básica | −0,009 ± 0,000 | −0,90 | 1,00 | — |
| **Double Q-learning** | **−0,026 ± 0,005** | −2,19 | 1,27 | −0,550 |
| **Q-learning** | **−0,029 ± 0,002** | −2,88 | 1,00 | −0,678 |
| **SARSA** | **−0,031 ± 0,003** | −3,07 | 1,00 | **−0,502** |
| Q-learning sin contador (ablation) | −0,030 ± 0,002 | −2,98 | 1,00 | −0,676 |
| Aleatorio | −4,62 ± 0,02 | −44,02 | 10,50 | — |

La tabla completa (porcentaje de manos ganadas, peor racha y manos hasta el umbral) está en [`figuras/tabla_final.md`](blackjack-conteo-rl/figuras/tabla_final.md).

- Los tres agentes aprenden a jugar de forma parecida a la estrategia básica: coinciden en alrededor del 80 % de las casillas de la tabla de juego. **Double Q-learning da el mejor resultado, pero por poco**: su ventaja media sobre Q-learning (0,003) es menor que la desviación entre semillas y con 5 semillas no es significativa. Pero pierde menos en 4 de las 5 semillas (esas 4 son mejores que todas las de Q-learning), juega mejor con cualquier contador cuando la apuesta es fija (tabla 2 de la memoria) y alcanza antes el umbral de −0,05 por mano (13,2 M de manos, frente a 14,7 M de SARSA y 15 M de Q-learning; esta métrica depende mucho del calendario de ε).
- **SARSA frente a Q-learning** (on-policy frente a off-policy): **mientras aprende, SARSA pierde mucho menos** (−0,50 por mano frente a −0,68), y la diferencia está sobre todo en **apostar menos mientras explora**: en un entrenamiento corto de comprobación (2 M de manos, 3 semillas) SARSA apuesta de media 3,05 unidades y Q-learning 3,75, y por unidad de apuesta inicial pierden casi lo mismo (−0,19 y −0,20). Lo mide `scripts/apuesta_mientras_aprende.py`. Double Q-learning, que es off-policy, también apuesta menos (3,08), así que caben dos explicaciones sin medir cuál pesa más: que SARSA tiene en cuenta sus errores de exploración (como en el acantilado de la práctica 6) o que Q-learning sobreestima el valor de las apuestas grandes al tomar el máximo de valores con ruido. **Al final, en evaluación voraz, quedan empatados** (−0,031 frente a −0,029), porque con ε = 0,01 la política de SARSA es casi la voraz.
- **Ninguno aprende a subir la apuesta con el contador alto.** Juegan algo peor que la estrategia básica, y esa diferencia se come la ventaja que da el conteo. Con su propio juego, apostar siempre 1 es lo más rentable.
- **El ablation** (sin contador) queda empatado con Q-learning: el agente tiene el contador, pero no lo aprovecha.
- **Prueba complementaria con α decreciente** (0,03 → 0,001, 60 M de manos; no vista en clase). Los agentes juegan casi como la estrategia básica: −0,012 (Q-learning), −0,011 (Double Q-learning) y −0,011 (SARSA) por mano, con un 89–91 % de casillas iguales. Aun así casi siempre apuestan 1 (solo 2 semillas de Q-learning suben algo con contador entre 2 y 5). Ver la figura `comparacion_alfa`.

---

## Instalación

Requiere **Python 3.12** (probado con 3.12.6). Desde la carpeta `blackjack-conteo-rl/`:

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Para comprobar que todo funciona (pruebas automáticas del entorno, los agentes y las métricas):

```bash
python -m pytest
```

Para hacer una prueba rápida de todo el proceso (unos segundos):

```bash
python scripts/entrenar.py configs/prueba_rapida.yaml
```

## Reproducir los experimentos

Cada experimento se configura con un archivo YAML en `configs/` (hiperparámetros, número de manos y semillas). Las semillas están fijadas, así que los resultados son reproducibles. Los resultados en bruto ya están incluidos en `resultados/`: no hace falta volver a entrenar para ver las tablas o regenerar las figuras.

**Todo de una vez** (Windows, PowerShell):

```powershell
.\ejecutar_todo.ps1
```

**Paso a paso** (cualquier sistema):

```bash
# 1) Barrido de hiperparámetros: α × número de intervalos del contador (los tres métodos)
python scripts/barrido.py configs/barrido.yaml          # Q-learning y Double Q-learning
python scripts/barrido.py configs/barrido_sarsa.yaml    # SARSA (el mismo barrido)

# 2) Experimento principal (configuración B): los tres métodos y el ablation, 5 semillas cada uno
python scripts/entrenar.py configs/prueba_b_qlearning.yaml
python scripts/entrenar.py configs/prueba_b_double_qlearning.yaml
python scripts/entrenar.py configs/prueba_b_sarsa.yaml
python scripts/entrenar.py configs/prueba_b_ablation_sin_contador.yaml

# 3) Evaluación final de todos los jugadores en las mismas condiciones (modo voraz, ε = 0)
python scripts/evaluar.py configs/evaluacion.yaml

# 4) Figuras y tabla final (no entrena ni simula; solo lee resultados/)
python scripts/figuras.py configs/evaluacion.yaml
```

**Experimentos complementarios** (se citan en la discusión de la memoria; no son necesarios para los resultados principales):

```bash
# Primera ejecución (α = 0,01, 8 intervalos, 3 M de manos)
python scripts/entrenar.py configs/qlearning.yaml
python scripts/entrenar.py configs/double_qlearning.yaml
python scripts/entrenar.py configs/ablation_sin_contador.yaml

# Prueba de α decreciente (no visto en clase), 60 M de manos
python scripts/entrenar.py configs/prueba_alfa_decreciente_qlearning.yaml
python scripts/entrenar.py configs/prueba_alfa_decreciente_double_qlearning.yaml
python scripts/entrenar.py configs/prueba_alfa_decreciente_sarsa.yaml
```

| Paso | Qué genera |
|---|---|
| `entrenar.py` | `resultados/<experimento>/`: curva de aprendizaje (`curva.csv`) y tabla Q (`q.npz`) de cada semilla, y `resumen.json` |
| `barrido.py` | `resultados/barrido/` y `resultados/barrido_sarsa/`: `barrido.csv`, con cada entrenamiento, y la matriz de cada método |
| `evaluar.py` | `resultados/evaluacion_final/`: `metricas_por_semilla.csv` y `resumen.json` |
| `figuras.py` | `figuras/` (PNG y PDF): ver la tabla siguiente |

Qué carpeta de `resultados/` corresponde a cada experimento: [`resultados/README.md`](blackjack-conteo-rl/resultados/README.md).

### Figuras

| Archivo en `figuras/` | Contenido |
|---|---|
| `curvas_aprendizaje` | Curvas de aprendizaje de los tres métodos (media ± desviación entre 5 semillas) con los baselines como referencia |
| `barrido_qlearning`, `barrido_double_qlearning`, `barrido_sarsa` | Mapas de calor del barrido α × número de intervalos |
| `tabla_final.md` / `.tex` | Todas las métricas de la evaluación final |
| `politica_apuesta` | Apuesta elegida en cada intervalo del contador: agentes frente a los dos Hi-Lo |
| `politica_juego_qlearning`, `politica_juego_double_qlearning`, `politica_juego_sarsa` | Jugada elegida (plantarse, pedir o doblar) frente a la estrategia básica |
| `ablation` | Q-learning con y sin contador |
| `comparacion_alfa` | Prueba complementaria: α fijo frente a α decreciente |

### Otros scripts

- `python scripts/ver_agente.py`: el agente en acción. El agente ya entrenado (Double Q-learning por defecto) juega unas manos en la terminal sin aprender; se ven el contador, la apuesta, cada jugada y dónde se separa de la estrategia básica. Ejemplo: `python scripts/ver_agente.py --manos 5 --pausa 1.5`.
- `python scripts/jugar.py`: jugar tú mismo en la terminal. Con `--ocultar-contador` puedes practicar contando.
- `python scripts/tabla_intervalos.py`: la tabla 2 de la memoria (ganancia por mano en cada intervalo del contador, con apuesta fija de 1). Guarda `resultados/evaluacion_final/ganancia_por_intervalo.csv` (unos minutos).
- `python scripts/comparar_con_gymnasium.py`: comprueba que el entorno juega igual que `Blackjack-v1` con la misma estrategia (pedir hasta 17): con 4 barajas da −0,056 por mano, y `Blackjack-v1` con natural 3:2, −0,058.
- `python scripts/sin_doblar.py`: juega la estrategia básica con y sin doblar (apuesta 1) y mide la ganancia en cada intervalo del contador. Muestra que sin doblar el conteo casi no da ventaja. Guarda `resultados/sin_doblar/ganancia_por_intervalo.csv` (unos minutos).
- `python scripts/apuesta_mientras_aprende.py`: mide cuánto apuesta cada método mientras aprende y cuánto pierde por unidad apostada (explica por qué SARSA pierde menos mientras aprende). Guarda `resultados/apuesta_mientras_aprende/resumen.csv` (unos minutos).

### Coste y hardware

Solo usa CPU, porque los métodos son tabulares y no necesitan GPU. Se ha probado en un portátil con Intel Core i7-13620H (16 hilos) y 32 GB de RAM, con Windows 11. Las semillas se entrenan en paralelo, una por núcleo. Tiempos medidos (también guardados en cada `resumen.json`):

| Experimento | Tiempo |
|---|---|
| Barrido de Q-learning y Double Q-learning (150 entrenamientos de 2 M de manos) | ≈ 20–25 min |
| Barrido de SARSA (75 entrenamientos) | ≈ 12 min |
| Configuración B, cada uno de los 4 experimentos (5 semillas en paralelo) | ≈ 10 min |
| Evaluación final y figuras | ≈ 5 min |
| **Total de `ejecutar_todo.ps1`** | **≈ 1 h 30 min** |
| Prueba de α decreciente (complementaria) | ≈ 52 min (Q-learning) + 37 min (Double Q-learning) + 28 min (SARSA) |

Los modelos guardados (`q.npz`) ocupan menos de 1 MB cada uno.

---

## Estructura del proyecto

```
blackjack-conteo-rl/
├── blackjack_conteo/        # el núcleo
│   ├── entorno.py           # BlackjackConteoEnv (zapato, apuesta, doblar, contador Hi-Lo)
│   ├── agentes.py           # QLearning, DoubleQLearning y Sarsa
│   ├── epsilon_greedy.py    # EpsilonGreedyGeom (como en libAI de las prácticas)
│   ├── baselines.py         # aleatorio, estrategia básica y los dos Hi-Lo
│   ├── evaluacion.py        # jugar() común a todos y métricas
│   ├── graficas.py          # funciones de las figuras (matplotlib)
│   └── progreso.py          # barras de progreso (tqdm)
├── scripts/                 # lo que se ejecuta (ver arriba)
├── configs/                 # configuración de cada experimento (YAML)
├── tests/                   # pruebas automáticas (pytest)
├── resultados/              # resultados en bruto (CSV/JSON) y modelos entrenados
├── figuras/                 # figuras y tabla de la memoria
├── memoria/                 # memoria en LaTeX (memoria.tex) y su PDF
├── requirements.txt         # dependencias con versiones exactas
└── ejecutar_todo.ps1        # reproduce los experimentos principales
```

## Métricas

En evaluación (política voraz, ε = 0, con zapatos distintos a los de entrenamiento) se miden:

- Ganancia media por mano (media ± desviación típica entre semillas).
- Ganancia por cada 100 unidades de apuesta inicial (sin contar lo que se añade al doblar).
- Porcentaje de manos ganadas.
- Apuesta media.
- Peor racha (máxima caída del saldo).
- Manos de entrenamiento hasta alcanzar un umbral fijado de antemano (−0,05 por mano).
- Ganancia media mientras aprende (media de toda la curva de aprendizaje, jugando con exploración).
- Tiempo de entrenamiento.

## Referencias

- Sutton, R. S. y Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2.ª ed.). MIT Press.
- van Hasselt, H. (2010). Double Q-learning. *Advances in Neural Information Processing Systems 23*.
- Thorp, E. O. (1966). *Beat the Dealer* (ed. revisada). Vintage Books.
- Towers, M. et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. [gymnasium.farama.org](https://gymnasium.farama.org/)
