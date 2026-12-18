# Resultados en bruto

Cada carpeta la genera un script a partir de un archivo de `configs/`. Todas las cifras de la memoria salen de aquí.

| Carpeta | Configuración | Qué es | Se usa en la memoria |
|---|---|---|---|
| `barrido/` | `configs/barrido.yaml` | Barrido α × número de intervalos (2 métodos × 5 × 5 × 3 semillas = 150 entrenamientos de 2 M de manos) | Mapas de calor; elección de α = 0,03 y 4 intervalos (en Q-learning, casi empatada con α = 0,01 y 6) |
| `barrido_sarsa/` | `configs/barrido_sarsa.yaml` | El mismo barrido para SARSA (75 entrenamientos) | Mapa de calor de SARSA; mejor casilla α = 0,03 y 4 intervalos |
| `prueba_b_qlearning/` | `configs/prueba_b_qlearning.yaml` | **Experimento principal**: Q-learning, configuración B (20 M de manos, 5 semillas) | Resultados principales |
| `prueba_b_double_qlearning/` | `configs/prueba_b_double_qlearning.yaml` | **Experimento principal**: Double Q-learning, configuración B | Resultados principales |
| `prueba_b_sarsa/` | `configs/prueba_b_sarsa.yaml` | **Experimento principal**: SARSA, configuración B (comparación pedida por el profesor) | Resultados principales; SARSA frente a Q-learning |
| `prueba_b_ablation_sin_contador/` | `configs/prueba_b_ablation_sin_contador.yaml` | **Experimento principal**: ablation (Q-learning sin contador), configuración B | Ablation |
| `apuesta_mientras_aprende/` | `scripts/apuesta_mientras_aprende.py` | Entrenamiento corto (2 M de manos, 3 semillas) con la configuración B: apuesta media y pérdida por unidad apostada **mientras aprende** cada método | Apartado 6 (on-policy frente a off-policy) |
| `sin_doblar/` | `scripts/sin_doblar.py` | Estrategia básica con y sin doblar, apuesta 1, ganancia por intervalo del contador (2 M de manos × 5 zapatos de evaluación) | Apartado 2 (por qué hace falta doblar) |
| `evaluacion_final/` | `configs/evaluacion.yaml` | Evaluación voraz de los 4 agentes de la configuración B (3 métodos y el ablation) y los 4 baselines en las mismas condiciones. `ganancia_por_intervalo.csv` lo genera `scripts/tabla_intervalos.py` | Tabla final y tabla 2 |
| `qlearning_base/`, `double_qlearning_base/`, `ablation_sin_contador/` | `configs/qlearning.yaml`, `configs/double_qlearning.yaml`, `configs/ablation_sin_contador.yaml` | Primera ejecución (α = 0,01, 8 intervalos, 3 M de manos) | Discusión: con 8 intervalos, el agente sin contador perdía bastante menos que el que lo tenía (sobre todo por 2 semillas que subían la apuesta; explicación probable: maldición de la dimensionalidad) |
| `prueba_alfa_decreciente_qlearning/`, `prueba_alfa_decreciente_double_qlearning/`, `prueba_alfa_decreciente_sarsa/` | `configs/prueba_alfa_decreciente_*.yaml` | Prueba complementaria: α decreciente de 0,03 a 0,001, 60 M de manos (**no visto en clase**) | Discusión y trabajo futuro |

## Contenido de cada carpeta de entrenamiento

- `config.yaml`: copia exacta de la configuración usada.
- `resumen.json`: evaluación voraz de cada semilla (media y desviación), apuesta elegida en cada intervalo del contador, tiempos y hardware.
- `semilla_<k>/curva.csv`: curva de aprendizaje (manos, recompensa media del bloque, ε).
- `semilla_<k>/q.npz`: tabla Q entrenada (comprimida). Se carga con `agente.leer_modelo(ruta)`.
