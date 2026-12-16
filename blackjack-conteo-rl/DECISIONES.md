# Registro de decisiones y experimentos

Este documento recoge, en orden, cada decisión de diseño del trabajo, **por qué** se tomó y **qué datos** la respaldan. Sirve de base para la memoria (sobre todo "Entorno", "Diseño experimental" y "Discusión") y para la defensa.

> Nota sobre las cifras de la fase de diseño (apartado 1): son simulaciones exploratorias hechas al diseñar el entorno, jugando con la estrategia básica y sin agente que aprenda. Los resultados definitivos de los agentes están en `resultados/` y en el apartado 3.

---

## 1. Diseño del entorno

### 1.1. Elección del problema: Blackjack con conteo de cartas
- **Descartado: póker.** No cumple la propiedad de Markov (no se ven las cartas del rival y el historial de apuestas importa), hay un rival que también decide y el número de estados es enorme.
- **Elegido: Blackjack.** Es pequeño, cabe en una tabla Q (métodos tabulares de la asignatura), tiene baselines conocidos (estrategia básica, conteo Hi-Lo) y no está entre los entornos usados en clase.
- **Idea propia:** jugar contando cartas (Hi-Lo) y decidir la apuesta según el contador real.

### 1.2. Zapato finito en lugar de la baraja infinita de Gymnasium
- `Blackjack-v1` saca cada carta "con reemplazo" (baraja infinita), así que las cartas que ya han salido no cambian nada y **contar no sirve**.
- Se usa un zapato finito que se conserva entre manos y se baraja al consumir el 75 %.
- **Las reglas de juego no se programan desde cero:** se importan de Gymnasium (`sum_hand`, `usable_ace`, `is_bust`, `score`, `cmp`, `is_natural`).
- **Verificación** (500.000 manos, misma estrategia "pedir hasta 17", apuesta 1): Gymnasium −0,0754 y nuestro entorno −0,0781 por mano, con el blackjack natural pagado 1:1 en los dos; Gymnasium con pago 3:2 −0,0579 y nuestro entorno −0,0563. Los dos entornos juegan igual. La pequeña diferencia viene de que en el nuestro el blackjack natural se resuelve al momento, como en un casino.
- Detalle encontrado: `Blackjack-v1` viene registrado con `sab=True`, que ignora `natural=True`.

### 1.3. Contador real en el estado, agrupado en intervalos
- Sin el contador, con zapato finito el problema **no es de Markov** (las cartas ya salidas importan y no están en el estado).
- El contador real (contador Hi-Lo ÷ barajas que quedan) resume esa información y hace el problema **aproximadamente de Markov**.
- Como es continuo, se discretiza con `np.digitize`, igual que el estado de la nave lunar en la práctica 7. Por defecto son 8 intervalos (≤−2, −1, 0, +1, +2, +3, +4, ≥+5). Se agrupan los extremos porque los negativos llevan a la misma decisión (apuesta mínima) y los muy altos son demasiado raros para aprenderlos por separado.
- La carta tapada del crupier no cuenta hasta que se revela (el agente solo ve lo que vería un jugador real).

### 1.4. γ = 1
- La mano dura pocos pasos y siempre termina. Lo que importa es el dinero total.
- Con γ < 1, ganar pidiendo cartas (más pasos) valdría menos que ganar plantándose, aunque sea el mismo dinero, y el agente aprendería a plantarse antes de tiempo.

### 1.5. La apuesta forma parte del estado (corrección de un fallo)
- **Primera versión:** la recompensa se multiplicaba por la apuesta, pero el estado de la fase de juego no incluía la apuesta. El agente no distinguía "tengo 20 habiendo apostado 1" de "tengo 20 habiendo apostado 8", y todas las apuestas acababan valorándose igual.
- **Corrección:** el índice de la apuesta forma parte del estado. Sin él, el estado no cumplía la propiedad de Markov (faltaba información que influye en la recompensa).

### 1.6. Añadir "doblar"
- **Datos sin doblar** (6 barajas, 3 millones de manos, apuesta fija de 1): el jugador pierde en todos los contadores, incluso con ≥+5 (−0,003 por mano, que no se distingue de 0). Lo óptimo sería apostar siempre el mínimo y **contar no serviría para nada**.
- Doblar es la jugada con la que un contador saca más partido del contador alto.
- **Datos con doblar** (6 barajas, 10 millones de manos, estrategia básica): a partir de +3 el jugador tiene ventaja (+3: +0,004; +4: +0,011; ≥+5: +0,021 por mano).
- "Puede doblar" forma parte del estado, porque cambia las acciones posibles (Markov).
- **No se añade "dividir"** (separar una pareja): complica mucho el entorno.

### 1.7. Número de barajas y apuestas: 4 barajas y apuestas de 1 a 32 (decisión del autor)
- Aunque con contador alto hay ventaja, esos momentos son raros (≥+3 solo en el 8 % de las manos con 6 barajas), y con apuestas de 1 a 8 no se recupera lo perdido en el resto.
- Ganancia por cada 100 unidades apostadas (estrategia básica + rampa Hi-Lo; 3 millones de manos por número de barajas):

  | | Siempre 1 | Rampa 1-8 | Rampa 1-16 | Rampa 1-32 |
  |---|---|---|---|---|
  | 6 barajas | −0,94 | −0,27 | +0,07 | +0,34 |
  | 2 barajas | −0,82 | +0,33 | +0,72 | +1,02 |
  | 1 baraja | −0,54 | +1,21 | +1,69 | +2,13 |

- **Elegido: 4 barajas, apuestas 1, 2, 4, 8, 16, 32.** Comprobación con 5 millones de manos: siempre 1, −0,95; rampa 1-8, −0,03; rampa 1-16, +0,37; **rampa 1-32, +0,69**. Se gana al casino con claridad.
- Por qué 4 barajas: la estrategia básica programada es la de 4 a 8 barajas (con 1 o 2 no sería exacta) y es un formato realista.

### 1.8. Apuesta mínima de 1: no se puede "no jugar" (decisión del autor)
- Se consideró una apuesta de 0 (quedarse mirando con contador bajo, *wonging*), que daba entre +0,46 y +0,83 por cada 100 apostadas con 6 barajas.
- **Rechazada por realismo:** quien se sienta en la mesa apuesta siempre, como mínimo, la apuesta mínima.

---

## 2. Métodos y baselines

### 2.1. Método 1: Q-learning tabular
- Visto en clase (Tema 6, práctica 6). Estructura de la clase `QLearningD` de la práctica 7: `(entorno, params)`, `EpsilonGreedyGeom`, entrenar y evaluar por separado, guardar y leer el modelo.
- Solo se eligen y comparan las acciones válidas en cada fase.

### 2.2. Método 2: Double Q-learning (no visto en clase)
- Fuente: van Hasselt (2010); Sutton y Barto (2018), apartado 6.7.
- **Por qué:** Q-learning sobreestima los valores (el máximo de estimaciones con ruido sale demasiado alto). En este problema el ruido es enorme (con apuestas de 32, una mano da ±32 o ±64), y esa sobreestimación podría hacerle creer que apostar fuerte es bueno.
- Conexión con la asignatura: el Tema 7 nombra Double DQN ("la red principal elige la acción y la red objetivo la valora: reduce la sobreestimación"), pero no lo desarrolla. Aquí se aplica la misma idea a la tabla, no a una red.
- **No es DQN:** no hay redes neuronales. Se escribe siempre "Double Q-learning" (sin siglas, para no confundirlo con DQN).

### 2.2 bis. Método 3: SARSA (visto en clase; pedido por el profesor el 13-12-2026)
- **Origen:** al revisar la propuesta, el profesor pidió: "Haz una comparación con SARSA o Expected SARSA para ver la diferencia en este entorno concreto". Se elige **SARSA** porque está en los apuntes (Tema 6, apartado 11, "SARSA: control on-policy", y el repaso "Monte Carlo, SARSA y Q-learning"). Expected SARSA no está en el temario.
- **Qué cambia respecto a Q-learning (lo mismo que en los apuntes):** el objetivo pasa a ser r + γ·Q(s′, a′), donde a′ es la acción que el agente **va a ejecutar** en s′ (ε-voraz, exploración incluida), en lugar de r + γ·max Q(s′, ·). Por eso a′ se elige antes de actualizar, y en el paso siguiente se ejecuta esa misma a′. El código (`Sarsa` en `agentes.py`) sigue el pseudocódigo del repaso del Tema 6: la acción se elige antes del bucle y la siguiente antes de `actualizar_tabla_q`.
- **Diferencia teórica:** Q-learning es off-policy, es decir, aprende el valor de jugar perfecto aunque explore. SARSA es on-policy: aprende el valor de la política que sigue de verdad, con sus errores de exploración.
- **Qué se espera en este entorno:** mientras ε es alto, SARSA "sabe" que después de apostar fuerte puede equivocarse explorando, y que ese error se multiplica por la apuesta. Por eso debería valorar las apuestas grandes aún peor que Q-learning, de forma más prudente (como en el acantilado de la práctica 6, donde SARSA elige el camino seguro). Al final ε = 0,01, así que las dos políticas deberían parecerse.
- **Comparación justa:** misma configuración B (α = 0,03, 4 intervalos, ε hasta el 80 %, 20 M de manos, 5 semillas), mismo barrido y misma evaluación que los otros dos métodos.

### 2.3. Baselines
| Baseline | Para qué |
|---|---|
| Aleatorio | El suelo (requisito de la guía) |
| Estrategia básica (apuesta 1) | Lo que vale jugar bien sin contar. Apuesta siempre 1 porque, sin contar, no tiene información para variar la apuesta, y como pierde, cuanto menos apueste, mejor |
| Hi-Lo escalonado | Un contador profesional prudente (apuesta 1, 2, 4… 32 según sube el contador) |
| Hi-Lo todo o nada | Lo óptimo en teoría para un agente que maximiza la ganancia media con saldo infinito: apuesta 1 si hay desventaja y 32 si hay ventaja (desde +2) |

- Estrategia básica frente a aleatorio mide **jugar bien**; Hi-Lo frente a estrategia básica mide **apostar bien**, porque juegan igual.

### 2.4. Limitación conocida: el "todo o nada" y el riesgo
- El agente maximiza la ganancia media con saldo infinito. Por eso, para él, lo óptimo es "todo o nada" e ignora el riesgo de arruinarse. Un jugador real, con saldo limitado, apostaría escalonado.
- Evidencia: Hi-Lo todo o nada frente a escalonado, y la métrica "peor racha".
- Trabajo futuro (una frase en la memoria): una recompensa que penalice el riesgo (por ejemplo, el criterio de Kelly). Es *reward shaping*, que la guía menciona como ampliación. Se probará solo si sobra tiempo.

---

## 3. Diseño experimental

### 3.1. Reproducibilidad
- Configuración de cada experimento en YAML (`configs/`), semillas fijadas (entorno y agente), resultados en bruto (CSV y JSON) y tablas Q guardadas comprimidas (`.npz`: de 6,5 MB a unos 0,15 MB, porque casi todas las casillas son 0).
- Evaluación separada del entrenamiento: modo voraz (ε = 0), sin aprender y con zapatos distintos (semillas distintas) a los del entrenamiento.

### 3.2. Métricas
- Ganancia media por mano: **media ± desviación típica entre semillas** (lo que pide la guía; se descartó el intervalo de confianza porque no es materia de la asignatura).
- Ganancia por cada 100 unidades apostadas, % de manos ganadas, apuesta media, manos hasta el umbral (−0,05 por mano, fijado antes de ver los resultados) y tiempo.
- **Peor racha:** máxima caída del saldo. Solo tiene sentido en las estrategias que ganan; en las que pierden coincide prácticamente con la pérdida total acumulada.

---

## 4. Experimentos

### 4.1. Primera ejecución completa (8-12-2026)
Configuración: α = 0,01, 8 intervalos, `epsilon_percentage` = 0,5, 3 millones de manos de entrenamiento, 5 semillas. Evaluación: 2 millones de manos por semilla.

| Jugador | Ganancia por mano | Por 100 apostadas | Apuesta media |
|---|---|---|---|
| Hi-Lo todo o nada | +0,038 ± 0,006 | +0,57 | 6,63 |
| Hi-Lo escalonado | +0,025 ± 0,005 | +0,74 | 3,37 |
| Estrategia básica | −0,009 ± 0,000 | −0,90 | 1,00 |
| Q-learning sin contador (ablation) | −0,021 ± 0,002 | −2,13 | 1,00 |
| Q-learning | −0,038 ± 0,016 | −3,16 | 1,15 |
| Double Q-learning | −0,038 ± 0,010 | −3,50 | 1,07 |
| Aleatorio | −4,62 ± 0,02 | −44,02 | 10,50 |

**Barrido** (α × número de intervalos, 3 semillas, 2 millones de manos): mejores casillas con **α = 0,03 y 4 intervalos** (Q-learning −0,030; Double Q-learning −0,023). α = 0,001 es demasiado lento (−0,3 a −1,4). Cuantos menos intervalos, mejor.

**Conclusiones:**
- Los agentes aprenden a **jugar**: de −4,6 a −0,038 por mano, y coinciden con la estrategia básica en el 90 % de las manos duras y el 75 % de las blandas.
- **No aprenden a apostar** según el contador: apuestan 1 casi siempre.
- **El agente sin contador lo hace mejor** que el que lo ve. Causa: la maldición de la dimensionalidad (unos 35.000 estados con contador frente a 8 veces menos sin él; con 3 millones de manos muchas casillas se visitan poco). Además, las casillas de "jugar habiendo apostado 32" casi no se exploran cuando ε ya es bajo (y los contadores altos son raros), así que el agente juega mal en ellas y concluye que apostar fuerte no compensa.
- Double Q-learning no mejora a Q-learning en estas condiciones.

### 4.2. Prueba B (en curso)
Objetivo: comprobar si los agentes aprenden a apostar con tres cambios, todos dentro de la materia:
1. **Hiperparámetros elegidos con el barrido** (α = 0,03 y 4 intervalos), como pide la guía.
2. **Más entrenamiento:** 20 millones de manos (frente a 3).
3. **Más exploración:** `epsilon_percentage` = 0,8 (ε llega al mínimo al 80 % del entrenamiento, no al 50 %).

Configuraciones: `configs/prueba_b_qlearning.yaml` y `configs/prueba_b_double_qlearning.yaml`. Unos 550 s por semilla (5 en paralelo).

**Resultado (evaluación voraz, 2 millones de manos por semilla):**

| | Primera ejecución | Prueba B |
|---|---|---|
| Q-learning | −0,037 ± 0,015 | **−0,029 ± 0,002** |
| Double Q-learning | −0,038 ± 0,011 | **−0,025 ± 0,003** |

- **Juegan mejor y son mucho más estables entre semillas** (la desviación baja de 0,015 a 0,002).
- **Double Q-learning supera ahora a Q-learning** (−0,025 frente a −0,029): con más datos se nota la corrección de la sobreestimación.
- La curva aún mejoraba al final (media por tramos de 4 millones de manos: Q-learning −0,050 y luego −0,040; Double Q-learning −0,039 y luego −0,032): no había convergido del todo.
- **Siguen apostando 1** en todos los contadores (solo una semilla de Double Q-learning apuesta 32 con contador ≥5).

**Por qué siguen apostando 1: la ventaja de su propio juego.** Se hizo jugar a cada agente apostando siempre 1 (2 millones de manos × 5 semillas) y se midió la ganancia en cada intervalo del contador:

| | contador < −1 (31 %) | −1 a 2 (51 %) | 2 a 5 (14 %) | ≥ 5 (4 %) |
|---|---|---|---|---|
| Estrategia básica | −0,024 | −0,007 | **+0,005** | **+0,018** |
| Q-learning | −0,042 | −0,027 | −0,016 | +0,000 |
| Double Q-learning | −0,038 | −0,023 | −0,007 | +0,013 |

- Los agentes juegan entre 1,5 y 2 puntos peor que la estrategia básica (coinciden con ella en el 82-86 % de las jugadas), y **esa desventaja se come la ventaja del conteo**: con su forma de jugar, Q-learning no tiene ventaja en ningún contador, así que **apostar siempre 1 es lo correcto para él**. Double Q-learning solo tiene ventaja con contador ≥ 5 (4 % de las manos), y la única semilla que apuesta 32 lo hace justo ahí.
- **Conclusión:** apostar fuerte solo compensa si se juega casi perfecto. El agente aprende a jugar bien, pero no lo bastante bien para que contar le salga a cuenta. Su decisión de apostar el mínimo es coherente con su propio nivel de juego.
- **Decisión del autor:** la configuración B pasa a ser el **experimento principal** (sus hiperparámetros salen del barrido, como exige la guía). Se repite el ablation con la misma configuración (`configs/prueba_b_ablation_sin_contador.yaml`) para comparar en igualdad de condiciones, y la evaluación final (`configs/evaluacion.yaml`) usa estos tres experimentos. Los baselines Hi-Lo juegan al mismo juego, pero ven el contador en 8 intervalos, que es para lo que están definidas sus rampas.
- Además, con apuestas grandes la recompensa tiene muchísimo ruido (±32 o ±64 por mano), y con α constante los valores Q de las apuestas altas se estiman con mucho error. Double Q-learning las valora de forma más pesimista que Q-learning, como predice la teoría (no sobreestima).

**Evaluación final del experimento principal (configuración B, 2 millones de manos × 5 semillas):**

| Jugador | Ganancia por mano | Por 100 apostadas | Apuesta media | Manos hasta umbral (−0,05) |
|---|---|---|---|---|
| Hi-Lo todo o nada | +0,038 ± 0,006 | +0,57 | 6,63 | — |
| Hi-Lo escalonado | +0,025 ± 0,005 | +0,74 | 3,37 | — |
| Estrategia básica | −0,009 ± 0,000 | −0,90 | 1,00 | — |
| **Double Q-learning** | **−0,026 ± 0,005** | −2,19 | 1,27 | 13,2 M (5/5) |
| **Q-learning** | **−0,029 ± 0,002** | −2,88 | 1,00 | 15,0 M (5/5) |
| Q-learning sin contador (ablation) | −0,030 ± 0,002 | −2,98 | 1,00 | 15,0 M (5/5) |
| Aleatorio | −4,62 ± 0,02 | −44,02 | 10,50 | — |

- **Double Q-learning es el mejor agente:** gana más, alcanza el umbral antes (13,2 frente a 15 millones de manos) y es el único que a veces apuesta más de 1 (apuesta media 1,27).
- **Ablation con la configuración B:** ahora el agente sin contador y el agente con contador quedan prácticamente igual (−0,030 frente a −0,029). Con 4 intervalos el contador ya no perjudica, como pasaba en la primera ejecución con 8, pero tampoco ayuda: el agente no consigue sacarle partido, por lo explicado arriba (no juega lo bastante bien para tener ventaja ni con el contador alto).

### 4.3. Prueba de α decreciente (solo prueba; no es el experimento principal)
**Por qué:** los agentes juegan entre 1,5 y 2 puntos peor que la estrategia básica. Una causa probable es **α fijo**: cada mano mueve el valor de la casilla un 3 %, así que la tabla "tiembla" siempre alrededor del valor real y no distingue las decisiones muy igualadas (por ejemplo, pedir o plantarse con 16 contra un 10). Más manos con α fijo no quitan ese temblor.

**Qué se prueba:** la configuración B con α que **baja** de 0,03 a 0,001 (decaimiento geométrico hasta el 80 % del entrenamiento, el mismo esquema que ε) y **60 millones de manos**.

**Coherencia con la asignatura:** el decaimiento de ε sí está en la materia (Tema 6: "ε se multiplica por un factor de decaimiento (0,995) tras cada episodio"; prácticas: `EpsilonGreedyGeom`; la guía: "ε y su decaimiento"). El de α **no**: en las prácticas α es siempre fijo. Por eso esto es solo una prueba. Si se menciona en la memoria, irá en la discusión, marcado como no visto en clase. Por defecto, el código mantiene α fijo (`alpha_min` solo se usa si la configuración lo pide).

Configuraciones: `configs/prueba_alfa_decreciente_qlearning.yaml` y `configs/prueba_alfa_decreciente_double_qlearning.yaml`.

**Resultado (9-12-2026).** Evaluación voraz de 2 M de manos por semilla, con 5 semillas:

| Agente | B (α fijo, 20 M) | α decreciente (60 M) | Coincidencia con la básica (contador neutro, apuesta 1) | Tiempo por semilla |
|---|---|---|---|---|
| Q-learning | −0,029 ± 0,002 | **−0,0116 ± 0,0006** | 80 % → 89 % | 9 min → 51 min |
| Double Q-learning | −0,025 ± 0,003 | **−0,0106 ± 0,0004** | 81 % → 91 % | 9 min → 36 min |
| Estrategia básica (referencia) | −0,009 | | 100 % | |

- **La hipótesis se confirma: el "temblor" de α fijo era lo que impedía jugar bien.** Con α decreciente, los agentes quedan a solo 0,1–0,3 céntimos por mano de la estrategia básica, cuando antes estaban a 1,5–2 puntos. Double Q-learning sigue siendo el mejor y el más estable.
- **Siguen apostando 1** (salvo una semilla de Q-learning, que apuesta 8 en el intervalo [2,5), y otra, que apuesta 2).
- **El agente sí ha aprendido que el contador alto es favorable.** En la tabla Q, el valor de apostar 1 con contador ≥ 5 es **positivo** en todas las semillas (entre +0,012 y +0,057 por unidad), y con contador bajo es negativo.
- **Pero las apuestas grandes le parecen peores (valor por unidad negativo).** Hay dos causas, que se ven en la tabla:
  1. **La tabla de juego está "partida" por apuesta.** El índice de apuesta forma parte del estado, así que hay 6 copias de la tabla de juego, una por tamaño de apuesta. Con contador ≥ 5, la copia de la apuesta 1 coincide con la básica en un 88–89 %, pero las de las apuestas 2–32 solo en un 80–85 %. Como casi siempre apuesta 1, solo esa copia se entrena bien.
  2. **Círculo vicioso con α pequeño.** Las apuestas grandes solo se probaron al principio, cuando el agente jugaba mal y α era grande, así que quedaron con valores malos. Cuando ε baja, casi nunca vuelven a elegirse y, con α ya pequeño, sus valores apenas se corrigen.
- **Conclusión de la prueba:** α decreciente resuelve el "aprender a jugar", pero no el "aprender a apostar". Para que aprendiera a apostar habría que compartir la tabla de juego entre todos los tamaños de apuesta (recompensa en unidades de apuesta) o explorar más las apuestas grandes. Queda como trabajo futuro y no se ha implementado.
- **Figura:** `figuras/comparacion_alfa`. Muestra la curva de aprendizaje con el eje en % del entrenamiento (las dos variantes duran distinto), la ganancia en evaluación y el % de jugadas iguales a la estrategia básica.
- **Uso en la memoria:** el experimento principal sigue siendo B, con α fijo, como en clase. Esta prueba irá en la discusión como resultado adicional, marcada como no vista en clase.

### 4.4. SARSA frente a Q-learning (pedido por el profesor, 13-12-2026)
**Origen:** al aceptar la propuesta, el profesor pidió: "Haz una comparación con SARSA o Expected SARSA para ver la diferencia en este entorno concreto". Se elige SARSA porque está en los apuntes del Tema 6; Expected SARSA no. El método se explica en el apartado 2.2 bis.

**Qué se ha hecho (en las mismas condiciones que los otros dos métodos):**
1. **Barrido** de α × número de intervalos, idéntico al de Q-learning y Double Q-learning (`configs/barrido_sarsa.yaml`, 75 entrenamientos, 12 minutos). **Mejor casilla: α = 0,03 con 4 intervalos (−0,029)**, la misma que en los otros dos métodos. Por tanto, la configuración B también es la adecuada para SARSA, y la comparación es justa sin cambiar nada.
2. **Experimento principal B** con SARSA (`configs/prueba_b_sarsa.yaml`: 20 M de manos, 5 semillas, 10 minutos).
3. **Evaluación final** junto al resto de jugadores (`configs/evaluacion.yaml`).
4. **Prueba de α decreciente** con SARSA (`configs/prueba_alfa_decreciente_sarsa.yaml`, 28 minutos), para completar la comparación del apartado 4.3.

**Resultados:**

| Agente | Evaluación voraz (B) | Ganancia por mano **mientras aprende** | Jugadas iguales a la básica | Manos hasta el umbral | α decreciente (60 M) |
|---|---|---|---|---|---|
| Q-learning | −0,029 ± 0,002 | −0,678 ± 0,002 | 80 % | 15,0 M | −0,0116 |
| Double Q-learning | **−0,026 ± 0,005** | −0,550 ± 0,002 | 81 % | **13,2 M** | **−0,0106** |
| SARSA | −0,031 ± 0,003 | **−0,502 ± 0,002** | 78 % | 14,7 M | −0,0112 |

**La diferencia en este entorno:**
- **Mientras aprende, SARSA es claramente el que menos pierde** (−0,50 por mano frente a −0,68 de Q-learning, con la misma diferencia en las 5 semillas). Es lo que predice la teoría, y es el mismo fenómeno que el acantilado de la práctica 6. SARSA es on-policy: aprende el valor de la política que sigue **explorando**, así que tiene en cuenta que después puede equivocarse y juega de forma más prudente mientras ε es alto. Q-learning es off-policy: valora cada jugada como si después fuera a jugar perfecto, y paga sus errores de exploración. La diferencia se concentra al principio, cuando ε es alto. En las curvas de aprendizaje (`curvas_aprendizaje`, panel izquierdo), SARSA va por encima de Q-learning hasta los ~7 M de manos.
- **Al final, en evaluación voraz, SARSA y Q-learning quedan prácticamente empatados** (−0,031 frente a −0,029; la diferencia es menor que la desviación entre semillas). También es lo esperado: cuando ε baja a 0,01, la política que sigue SARSA es casi la voraz, así que los dos aprenden casi lo mismo.
- **Con α decreciente** los tres métodos llegan casi al nivel de la estrategia básica (entre −0,0106 y −0,0116), y ninguno aprende a subir la apuesta.
- **Ninguno de los tres aprende a apostar según el contador.** Con SARSA ocurre lo mismo que con Q-learning y por los mismos motivos (apartados 4.2 y 4.3).

**Conclusión para la memoria:** en este entorno, on-policy u off-policy cambia **cuánto se pierde mientras se aprende** (SARSA es el más prudente), pero no el resultado final. **Double Q-learning sigue siendo el mejor agente** en evaluación y en eficiencia de muestras.

**Nueva métrica:** para que esta diferencia se vea en la tabla final, `evaluar.py` calcula ahora la "ganancia por mano entrenando": la media de toda la curva de aprendizaje, es decir, lo que gana el agente mientras aprende, con exploración. Sale de los `curva.csv` que ya existían, así que no hace falta volver a entrenar nada.

### 4.5. Intento de que el agente gane (descartado, 13–16-12-2026)
**Contexto:** en un correo se preguntó al profesor si dejar el objetivo como "el agente aprende pero no gana" o intentar que ganara. Mientras llegaba su respuesta se probaron tres mejoras, solo con Double Q-learning (5 semillas, evaluación voraz de 2 M de manos):

| Versión | Cambio | Ganancia por mano |
|---|---|---|
| M1 | **Tabla de juego compartida:** en la fase de juego, Q por unidad apostada y sin la apuesta en el estado (la mejor jugada es la misma con 1 que con 32) | −0,022 |
| M2 | M1 + α decreciente (60 M de manos) | −0,010 |
| M3 | M2 + la fase de apuesta sigue explorando un 10 % hasta el final | −0,009 (igual que la estrategia básica; 2 de 5 semillas suben a 4–8 con contador alto) |

**Ninguna gana al casino.** El valor de las apuestas grandes sigue siendo poco fiable porque se prueban pocas veces.

**Decisión:** el profesor respondió *"Si no consigues tu objetivo de contar cartas, déjalo como lo tienes pues ya nos estamos acercando a la fecha límite"*. Por eso se **descarta este código** y el trabajo queda como está, con los tres métodos. La idea de M1 queda como **trabajo futuro** en la memoria. Una continuación natural sería compartir también la fase de apuesta: un único valor por intervalo del contador, de modo que apostar b valga b × ese valor.
