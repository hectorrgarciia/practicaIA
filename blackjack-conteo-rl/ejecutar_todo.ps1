# Reproduce los experimentos PRINCIPALES de la memoria, en orden.
# Ejecutar desde la raiz del proyecto (PowerShell):   .\ejecutar_todo.ps1
# Tiempo aproximado en un i7-13620H (16 hilos): unos 80-90 minutos en total.

$python = ".\.venv\Scripts\python.exe"

# 1) Barrido de hiperparametros (alfa x numero de intervalos, los tres metodos).
#    De aqui salen alfa = 0.03 y 4 intervalos (en Q-learning, casi empatada con alfa = 0.01 y 6).
& $python scripts\barrido.py configs\barrido.yaml
& $python scripts\barrido.py configs\barrido_sarsa.yaml    # el mismo barrido para SARSA

# 2) Experimento principal ("configuracion B"): los tres metodos y el ablation sin contador,
#    5 semillas y 20 millones de manos cada uno
& $python scripts\entrenar.py configs\prueba_b_qlearning.yaml
& $python scripts\entrenar.py configs\prueba_b_double_qlearning.yaml
& $python scripts\entrenar.py configs\prueba_b_sarsa.yaml
& $python scripts\entrenar.py configs\prueba_b_ablation_sin_contador.yaml

# 3) Evaluacion final de todos los metodos y baselines en las mismas condiciones
& $python scripts\evaluar.py configs\evaluacion.yaml

# 4) Figuras y tabla final (en figuras/)
& $python scripts\figuras.py configs\evaluacion.yaml

# 5) Tabla 2 de la memoria: ganancia por intervalo del contador con apuesta fija de 1
& $python scripts\tabla_intervalos.py

# Experimentos complementarios (no forman parte del pipeline principal):
#   - Estrategia basica con y sin doblar: scripts\sin_doblar.py
#   - Apuesta mientras aprende (por que SARSA pierde menos al entrenar):
#       scripts\apuesta_mientras_aprende.py
#   - Comparacion con Blackjack-v1 de Gymnasium: scripts\comparar_con_gymnasium.py
#   - Primera ejecucion (alfa = 0.01, 8 intervalos, 3 millones de manos):
#       configs\qlearning.yaml, configs\double_qlearning.yaml, configs\ablation_sin_contador.yaml
#   - Prueba de alfa decreciente (no visto en clase), 60 millones de manos:
#       configs\prueba_alfa_decreciente_qlearning.yaml, configs\prueba_alfa_decreciente_double_qlearning.yaml,
#       configs\prueba_alfa_decreciente_sarsa.yaml
