# Reproduce los experimentos PRINCIPALES de la memoria, en orden (ver DECISIONES.md).
# Ejecutar desde la raiz del proyecto (PowerShell):   .\ejecutar_todo.ps1
# Tiempo aproximado en un i7-13620H (16 hilos): unos 60-70 minutos en total.

$python = ".\.venv\Scripts\python.exe"

# 1) Barrido de hiperparametros (alfa x numero de intervalos, los dos metodos).
#    Su mejor casilla (alfa = 0.03, 4 intervalos) es la que usa el experimento principal.
& $python scripts\barrido.py configs\barrido.yaml

# 2) Experimento principal ("configuracion B"): los dos metodos y el ablation sin contador,
#    5 semillas y 20 millones de manos cada uno
& $python scripts\entrenar.py configs\prueba_b_qlearning.yaml
& $python scripts\entrenar.py configs\prueba_b_double_qlearning.yaml
& $python scripts\entrenar.py configs\prueba_b_ablation_sin_contador.yaml

# 3) Evaluacion final de todos los metodos y baselines en las mismas condiciones
& $python scripts\evaluar.py configs\evaluacion.yaml

# 4) Figuras y tabla final (en figuras/)
& $python scripts\figuras.py configs\evaluacion.yaml

# Experimentos complementarios (no forman parte del pipeline principal):
#   - Primera ejecucion (alfa = 0.01, 8 intervalos, 3 millones de manos):
#       configs\qlearning.yaml, configs\double_qlearning.yaml, configs\ablation_sin_contador.yaml
#   - Prueba de alfa decreciente (no visto en clase), 60 millones de manos:
#       configs\prueba_alfa_decreciente_qlearning.yaml, configs\prueba_alfa_decreciente_double_qlearning.yaml
