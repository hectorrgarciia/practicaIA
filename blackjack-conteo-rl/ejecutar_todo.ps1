# Reproduce TODOS los experimentos de la memoria, en orden.
# Ejecutar desde la raiz del proyecto (PowerShell):   .\ejecutar_todo.ps1
# Tiempo aproximado en un i7-13620H (16 hilos): entre 40 minutos y 1 hora en total.

$python = ".\.venv\Scripts\python.exe"

# 1) Los dos metodos y el ablation (5 semillas cada uno)
& $python scripts\entrenar.py configs\qlearning.yaml
& $python scripts\entrenar.py configs\double_qlearning.yaml
& $python scripts\entrenar.py configs\ablation_sin_contador.yaml

# 2) Barrido de hiperparametros (alfa x numero de intervalos, los dos metodos)
& $python scripts\barrido.py configs\barrido.yaml

# 3) Evaluacion final de todos los metodos y baselines en las mismas condiciones
& $python scripts\evaluar.py configs\evaluacion.yaml

# 4) Figuras y tabla final (en figuras/)
& $python scripts\figuras.py configs\evaluacion.yaml
