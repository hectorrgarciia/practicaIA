| Jugador | Ganancia/mano | Por 100 de apuesta inicial | % manos ganadas | Apuesta media | Peor racha | Ganancia/mano entrenando | Manos hasta umbral | Tiempo entr. (s) |
|---|---|---|---|---|---|---|---|---|
| Q-learning | -0.0288 ± 0.0017 | -2.88 | 43.0 | 1.00 | 57674 | -0.678 | 15.00 M (5/5) | 550 |
| Double Q-learning | -0.0260 ± 0.0052 | -2.19 | 43.1 | 1.27 | 52143 | -0.550 | 13.20 M (5/5) | 544 |
| SARSA | -0.0307 ± 0.0032 | -3.07 | 42.9 | 1.00 | 61402 | -0.502 | 14.70 M (5/5) | 554 |
| Q-learning sin contador (ablation) | -0.0298 ± 0.0020 | -2.98 | 42.9 | 1.00 | 59536 | -0.676 | 15.00 M (5/5) | 546 |
| Aleatorio | -4.6225 ± 0.0208 | -44.02 | 30.3 | 10.50 | 9245074 | — | — | — |
| Estrategia basica | -0.0090 ± 0.0004 | -0.90 | 43.3 | 1.00 | 18274 | — | — | — |
| Hi-Lo escalonado | +0.0248 ± 0.0052 | +0.74 | 43.3 | 3.37 | 5065 | — | — | — |
| Hi-Lo todo o nada | +0.0380 ± 0.0064 | +0.57 | 43.3 | 6.63 | 9520 | — | — | — |

Ganancia en unidades por mano: media ± desviacion entre 5 semillas, 2,000,000 manos de evaluacion voraz por semilla. Umbral de eficiencia: -0.05 por mano. 'Ganancia/mano entrenando' = media de toda la curva de aprendizaje (jugando con exploracion).