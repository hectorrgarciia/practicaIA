"""
[PRUEBA - pendiente de decidir si se incorpora al trabajo]

El agente en accion: un agente ya entrenado juega unas manos en la terminal y
se ve, mano a mano, el contador, cuanto apuesta, que cartas salen, que decide
y si coincide con la estrategia basica. No entrena nada: lee la tabla Q guardada.

Uso (desde la carpeta blackjack-conteo-rl):
    python scripts/ver_agente.py                              # Double Q-learning, semilla 0, 10 manos
    python scripts/ver_agente.py --manos 20 --pausa 1.5       # mas manos, mas despacio (para la exposicion)
    python scripts/ver_agente.py --experimento prueba_b_sarsa --semilla-agente 2
    python scripts/ver_agente.py --zapato 7                   # otro orden de cartas
"""

import argparse
import sys
import time
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from blackjack_conteo import BlackjackConteoEnv  # noqa: E402
from blackjack_conteo.agentes import METODOS  # noqa: E402
from blackjack_conteo.baselines import estrategia_basica  # noqa: E402
from blackjack_conteo.entorno import DOBLAR, PEDIR, PLANTARSE, sum_hand  # noqa: E402

NOMBRE_ACCION = {PLANTARSE: "se planta", PEDIR: "pide carta", DOBLAR: "DOBLA"}


def carta(c):
    return "A" if c == 1 else str(c)


def mano(cartas, ocultar_segunda=False):
    textos = [carta(c) for c in cartas]
    if ocultar_segunda and len(textos) > 1:
        textos[1] = "?"
    return " ".join(textos)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experimento", default="prueba_b_double_qlearning",
                        help="carpeta de resultados/ con el agente entrenado")
    parser.add_argument("--semilla-agente", type=int, default=0)
    parser.add_argument("--manos", type=int, default=10)
    parser.add_argument("--zapato", type=int, default=123, help="semilla del zapato (orden de las cartas)")
    parser.add_argument("--pausa", type=float, default=0.8, help="segundos entre jugadas")
    args = parser.parse_args()

    carpeta = RAIZ / "resultados" / args.experimento
    with open(carpeta / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    env = BlackjackConteoEnv(**config["entorno"])
    agente = METODOS[config.get("metodo", "qlearning")](entorno=env, params=config["agente"])
    agente.leer_modelo(carpeta / f"semilla_{args.semilla_agente}" / "q.npz")

    print(f"Agente: {args.experimento} (semilla {args.semilla_agente}), sin explorar (epsilon = 0)")
    print(f"Apuesta segun el intervalo del contador real: "
          f"{[env.apuestas[i] for i in agente.politica_apuesta()]}\n")

    estado, info = env.reset(seed=args.zapato)
    saldo, iguales, decisiones = 0.0, 0, 0
    for n in range(1, args.manos + 1):
        if n > 1:
            estado, info = env.reset()
        print("-" * 60)
        print(f"Mano {n} | contador real {info['contador_real']:+.2f} (intervalo {estado[4]}) | saldo {saldo:+.1f}")

        accion = agente.accion_voraz(estado)
        estado, recompensa, fin, _, info = env.step(accion)
        print(f"  Apuesta {env.apuestas[accion]}")
        time.sleep(args.pausa)

        while not fin:
            accion = agente.accion_voraz(estado)
            basica = estrategia_basica(estado)
            decisiones += 1
            iguales += accion == basica
            nota = "" if accion == basica else f"   (la estrategia basica: {NOMBRE_ACCION[basica]})"
            print(f"  Jugador {mano(env.jugador)} (= {sum_hand(env.jugador)}) | "
                  f"crupier {mano(env.crupier, ocultar_segunda=True)}  ->  {NOMBRE_ACCION[accion]}{nota}")
            time.sleep(args.pausa)
            estado, recompensa, fin, _, info = env.step(accion)

        saldo += recompensa
        resultado = "GANA" if recompensa > 0 else "PIERDE" if recompensa < 0 else "EMPATE"
        print(f"  Final: jugador {mano(env.jugador)} (= {sum_hand(env.jugador)}) | "
              f"crupier {mano(env.crupier)} (= {sum_hand(env.crupier)})  =>  {resultado} {recompensa:+.1f}")
        time.sleep(args.pausa)

    print("=" * 60)
    print(f"Saldo tras {args.manos} manos: {saldo:+.1f} unidades")
    if decisiones:
        print(f"Decisiones iguales a la estrategia basica: {iguales} de {decisiones}")
    print("(Con tan pocas manos el saldo es pura suerte: la media real es la de la tabla final.)")


if __name__ == "__main__":
    main()
