"""
Juega tu mismo al Blackjack con conteo en la terminal.

Uso (desde la raiz del proyecto):
    python scripts/jugar.py                     # ves el contador
    python scripts/jugar.py --ocultar-contador  # practica contando tu
    python scripts/jugar.py --semilla 7         # otro orden de cartas
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blackjack_conteo import BlackjackConteoEnv  # noqa: E402
from blackjack_conteo.entorno import DOBLAR, PEDIR, PLANTARSE, sum_hand  # noqa: E402


def carta(c):
    return "A" if c == 1 else str(c)


def mano(cartas, ocultar_segunda=False):
    textos = [carta(c) for c in cartas]
    if ocultar_segunda:
        textos[1] = "?"
    return " ".join(textos)


def preguntar(texto, validas):
    while True:
        r = input(texto).replace("﻿", "").strip().lower()
        if r in validas:
            return r
        print(f"  Opciones: {', '.join(validas)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--ocultar-contador", action="store_true")
    args = parser.parse_args()

    env = BlackjackConteoEnv()
    env.reset(seed=args.semilla)
    saldo, manos = 0.0, 0
    print(f"Blackjack con conteo Hi-Lo ({env.n_barajas} barajas). Escribe 'q' para salir.\n")

    while True:
        if manos > 0:
            env.reset()
        info = env._info()
        print("-" * 50)
        print(f"Saldo: {saldo:+.1f} unidades | manos: {manos} | cartas en el zapato: {info['cartas_restantes']}")
        if not args.ocultar_contador:
            print(f"Contador continuo: {info['contador_continuo']:+d} | contador real: {info['contador_real']:+.2f}")

        opciones = {str(a): i for i, a in enumerate(env.apuestas)}
        r = preguntar(f"Apuesta ({'/'.join(opciones)}): ", list(opciones) + ["q"])
        if r == "q":
            break

        _, recompensa, fin, _, info = env.step(opciones[r])
        while not fin:
            print(f"  Tu mano: {mano(env.jugador)} (= {sum_hand(env.jugador)})   "
                  f"Crupier: {mano(env.crupier, ocultar_segunda=True)}")
            if DOBLAR in info["acciones_validas"]:
                r = preguntar("  [p]edir, [s]plantarse o [d]oblar? ", ["p", "s", "d", "q"])
            else:
                r = preguntar("  [p]edir o [s]plantarse? ", ["p", "s", "q"])
            if r == "q":
                print(f"\nSaldo final: {saldo:+.1f} unidades en {manos} manos")
                return
            _, recompensa, fin, _, info = env.step({"s": PLANTARSE, "p": PEDIR, "d": DOBLAR}[r])

        manos += 1
        saldo += recompensa
        print(f"  Tu mano: {mano(env.jugador)} (= {sum_hand(env.jugador)})   "
              f"Crupier: {mano(env.crupier)} (= {sum_hand(env.crupier)})")
        resultado = "GANAS" if recompensa > 0 else "PIERDES" if recompensa < 0 else "EMPATE"
        print(f"  >> {resultado} {recompensa:+.1f}")

    print(f"\nSaldo final: {saldo:+.1f} unidades en {manos} manos")


if __name__ == "__main__":
    main()
