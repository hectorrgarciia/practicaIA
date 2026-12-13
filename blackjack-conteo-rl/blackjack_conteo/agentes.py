"""
Agentes tabulares para BlackjackConteoEnv.

Siguen la estructura de la clase QLearningD de la practica 7
(qlearning_discrete.py):
    - __init__(entorno, params={}) lee los hiperparametros con params.get()
    - entrenar()            ~ train():  bucle de episodios con EpsilonGreedyGeom
    - actualizar_tabla_q()  ~ update_q_table(state, action, next_state, reward, done)
    - evaluar()             ~ test():   modo voraz, sin aprender
    - guardar_modelo() / leer_modelo() ~ save_model() / read_model()

Diferencias con la practica (necesarias para este problema):
1. El estado ya es discreto: (fase, suma, carta_crupier, as_usable, intervalo,
   apuesta, puede_doblar). La discretizacion del contador la hace el entorno
   con np.digitize, igual que discretize_state() en la practica 7.
2. No siempre valen las mismas acciones (6 apuestas; 3 jugadas con las dos
   primeras cartas; 2 despues): solo se eligen y se comparan las validas.
3. La tabla Q es un array de numpy (no un defaultdict) porque el numero de
   estados es fijo y conocido, y asi es mas rapido.

DoubleQLearning: metodo NO visto en clase (van Hasselt, 2010; Sutton y Barto,
2018, apartado 6.7). Igual que QLearning, pero con dos tablas para corregir
la sobreestimacion. Solo cambia actualizar_tabla_q().

Sarsa: control on-policy (visto en clase, Tema 6). Igual que QLearning, pero el
objetivo usa Q(s', a') con a' la accion que de verdad se va a ejecutar.
Cambian entrenar() (a' se elige antes de actualizar) y actualizar_tabla_q().
"""

from __future__ import annotations

import numpy as np

from .entorno import FASE_APUESTA
from .epsilon_greedy import EpsilonGreedyGeom
from .evaluacion import jugar
from .progreso import avanzar, barra


class QLearning:
    """Q-learning tabular (visto en clase)."""

    def __init__(self, entorno, params={}):
        self.env = entorno
        self.n_apuestas = len(entorno.apuestas)
        n_acciones = max(self.n_apuestas, 3)

        # Tabla Q (q_table en la practica): una casilla por
        # (fase, suma, carta, as, intervalo, apuesta, puede_doblar, accion). Empieza a ceros.
        self.tabla_q = np.zeros((2, 32, 11, 2, entorno.n_intervalos, self.n_apuestas, 2, n_acciones))

        # Hiperparametros (mismos nombres que en la practica)
        self.alpha = params.get("alpha", 0.01)
        self.gamma = params.get("gamma", 1.0)
        self.epsilon_max = params.get("epsilon_max", 1.0)
        self.epsilon_min = params.get("epsilon_min", 0.01)
        self.epsilon_percentage = params.get("epsilon_percentage", 0.5)  # % de manos hasta epsilon_min
        # SOLO PARA LA PRUEBA de alfa decreciente (no visto en clase; ver DECISIONES.md).
        # Si no se da alpha_min, alfa es fijo, como en las practicas.
        self.alpha_min = params.get("alpha_min", None)
        self.alpha_percentage = params.get("alpha_percentage", self.epsilon_percentage)

        # Generador aleatorio propio, con semilla -> experimentos reproducibles
        self.rng = np.random.default_rng(params.get("semilla", 0))

    # ------------------------------------------------------------------
    # Elegir acciones
    # ------------------------------------------------------------------
    def n_validas(self, estado) -> int:
        """Cuantas acciones valen: todas las apuestas, 3 jugadas si puede doblar, 2 si no."""
        if estado[0] == FASE_APUESTA:
            return self.n_apuestas
        return 3 if estado[6] else 2

    def valores(self, estado) -> np.ndarray:
        """Valores Q de las acciones VALIDAS en este estado."""
        return self.tabla_q[estado][: self.n_validas(estado)]

    def accion_voraz(self, estado) -> int:
        """La mejor accion segun la tabla (explotar)."""
        return int(np.argmax(self.valores(estado)))

    def elegir_accion(self, estado, epsilon_greedy) -> int:
        """Epsilon-voraz, como en la practica: explorar al azar o explotar la tabla."""
        if epsilon_greedy.random_action():
            return int(self.rng.integers(self.n_validas(estado)))  # Explore
        return self.accion_voraz(estado)  # Exploit

    # ------------------------------------------------------------------
    # Entrenar (train de la practica)
    # ------------------------------------------------------------------
    def entrenar(self, total_manos: int, tam_bloque: int = 10_000, descripcion="Entrenando",
                 posicion=0, mostrar_barra=True):
        """Juega total_manos aprendiendo.

        Devuelve (curva, epsilons): la recompensa media de cada bloque de tam_bloque
        manos (curva de aprendizaje) y el epsilon al final de cada bloque.
        """
        epsilon_greedy = EpsilonGreedyGeom(epsilon_max=self.epsilon_max, epsilon_min=self.epsilon_min,
                                           total_episodes=total_manos,
                                           percentage_target=self.epsilon_percentage, rng=self.rng)
        # Alfa decreciente (solo si la configuracion da alpha_min): mismo decaimiento geometrico
        # que epsilon, de alpha a alpha_min en alpha_percentage del entrenamiento.
        decaimiento_alpha = 1.0
        if self.alpha_min is not None:
            decaimiento_alpha = (self.alpha_min / self.alpha) ** (1.0 / max(1.0, self.alpha_percentage * total_manos))
        curva, epsilons, suma_bloque = [], [], 0.0
        with barra(total_manos, descripcion, posicion, mostrar_barra) as pbar:
            for mano in range(total_manos):
                estado, info = self.env.reset()
                while True:
                    accion = self.elegir_accion(estado, epsilon_greedy)
                    estado_sig, recompensa, terminado, truncado, info = self.env.step(accion)
                    hecho = terminado or truncado
                    self.actualizar_tabla_q(estado, accion, estado_sig, recompensa, hecho)
                    if hecho:
                        break
                    estado = estado_sig
                suma_bloque += recompensa  # solo hay recompensa al final de la mano
                if (mano + 1) % tam_bloque == 0:
                    curva.append(suma_bloque / tam_bloque)
                    epsilons.append(epsilon_greedy.epsilon)
                    suma_bloque = 0.0
                epsilon_greedy.step()  # menos exploracion, mas explotacion
                if self.alpha_min is not None:
                    self.alpha = max(self.alpha_min, self.alpha * decaimiento_alpha)
                avanzar(pbar, mano, total_manos)
        return curva, epsilons

    def actualizar_tabla_q(self, estado, accion, estado_sig, recompensa, hecho: bool) -> None:
        """Ecuacion de Bellman (update_q_table de la practica)."""
        if not hecho:
            objetivo = recompensa + self.gamma * np.max(self.valores(estado_sig))
        else:
            objetivo = recompensa  # con Q(s', a) = 0: no hay estado siguiente
        casilla = estado + (accion,)
        self.tabla_q[casilla] += self.alpha * (objetivo - self.tabla_q[casilla])

    # ------------------------------------------------------------------
    # Evaluar (test de la practica)
    # ------------------------------------------------------------------
    def politica(self, estado, info) -> int:
        """Politica voraz (epsilon = 0) en el formato que usa evaluacion.jugar()."""
        return self.accion_voraz(estado)

    def evaluar(self, total_manos: int, entorno=None, descripcion="Evaluando", posicion=0,
                mostrar_barra=True) -> np.ndarray:
        """Juega en modo voraz SIN aprender y devuelve la recompensa de cada mano.
        Se puede pasar otro entorno (p. ej. con otra semilla) para evaluar con un zapato distinto."""
        partida = jugar(self.politica, entorno or self.env, total_manos, descripcion, posicion, mostrar_barra)
        return partida["recompensas"]

    # ------------------------------------------------------------------
    # Lo aprendido, en forma legible, y guardar / leer
    # ------------------------------------------------------------------
    def politica_apuesta(self) -> np.ndarray:
        """Indice de la apuesta elegida para cada intervalo del contador."""
        return np.argmax(self.tabla_q[FASE_APUESTA, 0, 0, 0, :, 0, 0, : self.n_apuestas], axis=1)

    def guardar_modelo(self, ruta) -> None:
        """Guarda la tabla Q comprimida (.npz). Casi todas sus casillas son 0 (estados que no
        existen), asi que comprimida ocupa muy poco y se puede subir al repositorio."""
        np.savez_compressed(ruta, tabla_q=self.tabla_q)

    def leer_modelo(self, ruta) -> None:
        with np.load(ruta) as datos:
            self.tabla_q = datos["tabla_q"]


class DoubleQLearning(QLearning):
    """Double Q-learning (van Hasselt, 2010). Metodo NO visto en clase.

    Hereda TODO de QLearning (elegir acciones, epsilon, entrenar, evaluar) y
    solo cambia como se aprende:

    - Hay dos tablas, QA y QB, que aprenden de manos distintas.
    - En cada paso se tira una moneda para decidir cual se actualiza.
    - La tabla que se actualiza ELIGE la mejor accion del estado siguiente,
      pero la OTRA tabla dice CUANTO VALE esa accion. Asi un valor inflado por
      suerte en una tabla no se confirma con la otra.
    - Para decidir que hacer se usa la suma QA + QB (guardada en self.tabla_q,
      que es lo que usan los metodos heredados de QLearning).
    """

    def __init__(self, entorno, params={}):
        super().__init__(entorno, params)  # crea self.tabla_q (la suma) y el resto
        self.qa = np.zeros_like(self.tabla_q)
        self.qb = np.zeros_like(self.tabla_q)

    def actualizar_tabla_q(self, estado, accion, estado_sig, recompensa, hecho: bool) -> None:
        # 1) Moneda: que tabla se actualiza y cual hace de "juez"
        if self.rng.random() < 0.5:
            q_actualizar, q_juez = self.qa, self.qb
        else:
            q_actualizar, q_juez = self.qb, self.qa

        # 2) Objetivo de Bellman
        if not hecho:
            n = self.n_validas(estado_sig)
            mejor = int(np.argmax(q_actualizar[estado_sig][:n]))  # una tabla ELIGE la mejor accion...
            objetivo = recompensa + self.gamma * q_juez[estado_sig + (mejor,)]  # ...y la otra la VALORA
        else:
            objetivo = recompensa

        # 3) Corregir solo la tabla elegida (y la suma, para no recalcularla entera)
        casilla = estado + (accion,)
        correccion = self.alpha * (objetivo - q_actualizar[casilla])
        q_actualizar[casilla] += correccion
        self.tabla_q[casilla] += correccion

    def guardar_modelo(self, ruta) -> None:
        np.savez_compressed(ruta, qa=self.qa, qb=self.qb)  # un solo archivo con las dos tablas

    def leer_modelo(self, ruta) -> None:
        with np.load(ruta) as datos:
            self.qa, self.qb = datos["qa"], datos["qb"]
        self.tabla_q = self.qa + self.qb


class Sarsa(QLearning):
    """SARSA: control on-policy (visto en clase, Tema 6, apartado 11 y repaso).

    Hereda TODO de QLearning (tabla, epsilon-voraz, evaluar, guardar) y solo cambia
    lo mismo que cambia en los apuntes:

    - El objetivo es r + gamma * Q(s', a'), donde a' es la accion que el agente
      VA A EJECUTAR de verdad en s' (elegida con epsilon-voraz, exploracion incluida),
      en lugar del maximo de Q-learning.
    - Por eso a' se elige ANTES de actualizar, y en el paso siguiente se ejecuta
      esa misma a' (tupla s, a, r, s', a' -> SARSA).
    - On-policy: aprende el valor de la politica que sigue mientras explora.
    Se pide comparar con Q-learning (sugerencia del profesor, 13-12-2026).
    """

    def entrenar(self, total_manos: int, tam_bloque: int = 10_000, descripcion="Entrenando",
                 posicion=0, mostrar_barra=True):
        """Igual que QLearning.entrenar(), con el bucle de SARSA de los apuntes:
        la accion se elige antes del bucle y la siguiente antes de actualizar."""
        epsilon_greedy = EpsilonGreedyGeom(epsilon_max=self.epsilon_max, epsilon_min=self.epsilon_min,
                                           total_episodes=total_manos,
                                           percentage_target=self.epsilon_percentage, rng=self.rng)
        decaimiento_alpha = 1.0
        if self.alpha_min is not None:
            decaimiento_alpha = (self.alpha_min / self.alpha) ** (1.0 / max(1.0, self.alpha_percentage * total_manos))
        curva, epsilons, suma_bloque = [], [], 0.0
        with barra(total_manos, descripcion, posicion, mostrar_barra) as pbar:
            for mano in range(total_manos):
                estado, info = self.env.reset()
                accion = self.elegir_accion(estado, epsilon_greedy)  # <- ANTES del bucle
                while True:
                    estado_sig, recompensa, terminado, truncado, info = self.env.step(accion)
                    hecho = terminado or truncado
                    # a' se elige ANTES de actualizar (si la mano sigue) y es la que se ejecutara
                    accion_sig = None if hecho else self.elegir_accion(estado_sig, epsilon_greedy)
                    self.actualizar_tabla_q(estado, accion, estado_sig, recompensa, hecho, accion_sig)
                    if hecho:
                        break
                    estado, accion = estado_sig, accion_sig
                suma_bloque += recompensa
                if (mano + 1) % tam_bloque == 0:
                    curva.append(suma_bloque / tam_bloque)
                    epsilons.append(epsilon_greedy.epsilon)
                    suma_bloque = 0.0
                epsilon_greedy.step()
                if self.alpha_min is not None:
                    self.alpha = max(self.alpha_min, self.alpha * decaimiento_alpha)
                avanzar(pbar, mano, total_manos)
        return curva, epsilons

    def actualizar_tabla_q(self, estado, accion, estado_sig, recompensa, hecho: bool, accion_sig=None) -> None:
        """Regla de SARSA: objetivo = r + gamma * Q(s', a'), con a' la accion que se va a ejecutar."""
        if not hecho:
            objetivo = recompensa + self.gamma * self.tabla_q[estado_sig + (accion_sig,)]
        else:
            objetivo = recompensa  # no hay estado siguiente
        casilla = estado + (accion,)
        self.tabla_q[casilla] += self.alpha * (objetivo - self.tabla_q[casilla])


METODOS = {"qlearning": QLearning, "double_qlearning": DoubleQLearning, "sarsa": Sarsa}
