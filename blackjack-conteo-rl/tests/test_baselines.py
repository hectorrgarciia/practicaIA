"""Tests de la estrategia basica. Ejecutar desde la raiz con:  python -m pytest"""

import pytest

from blackjack_conteo.baselines import estrategia_basica
from blackjack_conteo.entorno import DOBLAR, PEDIR, PLANTARSE


def estado(suma, crupier, as_usable=0, puede_doblar=1):
    # (fase, suma, crupier, as usable, intervalo, apuesta, puede_doblar)
    return (1, suma, crupier, as_usable, 1, 0, puede_doblar)


@pytest.mark.parametrize("suma, crupier, as_usable, esperada", [
    (11, 6, 0, DOBLAR),      # 11 contra 6: doblar
    (11, 1, 0, PEDIR),       # 11 contra As: pedir
    (10, 10, 0, PEDIR),      # 10 contra 10: pedir
    (16, 10, 0, PEDIR),      # 16 contra 10: pedir
    (12, 4, 0, PLANTARSE),   # 12 contra 4: plantarse
    (12, 3, 0, PEDIR),       # 12 contra 3: pedir
    (17, 1, 0, PLANTARSE),   # duro 17: plantarse siempre
    (18, 9, 1, PEDIR),       # blando 18 contra 9: pedir
    (18, 7, 1, PLANTARSE),   # blando 18 contra 7: plantarse
    (17, 5, 1, DOBLAR),      # blando 17 contra 5: doblar
])
def test_tabla(suma, crupier, as_usable, esperada):
    assert estrategia_basica(estado(suma, crupier, as_usable)) == esperada


def test_sin_poder_doblar():
    # Si ya no se puede doblar: 11 -> pedir, blando 18 contra 4 -> plantarse
    assert estrategia_basica(estado(11, 6, 0, puede_doblar=0)) == PEDIR
    assert estrategia_basica(estado(18, 4, 1, puede_doblar=0)) == PLANTARSE
