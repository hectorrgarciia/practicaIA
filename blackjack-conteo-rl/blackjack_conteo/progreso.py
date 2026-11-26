"""Barra de progreso (con tqdm, como en la practica 7)."""

from tqdm import tqdm

CADA = 1_000  # la barra se actualiza cada 1.000 manos para no frenar la simulacion


def barra(total: int, descripcion: str = "", posicion: int = 0, activa: bool = True):
    """Crea una barra que muestra porcentaje, manos hechas / total, velocidad y tiempo restante."""
    return tqdm(
        total=total,
        desc=descripcion,
        unit=" manos",
        unit_scale=True,  # 1.5M en vez de 1500000
        position=posicion,  # una linea por semilla cuando se entrenan en paralelo
        leave=True,
        disable=not activa,
        mininterval=0.5,
    )


def avanzar(pbar, mano: int, total: int) -> None:
    """Llamar despues de cada mano: actualiza la barra cada CADA manos y al final."""
    hechas = mano + 1
    if hechas % CADA == 0:
        pbar.update(CADA)
    elif hechas == total:
        pbar.update(total % CADA)
