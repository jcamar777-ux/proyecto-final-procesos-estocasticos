"""
estadistica.py
--------------
Herramientas estadísticas generales (no dependen del modelo del servidor):

    - intervalo_wilson : IC para una proporción, ecuación (4) del enunciado.
    - intervalo_media  : IC para una media, ecuación (3) del enunciado.
    - pendiente_loglog : pendiente de una recta ajustada en escala log-log.
"""

from __future__ import annotations

import math

import numpy as np


def intervalo_wilson(n_exitos: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson para una proporción.

        [ p + z^2/(2N)  ±  z sqrt( p(1-p)/N + z^2/(4N^2) ) ] / (1 + z^2/N)

    A diferencia del intervalo normal, nunca tiene extremos fuera de [0, 1] ni
    ancho cero cuando p = 0 o p = 1.
    """
    p = n_exitos / n
    denominador = 1.0 + z ** 2 / n
    centro = (p + z ** 2 / (2.0 * n)) / denominador
    semiancho = z * math.sqrt(p * (1.0 - p) / n + z ** 2 / (4.0 * n ** 2)) / denominador
    # max/min solo corrigen errores de redondeo del orden de 1e-17
    return max(0.0, centro - semiancho), min(1.0, centro + semiancho)


def intervalo_media(
    muestra: np.ndarray, z: float = 1.96, truncar_en_cero: bool = False
) -> tuple[float, float, float]:
    """Intervalo de confianza para una media:  x_barra ± z s / sqrt(N).

    Devuelve (media, extremo_inferior, extremo_superior). `s` es la desviación
    estándar muestral (ddof = 1).

    Si `truncar_en_cero` es True, un extremo inferior negativo se lleva a 0.
    Se usa con variables que no pueden ser negativas (tiempo en saturación,
    peticiones sobre el umbral); solo cambia la presentación, no la estimación.
    """
    muestra = np.asarray(muestra, dtype=float)
    n = muestra.size
    media = float(muestra.mean())
    s = float(muestra.std(ddof=1))
    semiancho = z * s / math.sqrt(n)
    inferior = media - semiancho
    if truncar_en_cero:
        inferior = max(0.0, inferior)
    return media, inferior, media + semiancho


def pendiente_loglog(x: np.ndarray, y: np.ndarray) -> float:
    """Pendiente de la recta de mínimos cuadrados log10(y) = a + b log10(x)."""
    pendiente, _ordenada = np.polyfit(np.log10(x), np.log10(y), 1)
    return float(pendiente)
