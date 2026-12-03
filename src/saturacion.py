"""
saturacion.py
-------------
Evaluación de la saturación del servidor y decisión del número de réplicas.

Con c réplicas el sistema está saturado en cada instante en que lambda(t) > 8c.
Para cada trayectoria se registran tres métricas:

    1. si hubo saturación en algún momento de la ventana (indicador 0/1),
    2. el tiempo total en saturación [s],
    3. las peticiones por encima del umbral, integral de (lambda(t) - 8c)^+ dt.

Las integrales se aproximan con la regla del trapecio sobre la malla de simulación.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ParametrosServidor, ParametrosTrafico
from .estadistica import intervalo_media, intervalo_wilson
from .modelo import curva_base


@dataclass(frozen=True)
class ResultadoReplicas:
    """Estimaciones Monte Carlo con sus IC del 95 % para un número de réplicas c."""

    c: int
    umbral: float            # 8c [peticiones/s]
    n: int
    p_hat: float             # probabilidad de saturación (IC de Wilson)
    p_inf: float
    p_sup: float
    tiempo_medio: float      # tiempo en saturación [s] (IC normal)
    tiempo_inf: float
    tiempo_sup: float
    exceso_medio: float      # peticiones sobre el umbral [peticiones] (IC normal)
    exceso_inf: float
    exceso_sup: float


def _trapecio(y: np.ndarray, dt: float) -> np.ndarray:
    """Regla del trapecio a lo largo del último eje (el del tiempo)."""
    return dt * (y.sum(axis=-1) - 0.5 * (y[..., 0] + y[..., -1]))


def metricas_trayectorias(lam: np.ndarray, umbral: float, dt: float):
    """Las tres métricas para cada trayectoria (cada fila de `lam`)."""
    sobre_umbral = lam > umbral
    hubo_saturacion = sobre_umbral.any(axis=1)
    tiempo_saturado = _trapecio(sobre_umbral.astype(float), dt)
    exceso = _trapecio(np.maximum(lam - umbral, 0.0), dt)
    return hubo_saturacion, tiempo_saturado, exceso


def evaluar_replicas(
    lam: np.ndarray, c: int, servidor: ParametrosServidor, dt: float, z: float = 1.96
) -> ResultadoReplicas:
    """Estimación y IC del 95 % de las tres métricas para c réplicas."""
    umbral = servidor.umbral(c)
    hubo, tiempo, exceso = metricas_trayectorias(lam, umbral, dt)
    n = lam.shape[0]

    p_inf, p_sup = intervalo_wilson(int(hubo.sum()), n, z)
    t_media, t_inf, t_sup = intervalo_media(tiempo, z, truncar_en_cero=True)
    e_media, e_inf, e_sup = intervalo_media(exceso, z, truncar_en_cero=True)
    return ResultadoReplicas(
        c, umbral, n, float(hubo.mean()), p_inf, p_sup,
        t_media, t_inf, t_sup, e_media, e_inf, e_sup,
    )


def barrido_replicas(
    lam: np.ndarray, valores_c: tuple, servidor: ParametrosServidor, dt: float, z: float = 1.96
) -> list[ResultadoReplicas]:
    """Evalúa cada c con el MISMO conjunto de trayectorias (números aleatorios comunes).

    Usar las mismas trayectorias para todos los c hace que la comparación entre
    configuraciones sea consistente: P(saturación) no puede aumentar con c por
    puro ruido de muestreo.
    """
    return [evaluar_replicas(lam, c, servidor, dt, z) for c in valores_c]


def elegir_replicas(resultados: list[ResultadoReplicas], p_max: float) -> int | None:
    """Menor c cuyo EXTREMO SUPERIOR del intervalo de Wilson es menor que p_max."""
    for r in sorted(resultados, key=lambda r: r.c):
        if r.p_sup < p_max:
            return r.c
    return None


def replicas_deterministas(t: np.ndarray, trafico: ParametrosTrafico, servidor: ParametrosServidor):
    """Réplicas que recomendaría un análisis que ignora el ruido: solo el pico de m(t).

    Se necesita 8c >= max m(t), es decir c = ceil(pico / 8). Devuelve (c, pico).
    """
    pico = float(curva_base(t, trafico).max())
    return math.ceil(pico / servidor.umbral_por_replica), pico


def estadisticos_del_maximo(lam: np.ndarray, cuantil: float = 0.95) -> tuple[float, float]:
    """Media y cuantil del máximo de lambda(t) en la ventana, por trayectoria.

    P(saturación con c réplicas) = P(max_t lambda(t) > 8c): el cuantil 95 % del
    máximo es el umbral 8c que deja una probabilidad de saturación de 5 %.
    """
    maximos = lam.max(axis=1)
    return float(maximos.mean()), float(np.quantile(maximos, cuantil))
