"""
verificacion.py
---------------
Comprobaciones que justifican el uso del modelo y del método antes de tomar
la decisión sobre el número de réplicas:

    Parte 1 -> verificar_varianza   : Var(X(t)) simulada vs sigma^2/(2 theta).
    Parte 2 -> validar_montecarlo   : P(X(600) > 0.2) estimada por Monte Carlo
                                      vs el valor exacto de la normal estacionaria.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ParametrosOU
from .estadistica import intervalo_wilson, pendiente_loglog


# ---------------------------------------------------------------------------
# Parte 1: varianza estacionaria
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ResultadoVarianza:
    t: float
    var_muestral: float
    var_teorica: float
    error_relativo: float
    tolerancia: float   # error relativo esperado de una varianza muestral: sqrt(2/N)

    @property
    def razon(self) -> float:
        """|error relativo| medido en unidades de la tolerancia sqrt(2/N)."""
        return abs(self.error_relativo) / self.tolerancia


def verificar_varianza(
    trayectorias: np.ndarray, t: np.ndarray, ou: ParametrosOU, instantes: tuple
) -> list[ResultadoVarianza]:
    """Varianza muestral de X(t) entre trayectorias, en cada instante pedido."""
    n = trayectorias.shape[0]
    tolerancia = math.sqrt(2.0 / n)
    resultados = []
    for instante in instantes:
        k = int(np.argmin(np.abs(t - instante)))        # índice de la malla más cercano
        var_muestral = float(trayectorias[:, k].var(ddof=1))
        error = (var_muestral - ou.varianza_estacionaria) / ou.varianza_estacionaria
        resultados.append(
            ResultadoVarianza(float(t[k]), var_muestral, ou.varianza_estacionaria, error, tolerancia)
        )
    return resultados


# ---------------------------------------------------------------------------
# Parte 2: validación de Monte Carlo en un caso con respuesta conocida
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FilaValidacion:
    n: int
    p_hat: float
    p_inf: float
    p_sup: float
    error_abs: float

    @property
    def semiamplitud(self) -> float:
        return 0.5 * (self.p_sup - self.p_inf)


@dataclass(frozen=True)
class ResultadoValidacion:
    p_exacta: float
    filas: list
    pendiente_error: float          # pendiente log-log del error absoluto
    pendiente_semiamplitud: float   # pendiente log-log de la semiamplitud del IC

    def p_en_intervalo(self, fila: FilaValidacion) -> bool:
        return fila.p_inf <= self.p_exacta <= fila.p_sup


def probabilidad_exacta_cola(umbral: float, ou: ParametrosOU) -> float:
    """P(X > umbral) con X ~ N(0, sigma^2/(2 theta)), distribución estacionaria del OU.

    Se calcula con la función de error complementaria:  P = 0.5 erfc(u / (s sqrt 2)).
    """
    return 0.5 * math.erfc(umbral / (ou.desviacion_estacionaria * math.sqrt(2.0)))


def validar_montecarlo(
    x_final: np.ndarray, ou: ParametrosOU, umbral: float, tamanos: tuple, z: float
) -> ResultadoValidacion:
    """Estima P(X > umbral) con los primeros N valores de `x_final`, para cada N."""
    p_exacta = probabilidad_exacta_cola(umbral, ou)
    filas = []
    for n in tamanos:
        exitos = int(np.count_nonzero(x_final[:n] > umbral))
        p_inf, p_sup = intervalo_wilson(exitos, n, z)
        p_hat = exitos / n
        filas.append(FilaValidacion(n, p_hat, p_inf, p_sup, abs(p_hat - p_exacta)))

    ns = np.array([f.n for f in filas], dtype=float)
    pendiente_error = pendiente_loglog(ns, np.array([f.error_abs for f in filas]))
    pendiente_semi = pendiente_loglog(ns, np.array([f.semiamplitud for f in filas]))
    return ResultadoValidacion(p_exacta, filas, pendiente_error, pendiente_semi)
