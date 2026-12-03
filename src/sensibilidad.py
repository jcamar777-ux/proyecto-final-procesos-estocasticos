"""
sensibilidad.py
---------------
Respaldo numérico para la pregunta "¿qué ocurre si se duplica theta o sigma?".

Para cada escenario se reporta la desviación estacionaria del ruido, su tiempo
de correlación y la probabilidad de saturación con los números de réplicas de
interés. El escenario base reutiliza las trayectorias ya simuladas en la
Parte 2; los otros dos se simulan con flujos de números aleatorios propios.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .config import Configuracion
from .modelo import malla_temporal, simular_ou, tasa_peticiones
from .saturacion import ResultadoReplicas, evaluar_replicas


@dataclass(frozen=True)
class FilaSensibilidad:
    escenario: str
    theta: float
    sigma: float
    desviacion_estacionaria: float
    tiempo_correlacion: float
    resultados: tuple  # ResultadoReplicas, uno por cada c evaluado


def _fila(nombre: str, ou, lam: np.ndarray, cfg: Configuracion, valores_c: tuple) -> FilaSensibilidad:
    resultados = tuple(
        evaluar_replicas(lam, c, cfg.servidor, cfg.sim.dt, cfg.sim.z) for c in valores_c
    )
    return FilaSensibilidad(
        nombre, ou.theta, ou.sigma, ou.desviacion_estacionaria, ou.tiempo_correlacion, resultados
    )


def analizar_sensibilidad(
    lam_base: np.ndarray,
    cfg: Configuracion,
    valores_c: tuple,
    rng_theta: np.random.Generator,
    rng_sigma: np.random.Generator,
) -> list[FilaSensibilidad]:
    """Escenarios: base, theta x 2 y sigma x 2."""
    sim, ou = cfg.sim, cfg.ou
    t = malla_temporal(sim.dt, sim.horizonte)

    filas = [_fila("Base", ou, lam_base, cfg, valores_c)]
    escenarios = (
        ("theta x 2", replace(ou, theta=2.0 * ou.theta), rng_theta),
        ("sigma x 2", replace(ou, sigma=2.0 * ou.sigma), rng_sigma),
    )
    for nombre, ou_modificado, rng in escenarios:
        x = simular_ou(sim.n_trayectorias, ou_modificado, sim.dt, sim.horizonte, rng)
        lam = tasa_peticiones(x, t, cfg.trafico)
        filas.append(_fila(nombre, ou_modificado, lam, cfg, valores_c))
    return filas
