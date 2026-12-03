"""
modelo.py
---------
Modelo físico del problema:

    lambda(t) = m(t) * exp(X(t)),      dX_t = -theta X_t dt + sigma dB_t

con m(t) la curva base de tráfico y X(t) un proceso de Ornstein-Uhlenbeck.

Discretización de Euler-Maruyama
--------------------------------
Sobre la malla t_k = k*dt, la ecuación diferencial estocástica se aproxima como

    X_{k+1} = X_k + (-theta X_k) dt + sigma (B_{k+1} - B_k)

y, como los incrementos brownianos son independientes con
B_{k+1} - B_k ~ N(0, dt), es decir sqrt(dt) * Z_k con Z_k ~ N(0, 1),

    X_{k+1} = (1 - theta dt) X_k + sigma sqrt(dt) Z_k.

La condición inicial se toma en régimen estacionario,
X_0 ~ N(0, sigma^2 / (2 theta)), de modo que X(t) conserva esa varianza
(salvo un sesgo de orden theta*dt/2, despreciable con dt = 0.1 s).
"""

from __future__ import annotations

import numpy as np

from .config import ParametrosOU, ParametrosTrafico


def malla_temporal(dt: float, horizonte: float) -> np.ndarray:
    """Instantes 0, dt, 2dt, ..., horizonte (incluye ambos extremos)."""
    n_pasos = int(round(horizonte / dt))
    return np.linspace(0.0, horizonte, n_pasos + 1)


def curva_base(t: np.ndarray, trafico: ParametrosTrafico) -> np.ndarray:
    """Curva determinista m(t) en peticiones/s (pico de 25 a los 180 s)."""
    return trafico.base + trafico.amplitud * np.exp(-((t - trafico.t_pico) / trafico.ancho) ** 2)


def simular_ou(
    n_trayectorias: int,
    ou: ParametrosOU,
    dt: float,
    horizonte: float,
    rng: np.random.Generator,
    almacenar: bool = True,
) -> np.ndarray:
    """Simula n trayectorias independientes del proceso OU con Euler-Maruyama.

    Parámetros
    ----------
    almacenar : bool
        True  -> devuelve la matriz completa de forma (n_trayectorias, n_pasos + 1).
        False -> devuelve solo X(horizonte), vector de longitud n_trayectorias.
                 Se usa en la validación de Monte Carlo, donde se necesitan 10^5
                 valores finales y guardar las trayectorias completas
                 ocuparía casi 5 GB sin necesidad.
    """
    n_pasos = int(round(horizonte / dt))
    factor = 1.0 - ou.theta * dt          # (1 - theta dt)
    amplitud = ou.sigma * np.sqrt(dt)      # sigma sqrt(dt)

    x = rng.normal(0.0, ou.desviacion_estacionaria, size=n_trayectorias)  # X_0 estacionario
    if almacenar:
        trayectorias = np.empty((n_trayectorias, n_pasos + 1))
        trayectorias[:, 0] = x

    for k in range(n_pasos):
        x = factor * x + amplitud * rng.standard_normal(n_trayectorias)
        if almacenar:
            trayectorias[:, k + 1] = x

    return trayectorias if almacenar else x


def tasa_peticiones(x: np.ndarray, t: np.ndarray, trafico: ParametrosTrafico) -> np.ndarray:
    """lambda(t) = m(t) exp(X(t)); la exponencial garantiza lambda > 0.

    `x` puede ser un vector (una trayectoria) o una matriz (trayectorias por fila).
    """
    return curva_base(t, trafico) * np.exp(x)
