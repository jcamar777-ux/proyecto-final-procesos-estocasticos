"""
config.py
---------
Parámetros del modelo y de la simulación del proyecto final.

Todos los valores numéricos del enunciado viven aquí; el resto de los módulos
no contiene "números mágicos". Las clases son inmutables (frozen) para que un
parámetro no cambie por accidente durante la ejecución; para estudiar otro
escenario (por ejemplo, theta duplicado) se crea una copia con
`dataclasses.replace`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
CARPETA_SALIDAS = RAIZ_PROYECTO / "outputs"


@dataclass(frozen=True)
class ParametrosOU:
    """Ruido de Ornstein-Uhlenbeck:  dX_t = -theta X_t dt + sigma dB_t."""

    theta: float = 1.0 / 60.0  # velocidad de reversión a la media [1/s]
    sigma: float = 0.04        # intensidad del ruido [1/s^(1/2)]

    @property
    def varianza_estacionaria(self) -> float:
        """Var(X) en régimen estacionario: sigma^2 / (2 theta)."""
        return self.sigma ** 2 / (2.0 * self.theta)

    @property
    def desviacion_estacionaria(self) -> float:
        return math.sqrt(self.varianza_estacionaria)

    @property
    def tiempo_correlacion(self) -> float:
        """Escala de tiempo de la memoria del ruido, 1/theta [s]."""
        return 1.0 / self.theta


@dataclass(frozen=True)
class ParametrosTrafico:
    """Curva base  m(t) = base + amplitud * exp(-((t - t_pico)/ancho)^2)  [peticiones/s]."""

    base: float = 8.0
    amplitud: float = 17.0
    t_pico: float = 180.0
    ancho: float = 120.0


@dataclass(frozen=True)
class ParametrosServidor:
    """Capacidad de cada réplica y criterio de saturación."""

    capacidad_por_replica: float = 10.0  # peticiones/s
    uso_maximo: float = 0.8              # saturada por encima del 80 % de uso

    @property
    def umbral_por_replica(self) -> float:
        """Peticiones/s que una réplica atiende sin saturarse (8)."""
        return self.capacidad_por_replica * self.uso_maximo

    def umbral(self, c: int) -> float:
        """Umbral de saturación con c réplicas: 8c peticiones/s."""
        return c * self.umbral_por_replica


@dataclass(frozen=True)
class ParametrosSimulacion:
    """Parámetros numéricos de la simulación y del análisis estadístico."""

    # Discretización y horizonte
    dt: float = 0.1               # paso de Euler-Maruyama [s]
    horizonte: float = 600.0      # ventana de diez minutos [s]
    # Monte Carlo
    n_trayectorias: int = 1000
    semilla: int = 2026           # semilla fija: resultados reproducibles
    z: float = 1.96               # cuantil normal para el 95 %
    p_max_saturacion: float = 0.05
    valores_c: tuple = (2, 3, 4, 5, 6, 7)
    # Parte 1: verificación de la varianza
    instantes_varianza: tuple = (300.0, 600.0)
    # Parte 2: validación de Monte Carlo
    n_validacion: int = 100_000
    tamanos_muestra: tuple = (10, 100, 1_000, 10_000, 100_000)
    umbral_validacion: float = 0.2
    instante_validacion: float = 600.0


@dataclass(frozen=True)
class Configuracion:
    """Agrupa todos los parámetros para pasarlos juntos entre módulos."""

    ou: ParametrosOU = field(default_factory=ParametrosOU)
    trafico: ParametrosTrafico = field(default_factory=ParametrosTrafico)
    servidor: ParametrosServidor = field(default_factory=ParametrosServidor)
    sim: ParametrosSimulacion = field(default_factory=ParametrosSimulacion)
