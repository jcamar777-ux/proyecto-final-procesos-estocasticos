"""
visualizacion.py
----------------
Figuras del proyecto. Se guardan sin abrir ventanas (backend "Agg") en PNG y en
PDF vectorial (este último es el recomendable para incluir en LaTeX).

    figura_trayectorias            -> Figura 1 del reporte
    figura_validacion              -> Figura 2 del reporte
    figura_probabilidad_saturacion -> solo apoyo para el video: sus datos ya
                                      están en el cuadro del reporte y el enunciado
                                      prohíbe presentar un mismo resultado en
                                      cuadro y en figura.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # sin interfaz gráfica: solo guardar archivos
import matplotlib.pyplot as plt
import numpy as np

from .config import CARPETA_SALIDAS

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
TAMANO_FIGURA = (6.4, 3.4)  # pulgadas: cabe en una columna ancha de un reporte de 2 páginas


def guardar_figura(fig: plt.Figure, nombre: str) -> list:
    """Guarda `nombre`.png (300 dpi) y `nombre`.pdf en outputs/; devuelve las rutas."""
    CARPETA_SALIDAS.mkdir(parents=True, exist_ok=True)
    rutas = []
    for extension, opciones in (("png", {"dpi": 300}), ("pdf", {})):
        ruta = CARPETA_SALIDAS / f"{nombre}.{extension}"
        fig.savefig(ruta, bbox_inches="tight", **opciones)
        rutas.append(ruta)
    plt.close(fig)
    return rutas


def figura_trayectorias(
    t: np.ndarray, m: np.ndarray, lam: np.ndarray, umbrales: dict, n_mostrar: int = 5
) -> plt.Figure:
    """Cinco trayectorias de lambda(t) sobre la curva base m(t).

    `umbrales` es un dict {c: 8c} con las líneas horizontales de saturación a dibujar.
    """
    fig, ax = plt.subplots(figsize=TAMANO_FIGURA)
    for i in range(n_mostrar):
        ax.plot(t, lam[i], lw=0.9, alpha=0.8,
                label=r"Trayectorias de $\lambda(t)$" if i == 0 else None)
    ax.plot(t, m, color="black", lw=2.2, label=r"Curva base $m(t)$")

    estilos = ("--", ":", "-.")
    for (c, umbral), estilo in zip(umbrales.items(), estilos):
        ax.axhline(umbral, color="crimson", ls=estilo, lw=1.2, label=f"Umbral de saturación, $c={c}$ ({umbral:g} pet./s)")

    ax.set_xlabel("Tiempo desde la apertura de matrículas (s)")
    ax.set_ylabel(r"Tasa de peticiones $\lambda(t)$ (peticiones/s)")
    ax.set_xlim(0, t[-1])
    # Leyenda entre las líneas de umbral (zona vacía de la derecha), sin taparlas
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(0.995, 0.93), framealpha=0.9)
    return fig


def figura_validacion(
    resultado, z: float = 1.96
) -> plt.Figure:
    """Error absoluto y semiamplitud del IC de Wilson frente a N, en escala log-log."""
    filas = resultado.filas
    n = np.array([f.n for f in filas], dtype=float)
    error = np.array([f.error_abs for f in filas])
    semiamplitud = np.array([f.semiamplitud for f in filas])
    p = resultado.p_exacta
    referencia = np.sqrt(p * (1.0 - p)) / np.sqrt(n)  # error estándar de p_hat: proporcional a 1/sqrt(N)

    menos = lambda v: f"{v:.2f}".replace("-", "\u2212")  # signo menos tipográfico, igual en todas las etiquetas
    fig, ax = plt.subplots(figsize=TAMANO_FIGURA)
    ax.loglog(n, error, "o-", label=rf"Error absoluto $|\hat p_N - p|$ (pendiente {menos(resultado.pendiente_error)})")
    ax.loglog(n, semiamplitud, "s-",
              label=f"Semiamplitud del IC de Wilson (pendiente {menos(resultado.pendiente_semiamplitud)})")
    ax.loglog(n, referencia, "k--", label="Referencia $\\propto 1/\\sqrt{N}$ (pendiente \u22120.50)")
    ax.set_xlabel("Número de simulaciones $N$ (adimensional)")
    ax.set_ylabel("Error o semiamplitud (probabilidad, adimensional)")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)
    return fig


def figura_probabilidad_saturacion(resultados: list, p_max: float, c_det: int, c_rec: int | None) -> plt.Figure:
    """Probabilidad de saturación vs número de réplicas, con IC de Wilson (apoyo para el video)."""
    cs = [r.c for r in resultados]
    p = np.array([r.p_hat for r in resultados])
    err_inf = p - np.array([r.p_inf for r in resultados])
    err_sup = np.array([r.p_sup for r in resultados]) - p

    fig, ax = plt.subplots(figsize=TAMANO_FIGURA)
    ax.errorbar(cs, p, yerr=[err_inf, err_sup], fmt="o-", capsize=3, label="Estimación e IC de Wilson 95 %")
    ax.axhline(p_max, color="crimson", ls="--", label=f"Límite {p_max:.0%}")
    ax.axvline(c_det, color="gray", ls=":", label=f"Análisis determinista ($c={c_det}$)")
    if c_rec is not None:
        ax.axvline(c_rec, color="green", ls="-.", label=f"Recomendado con Monte Carlo ($c={c_rec}$)")
    ax.set_xlabel("Número de réplicas $c$")
    ax.set_ylabel("Probabilidad de saturación (adimensional)")
    ax.set_xticks(cs)
    ax.legend(fontsize=7)
    return fig
