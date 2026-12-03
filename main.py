"""
main.py
-------
Proyecto final - Procesos Estocásticos
Simulación de la carga de un servidor web: proceso de difusión y Monte Carlo.

Este script solo ORQUESTA: la lógica vive en los módulos de `src/`.

    src/config.py        parámetros del enunciado
    src/modelo.py        m(t), Euler-Maruyama del OU, lambda(t)
    src/estadistica.py   intervalos de confianza y ajuste log-log
    src/verificacion.py  varianza estacionaria y validación de Monte Carlo
    src/saturacion.py    métricas de saturación y decisión del número de réplicas
    src/sensibilidad.py  efecto de duplicar theta y sigma
    src/visualizacion.py figuras
    src/reporte.py       tablas, CSV y LaTeX

Ejecutar desde la raíz del proyecto:   python main.py
Con la semilla fija de src/config.py los resultados son reproducibles.
"""

import sys

import numpy as np

from src import modelo, reporte, saturacion, sensibilidad, verificacion
from src import visualizacion as viz
from src.config import CARPETA_SALIDAS, Configuracion
from src.reporte import Registro, separador

# Evita errores de codificación con símbolos (θ, σ, λ) en consolas de Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass


def parte1_trafico(cfg: Configuracion, log: Registro, rng: np.random.Generator):
    """Parte 1: simula el tráfico y verifica la varianza estacionaria del ruido."""
    separador(log, "PARTE 1: el tráfico como proceso de difusión")
    ou, sim = cfg.ou, cfg.sim

    log(f"theta = {ou.theta:.5f} 1/s (1/theta = {ou.tiempo_correlacion:.0f} s) ; sigma = {ou.sigma}")
    log(f"Varianza estacionaria teórica sigma^2/(2 theta) = {ou.varianza_estacionaria:.6f} "
        f"(desviación {ou.desviacion_estacionaria:.4f})")
    log(f"Euler-Maruyama: dt = {sim.dt} s, {int(round(sim.horizonte / sim.dt))} pasos, "
        f"N = {sim.n_trayectorias} trayectorias, semilla = {sim.semilla}")
    log()

    t = modelo.malla_temporal(sim.dt, sim.horizonte)
    x = modelo.simular_ou(sim.n_trayectorias, ou, sim.dt, sim.horizonte, rng)
    lam = modelo.tasa_peticiones(x, t, cfg.trafico)

    resultados = verificacion.verificar_varianza(x, t, ou, sim.instantes_varianza)
    reporte.imprimir_varianza(log, resultados, sim.n_trayectorias)
    return t, lam


def parte2_validacion(cfg: Configuracion, log: Registro, rng: np.random.Generator):
    """Parte 2 (validación): Monte Carlo en un caso con respuesta exacta conocida."""
    separador(log, "PARTE 2a: validación de Monte Carlo con respuesta conocida")
    sim = cfg.sim
    log(f"Simulando {sim.n_validacion:,} valores de X({sim.instante_validacion:.0f}) "
        f"(Euler-Maruyama, unos 10-15 s)...")
    x_final = modelo.simular_ou(
        sim.n_validacion, cfg.ou, sim.dt, sim.instante_validacion, rng, almacenar=False
    )
    log(f"Varianza muestral de los {sim.n_validacion:,} valores: {x_final.var(ddof=1):.6f} "
        f"(teórica {cfg.ou.varianza_estacionaria:.6f})")
    log()

    resultado = verificacion.validar_montecarlo(
        x_final, cfg.ou, sim.umbral_validacion, sim.tamanos_muestra, sim.z
    )
    reporte.imprimir_validacion(log, resultado, sim.umbral_validacion)
    return resultado


def parte2_saturacion(cfg: Configuracion, log: Registro, t: np.ndarray, lam: np.ndarray):
    """Parte 2 (decisión): métricas de saturación para c = 2..7 y elección de c."""
    separador(log, "PARTE 2b: saturación del servidor y número de réplicas")
    sim, servidor = cfg.sim, cfg.servidor

    log(f"Cada réplica atiende hasta {servidor.umbral_por_replica:g} peticiones/s sin saturarse; "
        f"saturación si lambda(t) > 8c. N = {sim.n_trayectorias} trayectorias (las mismas para todo c).")
    log()
    resultados = saturacion.barrido_replicas(lam, sim.valores_c, servidor, sim.dt, sim.z)
    reporte.imprimir_tabla_replicas(log, resultados)

    c_rec = saturacion.elegir_replicas(resultados, sim.p_max_saturacion)
    c_det, pico = saturacion.replicas_deterministas(t, cfg.trafico, servidor)

    log()
    log(f"Regla: menor c con extremo superior de Wilson < {sim.p_max_saturacion:.0%}.")
    if c_rec is None:
        log("  Ningún c del rango cumple la regla: ampliar `valores_c` en src/config.py.")
    else:
        r = next(r for r in resultados if r.c == c_rec)
        log(f"  >>> c recomendado (Monte Carlo) = {c_rec}: P(saturación) = {r.p_hat:.3f}, "
            f"extremo superior de Wilson = {r.p_sup:.3f}")

    log()
    log("Comparación con el análisis determinista (ignora el ruido):")
    r_det = next((r for r in resultados if r.c == c_det), None)
    log(f"  Pico de m(t) = {pico:.1f} peticiones/s -> c = ceil({pico:.1f}/8) = {c_det}  "
        f"(uso en el pico: {pico / (10 * c_det):.1%})")
    if r_det is not None:
        log(f"  Con c = {c_det}, Monte Carlo estima P(saturación) = {r_det.p_hat:.3f} "
            f"[{r_det.p_inf:.3f}, {r_det.p_sup:.3f}]")
    media_max, q95_max = saturacion.estadisticos_del_maximo(lam)
    log(f"  Máximo de lambda(t) por trayectoria: media = {media_max:.1f}, cuantil 95 % = {q95_max:.1f} "
        f"peticiones/s (el determinista solo ve {pico:.1f}); 8c debe superar ese cuantil.")
    return resultados, c_rec, c_det


def complemento_sensibilidad(cfg, log, lam, c_det, c_rec, rng_theta, rng_sigma):
    """Complemento de la Parte 1: efecto de duplicar theta y de duplicar sigma."""
    separador(log, "COMPLEMENTO: efecto de duplicar theta y sigma")
    valores_c = tuple(sorted({c for c in (c_det, c_rec) if c is not None}))
    filas = sensibilidad.analizar_sensibilidad(lam, cfg, valores_c, rng_theta, rng_sigma)
    reporte.imprimir_sensibilidad(log, filas)


def generar_figuras_y_tablas(cfg, log, t, lam, validacion, resultados, c_rec, c_det):
    """Guarda las figuras, el CSV y el fragmento LaTeX en outputs/."""
    separador(log, "ARCHIVOS GENERADOS")
    m = modelo.curva_base(t, cfg.trafico)
    umbrales = {c: cfg.servidor.umbral(c) for c in sorted({c_det, c_rec} - {None})}

    figuras = [
        ("fig1_trayectorias", viz.figura_trayectorias(t, m, lam, umbrales)),
        ("fig2_validacion_montecarlo", viz.figura_validacion(validacion, cfg.sim.z)),
        ("fig3_probabilidad_saturacion (solo video)",
         viz.figura_probabilidad_saturacion(resultados, cfg.sim.p_max_saturacion, c_det, c_rec)),
    ]
    for nombre, fig in figuras:
        nombre_archivo = nombre.split(" ")[0]
        viz.guardar_figura(fig, nombre_archivo)
        log(f"  outputs/{nombre_archivo}.png / .pdf" + ("  (apoyo para el video, no va en el reporte)" if "video" in nombre else ""))

    reporte.guardar_csv(resultados, CARPETA_SALIDAS / "tabla_metricas.csv")
    reporte.guardar_latex(resultados, CARPETA_SALIDAS / "tabla_metricas.tex")
    log("  outputs/tabla_metricas.csv  y  outputs/tabla_metricas.tex (fragmento LaTeX para el reporte)")


def main() -> None:
    cfg = Configuracion()
    log = Registro()

    # Un flujo de números aleatorios independiente por tarea, derivado de una sola semilla.
    flujos = np.random.SeedSequence(cfg.sim.semilla).spawn(4)
    rng_trayectorias, rng_validacion, rng_theta, rng_sigma = (np.random.default_rng(s) for s in flujos)

    t, lam = parte1_trafico(cfg, log, rng_trayectorias)
    validacion = parte2_validacion(cfg, log, rng_validacion)
    resultados, c_rec, c_det = parte2_saturacion(cfg, log, t, lam)
    complemento_sensibilidad(cfg, log, lam, c_det, c_rec, rng_theta, rng_sigma)
    generar_figuras_y_tablas(cfg, log, t, lam, validacion, resultados, c_rec, c_det)

    log.guardar(CARPETA_SALIDAS / "resultados.txt")
    log()
    log("Ejecución finalizada. Resultados completos en outputs/resultados.txt")


if __name__ == "__main__":
    main()
