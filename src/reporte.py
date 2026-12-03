"""
reporte.py
----------
Todo lo relacionado con presentar resultados en texto:

    - Registro            : imprime en consola Y guarda lo impreso en un archivo.
    - imprimir_*          : tablas formateadas para la consola.
    - guardar_csv / guardar_latex : cuadro de métricas para el reporte.
"""

from __future__ import annotations

import csv
from pathlib import Path


class Registro:
    """Imprime en consola y conserva cada línea para guardarla en outputs/resultados.txt."""

    def __init__(self) -> None:
        self._lineas: list = []

    def __call__(self, texto: str = "") -> None:
        print(texto)
        self._lineas.append(texto)

    def guardar(self, ruta: Path) -> None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        Path(ruta).write_text("\n".join(self._lineas) + "\n", encoding="utf-8")


def _decimales(valor: float) -> int:
    """Decimales necesarios para mostrar al menos dos cifras significativas de `valor`."""
    if valor >= 100:
        return 0
    if valor >= 10:
        return 1
    if valor >= 1:
        return 2
    return 3 if valor > 0 else 1


def separador(log: Registro, titulo: str) -> None:
    log()
    log("=" * 78)
    log(titulo)
    log("=" * 78)


# ---------------------------------------------------------------------------
# Parte 1
# ---------------------------------------------------------------------------
def imprimir_varianza(log: Registro, resultados: list, n: int) -> None:
    log(f"Varianza muestral de X(t) entre N = {n} trayectorias vs sigma^2/(2 theta):")
    log(f"{'t [s]':>8} {'Var muestral':>14} {'Var teórica':>13} {'Error rel.':>11} {'sqrt(2/N)':>10} {'|err|/tol':>10}")
    for r in resultados:
        log(f"{r.t:>8.0f} {r.var_muestral:>14.6f} {r.var_teorica:>13.6f} "
            f"{r.error_relativo:>+11.2%} {r.tolerancia:>10.2%} {r.razon:>10.2f}")
    log("  (un |err|/tol de hasta ~2 es compatible con la variabilidad de una varianza muestral)")


# ---------------------------------------------------------------------------
# Parte 2: validación
# ---------------------------------------------------------------------------
def imprimir_validacion(log: Registro, resultado, umbral: float) -> None:
    log(f"Validación: P(X(600) > {umbral}) con X ~ N(0, sigma^2/(2 theta)); valor exacto p = {resultado.p_exacta:.6f}")
    log(f"{'N':>8} {'p_hat':>9} {'IC Wilson 95 %':>22} {'Semiamplitud':>13} {'|p_hat - p|':>12} {'p en IC':>8}")
    for f in resultado.filas:
        dentro = "sí" if resultado.p_en_intervalo(f) else "NO"
        log(f"{f.n:>8d} {f.p_hat:>9.5f} {'[%.5f, %.5f]' % (f.p_inf, f.p_sup):>22} "
            f"{f.semiamplitud:>13.5f} {f.error_abs:>12.5f} {dentro:>8}")
    log(f"Pendiente log-log: error absoluto = {resultado.pendiente_error:+.3f} ; "
        f"semiamplitud = {resultado.pendiente_semiamplitud:+.3f} ; teórica = -0.500")


# ---------------------------------------------------------------------------
# Parte 2: saturación
# ---------------------------------------------------------------------------
def imprimir_tabla_replicas(log: Registro, resultados: list) -> None:
    log(f"{'c':>2} {'umbral':>7} | {'P(saturación)  [IC Wilson 95 %]':^34} | "
        f"{'Tiempo saturado [s]  [IC 95 %]':^34} | {'Peticiones sobre umbral  [IC 95 %]':^36}")
    for r in resultados:
        p = f"{r.p_hat:.3f}  [{r.p_inf:.3f}, {r.p_sup:.3f}]"
        t = f"{r.tiempo_medio:.1f}  [{r.tiempo_inf:.1f}, {r.tiempo_sup:.1f}]"
        e = f"{r.exceso_medio:.1f}  [{r.exceso_inf:.1f}, {r.exceso_sup:.1f}]"
        log(f"{r.c:>2} {r.umbral:>7.0f} | {p:^34} | {t:^34} | {e:^36}")


def imprimir_sensibilidad(log: Registro, filas: list) -> None:
    valores_c = [r.c for r in filas[0].resultados]
    cabecera = "".join(f"{'P(sat), c=' + str(c):>26}" for c in valores_c)
    log(f"{'Escenario':<10} {'theta':>8} {'sigma':>6} {'DE(X)':>7} {'1/theta [s]':>12}{cabecera}")
    for f in filas:
        celdas = "".join(
            f"{'%.3f [%.3f, %.3f]' % (r.p_hat, r.p_inf, r.p_sup):>26}" for r in f.resultados
        )
        log(f"{f.escenario:<10} {f.theta:>8.5f} {f.sigma:>6.3f} {f.desviacion_estacionaria:>7.3f} "
            f"{f.tiempo_correlacion:>12.1f}{celdas}")


# ---------------------------------------------------------------------------
# Exportación del cuadro de métricas
# ---------------------------------------------------------------------------
def guardar_csv(resultados: list, ruta: Path) -> None:
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["c", "umbral_pet_s", "n", "p_sat", "p_inf", "p_sup",
                    "tiempo_s", "tiempo_inf", "tiempo_sup",
                    "exceso_pet", "exceso_inf", "exceso_sup"])
        for r in resultados:
            w.writerow([r.c, r.umbral, r.n, f"{r.p_hat:.4f}", f"{r.p_inf:.4f}", f"{r.p_sup:.4f}",
                        f"{r.tiempo_medio:.2f}", f"{r.tiempo_inf:.2f}", f"{r.tiempo_sup:.2f}",
                        f"{r.exceso_medio:.2f}", f"{r.exceso_inf:.2f}", f"{r.exceso_sup:.2f}"])


def guardar_latex(resultados: list, ruta: Path) -> None:
    """Escribe un `tabular` (booktabs) listo para pegar dentro de \\begin{table}...\\end{table}."""
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    lineas = [
        "% Requiere \\usepackage{booktabs}. Pegar dentro de un entorno table con su \\caption y \\label.",
        "\\begin{tabular}{rccc}",
        "\\toprule",
        "$c$ & $\\hat p$ [IC Wilson 95\\,\\%] & Tiempo saturado (s) [IC 95\\,\\%] & "
        "Peticiones sobre el umbral [IC 95\\,\\%] \\\\",
        "\\midrule",
    ]
    for r in resultados:
        dt, de = _decimales(r.tiempo_medio), _decimales(r.exceso_medio)
        lineas.append(
            f"{r.c} & {r.p_hat:.3f} [{r.p_inf:.3f}, {r.p_sup:.3f}] & "
            f"{r.tiempo_medio:.{dt}f} [{r.tiempo_inf:.{dt}f}, {r.tiempo_sup:.{dt}f}] & "
            f"{r.exceso_medio:.{de}f} [{r.exceso_inf:.{de}f}, {r.exceso_sup:.{de}f}] \\\\"
        )
    lineas += ["\\bottomrule", "\\end{tabular}"]
    Path(ruta).write_text("\n".join(lineas) + "\n", encoding="utf-8")
