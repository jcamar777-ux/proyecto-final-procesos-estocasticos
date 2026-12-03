# Proyecto final — Simulación de la carga de un servidor web
Procesos Estocásticos · Proceso de difusión (Ornstein–Uhlenbeck) + Monte Carlo

Decide cuántas réplicas del servidor necesita el portal de inscripciones durante los diez
minutos posteriores a la apertura de matrículas para que la probabilidad de saturación sea
menor del 5 %.

## Estructura

```
proyecto_final/
├── main.py                  # Orquesta todo (sin lógica matemática propia)
├── requirements.txt
├── src/
│   ├── config.py            # Todos los parámetros del enunciado (dataclasses inmutables)
│   ├── modelo.py            # m(t), Euler–Maruyama del OU, lambda(t) = m(t)·exp(X(t))
│   ├── estadistica.py       # IC de Wilson (4), IC normal (3), pendiente log-log
│   ├── verificacion.py      # Varianza estacionaria (Parte 1) y validación de Monte Carlo (Parte 2)
│   ├── saturacion.py        # Métricas de saturación, IC por c, regla de decisión, caso determinista
│   ├── sensibilidad.py      # Efecto de duplicar theta y sigma
│   ├── visualizacion.py     # Figuras (PNG 300 dpi + PDF vectorial)
│   └── reporte.py           # Tablas de consola, CSV y fragmento LaTeX
└── outputs/                 # Se genera al ejecutar
    ├── resultados.txt               # Toda la salida de consola
    ├── fig1_trayectorias.png/.pdf   # Figura 1 del reporte
    ├── fig2_validacion_montecarlo.png/.pdf   # Figura 2 del reporte
    ├── fig3_probabilidad_saturacion.png/.pdf # SOLO apoyo para el video
    ├── tabla_metricas.csv
    └── tabla_metricas.tex           # tabular listo para pegar en el reporte
```

## Instalación y ejecución

Solo se necesitan dos librerías (no hace falta scipy ni Jupyter):

```bash
pip install numpy matplotlib
python main.py
```

Ejecutar desde la carpeta raíz `proyecto_final/` (la que contiene `main.py`). Tarda unos
15 s en total; el 70 % es la validación, que simula 10^5 valores de X(600) con 6000 pasos cada uno.

## Reproducibilidad

La semilla fija está en `src/config.py` (`semilla = 2026`). A partir de ella se derivan cuatro
flujos de números aleatorios independientes (`SeedSequence.spawn`), uno por tarea, de modo que
cambiar una parte del código no altera los números de las demás. Dos ejecuciones consecutivas
producen archivos de resultados idénticos byte a byte.

> **Importante para el reporte:** los números del reporte deben ser los que imprime *tu*
> ejecución (`outputs/resultados.txt`), no copiados de otra máquina. Con la misma versión de
> NumPy los resultados son idénticos; entre versiones muy distintas de NumPy podrían diferir
> en las últimas cifras decimales.

## Dónde está cada requisito del enunciado

| Requisito | Módulo / función | Salida |
|---|---|---|
| Discretización de Euler–Maruyama, Δt = 0.1 s | `modelo.simular_ou` (deducción en el docstring del módulo) | — |
| Varianza de X(t) en t = 300 y 600 s con N = 1000 vs. σ²/(2θ), y comparación con √(2/N) | `verificacion.verificar_varianza` | `resultados.txt` |
| Cinco trayectorias de λ(t) sobre m(t) | `visualizacion.figura_trayectorias` | `fig1_trayectorias` |
| Efecto de duplicar θ y σ | `sensibilidad.analizar_sensibilidad` | `resultados.txt` (sección COMPLEMENTO) |
| Validación: P(X(600) > 0.2) con N = 10, …, 10^5, IC de Wilson, error, pendiente | `verificacion.validar_montecarlo` | `resultados.txt`, `fig2_validacion_montecarlo` |
| Saturación para c = 2, …, 7: indicador, tiempo, peticiones sobre el umbral, con IC 95 % | `saturacion.barrido_replicas` | `resultados.txt`, `tabla_metricas.csv/.tex` |
| Elegir el menor c con extremo superior de Wilson < 5 % | `saturacion.elegir_replicas` | `resultados.txt` |
| Comparación con el análisis determinista | `saturacion.replicas_deterministas`, `estadisticos_del_maximo` | `resultados.txt` |

## Decisiones de implementación (útiles para explicar en el video)

1. **Euler–Maruyama vectorizado entre trayectorias.** El bucle recorre los 6000 pasos de tiempo y
   en cada paso actualiza las N trayectorias a la vez; los pasos son secuenciales (cada uno
   depende del anterior) pero las trayectorias son independientes.
2. **Condición inicial estacionaria.** X₀ ~ N(0, σ²/(2θ)), tal como pide el modelo (1); por eso la
   varianza debe ser ≈ σ²/(2θ) en cualquier instante, y la verificación de la Parte 1 tiene sentido.
3. **Memoria acotada en la validación.** Para las 10^5 simulaciones de X(600) solo se conserva el
   valor final (`almacenar=False`); guardar las trayectorias completas ocuparía ≈ 5 GB.
4. **Números aleatorios comunes.** Las mismas 1000 trayectorias se usan para todos los valores de c.
   Así la comparación entre configuraciones es consistente (la probabilidad de saturación no puede
   subir al añadir réplicas por puro ruido de muestreo) y la simulación se hace una sola vez.
5. **Integrales con la regla del trapecio** sobre la malla de 0.1 s, tanto para el tiempo en
   saturación (integral del indicador) como para las peticiones sobre el umbral.
6. **Extremo inferior truncado en 0** en los IC normales del tiempo en saturación y de las
   peticiones sobre el umbral (variables no negativas). Solo cambia la presentación: la fórmula
   (3) puede dar un extremo negativo cuando la media es casi cero.
7. **Cuando todas las trayectorias dan 0** (c = 7), `s = 0` y el IC normal (3) degenera a [0, 0]:
   es exactamente la limitación del intervalo normal que el enunciado menciona, y la razón por la
   que la probabilidad usa Wilson.
8. **Sin scipy.** El valor exacto de P(X > 0.2) se calcula con `math.erfc`, lo que reduce las
   dependencias a numpy y matplotlib.

## Figuras y cuadro del reporte

El enunciado limita el reporte a dos páginas, dos figuras como máximo y prohíbe mostrar un mismo
resultado en cuadro y en figura. Por eso:

- **Cuadro:** `tabla_metricas.tex` (métricas por número de réplicas).
- **Figura 1:** `fig1_trayectorias` · **Figura 2:** `fig2_validacion_montecarlo`.
- `fig3_probabilidad_saturacion` repite datos del cuadro: úsala solo en el video.
