"""Figuras del informe. Un color fijo por algoritmo; referencias en gris."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from .algoritmos import ALGORITMOS, NOMBRES
from .entorno import CLIMAS, RiegoEnv
from .experimentos import media_ic95

COLOR = {"sarsa": "#257de0", "expected_sarsa": "#f47230",
         "q_learning": "#00b894", "double_q": "#f2a600"}
MARCADOR = {"sarsa": "o", "expected_sarsa": "s", "q_learning": "^", "double_q": "D"}
RIEGO = ["#84b9f3", "#2370cd", "#0e3d7e"]   # rampa ordinal: 0, 1, 2 unidades
SIN_VISITA = "#e7e7e7"
TINTA, GRIS, REJILLA = "#191919", "#666666", "#e7e7e7"


def estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "figure.facecolor": "white",
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GRIS, "axes.titlecolor": TINTA,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": GRIS, "ytick.color": GRIS, "lines.linewidth": 2,
        "legend.frameon": False, "font.size": 10,
    })


def _leyenda(fig, ejes) -> None:
    manijas, etiquetas = ejes.get_legend_handles_labels()
    fig.legend(manijas, etiquetas, loc="upper center", ncol=len(etiquetas),
               bbox_to_anchor=(0.5, 0.0))


def linea_referencia(eje, y: float, texto: str, a_la_derecha: bool = False) -> None:
    eje.axhline(y, color=GRIS, linewidth=1)
    eje.annotate(f"{texto}: {y:.2f}", xy=(0.99 if a_la_derecha else 0.01, y),
                 xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                 ha="right" if a_la_derecha else "left", color=GRIS, fontsize=9)


def _banda(eje, x, matriz: np.ndarray, algoritmo: str) -> None:
    resumen = np.array([media_ic95(columna) for columna in matriz.T])
    media, ic = resumen[:, 0], resumen[:, 1]
    eje.plot(x, media, color=COLOR[algoritmo], label=NOMBRES[algoritmo])
    eje.fill_between(x, media - ic, media + ic, color=COLOR[algoritmo], alpha=0.12, linewidth=0)


def curvas_entrenamiento(resultados: list[dict]):
    """Rendimiento CON exploracion mientras se aprende (media e IC95 entre semillas)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    for algoritmo in ALGORITMOS:
        grupo = [r for r in resultados if r["algoritmo"] == algoritmo]
        x = np.array(grupo[0]["curva"]["episodios"]) / 1000
        _banda(a, x, np.array([r["curva"]["retorno"] for r in grupo]), algoritmo)
        _banda(b, x, 100 * np.array([r["curva"]["muerte"] for r in grupo]), algoritmo)
    a.set(title="Retorno por episodio al entrenar", xlabel="episodios (miles)", ylabel="retorno medio")
    b.set(title="Cultivos marchitos al entrenar", xlabel="episodios (miles)", ylabel="% de episodios")
    _leyenda(fig, a)
    fig.tight_layout()
    return fig


def curvas_evaluacion(resultados: list[dict], v_optimo: float, v_umbral: float):
    """Politica objetivo evaluada de forma exacta y error de la estimacion de Q."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    for algoritmo in ALGORITMOS:
        grupo = [r for r in resultados if r["algoritmo"] == algoritmo]
        x = np.array([e["episodio"] for e in grupo[0]["evaluaciones"]]) / 1000
        _banda(a, x, np.array([[e["v_greedy"] for e in r["evaluaciones"]] for r in grupo]), algoritmo)
        _banda(b, x, np.array([[e["sesgo"] for e in r["evaluaciones"]] for r in grupo]), algoritmo)
    linea_referencia(a, v_optimo, "óptimo", True)
    linea_referencia(a, v_umbral, "umbral", True)
    a.set(title="Valor exacto de la política greedy", xlabel="episodios (miles)", ylabel="V(inicio)")
    b.axhline(0, color=GRIS, linewidth=1)
    b.set(title="Estimado por Q menos valor real", xlabel="episodios (miles)",
          ylabel="diferencia en el inicio")
    _leyenda(fig, a)
    fig.tight_layout()
    return fig


def puntos_por_variante(resumen, metricas: list[tuple[str, str]], orden: list[str],
                        etiqueta_x: str):
    """Un panel por metrica: variantes en x, un punto con IC95 por algoritmo."""
    fig, ejes = plt.subplots(1, len(metricas), figsize=(11 if len(metricas) > 1 else 7, 3.8),
                             squeeze=False)
    for eje, (columna, titulo) in zip(ejes[0], metricas):
        for i, algoritmo in enumerate(ALGORITMOS):
            filas = resumen[resumen.algoritmo == algoritmo].set_index("variante").loc[orden]
            x = np.arange(len(orden)) + (i - 1.5) * 0.17
            eje.errorbar(x, filas[columna], yerr=filas[f"{columna}_ic"], color=COLOR[algoritmo],
                         marker=MARCADOR[algoritmo], markersize=7, linestyle="none",
                         elinewidth=2, label=NOMBRES[algoritmo])
        eje.set_xticks(range(len(orden)), orden)
        eje.set(title=titulo, xlabel=etiqueta_x)
        eje.grid(axis="x", visible=False)
    _leyenda(fig, ejes[0][0])
    fig.tight_layout()
    return fig


def mapas_politica(env: RiegoEnv, politicas: dict[str, list[int]], dias: list[int], clima: int,
                   alcanzable: np.ndarray):
    """Unidades de riego segun humedad (filas) y agua disponible (columnas).

    ``alcanzable`` marca los estados que se pueden visitar desde el inicio; los
    demas se pintan en gris para no confundirlos con una decision aprendida.
    """
    p = env.p
    cmap, norma = ListedColormap(RIEGO), BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)
    cmap.set_bad(SIN_VISITA)
    fig, ejes = plt.subplots(len(dias), len(politicas), squeeze=False, sharex=True, sharey=True,
                             figsize=(2.3 * len(politicas), 1.9 * len(dias)))
    for i, dia in enumerate(dias):
        for j, (nombre, acciones) in enumerate(politicas.items()):
            indices = np.array([[env.codificar(dia, h, w, clima)
                                 for w in range(p.agua_inicial + 1)]
                                for h in range(1, p.humedad_max + 1)])
            malla = np.ma.masked_array(np.asarray(acciones)[indices], mask=~alcanzable[indices])
            eje = ejes[i][j]
            eje.imshow(malla, origin="lower", cmap=cmap, norm=norma, aspect="auto",
                       extent=(-0.5, p.agua_inicial + 0.5, 0.5, p.humedad_max + 0.5))
            eje.grid(False)
            if i == 0:
                eje.set_title(nombre, fontsize=10)
            if j == 0:
                eje.set_ylabel(f"día {dia + 1}\nhumedad")
            if i == len(dias) - 1:
                eje.set_xlabel("agua disponible")
    manijas = [Patch(color=c, label=f"regar {a}") for a, c in enumerate(RIEGO)]
    manijas.append(Patch(color=SIN_VISITA, label="estado inalcanzable"))
    fig.legend(handles=manijas, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Políticas con clima {CLIMAS[clima]}", color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def simular_temporada(env: RiegoEnv, acciones: list[int], semilla: int) -> dict:
    estado, _ = env.reset(seed=semilla)
    humedad, riego, clima, terminado = [env.p.humedad_inicial], [], [], False
    while not terminado:
        estado, _, terminado, _, info = env.step(acciones[estado])
        humedad.append(info["humedad"])
        riego.append(info["riego"])
        clima.append(info["clima"])
    return {"humedad": humedad, "riego": riego, "clima": clima, "marchito": info["marchito"]}


def temporada(env: RiegoEnv, politicas: dict[str, list[int]], semilla: int):
    """Misma secuencia de clima para todas las politicas (misma semilla)."""
    fig, ejes = plt.subplots(len(politicas), 1, figsize=(10, 1.9 * len(politicas)), sharex=True,
                             squeeze=False)
    minimo, maximo = env.p.banda_optima
    climas: list[int] = []
    for eje, (nombre, acciones) in zip(ejes[:, 0], politicas.items()):
        t = simular_temporada(env, acciones, semilla)
        climas = max(climas, t["clima"], key=len)  # la trayectoria mas larga rotula el eje
        dias = np.arange(1, len(t["riego"]) + 1)
        eje.axhspan(minimo, maximo, color=GRIS, alpha=0.10, linewidth=0)
        eje.bar(dias, t["riego"], width=0.35, color=RIEGO[1], label="riego del día")
        eje.plot(np.arange(0, len(t["humedad"])), t["humedad"], color=TINTA, marker="o",
                 markersize=4, label="humedad al final del día")
        eje.set_title(f"{nombre}  (agua usada: {sum(t['riego'])})", fontsize=10)
        eje.set_ylim(0, env.p.humedad_max + 0.5)
        eje.set_yticks(range(0, env.p.humedad_max + 1, 2))
    iniciales = [CLIMAS[c][:3] for c in climas]
    ejes[-1][0].set_xticks(range(1, len(iniciales) + 1),
                           [f"{d}\n{c}" for d, c in enumerate(iniciales, 1)])
    ejes[-1][0].set_xlabel("día y clima (franja gris: banda óptima de humedad)")
    _leyenda(fig, ejes[0][0])
    fig.tight_layout()
    return fig
