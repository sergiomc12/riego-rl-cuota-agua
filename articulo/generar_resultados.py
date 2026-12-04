"""Genera las figuras y las tablas del artículo a partir de los resultados guardados.

No entrena nada si la caché de ``resultados/`` sigue vigente. Las cifras de las
tablas salen de aquí, no se escriben a mano.

Ejecutar desde la carpeta ``entrega``:  python articulo/generar_resultados.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

AQUI = Path(__file__).resolve().parent
ENTREGA = AQUI.parent
sys.path.insert(0, str(ENTREGA))

from riego_rl import experimentos as exp  # noqa: E402
from riego_rl.algoritmos import ALGORITMOS, NOMBRES  # noqa: E402
from riego_rl.diagnostico import politica_de_tabla, tabla_humedad_clima  # noqa: E402
from riego_rl.entorno import VARIABILIDAD, RiegoEnv  # noqa: E402
from riego_rl.graficos import COLOR, MARCADOR, RIEGO, SIN_VISITA  # noqa: E402

FIGURAS, TABLAS = AQUI / "figuras", AQUI / "tablas"
ANCHO_PAGINA, ANCHO_COLUMNA = 7.1, 3.45  # pulgadas, formato IEEE de dos columnas
ESTILO_LINEA = {"sarsa": "-", "expected_sarsa": "--", "q_learning": "-.", "double_q": ":"}
GRIS, TINTA = "#555555", "#191919"
CORTA = {"sarsa": "SARSA", "expected_sarsa": "E-SARSA", "q_learning": "Q-learning",
         "double_q": "Double Q"}
BASE = exp.BASE


def estilo() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.3, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def grupo(resultados: list[dict], algoritmo: str, variante: str | None = None) -> list[dict]:
    return [r for r in resultados if r["algoritmo"] == algoritmo
            and (variante is None or r["variante"] == variante)]


def media_de(filas: list[dict], clave: str) -> tuple[float, float]:
    """Media y desviación estándar muestral entre semillas."""
    x = np.array([r[clave] for r in filas], dtype=float)
    return float(x.mean()), float(x.std(ddof=1))


def referencias(parametros) -> dict:
    """Valores exactos de las políticas de referencia de un problema."""
    t = exp.referencias(parametros).set_index("politica")
    umbral = [i for i in t.index if i.startswith("umbral")][0]
    return {"optima": t.loc["optima (PD)"].to_dict(), "umbral": t.loc[umbral].to_dict(),
            "azar": t.loc["aleatoria"].to_dict(), "nunca": t.loc["nunca regar"].to_dict(),
            "nombre_umbral": umbral}


def pct_rango(v: float, refs: dict) -> float:
    azar, optimo = refs["azar"]["retorno"], refs["optima"]["retorno"]
    return 100 * (v - azar) / (optimo - azar)


def escribir(nombre: str, lineas: list[str]) -> None:
    (TABLAS / nombre).write_text("\n".join(lineas) + "\n", encoding="utf-8", newline="\n")


# --- Figuras -----------------------------------------------------------------
def figura_curvas(e1: list[dict], refs: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(ANCHO_PAGINA, 2.15))
    for algoritmo in ALGORITMOS:
        filas = grupo(e1, algoritmo)
        paneles = (
            (a, np.array(filas[0]["curva"]["episodios"]),
             np.array([r["curva"]["retorno"] for r in filas]), None),
            (b, np.array([e["episodio"] for e in filas[0]["evaluaciones"]]),
             np.array([[e["v_greedy"] for e in r["evaluaciones"]] for r in filas]), 4),
        )
        for eje, x, matriz, cada in paneles:
            media, desv = matriz.mean(axis=0), matriz.std(axis=0, ddof=1)
            eje.plot(x / 1000, media, color=COLOR[algoritmo], linestyle=ESTILO_LINEA[algoritmo],
                     marker=MARCADOR[algoritmo] if cada else None, markevery=cada, markersize=3.5,
                     label=NOMBRES[algoritmo])
            eje.fill_between(x / 1000, media - desv, media + desv, color=COLOR[algoritmo],
                             alpha=0.12, linewidth=0)
    for valor, texto in ((refs["optima"]["retorno"], "óptimo"), (refs["umbral"]["retorno"], "regla")):
        b.axhline(valor, color=GRIS, linewidth=0.8)
        b.annotate(f"{texto} {valor:.2f}", xy=(0.99, valor), xycoords=("axes fraction", "data"),
                   xytext=(0, 2), textcoords="offset points", ha="right", color=GRIS, fontsize=7)
    b.set_ylim(top=refs["optima"]["retorno"] + 0.7)
    a.set(title="(a) Retorno al entrenar (con exploración)", xlabel="episodios (miles)",
          ylabel="retorno medio")
    b.set(title="(b) Valor exacto de la política greedy", xlabel="episodios (miles)",
          ylabel=r"$V$(inicio)")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout()
    fig.savefig(FIGURAS / "curvas.pdf")
    plt.close(fig)


def figura_sensibilidad(res: dict, refs: dict) -> None:
    paneles = (
        ("e2_alfa", list(exp.VARIANTES_ALFA), ["0.02", "0.05", "0.1", "0.3", "decreciente"],
         r"(a) Tasa de aprendizaje $\alpha$"),
        ("e2_epsilon", list(exp.VARIANTES_EPSILON), [r"$1\to0.05$", "0.01", "0.1", "0.3"],
         r"(b) Exploración $\varepsilon$"),
    )
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_PAGINA, 2.15), sharey=True,
                             gridspec_kw={"width_ratios": [5, 4]})
    corte = refs["azar"]["retorno"] + 0.9 * (refs["optima"]["retorno"] - refs["azar"]["retorno"])
    for eje, (experimento, variantes, etiquetas, titulo) in zip(ejes, paneles):
        for i, algoritmo in enumerate(ALGORITMOS):
            datos = [media_de(grupo(res[experimento], algoritmo, v), "retorno") for v in variantes]
            media, desv = np.array(datos).T
            x = np.arange(len(variantes)) + (i - 1.5) * 0.17
            eje.errorbar(x, media, yerr=desv, color=COLOR[algoritmo], marker=MARCADOR[algoritmo],
                         markersize=4.5, linestyle="none", elinewidth=1.2, label=NOMBRES[algoritmo])
        eje.axhline(corte, color=GRIS, linewidth=0.8, linestyle="--")
        eje.axhline(refs["umbral"]["retorno"], color=GRIS, linewidth=0.8)
        eje.set_xticks(range(len(variantes)), etiquetas)
        eje.set_title(titulo)
        eje.grid(axis="x", visible=False)
    for valor, texto in ((corte, "criterio 90 %"), (refs["umbral"]["retorno"], "regla")):
        ejes[1].annotate(texto, xy=(1.0, valor), xycoords=("axes fraction", "data"),
                         xytext=(2, 0), textcoords="offset points", va="center", color=GRIS,
                         fontsize=7, annotation_clip=False)
    ejes[0].set_ylabel(r"$V$ de la política greedy")
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout()
    fig.savefig(FIGURAS / "sensibilidad.pdf")
    plt.close(fig)


def figura_politicas(e1: list[dict], modelo, env: RiegoEnv) -> None:
    p = env.p
    _, optima = modelo.iteracion_valor()
    politicas = {"Óptima (PD)": optima.argmax(axis=1)}
    politicas.update({NOMBRES[r["algoritmo"]]: np.array(r["politica"])
                      for r in e1 if "politica" in r})  # semilla 0
    alcanzable = modelo.ocupacion(modelo.politica_aleatoria()) > 0
    dias = [4, 8, 12]
    cmap, norma = ListedColormap(RIEGO), BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)
    cmap.set_bad(SIN_VISITA)
    fig, ejes = plt.subplots(len(dias), len(politicas), figsize=(ANCHO_PAGINA, 3.1),
                             sharex=True, sharey=True)
    for i, dia in enumerate(dias):
        for j, (nombre, acciones) in enumerate(politicas.items()):
            indices = np.array([[env.codificar(dia, h, w, 0) for w in range(p.agua_inicial + 1)]
                                for h in range(1, p.humedad_max + 1)])
            malla = np.ma.masked_array(acciones[indices], mask=~alcanzable[indices])
            eje = ejes[i][j]
            eje.imshow(malla, origin="lower", cmap=cmap, norm=norma, aspect="auto",
                       extent=(-0.5, p.agua_inicial + 0.5, 0.5, p.humedad_max + 0.5))
            eje.grid(False)
            eje.set_yticks([2, 4, 6, 8])
            eje.set_xticks([0, 5, 10])
            if i == 0:
                eje.set_title(nombre)
            if j == 0:
                eje.set_ylabel(f"día {dia + 1}\nhumedad")
            if i == len(dias) - 1:
                eje.set_xlabel("agua disponible")
    manijas = [Patch(color=c, label=f"regar {a}") for a, c in enumerate(RIEGO)]
    manijas.append(Patch(color=SIN_VISITA, label="estado inalcanzable"))
    fig.legend(handles=manijas, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    fig.savefig(FIGURAS / "politicas.pdf")
    plt.close(fig)


# --- Tablas ------------------------------------------------------------------
def celda(media: float, desv: float, decimales: int = 2, negrita: bool = False) -> str:
    valor = f"{media:.{decimales}f}"
    if negrita:
        valor = rf"\textbf{{{valor}}}"
    return rf"{valor} $\pm$ {desv:.{decimales}f}"


def num(valor: float, decimales: int) -> str:
    """Número para una celda; los negativos van en modo matemático (signo menos)."""
    texto = f"{valor:.{decimales}f}"
    return f"${texto}$" if valor < 0 else texto


def tabla_principal(res: dict, refs: dict, modelo) -> None:
    factibles = sum(modelo.env.n_acciones(s) for s in range(BASE.n_estados))

    def fija(nombre: str, m: dict) -> str:
        return (f"{nombre} & {num(m['retorno'], 2)} & {num(pct_rango(m['retorno'], refs), 1)} & "
                f"{100 * m['muerte']:.1f} & {m['agua']:.2f} & {m['dias_banda']:.2f} & "
                rf"{m['acuerdo']:.2f} & -- \\")

    def aprendidas(resultados: list[dict], variante: str | None) -> list[str]:
        datos = {a: grupo(resultados, a, variante) for a in ALGORITMOS}
        mejor = max(ALGORITMOS, key=lambda a: media_de(datos[a], "retorno")[0])
        lineas = []
        for a, filas in datos.items():
            v, dv = media_de(filas, "retorno")
            muerte, dm = media_de(filas, "muerte")
            parametros = factibles * (2 if a == "double_q" else 1)
            lineas.append(
                f"{NOMBRES[a]} & {celda(v, dv, 2, a == mejor)} & {pct_rango(v, refs):.1f} & "
                f"{celda(100 * muerte, 100 * dm, 1)} & {celda(*media_de(filas, 'agua'))} & "
                f"{celda(*media_de(filas, 'dias_banda'))} & {celda(*media_de(filas, 'acuerdo'))} & "
                rf"{parametros:,} \\".replace(",", r"\,"))
        return lineas

    sin_dia_ni_agua = politica_de_tabla(modelo, tabla_humedad_clima(modelo))
    diagnostico = {**modelo.metricas(sin_dia_ni_agua),
                   "acuerdo": modelo.acuerdo_con_optima(sin_dia_ni_agua)}

    nombre_regla = refs["nombre_umbral"].replace("umbral h<=", r"Regla $h\le ").replace(
        ", ", r"$, ")
    escribir("principal.tex", [
        r"\begin{tabular}{@{}lccccccr@{}}", r"\toprule",
        r"Política & $V$ & \% rango & \% marchitez & Agua (u.) & Días en banda & Acuerdo & "
        r"Entradas $Q$ \\", r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Referencias (cálculo exacto, sin aprendizaje)}} \\",
        fija("Nunca regar", refs["nunca"]), fija("Aleatoria", refs["azar"]),
        fija(f"{nombre_regla} (línea base)", refs["umbral"]),
        fija(r"Tabla humedad--clima$^{\dagger}$ (diagnóstico)", diagnostico),
        fija("Óptima (PD)", refs["optima"]),
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Aprendidas, $\alpha=0.1$ (20 semillas)}} \\",
        *aprendidas(res["e1"], None), r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Aprendidas, $\alpha$ decreciente (10 semillas)}} \\",
        *aprendidas(res["e2_alfa"], "decreciente"),
        r"\bottomrule", r"\end{tabular}",
    ])


def tabla_ablacion(res: dict) -> None:
    base = referencias(BASE)
    bloques = [
        ("Configuración base", [("sin cambios", "e1", "base", BASE)]),
        (r"Tasa de aprendizaje (base: 0.1)",
         [(rf"$\alpha={v}$", "e2_alfa", v, BASE) for v in ("0.02", "0.05", "0.3")]
         + [(r"$\alpha$ decreciente", "e2_alfa", "decreciente", BASE)]),
        (r"Exploración (base: $1\to0.05$)",
         [(rf"$\varepsilon={v}$ fijo", "e2_epsilon", f"fijo {v}", BASE)
          for v in ("0.01", "0.1", "0.3")]),
        ("Recompensa",
         [("sin penalizar marchitez", "e3_recompensa", "sin penalizacion",
           exp.VARIANTES_RECOMPENSA["sin penalizacion"]),
          ("solo al cosechar", "e3_recompensa", "solo cosecha",
           exp.VARIANTES_RECOMPENSA["solo cosecha"])]),
        ("Varianza del clima",
         [("baja", "e3_ruido", "baja", exp.VARIANTES_RUIDO["baja"]),
          ("alta", "e3_ruido", "alta", exp.VARIANTES_RUIDO["alta"])]),
    ]
    lineas = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
              r"Componente cambiado & $V^*$ & Regla & " + " & ".join(CORTA.values()) + r" \\"]
    for titulo, filas in bloques:
        lineas += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{titulo}}}}} \\"]
        for etiqueta, experimento, variante, parametros in filas:
            refs = base if parametros == BASE else referencias(parametros)
            amplitud = refs["optima"]["retorno"] - refs["azar"]["retorno"]
            columnas = []
            for algoritmo in ALGORITMOS:
                datos = grupo(res[experimento], algoritmo,
                              None if experimento == "e1" else variante)
                v, dv = media_de(datos, "retorno")
                columnas.append(celda(pct_rango(v, refs), 100 * dv / amplitud, 1))
            lineas.append(f"{etiqueta} & {refs['optima']['retorno']:.2f} & "
                          f"{pct_rango(refs['umbral']['retorno'], refs):.1f} & "
                          + " & ".join(columnas) + r" \\")
    escribir("ablacion.tex", lineas + [r"\bottomrule", r"\end{tabular}"])


def tabla_cosecha(res: dict) -> None:
    """Medidas físicas de la variante de recompensa que solo paga al final."""
    parametros = exp.VARIANTES_RECOMPENSA["solo cosecha"]
    refs = referencias(parametros)
    lineas = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
              r"Política & $V$ & \% marchitez & Agua (u.) & Días en banda \\", r"\midrule"]
    for nombre, m in (("Óptima (PD)", refs["optima"]), ("Regla de umbral", refs["umbral"])):
        lineas.append(f"{nombre} & {m['retorno']:.2f} & {100 * m['muerte']:.1f} & "
                      rf"{m['agua']:.2f} & {m['dias_banda']:.2f} \\")
    lineas.append(r"\midrule")
    for algoritmo in ALGORITMOS:
        datos = grupo(res["e3_recompensa"], algoritmo, "solo cosecha")
        lineas.append(
            f"{NOMBRES[algoritmo]} & {media_de(datos, 'retorno')[0]:.2f} & "
            f"{100 * media_de(datos, 'muerte')[0]:.1f} & {media_de(datos, 'agua')[0]:.2f} & "
            rf"{media_de(datos, 'dias_banda')[0]:.2f} \\")
    escribir("cosecha.tex", lineas + [r"\bottomrule", r"\end{tabular}"])


def tabla_clima() -> None:
    """Distribución de delta en las dos variantes de clima (la base va en otra tabla)."""
    def celdas(filas) -> str:
        return " ".join((f"${d:+d}$" if d else "$0$") + f"({str(p).lstrip('0')})"
                        for d, p in filas)

    lineas = [r"\begin{tabular}{@{}lll@{}}", r"\toprule",
              r"Clima & Varianza baja & Varianza alta \\", r"\midrule"]
    for i, clima in enumerate(("Soleado", "Nublado", "Lluvioso")):
        lineas.append(f"{clima} & {celdas(VARIABILIDAD['baja'][i])} & "
                      f"{celdas(VARIABILIDAD['alta'][i])} " + r"\\")
    escribir("clima.tex", lineas + [r"\bottomrule", r"\end{tabular}"])


def tabla_cuota() -> None:
    cuotas = (8, 10, 12, 14, 16, 18, 20)
    filas = []
    for cuota in cuotas:
        modelo = exp.obtener_modelo(replace(BASE, agua_inicial=cuota))
        filas.append(modelo.metricas(modelo.iteracion_valor()[1]))
    escribir("cuota.tex", [
        r"\begin{tabular}{@{}l" + "c" * len(cuotas) + "@{}}", r"\toprule",
        "Cuota (u.) & " + " & ".join(map(str, cuotas)) + r" \\", r"\midrule",
        r"$V^*$ & " + " & ".join(f"{f['retorno']:.1f}" for f in filas) + r" \\",
        r"\% marchitez & " + " & ".join(f"{100 * f['muerte']:.1f}" for f in filas) + r" \\",
        r"Agua usada & " + " & ".join(f"{f['agua']:.1f}" for f in filas) + r" \\",
        r"\bottomrule", r"\end{tabular}",
    ])


def tabla_errores(e1: list[dict], modelo, env: RiegoEnv) -> None:
    """En qué decisiones se equivoca cada política (semilla 0), ponderado por el óptimo."""
    _, optima = modelo.iteracion_valor()
    a_opt, q_opt = optima.argmax(axis=1), modelo.q_optima()
    peso = modelo.ocupacion(optima)
    humedad = np.array([env.decodificar(s)[1] for s in range(BASE.n_estados)])

    def errores(acciones: np.ndarray) -> list[float]:
        perdida = q_opt.max(axis=1) - q_opt[np.arange(BASE.n_estados), acciones]
        mala = perdida > 1e-9
        seco = humedad <= 2
        return [100 * (peso * mala).sum() / peso.sum(),
                100 * (peso * (mala & (acciones > a_opt))).sum() / peso.sum(),
                100 * (peso * (mala & (acciones < a_opt))).sum() / peso.sum(),
                100 * (peso * (mala & seco)).sum() / (peso * seco).sum(),
                (peso[mala] * perdida[mala]).sum() / peso[mala].sum()]

    _, _, regla = modelo.mejor_umbral()
    filas = {"Regla de umbral": regla.argmax(axis=1)}
    filas.update({NOMBRES[r["algoritmo"]]: np.array(r["politica"]) for r in e1 if "politica" in r})
    lineas = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
              r"Política & Error & De más & De menos & $h\le2$ & Pérdida \\", r"\midrule"]
    for nombre, acciones in filas.items():
        *pct, perdida = errores(acciones)
        lineas.append(f"{nombre} & " + " & ".join(f"{x:.1f}" for x in pct)
                      + rf" & {perdida:.2f} \\")
    escribir("errores.tex", lineas + [r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    FIGURAS.mkdir(exist_ok=True)
    TABLAS.mkdir(exist_ok=True)
    estilo()
    res = exp.ejecutar_experimentos("completo", carpeta=ENTREGA / "resultados")
    refs = referencias(BASE)
    modelo, env = exp.obtener_modelo(BASE), RiegoEnv(BASE)
    figura_curvas(res["e1"], refs)
    figura_sensibilidad(res, refs)
    figura_politicas(res["e1"], modelo, env)
    tabla_principal(res, refs, modelo)
    tabla_ablacion(res)
    tabla_cosecha(res)
    tabla_cuota()
    tabla_clima()
    tabla_errores(res["e1"], modelo, env)
    print("figuras:", sorted(f.name for f in FIGURAS.glob("*.pdf")))
    print("tablas:", sorted(f.name for f in TABLAS.glob("*.tex")))


if __name__ == "__main__":
    main()
