"""
graficos.py — genera los gráficos del informe a partir de las evaluaciones oficiales de resultados/*.json.

  - resultados/graficos/pareto.png:        accuracy int8 contra score de todas las corridas evaluadas.
  - resultados/graficos/restricciones.png: cuánto de cada límite usa cada modelo entregado.

Uso (desde la raíz; matplotlib no es dependencia del proyecto, uv lo trae en un entorno temporal):
    uv run --with matplotlib python graficos.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RAIZ = Path(__file__).resolve().parent
RESULTADOS = RAIZ / "resultados"
SALIDA = RESULTADOS / "graficos"
REGLAS = json.loads((RAIZ / "tp_cifar100" / "reglas.json").read_text(encoding="utf-8"))

# Paleta: los tres primeros colores categóricos de la paleta de referencia (validados para
# distinguirse entre todos los pares, también con daltonismo) + tintas de texto neutras.
COLOR = {"Bronce": "#f47230", "Plata": "#257de0", "Oro": "#00b894"}
MARCADOR = {"Bronce": "o", "Plata": "s", "Oro": "^"}
TEXTO, TEXTO2, GRILLA, FONDO = "#191919", "#666666", "#e5e5e5", "#ffffff"
ENTREGADOS = {"Bronce": "b_mix_32x3_ir64x3_e200_kd", "Plata": "p_d24x3_ir48t3x5_e200_kd",
              "Oro": "o_s16_d32_ir72t1x5_e200_kd"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRILLA, "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2,
    "ytick.color": TEXTO2, "text.color": TEXTO, "axes.titlecolor": TEXTO, "figure.facecolor": FONDO,
    "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
})


def coma(x: float, decimales: int) -> str:
    return f"{x:.{decimales}f}".replace(".", ",")


def cargar() -> list[dict]:
    corridas = []
    for f in sorted(RESULTADOS.glob("*.json")):
        if f.stem.startswith("exploracion"):
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        nombre = f.stem
        base = nombre.removeprefix("scr_")
        familia = {"b": "Bronce", "p": "Plata", "o": "Oro"}.get(base[0]) if base[1] == "_" else None
        corridas.append({"nombre": nombre, "familia": familia, "screening": nombre.startswith("scr_"),
                         "acc": 100 * r["acc_int8"], "score": r["score"], "r": r})
    return corridas


def frontera(puntos: list[dict]) -> list[dict]:
    """Puntos no dominados: ninguno tiene a la vez menor score y mayor accuracy."""
    out, mejor = [], -1.0
    for p in sorted(puntos, key=lambda p: (p["score"], -p["acc"])):
        if p["acc"] > mejor:
            out.append(p)
            mejor = p["acc"]
    return out


def grafico_pareto(corridas: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Mínimos de accuracy de cada nivel
    for acc, txt, va in [(63, "mínimo Bronce (y para competir): 63 %", "bottom"),
                         (62, "mínimo Plata: 62 %", "top"), (52, "mínimo Oro: 52 %", "bottom")]:
        ax.axhline(acc, color=TEXTO2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.text(1.25, acc + (0.25 if va == "bottom" else -0.25), txt, ha="right", va=va,
                fontsize=8.5, color=TEXTO2)

    # Frontera de Pareto
    fr = frontera(corridas)
    ax.plot([p["score"] for p in fr], [p["acc"] for p in fr], color=TEXTO2, linewidth=1.2,
            zorder=2, drawstyle="steps-post")

    # Corridas: forma y color por nivel; huecas = screening (60 épocas)
    for c in corridas:
        if c["familia"] is None:
            ax.scatter(c["score"], c["acc"], marker="D", s=70, color=TEXTO2, edgecolors=FONDO,
                       linewidths=1.5, zorder=4)
            ax.annotate("ResNet-56 (baseline)", (c["score"], c["acc"]), xytext=(-10, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=9, color=TEXTO)
            continue
        col = COLOR[c["familia"]]
        ax.scatter(c["score"], c["acc"], marker=MARCADOR[c["familia"]], s=55,
                   facecolors=FONDO if c["screening"] else col, edgecolors=col, linewidths=1.6, zorder=3)

    # Modelos entregados: anillo y etiqueta directa
    desplaz = {"Bronce": (10, 8), "Plata": (12, -2), "Oro": (10, -14)}
    for nivel, nombre in ENTREGADOS.items():
        c = next(c for c in corridas if c["nombre"] == nombre)
        ax.scatter(c["score"], c["acc"], marker="o", s=260, facecolors="none", edgecolors=TEXTO,
                   linewidths=1.2, zorder=5)
        dx, dy = desplaz[nivel]
        ax.annotate(f"{nivel.lower()}.onnx · {coma(c['acc'], 2)} % · score {coma(c['score'], 3)}",
                    (c["score"], c["acc"]), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", fontsize=9, fontweight="bold", color=TEXTO)

    ax.set_xlim(0.03, 1.3)
    ax.set_ylim(50, 74)
    ticks = [0.03, 0.05, 0.1, 0.2, 0.5, 1.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}".replace(".", ",") for t in ticks])
    ax.set_xlabel("score = ½ · pesos / pesos base + ½ · MACs / MACs base  (escala log, menor es mejor)")
    ax.set_ylabel("accuracy int8 en test (%)")
    ax.set_title("Accuracy int8 contra score de todas las corridas evaluadas con evaluar.py",
                 loc="left", fontsize=11.5, fontweight="bold", pad=12)

    leyenda = [Line2D([], [], marker=MARCADOR[n], linestyle="", markersize=7, markerfacecolor=COLOR[n],
                      markeredgecolor=COLOR[n], label=f"diseñadas para {n}") for n in COLOR]
    leyenda += [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=FONDO,
                       markeredgecolor=TEXTO2, label="hueco: screening (60 épocas)"),
                Line2D([], [], marker="o", linestyle="", markersize=12, markerfacecolor="none",
                       markeredgecolor=TEXTO, label="modelo entregado"),
                Line2D([], [], color=TEXTO2, linewidth=1.2, label="frontera de Pareto")]
    ax.legend(handles=leyenda, loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "pareto.png")
    plt.close(fig)


def grafico_restricciones(corridas: list[dict]) -> None:
    niveles = {n["nombre"]: n for n in REGLAS["niveles"]}
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), dpi=150, sharex=True)
    filas = [("Pesos (.espdl)", "pesos_bytes", "pesos_max"),
             ("Pico de activaciones", "pico_activaciones_bytes", "activ_max"),
             ("MACs", "macs", "macs_max")]
    for ax, (nivel, nombre) in zip(axes, ENTREGADOS.items()):
        r = next(c for c in corridas if c["nombre"] == nombre)["r"]
        lim = niveles[nivel]
        usos = [100 * r[k] / lim[m] for _, k, m in filas]
        ys = list(range(len(filas)))[::-1]
        ax.barh(ys, usos, height=0.55, color=COLOR[nivel], zorder=3)
        ax.axvline(100, color=TEXTO, linewidth=1, zorder=4)
        for y, u in zip(ys, usos):
            ax.text(u - 2, y, f"{u:.0f} %", ha="right", va="center", fontsize=9, color=FONDO,
                    fontweight="bold", zorder=5)
        ax.set_yticks(ys)
        ax.set_yticklabels([f[0] for f in filas] if nivel == "Bronce" else [""] * 3, color=TEXTO)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 105)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(["0 %", "50 %", "100 %"])
        ax.grid(True, axis="x", color=GRILLA, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{nivel.lower()}.onnx", fontsize=10.5, fontweight="bold", color=TEXTO)
    fig.suptitle("Uso de cada límite del nivel por el modelo entregado (100 % = el límite)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "restricciones.png")
    plt.close(fig)


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    corridas = cargar()
    grafico_pareto(corridas)
    grafico_restricciones(corridas)
    print(f"{len(corridas)} corridas: {SALIDA / 'pareto.png'}, {SALIDA / 'restricciones.png'}")


if __name__ == "__main__":
    main()
