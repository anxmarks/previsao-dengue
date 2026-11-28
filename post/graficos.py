"""Gráficos para o post no LinkedIn, a partir dos resultados do backtest em data/app/.

Rode a partir da raiz:  python -m post.graficos
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "app"
SAIDA = Path(__file__).resolve().parent

SUPERFICIE = "#fcfcfb"
TEXTO = "#0b0b0b"
TEXTO_2 = "#52514e"
GRADE = "#e4e3df"
AZUL = "#2a78d6"     # real
LARANJA = "#eb6834"  # previsão
CINZA = "#b5b4ae"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.edgecolor": GRADE,
    "axes.labelcolor": TEXTO_2,
    "xtick.color": TEXTO_2,
    "ytick.color": TEXTO_2,
    "figure.facecolor": SUPERFICIE,
    "axes.facecolor": SUPERFICIE,
})


def milhar(x: float, _=None) -> str:
    return f"{x:,.0f}".replace(",", ".")


def previsto_vs_real(municipio: str = "Porto Alegre", horizonte: int = 4) -> Path:
    bt = pd.read_parquet(DADOS / "backtest.parquet")
    hist = pd.read_parquet(DADOS / "historico.parquet")
    datas = hist[["geocode", "se", "data_inicio"]].rename(columns={"se": "se_alvo", "data_inicio": "data"})
    d = (bt[(bt.municipio == municipio) & (bt.horizonte == horizonte) & (bt.modelo == "LightGBM")]
         .merge(datas, on=["geocode", "se_alvo"]).sort_values("data"))
    d["data"] = pd.to_datetime(d["data"])
    d = d[(d.data >= "2023-10-01") & (d.data <= "2025-09-30")]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.fill_between(d.data, d.p10, d.p90, color=LARANJA, alpha=0.16, linewidth=0, label="Intervalo de 80%")
    ax.plot(d.data, d.real, color=AZUL, linewidth=2, label="Casos reais")
    ax.plot(d.data, d.previsto, color=LARANJA, linewidth=2, label=f"Previsto {horizonte} semanas antes")

    # Anotação no pico de 2025
    a = d[d.data.dt.year == 2025]
    pico = a.loc[a.real.idxmax()]
    ax.annotate(
        f"Pico de 2025: {milhar(pico.real)} casos\nPrevisto 4 semanas antes: {milhar(pico.previsto)}",
        xy=(pico.data, pico.real), xytext=(-215, -10), textcoords="offset points",
        fontsize=10.5, color=TEXTO, va="center",
        arrowprops=dict(arrowstyle="-", color=TEXTO_2, linewidth=0.8),
    )

    # O intervalo chega a 16 mil numa semana de 2024; cortar o eixo deixa as linhas legíveis
    TETO = 10_000
    ax.set_ylim(0, TETO)
    ax.yaxis.set_major_formatter(FuncFormatter(milhar))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    meses = {1: "jan", 4: "abr", 7: "jul", 10: "out"}
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{meses[mdates.num2date(x).month]}\n{mdates.num2date(x).year}"
                                               if mdates.num2date(x).month == 1 else meses[mdates.num2date(x).month]))
    ax.grid(axis="y", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ["top", "right", "left"]:
        ax.spines[lado].set_visible(False)
    ax.tick_params(length=0)

    fig.text(0.02, 0.965, f"Dengue em {municipio}: previsto × real",
             fontsize=15, fontweight="bold", color=TEXTO, ha="left")
    fig.text(0.02, 0.915, "Casos por semana. A linha laranja foi prevista 4 semanas antes, só com os dados disponíveis na época.",
             fontsize=10, color=TEXTO_2, ha="left")
    ax.legend(loc="upper left", frameon=False, fontsize=10.5, labelcolor=TEXTO)
    fig.text(0.02, 0.015, "Dados: InfoDengue. Modelo: LightGBM. Intervalo cortado em 10 mil. github.com/anxmarks/previsao-dengue",
             fontsize=9, color=TEXTO_2, ha="left")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12)

    caminho = SAIDA / "previsto_vs_real.png"
    fig.savefig(caminho, facecolor=SUPERFICIE)
    plt.close(fig)
    return caminho


def comparacao_modelos(horizonte: int = 4) -> Path:
    m = pd.read_parquet(DADOS / "metricas.parquet")
    m = m[(m.ano_alvo == 0) & (m.horizonte == horizonte)].set_index("modelo")["MAE"]
    nomes = {
        "Média sazonal": "Média da mesma semana\nnos anos anteriores",
        "Ingênuo (repete a semana atual)": "Repetir a semana atual",
        "Prophet": "Prophet",
        "LightGBM": "LightGBM (este projeto)",
    }
    ordem = ["Média sazonal", "Ingênuo (repete a semana atual)", "Prophet", "LightGBM"]
    valores = [m[k] for k in ordem]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    cores = [CINZA, CINZA, CINZA, LARANJA]
    barras = ax.barh([nomes[k] for k in ordem], valores, color=cores, height=0.6)
    for b, v in zip(barras, valores):
        ax.text(b.get_width() + 3, b.get_y() + b.get_height() / 2, f"{v:.0f}".replace(".", ","),
                va="center", fontsize=12, color=TEXTO, fontweight="bold" if b is barras[-1] else "normal")
    ax.invert_yaxis()
    ax.set_xlim(0, max(valores) * 1.15)
    ax.xaxis.set_visible(False)
    for lado in ["top", "right", "bottom", "left"]:
        ax.spines[lado].set_visible(False)
    ax.tick_params(length=0, labelsize=11.5, labelcolor=TEXTO)

    fig.text(0.02, 0.94, "Erro médio com 4 semanas de antecedência", fontsize=14.5, fontweight="bold",
             color=TEXTO, ha="left")
    fig.text(0.02, 0.88, "Casos por semana, média de 5 municípios do RS, 2023 a 2025. Menor é melhor.",
             fontsize=10.5, color=TEXTO_2, ha="left")
    fig.subplots_adjust(left=0.3, right=0.97, top=0.82, bottom=0.05)

    caminho = SAIDA / "comparacao_modelos.png"
    fig.savefig(caminho, facecolor=SUPERFICIE)
    plt.close(fig)
    return caminho


if __name__ == "__main__":
    print(previsto_vs_real())
    print(comparacao_modelos())
