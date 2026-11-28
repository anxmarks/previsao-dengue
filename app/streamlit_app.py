"""App de previsão de dengue: histórico, previsão das próximas 4 semanas e desempenho do modelo.

Rode a partir da raiz do repositório:  streamlit run app/streamlit_app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DADOS = Path(__file__).resolve().parents[1] / "data" / "app"

# Paleta categórica de referência (slots 1 e 2) e tinta neutra
COR_REAL = "#2a78d6"
COR_PREV = "#eb6834"
COR_NOWCAST = "#8a8984"

st.set_page_config(page_title="Previsão de dengue no RS", layout="wide")


@st.cache_data
def _ler(caminho: Path, modificado_em: float) -> pd.DataFrame:
    # modificado_em entra na chave do cache: quando o workflow semanal (ou um deploy)
    # atualiza o arquivo, o cache antigo deixa de valer.
    return pd.read_parquet(caminho)


def carregar(nome: str) -> pd.DataFrame:
    caminho = DADOS / f"{nome}.parquet"
    if not caminho.exists():
        return pd.DataFrame()
    return _ler(caminho, caminho.stat().st_mtime)


historico = carregar("historico")
previsoes = carregar("previsoes")
backtest = carregar("backtest")
metricas = carregar("metricas")
importancia = carregar("importancia")
acompanhamento = carregar("acompanhamento")

st.title("Previsão de casos de dengue no RS")
st.caption(
    "Dados do InfoDengue, atualizados toda semana. Previsão direta de 1 a 4 semanas com LightGBM. "
    f"Gerada em {pd.to_datetime(previsoes['gerado_em'].iloc[0]):%d/%m/%Y}."
)

col_mun, col_jan = st.columns([2, 1])
municipios = sorted(historico["municipio"].unique())
municipio = col_mun.selectbox("Município", municipios, index=municipios.index("Porto Alegre"))
semanas = col_jan.select_slider("Janela do histórico", options=[26, 52, 104, 208, 520], value=52,
                                format_func=lambda s: f"{s} semanas")

hist = historico[historico["municipio"] == municipio].sort_values("se").tail(semanas)
prev = previsoes[previsoes["municipio"] == municipio].sort_values("horizonte")

# ---- Indicadores ---------------------------------------------------------------
ultima = hist.iloc[-1]
c1, c2, c3 = st.columns(3)
c1.metric("Última semana (estimado)", f"{ultima['casos_est']:.0f} casos",
          help="casos_est: estimativa do InfoDengue que corrige o atraso de notificação.")
c2.metric("Próximas 4 semanas (previsto)", f"{prev['previsao'].sum():.0f} casos")
c3.metric("Pior cenário (soma do p90)", f"{prev['p90'].sum():.0f} casos")

# ---- Histórico + previsão --------------------------------------------------------
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=hist["data_inicio"], y=hist["casos"], name="Notificados", mode="lines",
    line=dict(color=COR_REAL, width=2),
    hovertemplate="%{x|%d/%m/%Y}<br>Notificados: %{y:.0f}<extra></extra>",
))
recentes = hist.tail(8)
fig.add_trace(go.Scatter(
    x=recentes["data_inicio"], y=recentes["casos_est"], name="Estimado (nowcast)", mode="lines",
    line=dict(color=COR_NOWCAST, width=2, dash="dot"),
    hovertemplate="%{x|%d/%m/%Y}<br>Estimado: %{y:.0f}<extra></extra>",
))
ponte = pd.concat([
    pd.DataFrame({"data_alvo": [ultima["data_inicio"]], "previsao": [ultima["casos_est"]],
                  "p10": [ultima["casos_est"]], "p90": [ultima["casos_est"]]}),
    prev[["data_alvo", "previsao", "p10", "p90"]],
])
fig.add_trace(go.Scatter(
    x=list(ponte["data_alvo"]) + list(ponte["data_alvo"])[::-1],
    y=list(ponte["p90"]) + list(ponte["p10"])[::-1],
    fill="toself", fillcolor="rgba(235,104,52,0.18)", line=dict(width=0),
    name="Intervalo 80%", hoverinfo="skip",
))
fig.add_trace(go.Scatter(
    x=ponte["data_alvo"], y=ponte["previsao"], name="Previsão", mode="lines+markers",
    line=dict(color=COR_PREV, width=2), marker=dict(size=8),
    customdata=ponte[["p10", "p90"]],
    hovertemplate="%{x|%d/%m/%Y}<br>Previsão: %{y:.0f}<br>Intervalo: %{customdata[0]:.0f} a %{customdata[1]:.0f}<extra></extra>",
))
fig.update_layout(
    title=f"Casos semanais em {municipio}", hovermode="x unified", height=420,
    margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15),
    yaxis_title="Casos por semana",
)
st.plotly_chart(fig, width="stretch")
st.caption(
    "As últimas semanas de casos notificados ficam baixas porque ainda não foram todas registradas. "
    "O modelo usa a estimativa corrigida (linha pontilhada) como ponto de partida."
)

with st.expander("Tabela da previsão"):
    tab = prev[["horizonte", "data_alvo", "previsao", "p10", "p90"]].copy()
    tab.columns = ["Semanas à frente", "Semana que começa em", "Previsão", "p10", "p90"]
    st.dataframe(tab.round(0), hide_index=True)

# ---- Previsões em tempo real -------------------------------------------------------
st.header("Previsões feitas em tempo real")
st.write(
    "Toda semana, a previsão publicada fica registrada e nunca é alterada. Quando a semana prevista "
    "chega, ela é comparada com os casos reais. Diferente do backtest, aqui o modelo não teve "
    "como ser ajustado depois de saber a resposta."
)
DEFINITIVO = 4  # semanas depois do alvo para considerar o número de casos estável
if acompanhamento.empty:
    st.info("O registro das previsões ainda não começou.")
else:
    acomp = acompanhamento.copy()
    acomp["data_origem"] = pd.to_datetime(acomp["data_origem"])
    avaliadas = acomp[acomp["real"].notna()]
    inicio = acomp["data_origem"].min()
    n_semanas = acomp["se_origem"].nunique()
    if avaliadas.empty:
        primeira = acomp["data_alvo"].min()
        st.info(
            f"Registro iniciado com a semana de {inicio:%d/%m/%Y} ({n_semanas} semana(s) registrada(s)). "
            f"A primeira comparação com os casos reais aparece quando chegarem os dados da semana de "
            f"{primeira:%d/%m/%Y}."
        )
    else:
        estaveis = avaliadas[avaliadas["semanas_desde_alvo"] >= DEFINITIVO]
        a1, a2, a3 = st.columns(3)
        a1.metric("Semanas registradas", n_semanas, help=f"Desde {inicio:%d/%m/%Y}.")
        a2.metric("Previsões já comparadas", len(avaliadas),
                  help=f"{len(estaveis)} delas com números já estáveis ({DEFINITIVO}+ semanas depois).")
        a3.metric("Real dentro do intervalo de 80%", f"{avaliadas['dentro_intervalo'].astype(bool).mean():.0%}")
        tab = avaliadas[avaliadas["municipio"] == municipio].sort_values(["data_alvo", "horizonte"], ascending=[False, True])
        tab = pd.DataFrame({
            "Previsão feita em": tab["data_origem"].dt.strftime("%d/%m/%Y"),
            "Semanas à frente": tab["horizonte"],
            "Semana prevista": tab["data_alvo"].dt.strftime("%d/%m/%Y"),
            "Previsto": tab["previsao"].round(0),
            "Intervalo 80%": tab["p10"].round(0).astype(int).astype(str) + " a " + tab["p90"].round(0).astype(int).astype(str),
            "Real": tab["real"].astype(int),
            "Número estável?": tab["semanas_desde_alvo"].ge(DEFINITIVO).map({True: "sim", False: "ainda pode subir"}),
        })
        st.dataframe(tab, hide_index=True)

# ---- Desempenho do modelo --------------------------------------------------------
st.header("O modelo é melhor que um palpite simples?")
st.write(
    "Backtest com janela expansível: para prever cada ano de 2023 a 2025, o modelo só foi treinado com "
    "semanas anteriores. Os baselines são *repetir a semana atual* e a *média da mesma semana nos anos anteriores*. "
    "O *Prophet* entra como comparação: um modelo de série temporal popular, que usa só a tendência e a "
    "sazonalidade dos casos, reajustado a cada semana como o LightGBM."
)

geral = metricas[metricas["ano_alvo"] == 0]
tabela = geral.pivot(index="modelo", columns="horizonte", values="MAE").round(1)
tabela.columns = [f"{h} sem." for h in tabela.columns]
picos = geral.pivot(index="modelo", columns="horizonte", values="MAE nos picos").round(1)
picos.columns = [f"{h} sem." for h in picos.columns]
cm1, cm2 = st.columns(2)
cm1.markdown("**Erro médio absoluto (casos/semana)**")
cm1.dataframe(tabela)
cm2.markdown("**Erro nas semanas de pico (10% mais altas)**")
cm2.dataframe(picos)

cobertura = metricas[(metricas["modelo"] == "LightGBM")].copy()
cobertura["periodo"] = cobertura["ano_alvo"].map(lambda a: "Total" if a == 0 else str(a))
cobertura = cobertura.pivot(index="periodo", columns="horizonte", values="Cobertura 80%").mul(100).round(0)
cobertura = cobertura.loc[sorted(cobertura.index, key=lambda p: (p == "Total", p))]
cobertura.columns = [f"{h} sem." for h in cobertura.columns]
st.markdown("**Cobertura do intervalo de 80%** (% das semanas em que o valor real ficou dentro; o ideal é 80%)")
st.dataframe(cobertura.astype(int).astype(str) + "%")
st.caption(
    "Nos picos, o modelo ainda erra mais que repetir a semana atual nos horizontes de 1 a 3 semanas: "
    "ele tende a prever a desaceleração cedo demais. Com 4 semanas de antecedência, passa a errar menos."
)

h = st.radio("Horizonte do backtest", [1, 2, 3, 4], index=3, horizontal=True,
             format_func=lambda x: f"{x} semana{'s' if x > 1 else ''} à frente")
bt = backtest[(backtest["municipio"] == municipio) & (backtest["horizonte"] == h)
              & (backtest["modelo"] == "LightGBM")].sort_values("se_alvo")
datas = historico[["geocode", "se", "data_inicio"]].rename(columns={"se": "se_alvo", "data_inicio": "data"})
bt = bt.merge(datas, on=["geocode", "se_alvo"], how="left")
fig_bt = go.Figure()
fig_bt.add_trace(go.Scatter(
    x=list(bt["data"]) + list(bt["data"])[::-1], y=list(bt["p90"]) + list(bt["p10"])[::-1],
    fill="toself", fillcolor="rgba(235,104,52,0.18)", line=dict(width=0),
    name="Intervalo 80%", hoverinfo="skip",
))
fig_bt.add_trace(go.Scatter(x=bt["data"], y=bt["real"], name="Real", mode="lines",
                            line=dict(color=COR_REAL, width=2),
                            hovertemplate="Real: %{y:.0f}<extra></extra>"))
fig_bt.add_trace(go.Scatter(x=bt["data"], y=bt["previsto"], name=f"Previsto {h} sem. antes", mode="lines",
                            line=dict(color=COR_PREV, width=2),
                            hovertemplate="Previsto: %{y:.0f}<extra></extra>"))
fig_bt.update_layout(title=f"Previsto × real em {municipio}, 2023–2025", hovermode="x unified", height=380,
                     margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15),
                     yaxis_title="Casos por semana", xaxis_hoverformat="semana de %d/%m/%Y")
st.plotly_chart(fig_bt, width="stretch")

# ---- Explicabilidade ---------------------------------------------------------------
st.header("O que pesa na previsão")
imp = importancia[importancia["horizonte"] == h].sort_values("shap_medio_abs")
fig_imp = go.Figure(go.Bar(
    x=imp["shap_medio_abs"], y=imp["feature"], orientation="h", marker_color=COR_REAL,
    hovertemplate="%{y}: %{x:.3f}<extra></extra>",
))
fig_imp.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Impacto médio |SHAP| (escala log do crescimento)")
st.plotly_chart(fig_imp, width="stretch")
st.caption("Features de clima (temp*, umid*) entram com 0 a 6 semanas de defasagem em relação à última semana observada.")
