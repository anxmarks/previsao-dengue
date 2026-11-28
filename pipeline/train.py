"""Modelagem: backtest temporal, comparação com baselines e previsão das próximas semanas.

Para cada horizonte h (1 a 4 semanas) treina um modelo direto LightGBM sobre
gold.fct_features. Resultados vão para o schema `previsao` do DuckDB e para
arquivos Parquet em data/app/, que o app Streamlit lê.

Validação: backtest por ano com janela expansível. Para testar o ano Y, o modelo
só vê linhas cujo ALVO cai antes de Y. Nunca split aleatório.
"""
from __future__ import annotations

import datetime as dt

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline.config import DB_PATH, HORIZONTE, ROOT

APP_DIR = ROOT / "data" / "app"
ANOS_TESTE = [2023, 2024, 2025]

FEATURES = [
    "geocode",
    "casos_lag0", "casos_lag1", "casos_lag3", "casos_lag7",
    "casos_media4", "casos_media8", "casos_variacao1",
    "tempmed_lag0", "tempmed_lag2", "tempmed_lag4", "tempmed_lag6", "tempmin_media8",
    "umidmed_lag0", "umidmed_lag2", "umidmed_lag4", "umidmed_lag6",
    "casos_ano_anterior",
    "semana_sin", "semana_cos",
    # Razões em escala log: descrevem a tendência sem depender do tamanho da epidemia
    "log_razao_lag1", "log_razao_media8", "log_razao_ano_anterior",
]

# O alvo é o crescimento em log, log1p(casos em t+h) - log1p(casos em t), e não o número
# absoluto. Árvores não extrapolam: com alvo absoluto, um modelo treinado antes de 2024
# nunca preveria uma epidemia maior que as já vistas. Com alvo relativo, ele só precisa
# aprender "quanto cresce" a partir do nível atual.
PARAMS = dict(
    objective="huber",
    alpha=1.0,
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    random_state=42,
)


def carregar() -> tuple[pd.DataFrame, pd.DataFrame]:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        feats = con.sql("select * from gold.fct_features order by geocode, se").df()
        serie = con.sql("select * from silver.stg_infodengue order by geocode, se").df()
    feats["geocode"] = feats["geocode"].astype("category")
    nivel = np.log1p(feats["casos_lag0"])
    feats["log_razao_lag1"] = nivel - np.log1p(feats["casos_lag1"])
    feats["log_razao_media8"] = nivel - np.log1p(feats["casos_media8"])
    feats["log_razao_ano_anterior"] = nivel - np.log1p(feats["casos_ano_anterior"])
    return feats, serie


def para_relativo(d: pd.DataFrame) -> pd.Series:
    return np.log1p(d["alvo"]) - np.log1p(d["casos_lag0"])


def para_absoluto(d: pd.DataFrame, pred_rel: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.log1p(d["casos_lag0"].to_numpy()) + pred_rel), 0, None)


def media_sazonal(serie: pd.DataFrame) -> pd.DataFrame:
    """Média dos casos na mesma semana epidemiológica, só nos anos anteriores."""
    s = serie[["geocode", "se", "ano_epi", "semana_epi", "casos"]].sort_values(["geocode", "semana_epi", "ano_epi"])
    s["media_sazonal"] = (
        s.groupby(["geocode", "semana_epi"])["casos"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )
    return s[["geocode", "se", "media_sazonal"]]


def dados_horizonte(feats: pd.DataFrame, h: int) -> pd.DataFrame:
    d = feats.dropna(subset=[f"alvo_h{h}"]).copy()
    d["alvo"] = d[f"alvo_h{h}"]
    d["se_alvo"] = d[f"se_alvo_h{h}"].astype(int)
    d["ano_alvo"] = d["se_alvo"] // 100
    return d


def modelo(alpha: float | None = None) -> lgb.LGBMRegressor:
    if alpha is None:
        return lgb.LGBMRegressor(**PARAMS)
    return lgb.LGBMRegressor(**{**PARAMS, "objective": "quantile", "alpha": alpha})


def backtest(feats: pd.DataFrame, sazonal: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for h in range(1, HORIZONTE + 1):
        d = dados_horizonte(feats, h)
        for ano in ANOS_TESTE:
            treino = d[d["ano_alvo"] < ano]
            teste = d[d["ano_alvo"] == ano].copy()
            if teste.empty:
                continue
            m = modelo().fit(treino[FEATURES], para_relativo(treino))
            teste["LightGBM"] = para_absoluto(teste, m.predict(teste[FEATURES]))
            teste["Ingênuo (repete a semana atual)"] = teste["casos_lag0"]
            teste = teste.merge(sazonal, left_on=["geocode", "se_alvo"], right_on=["geocode", "se"],
                                how="left", suffixes=("", "_saz"))
            teste["Média sazonal"] = teste["media_sazonal"]
            teste["horizonte"] = h
            linhas.append(teste)

    bt = pd.concat(linhas, ignore_index=True)
    modelos = ["LightGBM", "Ingênuo (repete a semana atual)", "Média sazonal"]
    bt = bt.melt(
        id_vars=["geocode", "municipio", "horizonte", "se", "se_alvo", "ano_alvo", "alvo"],
        value_vars=modelos, var_name="modelo", value_name="previsto",
    )
    bt["geocode"] = bt["geocode"].astype(int)
    return bt.rename(columns={"se": "se_origem", "alvo": "real"})


def metricas(bt: pd.DataFrame) -> pd.DataFrame:
    bt = bt.dropna(subset=["previsto"]).copy()
    # Pico: as 10% semanas com mais casos de cada município em cada ano de teste
    limiar = bt.groupby(["geocode", "ano_alvo"])["real"].transform(lambda x: x.quantile(0.9))
    bt["pico"] = bt["real"] >= limiar
    bt["erro_abs"] = (bt["real"] - bt["previsto"]).abs()

    def resumo(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "MAE": g["erro_abs"].mean(),
            "MAE nos picos": g.loc[g["pico"], "erro_abs"].mean(),
            "n": len(g),
        })

    por_ano = bt.groupby(["horizonte", "ano_alvo", "modelo"]).apply(resumo, include_groups=False).reset_index()
    geral = bt.groupby(["horizonte", "modelo"]).apply(resumo, include_groups=False).reset_index()
    geral["ano_alvo"] = 0  # 0 = todos os anos de teste
    return pd.concat([geral, por_ano], ignore_index=True)


def treinar_final_e_prever(feats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treina com todo o histórico e prevê a partir da última semana de cada município."""
    origem = feats.sort_values("se").groupby("geocode", observed=True).tail(1)
    previsoes, importancias = [], []
    for h in range(1, HORIZONTE + 1):
        d = dados_horizonte(feats, h)
        y = para_relativo(d)
        m = modelo().fit(d[FEATURES], y)
        p10 = modelo(0.1).fit(d[FEATURES], y)
        p90 = modelo(0.9).fit(d[FEATURES], y)

        prev = origem[["geocode", "municipio", "se", "data_inicio"]].copy()
        prev["horizonte"] = h
        prev["data_alvo"] = pd.to_datetime(prev["data_inicio"]) + pd.to_timedelta(7 * h, unit="D")
        central = para_absoluto(origem, m.predict(origem[FEATURES]))
        prev["previsao"] = central
        # Garante intervalo coerente mesmo se os quantis se cruzarem
        lo = para_absoluto(origem, p10.predict(origem[FEATURES]))
        hi = para_absoluto(origem, p90.predict(origem[FEATURES]))
        prev["p10"] = np.clip(np.minimum(np.minimum(lo, hi), central), 0, None)
        prev["p90"] = np.maximum(np.maximum(lo, hi), central)
        previsoes.append(prev)

        # SHAP (TreeSHAP nativo do LightGBM): peso médio de cada feature, últimos 2 anos.
        # Está na escala do alvo (crescimento em log).
        recente = d[d["ano_alvo"] >= d["ano_alvo"].max() - 1]
        contrib = m.predict(recente[FEATURES], pred_contrib=True)[:, :-1]
        importancias.append(pd.DataFrame({
            "horizonte": h,
            "feature": FEATURES,
            "shap_medio_abs": np.abs(contrib).mean(axis=0),
        }))

    prev = pd.concat(previsoes, ignore_index=True).rename(columns={"se": "se_origem", "data_inicio": "data_origem"})
    prev["geocode"] = prev["geocode"].astype(int)
    prev["gerado_em"] = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    return prev, pd.concat(importancias, ignore_index=True)


def salvar(tabelas: dict[str, pd.DataFrame]) -> None:
    APP_DIR.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS previsao")
        for nome, df in tabelas.items():
            con.register("tmp", df)
            con.execute(f"CREATE OR REPLACE TABLE previsao.{nome} AS SELECT * FROM tmp")
            con.unregister("tmp")
            df.to_parquet(APP_DIR / f"{nome}.parquet", index=False)


def main() -> None:
    feats, serie = carregar()
    sazonal = media_sazonal(serie)

    bt = backtest(feats, sazonal)
    met = metricas(bt)
    prev, imp = treinar_final_e_prever(feats)

    historico = serie[["geocode", "municipio", "se", "data_inicio", "casos", "casos_est",
                       "casos_est_min", "casos_est_max", "nivel_alerta", "tempmed", "umidmed"]]

    salvar({
        "historico": historico,
        "backtest": bt,
        "metricas": met,
        "previsoes": prev,
        "importancia": imp,
    })

    geral = met[met["ano_alvo"] == 0].pivot(index="horizonte", columns="modelo", values="MAE").round(1)
    print("MAE no backtest (2023-2025), por horizonte:")
    print(geral.to_string())
    print()
    print(prev[["municipio", "horizonte", "data_alvo", "previsao", "p10", "p90"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
