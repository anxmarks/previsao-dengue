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

from pipeline import acompanhamento
from pipeline.config import DB_PATH, HORIZONTE, ROOT
from pipeline.prophet_modelo import backtest_prophet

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
    # Aceleração: a curva está crescendo mais rápido ou mais devagar que antes?
    "aceleracao1", "crescimento4", "aceleracao4", "semanas_alta",
    # Indicadores do InfoDengue e nível relativo à população
    "rt", "rt_media4", "prob_rt_maior_1", "nivel_alerta", "incidencia_100k",
]

# O alvo é o crescimento em log, log1p(casos em t+h) - log1p(casos em t), e não o número
# absoluto. Árvores não extrapolam: com alvo absoluto, um modelo treinado antes de 2024
# nunca preveria uma epidemia maior que as já vistas. Com alvo relativo, ele só precisa
# aprender "quanto cresce" a partir do nível atual.
#
# A previsão central é o quantil 0,6 do crescimento, e não a média ou a mediana. Voltar da
# escala log puxa a previsão para baixo, e o modelo subestimava os picos. O 0,6 foi
# escolhido olhando só o backtest de 2023 e 2024; 2025 ficou como teste intocado.
QUANTIL_CENTRAL = 0.6

# No treino do modelo central, semanas em que os casos subiram até o alvo pesam 3 vezes
# mais. Sem isso o modelo aprende sobretudo com as semanas calmas, que são a maioria, e
# chega atrasado nas subidas: nos picos ele perdia para o baseline ingênuo. O peso 3 foi
# escolhido no backtest de 2023 e 2024, conferido com 5 sementes aleatórias; 2025 ficou
# como teste. O intervalo (p10/p90) é treinado sem peso.
PESO_SUBIDA = 3.0

# Semanas usadas para calibrar o intervalo de 80%. Com 52, a cobertura caía para 75% em
# 2024, um ano bem diferente do anterior. Com 104, a calibração vê mais de um tipo de ano.
# Escolhido no backtest de 2023 e 2024 (contra 52 semanas e janelas fixas de 2 e 3 anos).
JANELA_CALIBRACAO = 104

PARAMS = dict(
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
    l1, l2 = np.log1p(feats["casos_lag1"]), np.log1p(feats["casos_lag2"])
    l4, l8 = np.log1p(feats["casos_lag4"]), np.log1p(feats["casos_lag8"])
    feats["aceleracao1"] = (nivel - l1) - (l1 - l2)
    feats["crescimento4"] = (nivel - l4) / 4
    feats["aceleracao4"] = feats["crescimento4"] - (l4 - l8) / 4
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


def modelo(alpha: float) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**PARAMS, objective="quantile", alpha=alpha)


def peso_treino(d: pd.DataFrame) -> np.ndarray:
    """Peso maior para as semanas cujo alvo é maior que o nível atual (fase de subida)."""
    return np.where(d["alvo"] > d["casos_lag0"], PESO_SUBIDA, 1.0)


class Previsor:
    """Previsão central e intervalo de 80% para um horizonte.

    O intervalo vem de regressão quantílica (p10 e p90) com calibração conformal
    assimétrica. Sem calibração, o intervalo cobria só 62% a 74% dos casos reais no
    backtest, quase sempre errando para cima. A calibração mede, num período recente
    que os modelos quantílicos não viram, quanto cada limite precisa ser alargado para
    errar 10% de cada lado, e aplica esse ajuste aos modelos treinados com tudo.
    """

    def __init__(self, treino: pd.DataFrame, inicio_calibracao: int):
        y = para_relativo(treino)
        self.central = modelo(QUANTIL_CENTRAL).fit(treino[FEATURES], y, sample_weight=peso_treino(treino))

        base = treino[treino["se_alvo"] < inicio_calibracao]
        cal = treino[treino["se_alvo"] >= inicio_calibracao]
        y_base, y_cal = para_relativo(base), para_relativo(cal).to_numpy()
        lo0 = modelo(0.1).fit(base[FEATURES], y_base).predict(cal[FEATURES])
        hi0 = modelo(0.9).fit(base[FEATURES], y_base).predict(cal[FEATURES])
        # Resíduos de calibração: quanto o limite de baixo passou do real e o real passou
        # do limite de cima, por semana-alvo
        self.residuos = pd.DataFrame({"se_alvo": cal["se_alvo"].to_numpy(),
                                      "lo": lo0 - y_cal, "hi": y_cal - hi0})
        self.ajuste_lo = np.quantile(self.residuos["lo"], 0.9)
        self.ajuste_hi = np.quantile(self.residuos["hi"], 0.9)

        self.p10 = modelo(0.1).fit(treino[FEATURES], y)
        self.p90 = modelo(0.9).fit(treino[FEATURES], y)

    def prever(self, d: pd.DataFrame, ajuste_lo=None, ajuste_hi=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = d[FEATURES]
        a_lo = self.ajuste_lo if ajuste_lo is None else ajuste_lo
        a_hi = self.ajuste_hi if ajuste_hi is None else ajuste_hi
        central = self.central.predict(x)
        lo = np.minimum(self.p10.predict(x) - a_lo, central)
        hi = np.maximum(self.p90.predict(x) + a_hi, central)
        return para_absoluto(d, central), para_absoluto(d, lo), para_absoluto(d, hi)

    def prever_com_calibracao_movel(self, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Previsão do backtest, recalibrando o intervalo a cada semana de origem.

        Reproduz a produção, onde o modelo é retreinado toda semana e calibrado nas últimas
        JANELA_CALIBRACAO semanas: para prever a partir da semana t, usa os resíduos das
        semanas-alvo já conhecidas em t, inclusive as do próprio ano de teste.
        """
        x = d[FEATURES]
        y = para_relativo(d).to_numpy()
        residuos = pd.concat([self.residuos, pd.DataFrame({
            "se_alvo": d["se_alvo"].to_numpy(),
            "lo": self.p10.predict(x) - y,
            "hi": y - self.p90.predict(x),
        })], ignore_index=True)
        semanas = np.sort(residuos["se_alvo"].unique())
        origens = d["se"].to_numpy()
        a_lo, a_hi = np.empty(len(d)), np.empty(len(d))
        for origem in np.unique(origens):
            conhecidas = semanas[semanas <= origem][-JANELA_CALIBRACAO:]
            r = residuos[residuos["se_alvo"].isin(conhecidas)]
            linhas = origens == origem
            a_lo[linhas] = np.quantile(r["lo"], 0.9)
            a_hi[linhas] = np.quantile(r["hi"], 0.9)
        return self.prever(d, a_lo, a_hi)


def backtest(feats: pd.DataFrame, sazonal: pd.DataFrame, serie: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for h in range(1, HORIZONTE + 1):
        d = dados_horizonte(feats, h)
        for ano in ANOS_TESTE:
            treino = d[d["ano_alvo"] < ano]
            teste = d[d["ano_alvo"] == ano].copy()
            if teste.empty:
                continue
            # Calibração começa com os 2 anos antes do teste e avança semana a semana
            p = Previsor(treino, inicio_calibracao=(ano - 2) * 100)
            teste["LightGBM"], teste["p10"], teste["p90"] = p.prever_com_calibracao_movel(teste)
            teste["Ingênuo (repete a semana atual)"] = teste["casos_lag0"]
            teste = teste.merge(sazonal, left_on=["geocode", "se_alvo"], right_on=["geocode", "se"],
                                how="left", suffixes=("", "_saz"))
            teste["Média sazonal"] = teste["media_sazonal"]
            teste["horizonte"] = h
            linhas.append(teste)

    bt = pd.concat(linhas, ignore_index=True)
    modelos = ["LightGBM", "Ingênuo (repete a semana atual)", "Média sazonal"]
    bt = bt.melt(
        id_vars=["geocode", "municipio", "horizonte", "se", "se_alvo", "ano_alvo", "alvo", "p10", "p90"],
        value_vars=modelos, var_name="modelo", value_name="previsto",
    )
    # O intervalo só existe para o LightGBM
    sem_intervalo = bt["modelo"] != "LightGBM"
    bt.loc[sem_intervalo, ["p10", "p90"]] = np.nan
    bt["geocode"] = bt["geocode"].astype(int)
    bt = bt.rename(columns={"se": "se_origem", "alvo": "real"})

    # Prophet nas mesmas linhas (mesmas origens, horizontes e alvos) do LightGBM
    prophet = backtest_prophet(serie, ANOS_TESTE)
    base = bt[bt["modelo"] == "LightGBM"].drop(columns=["previsto", "modelo"])
    base[["p10", "p90"]] = np.nan
    prophet = base.merge(prophet, on=["geocode", "se_origem", "horizonte"], how="inner")
    prophet["modelo"] = "Prophet"
    return pd.concat([bt, prophet[bt.columns]], ignore_index=True)


def metricas(bt: pd.DataFrame) -> pd.DataFrame:
    bt = bt.dropna(subset=["previsto"]).copy()
    # Pico: as 10% semanas com mais casos de cada município em cada ano de teste
    limiar = bt.groupby(["geocode", "ano_alvo"])["real"].transform(lambda x: x.quantile(0.9))
    bt["pico"] = bt["real"] >= limiar
    bt["erro_abs"] = (bt["real"] - bt["previsto"]).abs()
    bt["dentro"] = (bt["real"] >= bt["p10"]) & (bt["real"] <= bt["p90"])

    def resumo(g: pd.DataFrame) -> pd.Series:
        tem_intervalo = g["p10"].notna().any()
        return pd.Series({
            "MAE": g["erro_abs"].mean(),
            "MAE nos picos": g.loc[g["pico"], "erro_abs"].mean(),
            "Viés nos picos": (g.loc[g["pico"], "previsto"] - g.loc[g["pico"], "real"]).mean(),
            "Cobertura 80%": g["dentro"].mean() if tem_intervalo else np.nan,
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
        # Calibra o intervalo nas últimas semanas com alvo conhecido
        inicio_cal = np.sort(d["se_alvo"].unique())[-JANELA_CALIBRACAO]
        p = Previsor(d, inicio_calibracao=inicio_cal)

        prev = origem[["geocode", "municipio", "se", "data_inicio"]].copy()
        prev["horizonte"] = h
        prev["data_alvo"] = pd.to_datetime(prev["data_inicio"]) + pd.to_timedelta(7 * h, unit="D")
        prev["previsao"], prev["p10"], prev["p90"] = p.prever(origem)
        previsoes.append(prev)

        # SHAP (TreeSHAP nativo do LightGBM): peso médio de cada feature, últimos 2 anos.
        # Está na escala do alvo (crescimento em log).
        recente = d[d["ano_alvo"] >= d["ano_alvo"].max() - 1]
        contrib = p.central.predict(recente[FEATURES], pred_contrib=True)[:, :-1]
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

    bt = backtest(feats, sazonal, serie)
    met = metricas(bt)
    prev, imp = treinar_final_e_prever(feats)
    acompanhamento.registrar(prev)
    acomp = acompanhamento.avaliar(serie)

    historico = serie[["geocode", "municipio", "se", "data_inicio", "casos", "casos_est",
                       "casos_est_min", "casos_est_max", "nivel_alerta", "tempmed", "umidmed"]]

    salvar({
        "historico": historico,
        "backtest": bt,
        "metricas": met,
        "previsoes": prev,
        "importancia": imp,
        "acompanhamento": acomp,
    })

    geral = met[met["ano_alvo"] == 0]
    for col in ["MAE", "MAE nos picos"]:
        print(f"{col} no backtest (2023-2025), por horizonte:")
        print(geral.pivot(index="horizonte", columns="modelo", values=col).round(1).to_string())
        print()
    lgbm = met[met["modelo"] == "LightGBM"]
    print("Cobertura do intervalo de 80% (LightGBM), por ano e horizonte:")
    print((lgbm.pivot(index="ano_alvo", columns="horizonte", values="Cobertura 80%") * 100).round(1).to_string())
    print()
    print(prev[["municipio", "horizonte", "data_alvo", "previsao", "p10", "p90"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
