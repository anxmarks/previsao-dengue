"""Prophet como modelo de comparação no backtest.

Univariado, por município: ajusta log1p(casos) com sazonalidade anual e prevê as 4
semanas seguintes. É reajustado a cada semana de origem, como o LightGBM, para que a
comparação seja justa. Até a origem, usa casos_est, a mesma série que alimenta as
features do LightGBM.

changepoint_prior_scale=5 deixa a tendência bem flexível. Com o valor padrão (0,05),
o Prophet errava de 30% a 45% mais; foi testado para dar a ele a melhor chance.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from pipeline.config import HORIZONTE

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _prever(hist: pd.DataFrame) -> np.ndarray:
    from prophet import Prophet

    df = pd.DataFrame({"ds": pd.to_datetime(hist["data_inicio"]), "y": np.log1p(hist["casos_est"])})
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=5,
        uncertainty_samples=0,
    )
    m.fit(df)
    futuro = pd.DataFrame({"ds": df["ds"].iloc[-1] + pd.to_timedelta(7 * np.arange(1, HORIZONTE + 1), unit="D")})
    return np.clip(np.expm1(m.predict(futuro)["yhat"].to_numpy()), 0, None)


def backtest_prophet(serie: pd.DataFrame, anos_teste: list[int]) -> pd.DataFrame:
    """Previsões do Prophet para todo alvo que cai nos anos de teste.

    Retorna geocode, se_origem, horizonte e previsto.
    """
    linhas = []
    for geocode, s in serie.groupby("geocode"):
        s = s.sort_values("se").reset_index(drop=True)
        se = s["se"].to_numpy()
        for i in range(len(s) - 1):
            horizontes = [h for h in range(1, HORIZONTE + 1) if i + h < len(s) and se[i + h] // 100 in anos_teste]
            if not horizontes:
                continue
            prev = _prever(s.iloc[: i + 1])
            for h in horizontes:
                linhas.append({"geocode": int(geocode), "se_origem": int(se[i]), "horizonte": h,
                               "previsto": prev[h - 1]})
    return pd.DataFrame(linhas)
