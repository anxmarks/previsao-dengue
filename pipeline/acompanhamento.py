"""Histórico de previsões feitas em tempo real, e a comparação delas com o que aconteceu.

Cada previsão semanal é gravada em data/previsoes_historico/, um arquivo por semana de
origem, versionado no git. O arquivo de uma semana nunca é sobrescrito: se o pipeline
rodar de novo para a mesma semana (por exemplo, depois de mudar o modelo), a previsão
registrada continua sendo a primeira. Assim o histórico mostra o que o modelo de fato
previu antes de saber a resposta, diferente do backtest, que é recalculado a cada versão.
"""
from __future__ import annotations

import os

import pandas as pd

from pipeline.config import ROOT

HISTORICO_DIR = ROOT / "data" / "previsoes_historico"


def registrar(previsoes: pd.DataFrame) -> None:
    HISTORICO_DIR.mkdir(parents=True, exist_ok=True)
    for se_origem, grupo in previsoes.groupby("se_origem"):
        caminho = HISTORICO_DIR / f"origem_{se_origem}.parquet"
        if caminho.exists():
            print(f"previsão da semana {se_origem} já registrada; mantida a original")
            continue
        grupo = grupo.copy()
        # Commit do código que gerou a previsão (definido no GitHub Actions)
        grupo["versao_codigo"] = os.environ.get("GITHUB_SHA", "local")[:7]
        grupo.to_parquet(caminho, index=False)
        print(f"previsão da semana {se_origem} registrada em {caminho.name}")


def avaliar(serie: pd.DataFrame) -> pd.DataFrame:
    """Junta cada previsão registrada com os casos da semana prevista, quando já existem.

    `real` são os casos notificados na versão mais recente dos dados. Nas semanas muito
    recentes ainda há atraso de notificação, por isso a coluna `semanas_desde_alvo`: o
    valor só deve ser considerado definitivo depois de algumas semanas.
    """
    arquivos = sorted(HISTORICO_DIR.glob("origem_*.parquet"))
    if not arquivos:
        return pd.DataFrame()
    prev = pd.concat([pd.read_parquet(a) for a in arquivos], ignore_index=True)
    prev["data_alvo"] = pd.to_datetime(prev["data_alvo"])

    real = serie[["geocode", "data_inicio", "se", "casos", "casos_est"]].copy()
    real["data_inicio"] = pd.to_datetime(real["data_inicio"])
    real = real.rename(columns={"data_inicio": "data_alvo", "se": "se_alvo", "casos": "real", "casos_est": "real_est"})

    av = prev.merge(real, on=["geocode", "data_alvo"], how="left")
    ultima = pd.to_datetime(serie["data_inicio"]).max()
    av["semanas_desde_alvo"] = ((ultima - av["data_alvo"]).dt.days // 7).where(av["real"].notna())
    av["dentro_intervalo"] = ((av["real"] >= av["p10"]) & (av["real"] <= av["p90"])).astype("boolean")
    av.loc[av["real"].isna(), "dentro_intervalo"] = pd.NA
    return av
