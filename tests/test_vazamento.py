"""Testes de vazamento de dados nas features do dbt (gold.fct_features).

Rodam o SQL compilado do dbt sobre a camada prata cortada numa semana de origem. Se
alguma feature dependesse de semanas posteriores à origem, o valor calculado com os dados
cortados seria diferente do calculado com o histórico completo.

Precisam do banco gerado pelo pipeline e do SQL compilado (rode `dbt build` antes).
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from pipeline.config import DB_PATH, ROOT

SQL_COMPILADO = ROOT / "dbt" / "target" / "compiled" / "previsao_dengue" / "models" / "gold" / "fct_features.sql"

pytestmark = pytest.mark.skipif(
    not (DB_PATH.exists() and SQL_COMPILADO.exists()),
    reason="rode o pipeline e o dbt build antes",
)


def colunas_de_feature(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith(("alvo_", "se_alvo_")) and c != "geocode"]


@pytest.fixture(scope="module")
def silver_e_gold() -> tuple[pd.DataFrame, pd.DataFrame]:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        silver = con.sql("select * from silver.stg_infodengue").df()
        gold = con.sql("select * from gold.fct_features").df()
    return silver, gold


def gold_com_dados_ate(silver: pd.DataFrame, se_corte: int) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS dengue")
    con.execute("CREATE SCHEMA dengue.silver")
    cortada = silver[silver["se"] <= se_corte]
    con.register("cortada", cortada)
    con.execute("CREATE TABLE dengue.silver.stg_infodengue AS SELECT * FROM cortada")
    return con.sql(Path(SQL_COMPILADO).read_text(encoding="utf-8")).df()


@pytest.mark.parametrize("se_corte", [201930, 202310, 202415, 202520])
def test_features_nao_usam_semanas_futuras(silver_e_gold, se_corte):
    silver, gold = silver_e_gold
    cortado = gold_com_dados_ate(silver, se_corte)
    cols = colunas_de_feature(gold)
    a = gold[gold["se"] == se_corte].set_index("geocode")[cols].sort_index()
    b = cortado[cortado["se"] == se_corte].set_index("geocode")[cols].sort_index()
    assert len(a) == len(b) > 0
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_alvo_e_os_casos_h_semanas_depois(silver_e_gold):
    silver, gold = silver_e_gold
    casos = silver.set_index(["geocode", "se"])["casos"]
    for h in range(1, 5):
        g = gold.dropna(subset=[f"alvo_h{h}"])
        esperado = casos.loc[list(zip(g["geocode"], g[f"se_alvo_h{h}"].astype(int)))].to_numpy()
        np.testing.assert_array_equal(g[f"alvo_h{h}"].to_numpy(), esperado)
        # e a semana-alvo vem mesmo h posições depois da origem
        ordem = silver.sort_values(["geocode", "se"]).groupby("geocode")["se"].shift(-h)
        mapa = dict(zip(zip(silver.sort_values(["geocode", "se"])["geocode"],
                            silver.sort_values(["geocode", "se"])["se"]), ordem))
        np.testing.assert_array_equal(
            g[f"se_alvo_h{h}"].to_numpy(),
            np.array([mapa[(gc, se)] for gc, se in zip(g["geocode"], g["se"])]),
        )
