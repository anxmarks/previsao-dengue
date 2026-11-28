import numpy as np
import pandas as pd
import pytest

from pipeline.train import FEATURES


@pytest.fixture
def feats_sinteticas() -> pd.DataFrame:
    """Tabela no formato de gold.fct_features (com as features derivadas), dados aleatórios.

    Dois municípios, semanas de 2019 a 2023, para treinar e calibrar um Previsor rápido.
    """
    rng = np.random.default_rng(0)
    semanas = [ano * 100 + s for ano in range(2019, 2024) for s in range(1, 53)]
    linhas = []
    for geocode in (1, 2):
        for se in semanas:
            linhas.append({"geocode": geocode, "se": se})
    d = pd.DataFrame(linhas)
    for col in FEATURES:
        if col != "geocode":
            d[col] = rng.normal(size=len(d))
    d["casos_lag0"] = rng.poisson(50, size=len(d)).astype(float)
    d["alvo"] = rng.poisson(50, size=len(d)).astype(float)
    d["se_alvo"] = d["se"]
    d["ano_alvo"] = d["se"] // 100
    d["geocode"] = d["geocode"].astype("category")
    return d
