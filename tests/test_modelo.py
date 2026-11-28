"""Testes das peças do modelo em pipeline/train.py."""
import numpy as np
import pandas as pd

from pipeline.train import Previsor, dados_horizonte, media_sazonal, para_absoluto, para_relativo


def test_alvo_relativo_ida_e_volta():
    d = pd.DataFrame({"casos_lag0": [0.0, 3.0, 100.0, 5000.0], "alvo": [0.0, 10.0, 80.0, 7200.0]})
    np.testing.assert_allclose(para_absoluto(d, para_relativo(d).to_numpy()), d["alvo"])


def test_alvo_relativo_nunca_negativo():
    d = pd.DataFrame({"casos_lag0": [0.0, 2.0]})
    assert (para_absoluto(d, np.array([-5.0, -10.0])) >= 0).all()


def test_dados_horizonte_usa_o_alvo_certo():
    feats = pd.DataFrame({
        "se": [202301, 202302],
        "alvo_h2": [7.0, np.nan],
        "se_alvo_h2": [202303, np.nan],
    })
    d = dados_horizonte(feats, 2)
    assert len(d) == 1  # a linha sem alvo conhecido sai
    assert d["alvo"].iloc[0] == 7.0
    assert d["se_alvo"].iloc[0] == 202303
    assert d["ano_alvo"].iloc[0] == 2023


def test_media_sazonal_so_usa_anos_anteriores():
    serie = pd.DataFrame({
        "geocode": [1, 1, 1],
        "se": [202110, 202210, 202310],
        "ano_epi": [2021, 2022, 2023],
        "semana_epi": [10, 10, 10],
        "casos": [10, 30, 1000],
    })
    m = media_sazonal(serie).set_index("se")["media_sazonal"]
    assert np.isnan(m[202110])  # sem ano anterior
    assert m[202210] == 10
    assert m[202310] == 20  # média de 2021 e 2022; o próprio 2023 (1000) não entra


def test_previsor_intervalo_contem_a_previsao(feats_sinteticas):
    treino = feats_sinteticas[feats_sinteticas["ano_alvo"] < 2023]
    teste = feats_sinteticas[feats_sinteticas["ano_alvo"] == 2023]
    p = Previsor(treino, inicio_calibracao=202200)
    central, lo, hi = p.prever(teste)
    assert len(central) == len(teste)
    assert (lo >= 0).all()
    assert (lo <= central + 1e-9).all()
    assert (central <= hi + 1e-9).all()


def test_previsor_calibracao_alarga_ou_estreita_de_forma_finita(feats_sinteticas):
    treino = feats_sinteticas[feats_sinteticas["ano_alvo"] < 2023]
    p = Previsor(treino, inicio_calibracao=202200)
    assert np.isfinite(p.ajuste_lo) and np.isfinite(p.ajuste_hi)


def test_calibracao_movel_nao_usa_alvos_futuros(feats_sinteticas):
    treino = feats_sinteticas[feats_sinteticas["ano_alvo"] < 2023]
    teste = feats_sinteticas[feats_sinteticas["ano_alvo"] == 2023]
    p = Previsor(treino, inicio_calibracao=202100)
    _, lo, hi = p.prever_com_calibracao_movel(teste)

    # Muda os casos reais das semanas depois da 202326: previsões feitas até ela não mudam
    alterado = teste.copy()
    futuro = alterado["se_alvo"] > 202326
    alterado.loc[futuro, "alvo"] = alterado.loc[futuro, "alvo"] * 50
    _, lo2, hi2 = p.prever_com_calibracao_movel(alterado)

    ate = (teste["se"] <= 202326).to_numpy()
    np.testing.assert_allclose(lo[ate], lo2[ate])
    np.testing.assert_allclose(hi[ate], hi2[ate])
    # e as previsões depois dela mudam (o teste não é vazio)
    assert not np.allclose(hi[~ate], hi2[~ate])
