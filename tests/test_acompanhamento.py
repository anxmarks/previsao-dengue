"""Testes do registro de previsões em tempo real (pipeline/acompanhamento.py)."""
import pandas as pd
import pytest

from pipeline import acompanhamento


@pytest.fixture
def pasta_historico(tmp_path, monkeypatch):
    monkeypatch.setattr(acompanhamento, "HISTORICO_DIR", tmp_path)
    return tmp_path


def previsoes(se_origem: int, data_origem: str, valor: float) -> pd.DataFrame:
    origem = pd.Timestamp(data_origem)
    return pd.DataFrame({
        "geocode": [1, 1],
        "municipio": ["A", "A"],
        "se_origem": [se_origem, se_origem],
        "data_origem": [origem, origem],
        "horizonte": [1, 2],
        "data_alvo": [origem + pd.Timedelta(days=7), origem + pd.Timedelta(days=14)],
        "previsao": [valor, valor],
        "p10": [valor - 5, valor - 5],
        "p90": [valor + 5, valor + 5],
    })


def test_registro_nunca_sobrescreve(pasta_historico):
    acompanhamento.registrar(previsoes(202601, "2026-01-04", 10.0))
    acompanhamento.registrar(previsoes(202601, "2026-01-04", 999.0))  # modelo mudou na mesma semana
    salvo = pd.read_parquet(pasta_historico / "origem_202601.parquet")
    assert (salvo["previsao"] == 10.0).all()


def test_registro_guarda_versao_do_codigo(pasta_historico, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "abcdef1234567")
    acompanhamento.registrar(previsoes(202601, "2026-01-04", 10.0))
    salvo = pd.read_parquet(pasta_historico / "origem_202601.parquet")
    assert (salvo["versao_codigo"] == "abcdef1").all()


def test_avaliar_compara_so_semanas_que_ja_chegaram(pasta_historico):
    acompanhamento.registrar(previsoes(202601, "2026-01-04", 10.0))
    # A série real só tem a semana de 11/01: a de 18/01 ainda não chegou
    serie = pd.DataFrame({
        "geocode": [1, 1],
        "data_inicio": [pd.Timestamp("2026-01-04"), pd.Timestamp("2026-01-11")],
        "se": [202601, 202602],
        "casos": [8, 12],
        "casos_est": [8.0, 13.0],
    })
    av = acompanhamento.avaliar(serie).set_index("horizonte")
    assert av.loc[1, "real"] == 12
    assert bool(av.loc[1, "dentro_intervalo"])  # 12 está entre 5 e 15
    assert av.loc[1, "semanas_desde_alvo"] == 0
    assert pd.isna(av.loc[2, "real"])
    assert pd.isna(av.loc[2, "dentro_intervalo"])


def test_avaliar_sem_registros_devolve_vazio(pasta_historico):
    assert acompanhamento.avaliar(pd.DataFrame()).empty
