"""Teste da extração com a API do InfoDengue simulada (sem rede)."""
import requests

from pipeline import extract

CSV = """data_iniSE,SE,casos_est,casos
2024-01-07,202402,66.0,66
2023-12-31,202401,66.0,66
"""


class RespostaFalsa:
    def __init__(self, texto, status=200):
        self.text = texto
        self.status = status

    def raise_for_status(self):
        if self.status != 200:
            raise requests.HTTPError(f"status {self.status}")


def test_baixar_municipio_le_csv_e_marca_o_municipio(monkeypatch):
    chamadas = []

    def get_falso(url, params, timeout):
        chamadas.append(params)
        return RespostaFalsa(CSV)

    monkeypatch.setattr(extract.requests, "get", get_falso)
    df = extract.baixar_municipio(4314902, 2023, 2024)
    assert len(df) == 2
    assert (df["geocode"] == 4314902).all()
    assert chamadas[0]["disease"] == "dengue"
    assert chamadas[0]["ey_start"] == 2023 and chamadas[0]["ey_end"] == 2024


def test_baixar_municipio_tenta_de_novo_apos_falha(monkeypatch):
    respostas = iter([RespostaFalsa("", status=503), RespostaFalsa(CSV)])
    monkeypatch.setattr(extract.requests, "get", lambda url, params, timeout: next(respostas))
    monkeypatch.setattr(extract.time, "sleep", lambda s: None)
    assert len(extract.baixar_municipio(4314902, 2023, 2024)) == 2
