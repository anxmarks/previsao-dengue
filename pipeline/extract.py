"""Extração: baixa a série semanal do InfoDengue e grava na camada bronze do DuckDB.

Usa a API pública do InfoDengue (https://info.dengue.mat.br/services/api), a mesma
que o PySUS consultava no antigo módulo `Infodengue`, removido nas versões 2.x.

A cada execução, o histórico inteiro é baixado de novo, porque o InfoDengue revisa
as semanas recentes (atraso de notificação). A API só devolve a versão mais recente
de cada semana, então cada extração também é salva como um snapshot Parquet datado
em data/snapshots/, versionado no git. Com o tempo, isso permite treinar e avaliar
o modelo com os dados como eles estavam disponíveis em cada semana.

Tabelas na camada bronze:
- bronze.infodengue: a extração atual
- bronze.infodengue_snapshots: todas as extrações salvas, com a coluna extraido_em
"""
from __future__ import annotations

import datetime as dt
import io
import time

import duckdb
import pandas as pd
import requests

from pipeline.config import ANO_INICIO, DB_PATH, DOENCA, MUNICIPIOS, SNAPSHOT_DIR

API_URL = "https://info.dengue.mat.br/api/alertcity"


def baixar_municipio(geocode: int, ano_inicio: int, ano_fim: int) -> pd.DataFrame:
    params = {
        "geocode": geocode,
        "disease": DOENCA,
        "format": "csv",
        "ew_start": 1,
        "ew_end": 53,
        "ey_start": ano_inicio,
        "ey_end": ano_fim,
    }
    for tentativa in range(3):
        try:
            resp = requests.get(API_URL, params=params, timeout=60)
            resp.raise_for_status()
            break
        except requests.RequestException:
            if tentativa == 2:
                raise
            time.sleep(5 * (tentativa + 1))
    df = pd.read_csv(io.StringIO(resp.text))
    df["geocode"] = geocode
    return df


def main() -> None:
    ano_fim = dt.date.today().year
    extraido_em = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

    partes = []
    for geocode, nome in MUNICIPIOS.items():
        df = baixar_municipio(geocode, ANO_INICIO, ano_fim)
        print(f"{nome}: {len(df)} semanas")
        partes.append(df)

    bruto = pd.concat(partes, ignore_index=True)
    bruto["extraido_em"] = extraido_em

    # Snapshot do dia. Rodar de novo no mesmo dia substitui o arquivo.
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = SNAPSHOT_DIR / f"infodengue_{extraido_em:%Y-%m-%d}.parquet"
    bruto.to_parquet(snapshot, index=False)
    print(f"snapshot salvo em {snapshot.relative_to(SNAPSHOT_DIR.parents[1])}")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        con.register("bruto", bruto)
        con.execute("CREATE OR REPLACE TABLE bronze.infodengue AS SELECT * FROM bruto")
        # union_by_name: tolera colunas novas ou removidas pela API ao longo do tempo
        padrao = (SNAPSHOT_DIR / "*.parquet").as_posix()
        con.execute(
            "CREATE OR REPLACE TABLE bronze.infodengue_snapshots AS "
            f"SELECT * FROM read_parquet('{padrao}', union_by_name = true)"
        )
        n = con.execute("SELECT count(*) FROM bronze.infodengue").fetchone()[0]
        versoes = con.execute(
            "SELECT count(DISTINCT extraido_em) FROM bronze.infodengue_snapshots"
        ).fetchone()[0]
    print(f"bronze.infodengue: {n} linhas; bronze.infodengue_snapshots: {versoes} extrações")


if __name__ == "__main__":
    main()
