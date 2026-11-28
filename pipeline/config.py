"""Configuração compartilhada do pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "dengue.duckdb"
# Uma cópia de cada extração semanal, versionada no git
SNAPSHOT_DIR = ROOT / "data" / "snapshots"

# Municípios do RS (código IBGE de 7 dígitos)
MUNICIPIOS = {
    4314902: "Porto Alegre",
    4305108: "Caxias do Sul",
    4314407: "Pelotas",
    4316907: "Santa Maria",
    4304606: "Canoas",
}

ANO_INICIO = 2015
DOENCA = "dengue"

# Horizonte de previsão, em semanas
HORIZONTE = 4
