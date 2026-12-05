import csv
import json
import sqlite3
from contextlib import closing
from io import StringIO
from pathlib import Path


CAMINHO_BANCO = Path(__file__).resolve().parents[1] / "data" / "historico.sqlite3"
CAMPOS_ENTRADA = (
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude",
)
CAMPOS_RESULTADO = ("prediction", "unit", "model_name", "model_version")


def _abrir_banco(caminho_banco):
    conexao = sqlite3.connect(caminho_banco)
    conexao.row_factory = sqlite3.Row
    conexao.execute("""
        CREATE TABLE IF NOT EXISTS historico (
            id INTEGER PRIMARY KEY,
            timestamp TEXT NOT NULL,
            entradas TEXT NOT NULL,
            prediction REAL NOT NULL,
            unit TEXT NOT NULL,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL
        )
    """)
    return conexao


def save_run(registro, caminho_banco=CAMINHO_BANCO):
    entradas = {campo: registro[campo] for campo in CAMPOS_ENTRADA}
    valores = (
        registro["timestamp"],
        json.dumps(entradas),
        *(registro[campo] for campo in CAMPOS_RESULTADO),
    )
    with closing(_abrir_banco(caminho_banco)) as conexao, conexao:
        conexao.execute("""
            INSERT INTO historico
                (timestamp, entradas, prediction, unit, model_name, model_version)
            VALUES (?, ?, ?, ?, ?, ?)
        """, valores)


def list_runs(caminho_banco=CAMINHO_BANCO):
    with closing(_abrir_banco(caminho_banco)) as conexao:
        linhas = conexao.execute("SELECT * FROM historico ORDER BY id DESC")
        return [
            {
                "timestamp": linha["timestamp"],
                **json.loads(linha["entradas"]),
                **{campo: linha[campo] for campo in CAMPOS_RESULTADO},
            }
            for linha in linhas
        ]


def export_csv(caminho_banco=CAMINHO_BANCO):
    saida = StringIO(newline="")
    campos = ("timestamp", *CAMPOS_ENTRADA, *CAMPOS_RESULTADO)
    escritor = csv.DictWriter(saida, fieldnames=campos)
    escritor.writeheader()
    escritor.writerows(list_runs(caminho_banco))
    return saida.getvalue()
