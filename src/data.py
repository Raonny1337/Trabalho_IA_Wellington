"""Preparação dos dados: Real Estate Valuation (UCI id 477).

Fluxo: obter/verificar o arquivo bruto -> validar e limpar -> dividir em
desenvolvimento (80%) e teste (20%) sem separar imóveis da mesma coordenada
-> salvar CSVs e o domínio observado (dominio.json).

Uso (a partir de qualquer pasta):  python src/data.py
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# --- Caminhos ancorados na raiz do repositório (não dependem da pasta atual) ---
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_FILE = RAW_DIR / "Real estate valuation data set.xlsx"
DOMAIN_FILENAME = "dominio.json"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/477/real+estate+valuation+data+set.zip"
EXPECTED_SHA256: Optional[str] = "597d72fcc6c0539e6035a033ddb387db48fff3fb1f3c98fee31fe081c64a9059"

# --- Esquema da base ---
TARGET_COL = "Y house price of unit area"  # 10.000 NTD por Ping
DATE_COL = "X1 transaction date"
AGE_COL = "X2 house age"
DIST_COL = "X3 distance to the nearest MRT station"
STORES_COL = "X4 number of convenience stores"
LAT_COL = "X5 latitude"
LON_COL = "X6 longitude"
FEATURE_COLS = [DATE_COL, AGE_COL, DIST_COL, STORES_COL, LAT_COL, LON_COL]

# Faixas aceitas na validação dos dados brutos: (mínimo, máximo); None = sem limite.
# Latitude/longitude: caixa ampla em torno de Taiwan, só para pegar erros grosseiros.
VALID_RANGES: dict[str, tuple[Optional[float], Optional[float]]] = {
    DATE_COL: (2012.0, 2014.0),
    AGE_COL: (0.0, None),
    DIST_COL: (0.0, None),
    STORES_COL: (0.0, None),
    LAT_COL: (21.5, 25.5),
    LON_COL: (119.5, 122.5),
}

# --- Protocolo de divisão ---
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ----------------------------------------------------------------------------
# Obtenção e integridade do arquivo bruto
# ----------------------------------------------------------------------------
def ensure_raw_data(file_path: Path = RAW_FILE) -> Path:
    """Usa o arquivo local em data/raw ou baixa da UCI caso não exista.

    O arquivo bruto é reutilizado para evitar um download a cada execução.
    Quando ausente, o ZIP da UCI é aberto em memória e apenas o .xlsx é salvo.
    """
    if file_path.exists():
        return file_path

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_ZIP_URL) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as zf:
            xlsx_name = [n for n in zf.namelist() if n.endswith(".xlsx")][0]
            file_path.write_bytes(zf.read(xlsx_name))
    return file_path


def verify_sha256(file_path: Path, expected_hash: Optional[str] = EXPECTED_SHA256) -> str:
    """Calcula o SHA-256 do arquivo bruto e interrompe se houver divergência.

    Essa verificação impede que o pipeline use uma versão incompleta ou
    modificada da base, mesmo que ela esteja no caminho esperado.
    """
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    if expected_hash and digest != expected_hash:
        raise ValueError(f"SHA-256 inválido! Esperado: {expected_hash} | Obtido: {digest}")
    return digest


# ----------------------------------------------------------------------------
# Validação e limpeza
# ----------------------------------------------------------------------------
def validate_data(df: pd.DataFrame) -> None:
    """Confere faixas e tipos e levanta um erro com todos os problemas encontrados.

    A validação ocorre antes da divisão, evitando que dados plausivelmente
    inválidos sejam distribuídos entre os conjuntos de treino e teste.
    """
    problems: list[str] = []

    # Faixas superiores iguais a None representam variáveis sem limite máximo.
    for col, (low, high) in VALID_RANGES.items():
        series = df[col]
        if low is not None:
            n = int((series < low).sum())
            if n:
                problems.append(f"{col}: {n} valor(es) abaixo de {low}")
        if high is not None:
            n = int((series > high).sum())
            if n:
                problems.append(f"{col}: {n} valor(es) acima de {high}")

    n = int((df[STORES_COL] != df[STORES_COL].round()).sum())
    if n:
        problems.append(f"{STORES_COL}: {n} valor(es) não inteiro(s)")

    n = int((df[TARGET_COL] <= 0).sum())
    if n:
        problems.append(f"{TARGET_COL}: {n} valor(es) menor(es) ou igual(is) a zero")

    if problems:
        raise ValueError("Dados inválidos: " + "; ".join(problems))


def load_and_clean_data(file_path: Path = RAW_FILE) -> tuple[pd.DataFrame, dict]:
    """Lê a planilha e produz o DataFrame limpo usado em todo o projeto.

    O resultado também inclui estatísticas de limpeza para permitir uma
    comparação objetiva entre o arquivo bruto e o conjunto final.
    """
    df = pd.read_excel(file_path)
    # Normaliza os nomes para evitar falhas causadas por espaços nas extremidades.
    df.columns = df.columns.str.strip()
    raw_rows = len(df)

    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas ausentes na planilha: {missing_cols}")

    # 1. Descarta o índice da linha ('No') e mantém só atributos + alvo, em ordem fixa
    df = df[FEATURE_COLS + [TARGET_COL]]

    # 2. Tipos numéricos
    try:
        df = df.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Valor não numérico na planilha: {exc}") from exc

    # 3. Ausentes
    missing_values = int(df.isna().sum().sum())
    if missing_values > 0:
        df = df.dropna()

    # 4. Faixas plausíveis
    validate_data(df)

    # 5. Duplicatas exatas (mesmos X e mesmo Y)
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    exact_duplicates = before_dedup - len(df)

    stats = {
        "raw_rows": raw_rows,
        "missing_values": missing_values,
        "exact_duplicates": exact_duplicates,
        "clean_rows": len(df),
    }
    return df, stats


# ----------------------------------------------------------------------------
# Grupos, divisão e domínio observado
# ----------------------------------------------------------------------------
def make_groups(df: pd.DataFrame) -> pd.Series:
    """Grupo = par (latitude, longitude). Aproxima 'mesmo prédio/terreno'.

    Use estes grupos na divisão treino/teste E na validação cruzada
    (GroupKFold), para que o mesmo imóvel não apareça em partes diferentes.
    """
    return df[LAT_COL].astype(str) + "_" + df[LON_COL].astype(str)


def compute_domain(train_dev: pd.DataFrame) -> dict:
    """Mínimo e máximo de cada atributo (e do alvo) no conjunto de desenvolvimento."""
    def span(col: str) -> dict:
        return {"min": float(train_dev[col].min()), "max": float(train_dev[col].max())}

    return {
        "fonte": "train_dev.csv (80% de desenvolvimento)",
        "n_registros": int(len(train_dev)),
        "atributos": {col: span(col) for col in FEATURE_COLS},
        "alvo": {"coluna": TARGET_COL, "unidade": "10.000 NTD por Ping", **span(TARGET_COL)},
    }


def split_and_save(df: pd.DataFrame, output_dir: Path = PROCESSED_DIR) -> dict:
    """Divide 80/20 mantendo imóveis da mesma coordenada no mesmo conjunto.

    Salva train_dev.csv, test.csv e dominio.json (calculado só no desenvolvimento).

    A versão fixa de random_state torna o particionamento reproduzível: duas
    execuções com os mesmos dados devem produzir exatamente as mesmas linhas.
    """
    groups = make_groups(df)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    dev_idx, test_idx = next(splitter.split(df, groups=groups))

    train_dev = df.iloc[dev_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_dev.to_csv(output_dir / "train_dev.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    (output_dir / DOMAIN_FILENAME).write_text(
        json.dumps(compute_domain(train_dev), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "total_groups": int(groups.nunique()),
        "train_dev_rows": len(train_dev),
        "test_rows": len(test),
    }


# ----------------------------------------------------------------------------
# Funções de acesso para os demais módulos (modelagem, avaliação, interface)
# ----------------------------------------------------------------------------
def _read_processed(name: str, processed_dir: Path) -> pd.DataFrame:
    path = processed_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} não encontrado. Rode `python src/data.py` primeiro.")
    return pd.read_csv(path)


def load_train_dev(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Retorna (X, y, groups) do desenvolvimento. Use groups em GroupKFold(5)."""
    df = _read_processed("train_dev.csv", processed_dir)
    return df[FEATURE_COLS], df[TARGET_COL], make_groups(df)


def load_test(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Retorna (X, y) do teste. Usar somente na avaliação final."""
    df = _read_processed("test.csv", processed_dir)
    return df[FEATURE_COLS], df[TARGET_COL]


def load_domain(processed_dir: Path = PROCESSED_DIR) -> dict:
    """Lê dominio.json (faixas observadas no desenvolvimento) para o alerta de extrapolação."""
    path = processed_dir / DOMAIN_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"{path} não encontrado. Rode `python src/data.py` primeiro.")
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Codificação da data da transação (X1 = ano + mês/12)
# ----------------------------------------------------------------------------
def encode_transaction_date(year: int, month: int) -> float:
    """Converte (ano, mês) para o formato da base: ano + mês/12.

    Exemplos da UCI: 2013.250 = março/2013; 2013.500 = junho/2013.
    Atenção: dezembro/2012 = 2013.000 (12/12 soma 1 ao ano).
    """
    if not 1 <= month <= 12:
        raise ValueError("month deve estar entre 1 e 12")
    return year + month / 12


def decode_transaction_date(value: float) -> tuple[int, int]:
    """Inverso de encode_transaction_date: retorna (ano, mês)."""
    year = int(value)
    month = round((value - year) * 12)
    if month == 0:  # valor inteiro = dezembro do ano anterior
        return year - 1, 12
    return year, month


if __name__ == "__main__":
    raw_path = ensure_raw_data()
    sha256 = verify_sha256(raw_path)
    df_clean, clean_stats = load_and_clean_data(raw_path)
    split_stats = split_and_save(df_clean)

    print(f"SHA-256: {sha256}")
    print(f"Limpeza: {clean_stats}")
    print(f"Divisão: {split_stats}")
    print(f"Domínio salvo em: {PROCESSED_DIR / DOMAIN_FILENAME}")
