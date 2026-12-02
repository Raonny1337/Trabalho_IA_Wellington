import json

import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.data import (
    DATE_COL,
    DOMAIN_FILENAME,
    FEATURE_COLS,
    TARGET_COL,
    decode_transaction_date,
    encode_transaction_date,
    load_and_clean_data,
    load_domain,
    load_test,
    load_train_dev,
    make_groups,
    split_and_save,
    validate_data,
    verify_sha256,
)


def test_verify_sha256_blocks_corrupted_file(tmp_path):
    """Garante que a integridade do arquivo bruto é verificavel."""
    # Cria um conteúdo deliberadamente diferente do hash registrado no módulo.
    fake_file = tmp_path / "corrompido.xlsx"
    fake_file.write_bytes(b"dados alterados")

    # A divergência de integridade deve bloquear o uso do arquivo.
    with pytest.raises(ValueError):
        verify_sha256(fake_file)


def test_no_column_removed_and_no_group_leakage(tmp_path):
    """Confere o esquema limpo e a ausência de vazamento entre conjunto e teste."""
    # Confirma o esquema limpo e garante que o índice original não permaneceu.
    df_clean, _ = load_and_clean_data()
    assert "No" not in df_clean.columns
    assert list(df_clean.columns) == FEATURE_COLS + [TARGET_COL]

    split_and_save(df_clean, output_dir=tmp_path)
    dev = pd.read_csv(tmp_path / "train_dev.csv")
    test = pd.read_csv(tmp_path / "test.csv")

    # Uma coordenada presente em um conjunto não pode aparecer no outro.
    dev_coords = set(zip(dev["X5 latitude"], dev["X6 longitude"]))
    test_coords = set(zip(test["X5 latitude"], test["X6 longitude"]))
    assert dev_coords.isdisjoint(test_coords)


def test_split_is_reproducible_and_complete(tmp_path):
    """Verifica estatísticas, completude e reprodutibilidade da divisão."""
    df_clean, stats = load_and_clean_data()
    # Estes valores documentam o estado esperado da base fornecida no projeto.
    assert stats == {"raw_rows": 414, "missing_values": 0, "exact_duplicates": 0, "clean_rows": 414}

    # Executar a divisão em dois diretórios deve produzir a mesma amostra.
    first = split_and_save(df_clean, output_dir=tmp_path / "a")
    second = split_and_save(df_clean, output_dir=tmp_path / "b")
    assert first == second
    assert first["train_dev_rows"] + first["test_rows"] == 414
    assert first["total_groups"] == 259

    a = pd.read_csv(tmp_path / "a" / "train_dev.csv")
    b = pd.read_csv(tmp_path / "b" / "train_dev.csv")
    assert a.equals(b)


def test_validate_data_rejects_invalid_values():
    """Confirma que valores fora das regras de domínio são rejeitados."""
    df_clean, _ = load_and_clean_data()
    # Primeiro assegura que a base real continua dentro das faixas válidas.
    validate_data(df_clean)  # base real é válida

    # Cada caso representa uma violação específica das regras de domínio.
    invalid_cases = {
        "X2 house age": -1.0,
        "X3 distance to the nearest MRT station": -10.0,
        "X4 number of convenience stores": 2.5,
        "X5 latitude": 90.0,
        TARGET_COL: 0.0,
    }
    for col, bad_value in invalid_cases.items():
        broken = df_clean.astype(float)  # permite inserir valor não inteiro em X4
        broken.loc[0, col] = bad_value
        with pytest.raises(ValueError):
            validate_data(broken)


def test_domain_json_matches_train_dev(tmp_path):
    """Confere se o JSON de domínio representa exatamente o desenvolvimento."""
    df_clean, _ = load_and_clean_data()
    split_and_save(df_clean, output_dir=tmp_path)

    X, y, _ = load_train_dev(tmp_path)
    domain = load_domain(tmp_path)
    # O arquivo JSON deve existir e todos os atributos precisam estar presentes.
    assert (tmp_path / DOMAIN_FILENAME).exists()
    assert set(domain["atributos"]) == set(FEATURE_COLS)
    for col in FEATURE_COLS:
        assert domain["atributos"][col]["min"] == X[col].min()
        assert domain["atributos"][col]["max"] == X[col].max()
    assert domain["alvo"]["max"] == y.max()
    json.dumps(domain)  # serializável


def test_loaders_and_groups_keep_test_isolated(tmp_path):
    """Valida os carregadores e a separação dos grupos entre os conjuntos."""
    df_clean, _ = load_and_clean_data()
    split_and_save(df_clean, output_dir=tmp_path)

    # Os carregadores devem separar corretamente os papéis de desenvolvimento e teste.
    X_dev, y_dev, groups_dev = load_train_dev(tmp_path)
    X_test, y_test = load_test(tmp_path)
    assert list(X_dev.columns) == FEATURE_COLS
    assert len(X_dev) == len(y_dev) == len(groups_dev)
    assert len(X_test) == len(y_test)

    groups_test = make_groups(X_test)
    assert set(groups_dev).isdisjoint(set(groups_test))


def test_groupkfold_does_not_split_a_building_across_folds(tmp_path):
    """Garante que o GroupKFold não divide uma coordenada entre folds."""
    df_clean, _ = load_and_clean_data()
    split_and_save(df_clean, output_dir=tmp_path)
    X_dev, y_dev, groups_dev = load_train_dev(tmp_path)

    # Em cada fold, os índices de treino e validação devem usar grupos disjuntos.
    for train_idx, val_idx in GroupKFold(n_splits=5).split(X_dev, y_dev, groups_dev):
        assert set(groups_dev.iloc[train_idx]).isdisjoint(set(groups_dev.iloc[val_idx]))


def test_paths_do_not_depend_on_current_directory(tmp_path, monkeypatch):
    """Comprova que os caminhos absolutos continuam válidos fora da raiz."""
    monkeypatch.chdir(tmp_path)
    df_clean, stats = load_and_clean_data()
    # As estatísticas e a quantidade de linhas não podem mudar com o diretório.
    assert stats["clean_rows"] == 414
    assert len(df_clean) == 414


def test_transaction_date_encoding_roundtrip():
    """Testa a conversão entre ano/mês e o formato numérico da UCI."""
    # Casos conhecidos do dataset e a representação especial de dezembro.
    assert encode_transaction_date(2013, 3) == 2013.25  # exemplo da UCI
    assert encode_transaction_date(2013, 6) == 2013.5  # exemplo da UCI
    assert encode_transaction_date(2012, 12) == 2013.0  # dezembro vira ano seguinte + 0
    assert decode_transaction_date(2013.0) == (2012, 12)

    # Os pares recorrentes devem retornar exatamente após codificar e decodificar.
    for year, month in [(2012, 8), (2012, 12), (2013, 1), (2013, 7)]:
        assert decode_transaction_date(encode_transaction_date(year, month)) == (year, month)

    # Meses fora de 1 a 12 são inválidos.
    with pytest.raises(ValueError):
        encode_transaction_date(2013, 13)


def test_all_dates_in_dataset_decode_to_consecutive_months():
    """Confere o período completo e a cobertura mensal da base limpa."""
    df_clean, _ = load_and_clean_data()
    months = sorted({decode_transaction_date(v) for v in df_clean[DATE_COL]})
    assert months[0] == (2012, 8)
    assert months[-1] == (2013, 7)
    assert len(months) == 12
