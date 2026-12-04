import json

import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.data import (
    ROTULOS_COLUNAS_PT,
    COLUNA_DATA,
    COLUNAS_ATRIBUTOS,
    ARQUIVO_FAIXAS_ATRIBUTOS,
    COLUNA_ALVO,
    decodificar_data_transacao,
    codificar_data_transacao,
    carregar_e_limpar_dados,
    carregar_conjunto_desenvolvimento,
    carregar_faixas_atributos,
    carregar_conjunto_teste,
    criar_grupos_imoveis,
    dividir_desenvolvimento_teste_e_salvar,
    validar_dados,
    verificar_hash_sha256,
)


def test_verify_sha256_blocks_corrupted_file(tmp_path):
    arquivo_falso = tmp_path / "corrompido.xlsx"
    arquivo_falso.write_bytes(b"dados alterados")

    with pytest.raises(ValueError):
        verificar_hash_sha256(arquivo_falso)


def test_no_column_removed_and_no_group_leakage(tmp_path):
    dados_limpos, _ = carregar_e_limpar_dados()
    assert "No" not in dados_limpos.columns
    assert list(dados_limpos.columns) == COLUNAS_ATRIBUTOS + [COLUNA_ALVO]

    dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=tmp_path)
    dados_desenvolvimento = pd.read_csv(tmp_path / "dev.csv")
    dados_teste = pd.read_csv(tmp_path / "test.csv")

    dev_coords = set(zip(dados_desenvolvimento["X5 latitude"], dados_desenvolvimento["X6 longitude"]))
    test_coords = set(zip(dados_teste["X5 latitude"], dados_teste["X6 longitude"]))
    assert dev_coords.isdisjoint(test_coords)


def test_split_is_reproducible_and_complete(tmp_path):
    dados_limpos, relatorio_limpeza = carregar_e_limpar_dados()
    assert relatorio_limpeza == {
        "raw_rows": 414,
        "missing_values": 0,
        "exact_duplicates": 0,
        "clean_rows": 414,
    }

    primeira_execucao = dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=tmp_path / "a")
    segunda_execucao = dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=tmp_path / "b")
    assert primeira_execucao == segunda_execucao
    assert primeira_execucao["dev_rows"] + primeira_execucao["test_rows"] == 414
    assert primeira_execucao["total_groups"] == 259

    dev_a = pd.read_csv(tmp_path / "a" / "dev.csv")
    dev_b = pd.read_csv(tmp_path / "b" / "dev.csv")
    assert dev_a.equals(dev_b)


def test_validate_data_rejects_invalid_values():
    dados_limpos, _ = carregar_e_limpar_dados()
    validar_dados(dados_limpos)  # base real é válida

    casos_invalidos = {
        "X2 house age": -1.0,
        "X3 distance to the nearest MRT station": -10.0,
        "X4 number of convenience stores": 2.5,
        "X5 latitude": 90.0,
        COLUNA_ALVO: 0.0,
    }
    for coluna, valor_invalido in casos_invalidos.items():
        dados_com_erro = dados_limpos.astype(float)  # permite inserir valor não inteiro em X4
        dados_com_erro.loc[0, coluna] = valor_invalido
        with pytest.raises(ValueError):
            validar_dados(dados_com_erro)


def test_feature_ranges_json_matches_dev_set(tmp_path):
    dados_limpos, _ = carregar_e_limpar_dados()
    dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=tmp_path)

    atributos_desenvolvimento, alvo_desenvolvimento, _ = carregar_conjunto_desenvolvimento(tmp_path)
    ranges = carregar_faixas_atributos(tmp_path)
    assert (tmp_path / ARQUIVO_FAIXAS_ATRIBUTOS).exists()
    assert set(ranges["features"]) == set(COLUNAS_ATRIBUTOS)
    for coluna in COLUNAS_ATRIBUTOS:
        assert ranges["features"][coluna]["min"] == atributos_desenvolvimento[coluna].min()
        assert ranges["features"][coluna]["max"] == atributos_desenvolvimento[coluna].max()
    assert ranges["target"]["max"] == alvo_desenvolvimento.max()
    json.dumps(ranges)  # serializável


def test_loaders_and_groups_keep_test_isolated(tmp_path):
    dados_limpos, _ = carregar_e_limpar_dados()
    dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=tmp_path)

    atributos_desenvolvimento, alvo_desenvolvimento, grupos_desenvolvimento = carregar_conjunto_desenvolvimento(tmp_path)
    atributos_teste, alvo_teste = carregar_conjunto_teste(tmp_path)
    assert list(atributos_desenvolvimento.columns) == COLUNAS_ATRIBUTOS
    assert len(atributos_desenvolvimento) == len(alvo_desenvolvimento) == len(grupos_desenvolvimento)
    assert len(atributos_teste) == len(alvo_teste)

    grupos_teste = criar_grupos_imoveis(atributos_teste)
    assert set(grupos_desenvolvimento).isdisjoint(set(grupos_teste))


def test_groupkfold_does_not_split_a_building_across_folds(tmp_path):
    dados_limpos, _ = carregar_e_limpar_dados()
    dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=tmp_path)
    atributos_desenvolvimento, alvo_desenvolvimento, grupos_desenvolvimento = carregar_conjunto_desenvolvimento(tmp_path)

    for indices_treino, indices_validacao in GroupKFold(n_splits=5).split(atributos_desenvolvimento, alvo_desenvolvimento, grupos_desenvolvimento):
        assert set(grupos_desenvolvimento.iloc[indices_treino]).isdisjoint(set(grupos_desenvolvimento.iloc[indices_validacao]))


def test_paths_do_not_depend_on_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dados_limpos, relatorio_limpeza = carregar_e_limpar_dados()
    assert relatorio_limpeza["clean_rows"] == 414
    assert len(dados_limpos) == 414


def test_portuguese_labels_cover_all_columns():
    assert set(ROTULOS_COLUNAS_PT) == set(COLUNAS_ATRIBUTOS) | {COLUNA_ALVO}
    assert all(label.strip() for label in ROTULOS_COLUNAS_PT.values())


def test_transaction_date_encoding_roundtrip():
    assert codificar_data_transacao(2013, 3) == 2013.25  # exemplo da UCI
    assert codificar_data_transacao(2013, 6) == 2013.5  # exemplo da UCI
    assert codificar_data_transacao(2012, 12) == 2013.0  # dezembro vira ano seguinte + 0
    assert decodificar_data_transacao(2013.0) == (2012, 12)

    for ano, mes in [(2012, 8), (2012, 12), (2013, 1), (2013, 7)]:
        assert decodificar_data_transacao(codificar_data_transacao(ano, mes)) == (ano, mes)

    with pytest.raises(ValueError):
        codificar_data_transacao(2013, 13)


def test_all_dates_in_dataset_decode_to_consecutive_months():
    dados_limpos, _ = carregar_e_limpar_dados()
    meses = sorted({decodificar_data_transacao(v) for v in dados_limpos[COLUNA_DATA]})
    assert meses[0] == (2012, 8)
    assert meses[-1] == (2013, 7)
    assert len(meses) == 12
