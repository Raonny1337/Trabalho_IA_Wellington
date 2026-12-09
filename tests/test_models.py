import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src import models as M
from src.data import (
    COLUNAS_ATRIBUTOS,
    carregar_conjunto_desenvolvimento,
    carregar_conjunto_teste,
    carregar_e_limpar_dados,
    dividir_desenvolvimento_teste_e_salvar,
)
from src.train import treinar_todos_modelos

NOMES = ["baseline", "linear", "ridge", "tree"]
LINHA = pd.DataFrame([[2013.25, 10.0, 500.0, 5, 24.98, 121.54]], columns=COLUNAS_ATRIBUTOS)


@pytest.fixture(scope="module")
def treino(tmp_path_factory):
    """Treina uma vez em pastas temporárias (não mexe em models/ nem results/)."""
    base = tmp_path_factory.mktemp("treino")
    dados, _ = carregar_e_limpar_dados()
    dividir_desenvolvimento_teste_e_salvar(dados, pasta_saida=base / "processed")
    meta = treinar_todos_modelos(base / "processed", base / "models", base / "results", verbose=False)
    return base, meta


# --- Definição dos modelos ---------------------------------------------------------------
def test_os_quatro_modelos_exigidos_existem():
    assert list(M.criar_modelos()) == NOMES


def test_grades_tem_pelo_menos_tres_valores():
    modelos = M.criar_modelos()
    assert len(modelos["ridge"][2]["modelo__alpha"]) >= 3
    assert len(modelos["tree"][2]["modelo__max_depth"]) >= 3


def test_baseline_e_dummy_de_media():
    etapa = M.criar_modelos()["baseline"][1]["modelo"]
    assert isinstance(etapa, DummyRegressor) and etapa.strategy == "mean"


def test_baseline_preve_a_media_do_treino():
    X_dev, y_dev, _ = carregar_conjunto_desenvolvimento()
    X_teste, _ = carregar_conjunto_teste()
    previsoes = M.criar_modelos()["baseline"][1].fit(X_dev, y_dev).predict(X_teste)
    assert np.allclose(previsoes, y_dev.mean())


def test_so_o_ridge_padroniza():
    for nome, (_, pipeline, _) in M.criar_modelos().items():
        assert any(isinstance(e, StandardScaler) for _, e in pipeline.steps) == (nome == "ridge")


# --- Protocolo: sem vazamento ----------------------------------------------------------------
def test_scaler_aprende_so_com_o_treino_de_cada_parte():
    X_dev, y_dev, grupos = carregar_conjunto_desenvolvimento()
    ridge = M.criar_modelos()["ridge"][1]
    for idx_treino, _ in GroupKFold(5).split(X_dev, y_dev, grupos):
        ajustado = clone(ridge).fit(X_dev.iloc[idx_treino], y_dev.iloc[idx_treino])
        assert np.allclose(ajustado["scaler"].mean_, X_dev.iloc[idx_treino].mean())
        assert not np.allclose(ajustado["scaler"].mean_, X_dev.mean())


def test_validacao_cruzada_e_groupkfold_de_5_partes():
    X_dev, y_dev, grupos = carregar_conjunto_desenvolvimento()
    _, ridge, grade = M.criar_modelos()["ridge"]
    cv = M.buscar_hiperparametros(ridge, grade, X_dev, y_dev, grupos).cv
    assert isinstance(cv, GroupKFold) and cv.n_splits == 5


def test_o_mesmo_imovel_nunca_fica_no_treino_e_na_validacao():
    X_dev, y_dev, grupos = carregar_conjunto_desenvolvimento()
    _, ridge, grade = M.criar_modelos()["ridge"]
    busca = M.buscar_hiperparametros(ridge, grade, X_dev, y_dev, grupos)
    for idx_treino, idx_validacao in busca.cv.split(X_dev, y_dev, grupos):
        assert set(grupos.iloc[idx_treino]).isdisjoint(grupos.iloc[idx_validacao])


def test_treino_recusa_vazamento(tmp_path):
    dados, _ = carregar_e_limpar_dados()
    dividir_desenvolvimento_teste_e_salvar(dados, pasta_saida=tmp_path)
    dev, teste = pd.read_csv(tmp_path / "dev.csv"), pd.read_csv(tmp_path / "test.csv")
    pd.concat([teste, dev.iloc[[0]]]).to_csv(tmp_path / "test.csv", index=False)  # imóvel do dev no teste
    with pytest.raises(ValueError, match="Vazamento"):
        treinar_todos_modelos(tmp_path, tmp_path / "m", tmp_path / "r", verbose=False)


# --- Resultado do treino -------------------------------------------------------------------------
def test_melhores_hiperparametros_estao_na_grade(treino):
    for info in treino[1]["models"].values():
        for parametro, valor in info["best_params"].items():
            assert valor in info["param_grid"][parametro]


def test_modelo_escolhido_tem_o_menor_rmse_de_validacao(treino):
    modelos = treino[1]["models"]
    assert treino[1]["selected_model"] == min(modelos, key=lambda n: modelos[n]["cv"]["rmse_mean"])


def test_modelos_reais_superam_o_baseline(treino):
    modelos = treino[1]["models"]
    for nome in ["linear", "ridge", "tree"]:
        assert modelos[nome]["cv"]["rmse_mean"] < modelos["baseline"]["cv"]["rmse_mean"]
        assert modelos[nome]["test"]["rmse"] < modelos["baseline"]["test"]["rmse"]


def test_treino_e_reprodutivel(treino, tmp_path):
    de_novo = treinar_todos_modelos(treino[0] / "processed", tmp_path / "m", tmp_path / "r", verbose=False)
    for nome in NOMES:
        for chave in ["best_params", "cv", "test"]:
            assert de_novo["models"][nome][chave] == treino[1]["models"][nome][chave]


# --- Arquivos salvos e carregamento ---------------------------------------------------------------
def test_arquivos_sao_gerados(treino):
    base = treino[0]
    for nome in NOMES:
        assert (base / "models" / f"{nome}.joblib").exists()
    for arquivo in ["models/metadata.json", "results/model_comparison.csv", "results/test_predictions.csv"]:
        assert (base / arquivo).exists()


def test_tabela_da_grade_tem_todos_os_modelos(treino):
    grade = pd.read_csv(treino[0] / "results" / "grid_search_results.csv")
    assert set(grade["model"]) == set(NOMES)
    assert len(grade[grade.model == "tree"]) == 7 * 5  # profundidades x tamanhos mínimos de folha


def test_metadados_tem_o_que_a_interface_e_a_avaliacao_usam(treino):
    meta = treino[1]
    assert meta["features"] == COLUNAS_ATRIBUTOS
    assert meta["target"]["unit"] == "10.000 NTD por Ping"
    assert set(meta["feature_ranges"]["features"]) == set(COLUNAS_ATRIBUTOS)
    assert meta["data"]["test_sha256"] and meta["scikit_learn"] and meta["seed"] == 42
    for nome, info in meta["models"].items():
        assert info["model_version"].startswith(nome) and {"mae", "rmse", "r2"} <= set(info["test"])


def test_modelo_carregado_reproduz_as_previsoes_do_treino(treino):
    base = treino[0]
    X_teste, _ = carregar_conjunto_teste(base / "processed")
    previsoes = pd.read_csv(base / "results" / "test_predictions.csv")
    for nome in NOMES:
        pipeline, info = M.carregar_pipeline(nome, base / "models")
        assert info["model_name"] == nome
        assert np.allclose(pipeline.predict(X_teste), previsoes[f"pred_{nome}"])


def test_sem_nome_carrega_o_modelo_escolhido(treino):
    _, info = M.carregar_pipeline(pasta_modelos=treino[0] / "models")
    assert info["model_name"] == treino[1]["selected_model"]


def test_mesma_entrada_gera_a_mesma_previsao(treino):
    primeira, _ = M.carregar_pipeline(pasta_modelos=treino[0] / "models")
    segunda, _ = M.carregar_pipeline(pasta_modelos=treino[0] / "models")
    assert primeira.predict(LINHA)[0] == primeira.predict(LINHA)[0] == segunda.predict(LINHA)[0]


def test_carregar_pipeline_com_modelo_desconhecido_ou_pasta_vazia(treino, tmp_path):
    with pytest.raises(KeyError):
        M.carregar_pipeline("floresta", treino[0] / "models")
    with pytest.raises(FileNotFoundError):
        M.carregar_pipeline(pasta_modelos=tmp_path / "vazio")