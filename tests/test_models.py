import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src import models as M
from src.data import (
    COLUNAS_ATRIBUTOS,
    carregar_e_limpar_dados,
    carregar_conjunto_desenvolvimento,
    carregar_conjunto_teste,
    dividir_desenvolvimento_teste_e_salvar,
)
from src.train import treinar_todos_modelos


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Roda o protocolo completo uma vez, em pastas temporárias (não toca em models/ nem results/)."""
    pasta_base = tmp_path_factory.mktemp("run")
    dados_limpos, _ = carregar_e_limpar_dados()
    dados_processados = pasta_base / "processed"
    dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=dados_processados)
    metadados = treinar_todos_modelos(dados_processados, pasta_base / "models", pasta_base / "results", verbose=False)
    return {"base": pasta_base, "processed": dados_processados, "metadata": metadados}


# --- Especificação dos modelos ---------------------------------------------------------------
def test_four_required_models_are_defined():
    assert list(M.obter_especificacoes_modelos()) == ["baseline", "linear", "ridge", "tree"]


def test_grids_meet_minimum_requirements():
    especificacoes = M.obter_especificacoes_modelos()
    assert len(especificacoes["ridge"].param_grid["regressor__alpha"]) >= 3
    assert len(set(especificacoes["tree"].param_grid["regressor__max_depth"])) >= 3
    assert especificacoes["baseline"].param_grid == {} and especificacoes["linear"].param_grid == {}


def test_baseline_is_mean_dummy():
    etapa = M.obter_especificacoes_modelos()["baseline"].fluxo_modelo.named_steps["regressor"]
    assert isinstance(etapa, DummyRegressor) and etapa.strategy == "mean"


def test_only_ridge_standardizes_and_inside_the_pipeline():
    especificacoes = M.obter_especificacoes_modelos()
    ridge_steps = [type(s) for _, s in especificacoes["ridge"].fluxo_modelo.steps]
    assert ridge_steps[0] is StandardScaler
    for nome in ("baseline", "linear", "tree"):
        assert not any(isinstance(s, StandardScaler) for _, s in especificacoes[nome].fluxo_modelo.steps)


def test_cv_is_groupkfold_5():
    validacao_cruzada = M.criar_validacao_cruzada()
    assert isinstance(validacao_cruzada, GroupKFold) and validacao_cruzada.n_splits == 5


def test_baseline_predicts_training_mean():
    atributos_desenvolvimento, alvo_desenvolvimento, _ = carregar_conjunto_desenvolvimento()
    atributos_teste, _ = carregar_conjunto_teste()
    modelo_em_fluxo = M.obter_especificacoes_modelos()["baseline"].fluxo_modelo.fit(atributos_desenvolvimento, alvo_desenvolvimento)
    previsoes = modelo_em_fluxo.predict(atributos_teste)
    assert np.allclose(previsoes, alvo_desenvolvimento.mean())


# --- Protocolo: sem vazamento e seleção só pela validação -------------------------------------
def test_scaler_is_fit_per_fold_not_on_all_data():
    """Dentro do CV, o scaler do Ridge deve ser aprendido só no treino de cada parte."""
    from sklearn.base import clone

    atributos_desenvolvimento, alvo_desenvolvimento, grupos = carregar_conjunto_desenvolvimento()
    modelo_em_fluxo = M.obter_especificacoes_modelos()["ridge"].fluxo_modelo
    media_completa = atributos_desenvolvimento.mean().to_numpy()
    for indices_treino, _ in M.criar_validacao_cruzada().split(atributos_desenvolvimento, alvo_desenvolvimento, grupos):
        parte = clone(modelo_em_fluxo).fit(atributos_desenvolvimento.iloc[indices_treino], alvo_desenvolvimento.iloc[indices_treino])
        media_parte = parte.named_steps["scaler"].mean_
        assert np.allclose(media_parte, atributos_desenvolvimento.iloc[indices_treino].mean().to_numpy())
        assert not np.allclose(media_parte, media_completa)


def test_grid_search_keeps_buildings_in_one_fold():
    atributos_desenvolvimento, alvo_desenvolvimento, grupos = carregar_conjunto_desenvolvimento()
    busca = M.executar_busca_grade(M.obter_especificacoes_modelos()["ridge"], atributos_desenvolvimento, alvo_desenvolvimento, grupos)
    for indices_treino, indices_validacao in busca.cv.split(atributos_desenvolvimento, alvo_desenvolvimento, grupos):
        assert set(grupos.iloc[indices_treino]).isdisjoint(set(grupos.iloc[indices_validacao]))


def test_best_params_are_inside_the_grid(trained):
    for nome, informacoes in trained["metadata"]["models"].items():
        for parametro, valor in informacoes["best_params"].items():
            assert valor in informacoes["param_grid"][parametro], (nome, parametro)


def test_selected_model_is_best_on_validation_not_test(trained):
    models = trained["metadata"]["models"]
    by_val = min(models, key=lambda quantidade: models[quantidade]["cv"]["rmse_mean"])
    assert trained["metadata"]["selected_model"] == by_val
    assert "teste não participa" in trained["metadata"]["protocol"]["selection_rule"]


def test_models_beat_the_baseline_on_validation(trained):
    models = trained["metadata"]["models"]
    for nome in ("linear", "ridge", "tree"):
        assert models[nome]["cv"]["rmse_mean"] < models["baseline"]["cv"]["rmse_mean"]
        assert models[nome]["test"]["mae"] < models["baseline"]["test"]["mae"]


# --- Artefatos salvos ----------------------------------------------------------------------------
def test_artifacts_are_written(trained):
    pasta_modelos, pasta_resultados = trained["base"] / "models", trained["base"] / "results"
    for nome in ("baseline", "linear", "ridge", "tree"):
        assert (pasta_modelos / f"{nome}.joblib").exists()
    assert (pasta_modelos / "metadata.json").exists()
    for f in ("grid_search_results.csv", "model_comparison.csv", "test_predictions.csv"):
        assert (pasta_resultados / f).exists()

    grade_resultados = pd.read_csv(pasta_resultados / "grid_search_results.csv")
    assert set(grade_resultados["model"]) == {"baseline", "linear", "ridge", "tree"}
    assert grade_resultados[grade_resultados.model == "ridge"].shape[0] >= 3
    assert grade_resultados[grade_resultados.model == "tree"]["max_depth"].nunique() >= 3
    assert grade_resultados.groupby("model")["selected"].sum().eq(1).all()


def test_metadata_has_everything_the_interface_and_report_need(trained):
    meta = json.loads((trained["base"] / "models" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["features"] == COLUNAS_ATRIBUTOS
    assert meta["target"]["unit"] == "10.000 NTD por Ping"
    assert meta["protocol"]["seed"] == 42
    assert meta["environment"]["scikit_learn"]
    assert set(meta["feature_ranges"]["features"]) == set(COLUNAS_ATRIBUTOS)
    assert meta["data"]["dev_rows"] + meta["data"]["test_rows"] == 414
    assert meta["data"]["raw_sha256"] and meta["data"]["dev_sha256"] and meta["data"]["test_sha256"]
    assert "avaliação imobiliária oficial" in meta["disclaimer"]
    for informacoes in meta["models"].values():
        assert {"mae", "rmse", "r2"} <= set(informacoes["test"])
        assert {"mae_mean", "rmse_mean", "r2_mean", "rmse_std"} <= set(informacoes["cv"])
        assert informacoes["model_version"].startswith(informacoes["file"].removesuffix(".joblib"))


def test_load_pipeline_roundtrip_matches_training(trained):
    pasta_modelos = trained["base"] / "models"
    atributos_teste, _ = carregar_conjunto_teste(trained["processed"])
    previsoes_salvas = pd.read_csv(trained["base"] / "results" / "test_predictions.csv")
    for nome in ("baseline", "linear", "ridge", "tree"):
        modelo_em_fluxo, informacoes = M.carregar_pipeline(nome, pasta_modelos)
        assert informacoes["model_name"] == nome
        assert np.allclose(modelo_em_fluxo.predict(atributos_teste), previsoes_salvas[f"pred_{nome}"])


def test_load_pipeline_defaults_to_selected_model(trained):
    _, informacoes = M.carregar_pipeline(pasta_modelos=trained["base"] / "models")
    assert informacoes["model_name"] == trained["metadata"]["selected_model"]


def test_same_input_gives_same_prediction(trained):
    modelo_em_fluxo, _ = M.carregar_pipeline(pasta_modelos=trained["base"] / "models")
    linha = pd.DataFrame([[2013.25, 10.0, 500.0, 5, 24.98, 121.54]], columns=COLUNAS_ATRIBUTOS)
    assert modelo_em_fluxo.predict(linha)[0] == modelo_em_fluxo.predict(linha)[0]
    segunda_execucao, _ = M.carregar_pipeline(pasta_modelos=trained["base"] / "models")
    assert segunda_execucao.predict(linha)[0] == modelo_em_fluxo.predict(linha)[0]


def test_load_pipeline_detects_tampered_file(trained, tmp_path):
    import shutil

    copia = tmp_path / "models"
    shutil.copytree(trained["base"] / "models", copia)
    (copia / "tree.joblib").write_bytes(b"corrompido")
    with pytest.raises(ValueError):
        M.carregar_pipeline("tree", copia)


def test_load_pipeline_unknown_model_and_missing_dir(trained, tmp_path):
    with pytest.raises(KeyError):
        M.carregar_pipeline("floresta", trained["base"] / "models")
    with pytest.raises(FileNotFoundError):
        M.carregar_pipeline(pasta_modelos=tmp_path / "vazio")


def test_training_is_reproducible(trained, tmp_path):
    segunda_execucao = treinar_todos_modelos(trained["processed"], tmp_path / "m", tmp_path / "r", verbose=False)
    primeira_execucao = trained["metadata"]
    assert segunda_execucao["selected_model"] == primeira_execucao["selected_model"]
    for nome in primeira_execucao["models"]:
        assert segunda_execucao["models"][nome]["best_params"] == primeira_execucao["models"][nome]["best_params"]
        assert segunda_execucao["models"][nome]["cv"] == primeira_execucao["models"][nome]["cv"]
        assert segunda_execucao["models"][nome]["test"] == primeira_execucao["models"][nome]["test"]


def test_train_refuses_leaky_split(tmp_path):
    """Se o teste tiver imóvel (coordenada) que está no desenvolvimento, o treino deve parar."""
    dados_limpos, _ = carregar_e_limpar_dados()
    dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=tmp_path)
    desenvolvimento = pd.read_csv(tmp_path / "dev.csv")
    teste = pd.read_csv(tmp_path / "test.csv")
    teste = pd.concat([teste, desenvolvimento.iloc[[0]]], ignore_index=True)  # mistura um imóvel do dev no teste
    teste.to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(ValueError, match="Vazamento"):
        treinar_todos_modelos(tmp_path, tmp_path / "m", tmp_path / "r", verbose=False)