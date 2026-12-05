import numpy as np
import pandas as pd
import pytest

from src import evaluate as E
from src.data import carregar_e_limpar_dados, dividir_desenvolvimento_teste_e_salvar
from src.train import treinar_todos_modelos


@pytest.fixture(scope="module")
def execucao(tmp_path_factory):
    """Prepara os dados, treina e avalia tudo uma vez, usando pastas temporárias.

    Assim, os testes não alteram as pastas models/ e results/ do projeto.
    """
    pasta_base = tmp_path_factory.mktemp("avaliacao")
    dados_limpos, _ = carregar_e_limpar_dados()
    pasta_dados = pasta_base / "processed"
    dividir_desenvolvimento_teste_e_salvar(dados_limpos, pasta_saida=pasta_dados)

    info_treino = treinar_todos_modelos(
        pasta_dados,
        pasta_base / "models",
        pasta_base / "results",
        verbose=False,
    )
    resultados = E.avaliar_todos_os_modelos(
        pasta_dados,
        pasta_base / "models",
        pasta_base / "results",
        mostrar_detalhes=False,
    )

    return {
        "pasta_base": pasta_base,
        "pasta_dados": pasta_dados,
        "informacoes_treino": info_treino,
        "resultados": resultados,
    }


# --- Arquivos gerados ------------------------------------------------------------------------


def test_todos_os_arquivos_de_saida_sao_criados(execucao):
    pasta_resultados = execucao["pasta_base"] / "results"

    for nome_arquivo in [
        "metrics_summary.csv",
        "top_errors.csv",
        "errors_by_price_band.csv",
        "evaluation_info.json",
    ]:
        assert (pasta_resultados / nome_arquivo).exists(), nome_arquivo

    for nome_arquivo in [
        "observed_vs_predicted_all_models.png",
        "observed_vs_predicted_selected_model.png",
        "mae_by_price_band.png",
    ]:
        assert (pasta_resultados / "figures" / nome_arquivo).exists(), nome_arquivo


# --- Métricas --------------------------------------------------------------------------------


def test_metricas_incluem_os_quatro_modelos_e_as_tres_medidas(execucao):
    metricas = execucao["resultados"]["metrics"]

    assert list(metricas["model"]) == ["baseline", "linear", "ridge", "tree"]

    for coluna in ["test_mae", "test_rmse", "test_r2"]:
        assert metricas[coluna].notna().all()


def test_metricas_do_teste_sao_iguais_as_salvas_durante_o_treino(execucao):
    """A avaliação usa os modelos salvos e deve chegar aos mesmos resultados do treinamento."""
    metricas = execucao["resultados"]["metrics"].set_index("model")

    for nome_modelo, informacoes in execucao["informacoes_treino"]["models"].items():
        assert metricas.loc[nome_modelo, "test_mae"] == pytest.approx(informacoes["test"]["mae"])
        assert metricas.loc[nome_modelo, "test_rmse"] == pytest.approx(informacoes["test"]["rmse"])
        assert metricas.loc[nome_modelo, "test_r2"] == pytest.approx(informacoes["test"]["r2"])


def test_previsoes_sao_iguais_as_geradas_durante_o_treino(execucao):
    """Confere se a avaliação reproduz as previsões que o treinamento salvou."""
    previsoes_treino = pd.read_csv(execucao["pasta_base"] / "results" / "test_predictions.csv")
    previsoes_avaliacao = execucao["resultados"]["predictions"]

    for nome_modelo in ["baseline", "linear", "ridge", "tree"]:
        assert np.allclose(
            previsoes_avaliacao[f"pred_{nome_modelo}"],
            previsoes_treino[f"pred_{nome_modelo}"],
        )


def test_modelo_selecionado_veio_da_validacao_e_nao_do_teste(execucao):
    metricas = execucao["resultados"]["metrics"]
    modelo_selecionado = metricas[metricas["selected_by_validation"]]

    assert len(modelo_selecionado) == 1
    assert modelo_selecionado.iloc[0]["model"] == execucao["informacoes_treino"]["selected_model"]

    # O modelo escolhido deve ser aquele com o menor RMSE na validação.
    assert modelo_selecionado.iloc[0]["val_rmse"] == metricas["val_rmse"].min()


# --- Maiores erros ---------------------------------------------------------------------------


def test_erro_e_a_diferenca_entre_previsao_e_preco_real(execucao):
    maiores_erros = execucao["resultados"]["top_errors"]
    primeiro_erro = maiores_erros.iloc[0]

    assert primeiro_erro["error"] == pytest.approx(
        primeiro_erro["y_pred"] - primeiro_erro["y_true"]
    )
    assert primeiro_erro["direction"] == (
        "superestimou" if primeiro_erro["error"] > 0 else "subestimou"
    )


def test_lista_mostra_realmente_os_maiores_erros(execucao):
    previsoes = execucao["resultados"]["predictions"]
    maiores_erros = execucao["resultados"]["top_errors"]
    nome_modelo = execucao["informacoes_treino"]["selected_model"]

    erros_absolutos = (
        previsoes[f"pred_{nome_modelo}"] - previsoes["y_true"]
    ).abs()
    linhas_esperadas = (
        erros_absolutos.sort_values(ascending=False)
        .head(E.QUANTIDADE_DE_MAIORES_ERROS)
        .index.tolist()
    )

    assert len(maiores_erros) == E.QUANTIDADE_DE_MAIORES_ERROS
    assert maiores_erros["test_row"].tolist() == linhas_esperadas
    assert maiores_erros["abs_error"].is_monotonic_decreasing
    assert maiores_erros["rank"].tolist() == list(
        range(1, E.QUANTIDADE_DE_MAIORES_ERROS + 1)
    )


# --- Faixas de preço -------------------------------------------------------------------------


def test_nomes_das_faixas_de_preco():
    assert E.criar_nomes_das_faixas([0, 30, 40, np.inf]) == [
        "0 a 30",
        "30 a 40",
        "40 ou mais",
    ]


def test_limite_da_faixa_entra_na_faixa_seguinte():
    precos_reais = pd.Series([29.9, 30.0, 39.9, 40.0, 100.0])

    faixas = E.identificar_faixa_de_preco(
        precos_reais,
        limites_faixas=[0, 30, 40, np.inf],
    ).astype(str).tolist()

    assert faixas == ["0 a 30", "30 a 40", "30 a 40", "40 ou mais", "40 ou mais"]


def test_todos_os_imoveis_do_teste_entram_em_uma_unica_faixa(execucao):
    previsoes = execucao["resultados"]["predictions"]
    faixas = E.identificar_faixa_de_preco(previsoes["y_true"])

    assert faixas.notna().all()

    tabela_faixas = execucao["resultados"]["bands"]
    quantidade_por_faixa = tabela_faixas.drop_duplicates("price_band")["n"]

    assert quantidade_por_faixa.sum() == len(previsoes)

    # Cada faixa deve aparecer uma vez para cada um dos quatro modelos.
    assert tabela_faixas.groupby("price_band")["model"].count().eq(4).all()


def test_mae_da_faixa_confere_com_o_calculo_manual(execucao):
    previsoes = execucao["resultados"]["predictions"]
    tabela_faixas = execucao["resultados"]["bands"]
    faixas = E.identificar_faixa_de_preco(previsoes["y_true"])

    primeira_faixa = E.criar_nomes_das_faixas(E.LIMITES_DAS_FAIXAS_DE_PRECO)[0]
    imoveis_na_faixa = previsoes[(faixas == primeira_faixa).to_numpy()]

    mae_calculado = (
        imoveis_na_faixa["pred_linear"] - imoveis_na_faixa["y_true"]
    ).abs().mean()

    mae_da_tabela = tabela_faixas[
        (tabela_faixas["price_band"] == primeira_faixa)
        & (tabela_faixas["model"] == "linear")
    ]["mae"].iloc[0]

    assert mae_da_tabela == pytest.approx(mae_calculado)


# --- Protocolo -------------------------------------------------------------------------------


def test_avaliacao_produz_os_mesmos_resultados_quando_executada_novamente(execucao):
    """Executar a avaliação de novo, com os mesmos dados e modelos, deve dar o mesmo resultado."""
    segunda_avaliacao = E.avaliar_todos_os_modelos(
        execucao["pasta_dados"],
        execucao["pasta_base"] / "models",
        execucao["pasta_base"] / "resultados_novamente",
        mostrar_detalhes=False,
    )

    pd.testing.assert_frame_equal(
        execucao["resultados"]["metrics"],
        segunda_avaliacao["metrics"],
    )
    pd.testing.assert_frame_equal(
        execucao["resultados"]["top_errors"],
        segunda_avaliacao["top_errors"],
    )


def test_avaliacao_nao_aceita_arquivo_de_teste_diferente(execucao, tmp_path):
    """Se o test.csv mudar depois do treinamento, a avaliação deve avisar em vez de continuar."""
    outra_pasta_dados = tmp_path / "processed"
    outra_pasta_dados.mkdir()

    for caminho_csv in execucao["pasta_dados"].glob("*"):
        (outra_pasta_dados / caminho_csv.name).write_bytes(caminho_csv.read_bytes())

    arquivo_teste = outra_pasta_dados / "test.csv"
    linhas = arquivo_teste.read_text().splitlines()
    arquivo_teste.write_text("\n".join(linhas[:-1]) + "\n")

    with pytest.raises(ValueError, match="test.csv diverge"):
        E.avaliar_todos_os_modelos(
            outra_pasta_dados,
            execucao["pasta_base"] / "models",
            tmp_path / "results",
            mostrar_detalhes=False,
        )
