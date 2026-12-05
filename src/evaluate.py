import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # permite rodar com `python src/evaluate.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")  # Assim os gráficos são salvos em arquivos, sem abrir janelas na tela.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from src import models as M
from src.data import (
    COLUNAS_ATRIBUTOS,
    PASTA_DADOS_TRATADOS,
    SEMENTE_DIVISAO,
    ARQUIVO_TESTE,
    carregar_conjunto_teste,
)

# --- Ajustes da avaliação ---
QUANTIDADE_DE_MAIORES_ERROS = 5

# Define os limites das faixas de preço (em 10.000 NTD por Ping). Cada faixa inclui o limite
# inferior, mas não inclui o superior. Por exemplo, 30 entra na faixa "30 a 40".
# Os limites foram definidos a partir dos quartis do conjunto de desenvolvimento (28,5 / 39 / 47),
# com valores arredondados. O conjunto de teste não foi usado nessa escolha.
LIMITES_DAS_FAIXAS_DE_PRECO = [0, 30, 40, 50, np.inf]

# Cada modelo tem uma cor. A paleta também facilita a distinção para pessoas daltônicas.
CORES_DOS_MODELOS = {
    "baseline": "#7F7F7F",
    "linear": "#0072B2",
    "ridge": "#009E73",
    "tree": "#D55E00",
}
UNIDADE_DO_PRECO = "10.000 NTD por Ping"


# ----------------------------------------------------------------------------
# 1) Previsões de todos os modelos no teste
# ----------------------------------------------------------------------------
def calcular_hash_sem_diferenca_de_quebra(caminho):
    """Calcula o SHA-256 sem diferenciar quebras de linha do Windows e do Linux.

    O hash de um mesmo CSV pode mudar dependendo do sistema operacional,
    mesmo quando os dados são iguais. Por isso, esta conferência padroniza as quebras de linha antes de calcular o hash.
    """
    conteudo_arquivo = Path(caminho).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(conteudo_arquivo).hexdigest()


def carregar_modelos_treinados(pasta_modelos=M.PASTA_MODELOS):
    """Carrega os modelos salvos por src/train.py e suas informações de treinamento."""
    informacoes_modelos = M.carregar_metadados(pasta_modelos)
    modelos_treinados = {}
    for nome_modelo in informacoes_modelos["models"]:
        modelo_treinado, _ = M.carregar_pipeline(nome_modelo, pasta_modelos)  # também confere o SHA-256 do arquivo
        modelos_treinados[nome_modelo] = modelo_treinado
    return modelos_treinados, informacoes_modelos


def criar_tabela_de_previsoes(atributos_teste, precos_reais_teste, modelos_treinados):
    """Monta uma tabela com os atributos, o preço real e a previsão de cada modelo."""
    tabela = atributos_teste.copy()
    tabela["y_true"] = precos_reais_teste.to_numpy()
    for nome_modelo, modelo_treinado in modelos_treinados.items():
        tabela[f"pred_{nome_modelo}"] = modelo_treinado.predict(atributos_teste)
    return tabela


def listar_modelos(tabela_previsoes):
    """Retorna os nomes dos modelos a partir das colunas de previsão."""
    return [coluna.removeprefix("pred_") for coluna in tabela_previsoes.columns if coluna.startswith("pred_")]


def calcular_erros(tabela_previsoes, nome_modelo):
    """Calcula o erro de cada imóvel: preço previsto menos preço real."""
    return tabela_previsoes[f"pred_{nome_modelo}"] - tabela_previsoes["y_true"]


# ----------------------------------------------------------------------------
# 2) MAE, RMSE e R² no teste
# ----------------------------------------------------------------------------
def criar_resumo_das_metricas(modelos_treinados, atributos_teste, precos_reais_teste, informacoes_modelos):
    """Monta uma linha por modelo, reunindo as métricas da validação e do teste."""
    modelo_selecionado = informacoes_modelos["selected_model"]
    rmse_modelo_base = M.avaliar_regressao(modelos_treinados["baseline"], atributos_teste, precos_reais_teste)["rmse"]

    linhas_resultado = []
    for nome_modelo, modelo_treinado in modelos_treinados.items():
        dados_modelo = informacoes_modelos["models"][nome_modelo]
        metricas_teste = M.avaliar_regressao(modelo_treinado, atributos_teste, precos_reais_teste)  # usa as mesmas métricas calculadas durante o treinamento
        linhas_resultado.append(
            {
                "model": nome_modelo,
                "label": dados_modelo["label"],
                "model_version": dados_modelo["model_version"],
                "best_params": M.formatar_parametros(dados_modelo["best_params"]),
                "val_mae": dados_modelo["cv"]["mae_mean"],
                "val_rmse": dados_modelo["cv"]["rmse_mean"],
                "val_r2": dados_modelo["cv"]["r2_mean"],
                "test_mae": metricas_teste["mae"],
                "test_rmse": metricas_teste["rmse"],
                "test_r2": metricas_teste["r2"],
                "n_test": len(precos_reais_teste),
                # mostra a redução do RMSE em relação ao modelo base
                "rmse_reduction_vs_baseline_pct": 100 * (1 - metricas_teste["rmse"] / rmse_modelo_base),
                "selected_by_validation": nome_modelo == modelo_selecionado,
            }
        )
    return pd.DataFrame(linhas_resultado)


# ----------------------------------------------------------------------------
# 3) Maiores erros absolutos
# ----------------------------------------------------------------------------
def contar_atributos_fora_da_faixa(tabela_previsoes, limites_atributos):
    """Conta quantos atributos de cada imóvel estão fora dos limites vistos no conjunto de desenvolvimento.

    Usa a mesma regra do aviso de extrapolação mostrado na interface.
    """
    quantidade_fora_da_faixa = pd.Series(0, index=tabela_previsoes.index)
    for coluna in COLUNAS_ATRIBUTOS:
        limite_inferior = limites_atributos["features"][coluna]["min"]
        limite_superior = limites_atributos["features"][coluna]["max"]
        quantidade_fora_da_faixa += ((tabela_previsoes[coluna] < limite_inferior) | (tabela_previsoes[coluna] > limite_superior)).astype(int)
    return quantidade_fora_da_faixa


def encontrar_maiores_erros(tabela_previsoes, nome_modelo, limites_atributos, quantidade_erros=QUANTIDADE_DE_MAIORES_ERROS):
    """Encontra os imóveis em que o modelo teve os maiores erros absolutos."""
    nomes_modelos = listar_modelos(tabela_previsoes)

    maiores_erros = tabela_previsoes[COLUNAS_ATRIBUTOS + ["y_true"]].copy()
    maiores_erros["y_pred"] = tabela_previsoes[f"pred_{nome_modelo}"]
    maiores_erros["error"] = calcular_erros(tabela_previsoes, nome_modelo)  # previsão - real
    maiores_erros["abs_error"] = maiores_erros["error"].abs()
    # Compara previsão e preço real diretamente para identificar se o modelo passou ou ficou abaixo do valor.
    maiores_erros["direction"] = np.where(maiores_erros["y_pred"] > maiores_erros["y_true"], "superestimou", "subestimou")

    # Também registra os erros dos outros modelos nesses imóveis, para facilitar a comparação.
    for outro_modelo in nomes_modelos:
        if outro_modelo != nome_modelo:
            maiores_erros[f"abs_error_{outro_modelo}"] = calcular_erros(tabela_previsoes, outro_modelo).abs()

    maiores_erros["features_outside_dev_range"] = contar_atributos_fora_da_faixa(tabela_previsoes, limites_atributos)

    maiores_erros = maiores_erros.sort_values("abs_error", ascending=False, kind="stable").head(quantidade_erros)
    maiores_erros.index.name = "test_row"  # número da linha no test.csv, começando em zero
    maiores_erros = maiores_erros.reset_index()
    maiores_erros.insert(0, "rank", range(1, len(maiores_erros) + 1))
    return maiores_erros


# ----------------------------------------------------------------------------
# 4) Erro por faixa de preço
# ----------------------------------------------------------------------------
def criar_nomes_das_faixas(limites_faixas):
    """Cria nomes fáceis de entender para cada faixa de preço."""
    nomes_exibicao = []
    for limite_inferior, limite_superior in zip(limites_faixas[:-1], limites_faixas[1:]):
        if np.isinf(limite_superior):
            nomes_exibicao.append(f"{limite_inferior:g} ou mais")
        else:
            nomes_exibicao.append(f"{limite_inferior:g} a {limite_superior:g}")
    return nomes_exibicao


def identificar_faixa_de_preco(y_true, limites_faixas=LIMITES_DAS_FAIXAS_DE_PRECO):
    """Identifica a faixa de cada imóvel usando seu preço real."""
    return pd.cut(y_true, bins=limites_faixas, labels=criar_nomes_das_faixas(limites_faixas), right=False)


def calcular_erros_por_faixa(tabela_previsoes, limites_faixas=LIMITES_DAS_FAIXAS_DE_PRECO):
    """Calcula MAE, RMSE e viés de cada modelo em cada faixa, além da quantidade de imóveis."""
    faixa_de_cada_imovel = identificar_faixa_de_preco(tabela_previsoes["y_true"], limites_faixas)

    linhas_resultado = []
    for nome_faixa in criar_nomes_das_faixas(limites_faixas):
        imoveis_na_faixa = (faixa_de_cada_imovel == nome_faixa).to_numpy()
        quantidade_na_faixa = int(imoveis_na_faixa.sum())
        for nome_modelo in listar_modelos(tabela_previsoes):
            erro = calcular_erros(tabela_previsoes, nome_modelo)[imoveis_na_faixa]
            linhas_resultado.append(
                {
                    "price_band": nome_faixa,
                    "n": quantidade_na_faixa,
                    "model": nome_modelo,
                    "mae": erro.abs().mean(),
                    "rmse": np.sqrt((erro**2).mean()),
                    "bias": erro.mean(),  # positivo indica que, em média, o modelo superestima; negativo indica que subestima
                }
            )
    return pd.DataFrame(linhas_resultado)


# ----------------------------------------------------------------------------
# 5) Gráficos
# ----------------------------------------------------------------------------
def gerar_graficos_de_todos_os_modelos(tabela_previsoes, metricas, nomes_exibicao, caminho_arquivo):
    """Compara os preços reais e previstos de todos os modelos, cada um em seu próprio gráfico."""
    nomes_modelos = listar_modelos(tabela_previsoes)
    limite_grafico = max(tabela_previsoes["y_true"].max(), *(tabela_previsoes[f"pred_{m}"].max() for m in nomes_modelos)) + 5

    figura, eixos = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    for eixo, nome_modelo in zip(eixos.flatten(), nomes_modelos):
        linha = metricas[metricas["model"] == nome_modelo].iloc[0]
        eixo.scatter(tabela_previsoes["y_true"], tabela_previsoes[f"pred_{nome_modelo}"],
                   s=28, alpha=0.75, color=CORES_DOS_MODELOS[nome_modelo])
        eixo.plot([0, limite_grafico], [0, limite_grafico], "k--", linewidth=1)
        eixo.set_title(f"{nomes_exibicao[nome_modelo]}\nMAE {linha['test_mae']:.2f} | RMSE {linha['test_rmse']:.2f} | R² {linha['test_r2']:.2f}",
                     fontsize=10)
        eixo.set_xlim(0, limite_grafico)
        eixo.set_ylim(0, limite_grafico)
        eixo.grid(alpha=0.3)
    for eixo in eixos[1]:
        eixo.set_xlabel(f"Preço observado ({UNIDADE_DO_PRECO})")
    for eixo in eixos[:, 0]:
        eixo.set_ylabel(f"Preço previsto ({UNIDADE_DO_PRECO})")
    figura.suptitle(f"Observado × previsto no teste (n = {len(tabela_previsoes)})")
    figura.tight_layout()
    figura.savefig(caminho_arquivo, dpi=200)
    plt.close(figura)


def gerar_grafico_do_modelo_selecionado(tabela_previsoes, maiores_erros, nome_modelo, nome_exibicao, limites_faixas, caminho_arquivo):
    """Mostra as previsões do modelo escolhido e destaca seus maiores erros."""
    limite_grafico = max(tabela_previsoes["y_true"].max(), tabela_previsoes[f"pred_{nome_modelo}"].max()) + 5

    figura, eixo = plt.subplots(figsize=(7.5, 7))
    eixo.scatter(tabela_previsoes["y_true"], tabela_previsoes[f"pred_{nome_modelo}"],
               s=30, alpha=0.6, color=CORES_DOS_MODELOS[nome_modelo], label="Imóveis do teste")
    eixo.scatter(maiores_erros["y_true"], maiores_erros["y_pred"],
               s=90, facecolors="none", edgecolors="black", linewidths=1.8,
               label=f"{len(maiores_erros)} maiores erros")
    for _, linha in maiores_erros.iterrows():
        eixo.annotate(str(int(linha["rank"])), (linha["y_true"], linha["y_pred"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=11, fontweight="bold")
    eixo.plot([0, limite_grafico], [0, limite_grafico], "k--", linewidth=1, label="Previsão perfeita")

    # As linhas pontilhadas mostram onde começa cada faixa de preço.
    for limite in limites_faixas[1:-1]:
        eixo.axvline(limite, color="gray", linestyle=":", linewidth=1)

    eixo.set_xlim(0, limite_grafico)
    eixo.set_ylim(0, limite_grafico)
    eixo.set_xlabel(f"Preço observado ({UNIDADE_DO_PRECO})")
    eixo.set_ylabel(f"Preço previsto ({UNIDADE_DO_PRECO})")
    eixo.set_title(f"{nome_exibicao}: maiores erros no teste")
    eixo.legend(loc="upper left")
    eixo.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(caminho_arquivo, dpi=200)
    plt.close(figura)


def gerar_grafico_de_erro_por_faixa(tabela_faixas, nomes_exibicao, limites_faixas, caminho_arquivo):
    """Compara o MAE dos modelos em cada faixa de preço e mostra quantos imóveis há em cada faixa."""
    nomes_faixas = criar_nomes_das_faixas(limites_faixas)
    nomes_modelos = list(tabela_faixas["model"].unique())
    largura_barra = 0.8 / len(nomes_modelos)
    posicoes_barras = np.arange(len(nomes_faixas))

    figura, eixo = plt.subplots(figsize=(9, 5.5))
    for i, nome_modelo in enumerate(nomes_modelos):
        dados_do_modelo = tabela_faixas[tabela_faixas["model"] == nome_modelo].set_index("price_band").loc[nomes_faixas]
        eixo.bar(posicoes_barras + i * largura_barra, dados_do_modelo["mae"], width=largura_barra,
               color=CORES_DOS_MODELOS[nome_modelo], label=nomes_exibicao[nome_modelo])

    quantidade_por_faixa = tabela_faixas.drop_duplicates("price_band").set_index("price_band").loc[nomes_faixas, "n"]
    eixo.set_xticks(posicoes_barras + largura_barra * (len(nomes_modelos) - 1) / 2)
    eixo.set_xticklabels([f"{band}\n(n = {quantidade_por_faixa[band]})" for band in nomes_faixas])
    eixo.set_xlabel(f"Faixa do preço observado ({UNIDADE_DO_PRECO})")
    eixo.set_ylabel(f"MAE ({UNIDADE_DO_PRECO})")
    eixo.set_title("Erro absoluto médio por faixa de preço (teste)")
    eixo.legend()
    eixo.grid(axis="y", alpha=0.3)
    figura.tight_layout()
    figura.savefig(caminho_arquivo, dpi=200)
    plt.close(figura)


# ----------------------------------------------------------------------------
# 6) Registro do ambiente e das configurações
# ----------------------------------------------------------------------------
def criar_registro_da_avaliacao(informacoes_modelos, quantidade_teste, hash_teste, tempo_gasto, limites_faixas, quantidade_erros):
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": informacoes_modelos["selected_model"],
        "model_versions": {name: dados_modelo["model_version"] for name, dados_modelo in informacoes_modelos["models"].items()},
        "test_file": ARQUIVO_TESTE,
        "test_sha256": hash_teste,
        "test_rows": quantidade_teste,
        "split_seed": SEMENTE_DIVISAO,
        "training_seed": M.SEMENTE,
        "randomness_in_evaluation": "nenhuma (só aplica modelos já treinados ao teste); resultado determinístico",
        "error_convention": "erro = previsão - valor real (positivo = superestimou)",
        "target_unit": UNIDADE_DO_PRECO,
        "top_n_errors": quantidade_erros,
        "price_band_edges": [None if np.isinf(e) else float(e) for e in limites_faixas],  # None indica que a faixa não tem limite superior
        "price_band_rule": "faixa inclui o limite de baixo e exclui o de cima; usa o preço observado",
        "evaluation_seconds": round(tempo_gasto, 3),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------
def avaliar_todos_os_modelos(
    pasta_dados_processados=PASTA_DADOS_TRATADOS,
    pasta_modelos=M.PASTA_MODELOS,
    pasta_resultados=M.PASTA_RESULTADOS,
    mostrar_detalhes=True,
):
    """Faz a avaliação completa, salva os resultados e devolve as principais tabelas."""
    inicio_avaliacao = time.perf_counter()
    pasta_dados_processados, pasta_modelos, pasta_resultados = Path(pasta_dados_processados), Path(pasta_modelos), Path(pasta_resultados)
    pasta_graficos = pasta_resultados / "figures"
    pasta_graficos.mkdir(parents=True, exist_ok=True)

    # --- Carrega o conjunto de teste e os modelos já treinados ---
    atributos_teste, precos_reais_teste = carregar_conjunto_teste(pasta_dados_processados)
    modelos_treinados, informacoes_modelos = carregar_modelos_treinados(pasta_modelos)

    # Confere se o arquivo de teste continua sendo o mesmo usado no treinamento.
    hash_teste = calcular_hash_sem_diferenca_de_quebra(pasta_dados_processados / ARQUIVO_TESTE)
    if hash_teste != informacoes_modelos["data"]["test_sha256"]:
        raise ValueError("test.csv diverge do registrado em metadata.json. Rode `python src/train.py` de novo.")

    modelo_selecionado = informacoes_modelos["selected_model"]
    nomes_exibicao = {name: dados_modelo["label"] for name, dados_modelo in informacoes_modelos["models"].items()}

    # --- Gera as previsões e monta as tabelas ---
    tabela_previsoes = criar_tabela_de_previsoes(atributos_teste, precos_reais_teste, modelos_treinados)
    metricas = criar_resumo_das_metricas(modelos_treinados, atributos_teste, precos_reais_teste, informacoes_modelos)
    maiores_erros = encontrar_maiores_erros(tabela_previsoes, modelo_selecionado, informacoes_modelos["feature_ranges"])
    tabela_faixas = calcular_erros_por_faixa(tabela_previsoes)

    metricas.to_csv(pasta_resultados / "metrics_summary.csv", index=False)
    maiores_erros.to_csv(pasta_resultados / "top_errors.csv", index=False)
    tabela_faixas.to_csv(pasta_resultados / "errors_by_price_band.csv", index=False)

    # --- Gráficos ---
    gerar_graficos_de_todos_os_modelos(tabela_previsoes, metricas, nomes_exibicao,
                                          pasta_graficos / "observed_vs_predicted_all_models.png")
    gerar_grafico_do_modelo_selecionado(tabela_previsoes, maiores_erros, modelo_selecionado, nomes_exibicao[modelo_selecionado],
                                        LIMITES_DAS_FAIXAS_DE_PRECO, pasta_graficos / "observed_vs_predicted_selected_model.png")
    gerar_grafico_de_erro_por_faixa(tabela_faixas, nomes_exibicao, LIMITES_DAS_FAIXAS_DE_PRECO, pasta_graficos / "mae_by_price_band.png")

    # --- Salva as informações desta avaliação ---
    dados_modelo = criar_registro_da_avaliacao(informacoes_modelos, len(precos_reais_teste), hash_teste,
                                 time.perf_counter() - inicio_avaliacao, LIMITES_DAS_FAIXAS_DE_PRECO, QUANTIDADE_DE_MAIORES_ERROS)
    (pasta_resultados / "evaluation_info.json").write_text(
        json.dumps(dados_modelo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if mostrar_detalhes:
        mostrar_resumo(metricas, maiores_erros, tabela_faixas, modelo_selecionado, pasta_resultados)

    return {"predictions": tabela_previsoes, "metrics": metricas, "top_errors": maiores_erros, "bands": tabela_faixas}


def mostrar_resumo(metricas, maiores_erros, tabela_faixas, modelo_selecionado, pasta_resultados):
    """Mostra no terminal um resumo dos resultados que também foram salvos nos arquivos."""
    formatar_decimal = lambda valor: f"{valor:.2f}"
    print(f"\nMétricas no teste ({UNIDADE_DO_PRECO}):")
    print(metricas[["model", "test_mae", "test_rmse", "test_r2", "rmse_reduction_vs_baseline_pct"]]
          .to_string(index=False, float_format=formatar_decimal))
    print(f"\nModelo selecionado na validação: {modelo_selecionado}")

    print(f"\n{len(maiores_erros)} maiores erros do modelo '{modelo_selecionado}' (erro = previsão - real):")
    print(maiores_erros[["rank", "test_row", "y_true", "y_pred", "error", "direction"]]
          .to_string(index=False, float_format=formatar_decimal))

    print(f"\nErro por faixa de preço (n = casos na faixa):")
    print(tabela_faixas.pivot(index="price_band", columns="model", values="mae")
          .join(tabela_faixas.drop_duplicates("price_band").set_index("price_band")["n"])
          .loc[criar_nomes_das_faixas(LIMITES_DAS_FAIXAS_DE_PRECO)]
          .to_string(float_format=formatar_decimal))
    print(f"\nArquivos salvos em: {pasta_resultados}")


if __name__ == "__main__":
    avaliar_todos_os_modelos()
