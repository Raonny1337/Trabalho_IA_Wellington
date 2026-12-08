"""Treino e seleção dos modelos de regressão (questão 9).

  1. carrega desenvolvimento e teste (preparados por src/data.py);
  2. busca os hiperparâmetros de cada modelo com GroupKFold(5) SÓ no desenvolvimento;
  3. escolhe o modelo de menor RMSE médio na validação;
  4. só então mede cada modelo no teste, uma vez;
  5. salva pipelines (.joblib), metadata.json e tabelas em results/.

Uso:  python src/train.py
"""
import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar com `python src/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import sklearn

from src import models as M
from src.data import (
    ARQUIVO_TESTE,
    COLUNA_ALVO,
    COLUNAS_ATRIBUTOS,
    PASTA_DADOS_TRATADOS,
    carregar_conjunto_desenvolvimento,
    carregar_conjunto_teste,
    carregar_faixas_atributos,
    criar_grupos_imoveis,
)


def treinar_todos_modelos(
    pasta_dados=PASTA_DADOS_TRATADOS, pasta_modelos=M.PASTA_MODELOS, pasta_resultados=M.PASTA_RESULTADOS, verbose=True
):
    """Executa o protocolo completo e devolve os metadados (também salvos em pasta_modelos)."""
    pasta_dados, pasta_modelos, pasta_resultados = Path(pasta_dados), Path(pasta_modelos), Path(pasta_resultados)
    pasta_modelos.mkdir(parents=True, exist_ok=True)
    pasta_resultados.mkdir(parents=True, exist_ok=True)

    # 1. Dados. Imóvel (coordenada) no desenvolvimento e no teste = vazamento.
    X_dev, y_dev, grupos_dev = carregar_conjunto_desenvolvimento(pasta_dados)
    X_teste, y_teste = carregar_conjunto_teste(pasta_dados)
    if set(grupos_dev) & set(criar_grupos_imoveis(X_teste)):
        raise ValueError("Vazamento: há imóveis (mesma coordenada) no desenvolvimento e no teste.")

    # 2. Busca de hiperparâmetros (só desenvolvimento).
    modelos = M.criar_modelos()
    buscas = {n: M.buscar_hiperparametros(p, g, X_dev, y_dev, grupos_dev) for n, (_, p, g) in modelos.items()}

    # 3. Escolha pela validação.
    validacao = {n: M.resumir_validacao(b) for n, b in buscas.items()}
    selecionado = min(validacao, key=lambda n: validacao[n]["rmse_mean"])

    # 4. Avaliação final no teste e 5. salvamento dos modelos.
    info = {}
    for nome, busca in buscas.items():
        caminho = pasta_modelos / f"{nome}.joblib"
        joblib.dump(busca.best_estimator_, caminho)
        info[nome] = {
            "label": modelos[nome][0],
            "model_version": f"{nome}-{hashlib.sha256(caminho.read_bytes()).hexdigest()[:8]}",
            "best_params": M.limpar_parametros(busca.best_params_),
            "param_grid": M.limpar_parametros(modelos[nome][2]),
            "cv": validacao[nome],
            "test": M.avaliar_regressao(busca.best_estimator_, X_teste, y_teste),
        }

    metadados = {
        "target": {"column": COLUNA_ALVO, "unit": "10.000 NTD por Ping"},
        "features": COLUNAS_ATRIBUTOS,
        "feature_ranges": carregar_faixas_atributos(pasta_dados),  # base do alerta de extrapolação
        "seed": M.SEMENTE,
        "scikit_learn": sklearn.__version__,
        # Hash sem diferenciar CRLF/LF; o evaluate.py confere se o teste mudou desde o treino.
        "data": {"test_sha256": hashlib.sha256((pasta_dados / ARQUIVO_TESTE).read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
        "selected_model": selecionado,
        "models": info,
    }
    (pasta_modelos / "metadata.json").write_text(json.dumps(metadados, indent=2, ensure_ascii=False), encoding="utf-8")

    # Tabelas em results/.
    grade = pd.concat([pd.DataFrame(b.cv_results_).assign(model=n) for n, b in buscas.items()])
    grade["val_rmse_mean"] = -grade["mean_test_rmse"]  # volta ao sinal normal
    grade[["model", "params", "val_rmse_mean", "std_test_rmse", "rank_test_rmse"]].to_csv(
        pasta_resultados / "grid_search_results.csv", index=False
    )
    comparacao = pd.DataFrame(
        [
            {"model": n, "best_params": M.formatar_parametros(i["best_params"]),
             **{f"val_{k}": v for k, v in i["cv"].items()}, **{f"test_{k}": v for k, v in i["test"].items()},
             "selected": n == selecionado}
            for n, i in info.items()
        ]
    ).sort_values("val_rmse_mean")
    comparacao.to_csv(pasta_resultados / "model_comparison.csv", index=False)

    previsoes = X_teste.assign(y_true=y_teste.to_numpy())
    for nome, busca in buscas.items():
        previsoes[f"pred_{nome}"] = busca.best_estimator_.predict(X_teste)
    previsoes.to_csv(pasta_resultados / "test_predictions.csv", index=False)

    if verbose:
        colunas = ["model", "best_params", "val_mae_mean", "val_rmse_mean", "test_mae", "test_rmse", "test_r2"]
        print(comparacao[colunas].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"\nModelo escolhido pela validação: {selecionado}")
    return metadados


if __name__ == "__main__":
    treinar_todos_modelos()