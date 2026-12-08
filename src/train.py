"""Treino e seleção dos modelos de regressão (questão 9).

Fluxo:
  1. carrega desenvolvimento (dev.csv) e teste (test.csv) já preparados por src/data.py;
  2. para cada modelo, roda o grid search com GroupKFold(5) SOMENTE no desenvolvimento
     e reajusta a melhor configuração no desenvolvimento inteiro;
  3. escolhe o melhor modelo pela métrica de validação (RMSE médio nas 5 partes);
  4. só então avalia os quatro modelos, uma única vez, no conjunto de teste;
  5. salva pipelines (.joblib), metadata.json e as tabelas de resultados.

O teste não participa da escolha de hiperparâmetros nem do modelo selecionado.

Uso (a partir de qualquer pasta):
    python src/train.py
    python -m src.train --help
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):  # permite `python src/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV

from src import models as M
from src.data import (
    ROTULOS_COLUNAS_PT,
    ARQUIVO_DESENVOLVIMENTO,
    COLUNAS_ATRIBUTOS,
    PASTA_DADOS_TRATADOS,
    SEMENTE_DIVISAO as SPLIT_SEED,
    ARQUIVO_ORIGINAL,
    PASTA_RAIZ,
    COLUNA_ALVO,
    ARQUIVO_TESTE,
    TAMANHO_TESTE,
    carregar_conjunto_desenvolvimento,
    carregar_faixas_atributos,
    carregar_conjunto_teste,
    criar_grupos_imoveis,
)

VERSAO_ESQUEMA_MODELO = 1
AVISO_LIMITACAO = (
    "Estimativa estatística de preço por unidade de área para imóveis de Sindian (New Taipei, "
    "Taiwan), ago/2012-jul/2013. Não é avaliação imobiliária oficial, não prevê preços futuros "
    "nem de outras regiões e não é um intervalo de confiança."
)

def calcular_hash_sem_diferenca_de_quebra(caminho: Path) -> str:
    """SHA-256 que ignora a diferença de quebra de linha (CRLF no Windows, LF no Linux)."""
    return hashlib.sha256(Path(caminho).read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def obter_commit_git() -> Optional[str]:
    try:
        resultado = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PASTA_RAIZ, capture_output=True, text=True, timeout=5
        )
        return resultado.stdout.strip() if resultado.returncode == 0 and resultado.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def obter_informacoes_ambiente() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "git_commit": obter_commit_git(),
    }


def obter_informacoes_dados(pasta_dados_tratados: Path, n_dev: int, n_test: int, dev_groups, test_groups) -> dict:
    return {
        "source": "UCI Real Estate Valuation (id 477), CC BY 4.0",
        "raw_file": ARQUIVO_ORIGINAL.name,
        "raw_sha256": M.calcular_hash_arquivo(ARQUIVO_ORIGINAL) if ARQUIVO_ORIGINAL.exists() else None,
        "dev_file": ARQUIVO_DESENVOLVIMENTO,
        "dev_sha256": calcular_hash_sem_diferenca_de_quebra(pasta_dados_tratados / ARQUIVO_DESENVOLVIMENTO),
        "dev_rows": n_dev,
        "dev_groups": int(dev_groups.nunique()),
        "test_file": ARQUIVO_TESTE,
        "test_sha256": calcular_hash_sem_diferenca_de_quebra(pasta_dados_tratados / ARQUIVO_TESTE),
        "test_rows": n_test,
        "test_groups": int(test_groups.nunique()),
    }


def treinar_todos_modelos(
    pasta_dados_tratados: Path = PASTA_DADOS_TRATADOS,
    pasta_modelos: Path = M.PASTA_MODELOS,
    pasta_resultados: Path = M.PASTA_RESULTADOS,
    trabalhos_paralelos: Optional[int] = None,
    verbose: bool = True,
) -> dict:
    """Executa todo o protocolo e devolve o dicionário de metadados (também salvo em models_dir)."""
    pasta_dados_tratados, pasta_modelos, pasta_resultados = Path(pasta_dados_tratados), Path(pasta_modelos), Path(pasta_resultados)

    atributos_desenvolvimento, alvo_desenvolvimento, grupos_desenvolvimento = carregar_conjunto_desenvolvimento(pasta_dados_tratados)
    atributos_teste, alvo_teste = carregar_conjunto_teste(pasta_dados_tratados)
    grupos_teste = criar_grupos_imoveis(atributos_teste)
    if not set(grupos_desenvolvimento).isdisjoint(set(grupos_teste)):
        raise ValueError("Vazamento: há imóveis (mesma coordenada) no desenvolvimento e no teste.")
    faixas_atributos = carregar_faixas_atributos(pasta_dados_tratados)

    # Primeiro, testamos as combinações usando apenas os dados de desenvolvimento.
    especificacoes = M.obter_especificacoes_modelos()
    buscas: dict[str, GridSearchCV] = {}
    tempos_execucao: dict[str, dict[str, float]] = {}
    tabelas_grade = []
    for nome, especificacao in especificacoes.items():
        inicio = time.perf_counter()
        busca = M.executar_busca_grade(especificacao, atributos_desenvolvimento, alvo_desenvolvimento, grupos_desenvolvimento, trabalhos_paralelos=trabalhos_paralelos)
        tempos_execucao[nome] = {
            "search_seconds": time.perf_counter() - inicio,
            "refit_seconds": float(busca.refit_time_),
        }
        buscas[nome] = busca
        tabelas_grade.append(M.montar_tabela_validacao(busca, nome))
        if verbose:
            qtd_configuracoes = len(busca.cv_results_["params"])
            print(f"[{nome}] {qtd_configuracoes} configuração(ões) | melhor: {M.formatar_parametros({M.limpar_nome_parametro(k): v for k, v in busca.best_params_.items()})}")

    # A escolha é feita pela validação cruzada; o conjunto de teste fica de fora.
    resultados_validacao = {nome: M.resumir_validacao_cruzada(s) for nome, s in buscas.items()}
    selecionado = min(resultados_validacao, key=lambda quantidade: resultados_validacao[quantidade][f"{M.METRICA_ESCOLHA}_mean"])

    # Só depois da escolha avaliamos cada modelo no conjunto de teste.
    resultados_teste = {nome: M.avaliar_regressao(s.best_estimator_, atributos_teste, alvo_teste) for nome, s in buscas.items()}

    # Guardamos os modelos treinados e as informações de cada um.
    informacoes_modelos: dict[str, dict] = {}
    for nome, busca in buscas.items():
        especificacao = especificacoes[nome]
        nome_arquivo = f"{nome}.joblib"
        hash_arquivo = M.salvar_pipeline(busca.best_estimator_, pasta_modelos / nome_arquivo)
        estimador = busca.best_estimator_.named_steps[M.ETAPA_ESTIMADOR]
        informacoes_modelos[nome] = {
            "label": especificacao.rotulo,
            "description": especificacao.descricao,
            "file": nome_arquivo,
            "sha256": hash_arquivo,
            "model_version": f"{nome}-{hash_arquivo[:8]}",
            "pipeline_steps": [type(etapa).__name__ for _, etapa in busca.best_estimator_.steps],
            "estimator_class": f"{type(estimador).__module__}.{type(estimador).__name__}",
            "param_grid": {M.limpar_nome_parametro(k): v for k, v in especificacao.param_grid.items()},
            "best_params": {M.limpar_nome_parametro(k): v for k, v in busca.best_params_.items()},
            "cv": resultados_validacao[nome],
            "test": resultados_teste[nome],
            **tempos_execucao[nome],
        }

    metadados = {
        "schema_version": VERSAO_ESQUEMA_MODELO,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "problem": "Estimador de preços de imóveis (questão 9): regressão do preço por unidade de área",
        "target": {
            "column": COLUNA_ALVO,
            "label": ROTULOS_COLUNAS_PT[COLUNA_ALVO],
            "unit": "10.000 NTD por Ping",
            "scale": "original (sem transformação do alvo)",
        },
        "features": COLUNAS_ATRIBUTOS,
        "feature_labels_pt": {c: ROTULOS_COLUNAS_PT[c] for c in COLUNAS_ATRIBUTOS},
        "date_encoding": "X1 = ano + mês/12 (dezembro/2012 = 2013.0)",
        "feature_ranges": faixas_atributos,
        "protocol": {
            "split": f"GroupShuffleSplit, test_size={TAMANHO_TESTE}, random_state={SPLIT_SEED}, grupo = (latitude, longitude)",
            "cv": f"GroupKFold(n_splits={M.NUM_PARTES}) no desenvolvimento, grupo = (latitude, longitude)",
            "seed": M.SEMENTE,
            "scoring": M.METRICAS_AVALIACAO,
            "selection_metric": M.METRICA_ESCOLHA,
            "selection_rule": f"menor {M.METRICA_ESCOLHA.upper()} médio na validação cruzada; "
            "o teste não participa da seleção",
            "final_fit": "melhor configuração reajustada no desenvolvimento completo (sem o teste)",
            "test_evaluations": "uma única avaliação por modelo, após a seleção",
        },
        "data": obter_informacoes_dados(pasta_dados_tratados, len(atributos_desenvolvimento), len(atributos_teste), grupos_desenvolvimento, grupos_teste),
        "environment": obter_informacoes_ambiente(),
        "selected_model": selecionado,
        "models": informacoes_modelos,
        "disclaimer": AVISO_LIMITACAO,
    }

    # Montamos as tabelas para facilitar a comparação dos resultados.
    pasta_resultados.mkdir(parents=True, exist_ok=True)
    grade_resultados = pd.concat(tabelas_grade, ignore_index=True)
    grade_resultados.to_csv(pasta_resultados / "grid_search_results.csv", index=False)

    comparacao = pd.DataFrame(
        [
            {
                "model": nome,
                "label": informacoes["label"],
                "best_params": M.formatar_parametros(informacoes["best_params"]),
                "val_mae": informacoes["cv"]["mae_mean"],
                "val_mae_std": informacoes["cv"]["mae_std"],
                "val_rmse": informacoes["cv"]["rmse_mean"],
                "val_rmse_std": informacoes["cv"]["rmse_std"],
                "val_r2": informacoes["cv"]["r2_mean"],
                "val_r2_std": informacoes["cv"]["r2_std"],
                "test_mae": informacoes["test"]["mae"],
                "test_rmse": informacoes["test"]["rmse"],
                "test_r2": informacoes["test"]["r2"],
                "selected": nome == selecionado,
            }
            for nome, informacoes in informacoes_modelos.items()
        ]
    ).sort_values("val_rmse")
    comparacao.to_csv(pasta_resultados / "model_comparison.csv", index=False)

    previsoes = atributos_teste.copy()
    previsoes["y_true"] = alvo_teste.to_numpy()
    for nome, busca in buscas.items():
        previsoes[f"pred_{nome}"] = busca.best_estimator_.predict(atributos_teste)
    previsoes.to_csv(pasta_resultados / "test_predictions.csv", index=False)

    M.salvar_metadados(metadados, pasta_modelos)

    if verbose:
        visualizacao = comparacao[["model", "best_params", "val_mae", "val_rmse", "val_r2", "test_mae", "test_rmse", "test_r2"]]
        print("\nComparação (validação = média das 5 partes; teste = avaliação final):")
        print(visualizacao.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"\nModelo selecionado pela validação: {selecionado} ({informacoes_modelos[selecionado]['model_version']})")
        print(f"Pipelines e metadata.json em: {pasta_modelos}")
        print(f"Tabelas em: {pasta_resultados}")
    return metadados


def executar_programa(argumentos_cli: Optional[list[str]] = None) -> None:
    analisador_argumentos = argparse.ArgumentParser(description="Treina e compara os modelos de regressão.")
    analisador_argumentos.add_argument("--processed-dir", type=Path, default=PASTA_DADOS_TRATADOS, help="pasta com dev.csv/test.csv")
    analisador_argumentos.add_argument("--models-dir", type=Path, default=M.PASTA_MODELOS, help="saída dos pipelines e metadata.json")
    analisador_argumentos.add_argument("--results-dir", type=Path, default=M.PASTA_RESULTADOS, help="saída das tabelas CSV")
    analisador_argumentos.add_argument("--n-jobs", type=int, default=None, help="paralelismo do grid search")
    argumentos = analisador_argumentos.parse_args(argumentos_cli)   
    treinar_todos_modelos(argumentos.processed_dir, argumentos.models_dir, argumentos.results_dir, trabalhos_paralelos=argumentos.n_jobs)

if __name__ == "__main__":
    executar_programa()