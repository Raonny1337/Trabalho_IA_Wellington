"""Modelagem: definição dos modelos, grid search e persistência do pipeline.

Modelos comparados (questão 9 do trabalho):
  1. baseline  - previsão constante pela média do treino (DummyRegressor)
  2. linear    - regressão linear (mínimos quadrados)
  3. ridge     - regressão com penalidade L2; atributos padronizados DENTRO do pipeline
  4. tree      - árvore de regressão

Protocolo (comum a todos): validação cruzada de 5 partes por grupo de imóvel
(GroupKFold) apenas sobre o conjunto de desenvolvimento. O conjunto de teste
não é usado aqui: quem treina (src/train.py) só o toca na avaliação final.

Este módulo não lê arquivos de dados; ele recebe X, y e groups já carregados
(ver src/data.py) e devolve objetos do scikit-learn.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.data import PASTA_RAIZ

# Pastas onde ficam os modelos e os resultados.
PASTA_MODELOS = PASTA_RAIZ / "models"
PASTA_RESULTADOS = PASTA_RAIZ / "results"
ARQUIVO_METADADOS = "metadata.json"

# Configurações usadas na comparação dos modelos.
SEMENTE = 42  # mesma semente usada na divisão desenvolvimento/teste (src/data.py)
NUM_PARTES = 5

# Estas são as métricas que vamos acompanhar em cada rodada.
METRICAS_AVALIACAO = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
# O scikit-learn inverte o sinal de algumas métricas; aqui voltamos aos valores normais.
SINAL_METRICAS = {"mae": -1.0, "rmse": -1.0, "r2": 1.0}
# É por esta métrica que decidimos qual configuração se saiu melhor.
METRICA_ESCOLHA = "rmse"

# Opções que o programa vai testar para cada modelo.
VALORES_ALPHA_RIDGE = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
PROFUNDIDADES_MAX_ARVORE = [2, 3, 4, 5, 6, 8, 10]
MINIMO_AMOSTRAS_FOLHA = [1, 5, 10, 15, 20]

# O estimador fica sempre no último passo do pipeline.
ETAPA_ESTIMADOR = "regressor"


@dataclass(frozen=True)
class EspecificacaoModelo:
    """Um modelo candidato: pipeline + grade de hiperparâmetros a testar."""

    nome: str  # identificador curto, usado em nomes de arquivo
    rotulo: str  # nome para a interface e o relatório
    fluxo_modelo: Pipeline
    param_grid: dict[str, list] = field(default_factory=dict)
    descricao: str = ""


def montar_grade_parametros(parametro: str, valores: list) -> dict[str, list]:
    return {f"{ETAPA_ESTIMADOR}__{parametro}": list(valores)}


def obter_especificacoes_modelos(semente: int = SEMENTE) -> dict[str, EspecificacaoModelo]:
    """Devolve os quatro modelos candidatos, na ordem de apresentação.

    Sempre cria objetos novos (pipelines do scikit-learn são mutáveis).
    """
    especificacoes = [
        EspecificacaoModelo(
            nome="baseline",
            rotulo="Baseline (média do treino)",
            fluxo_modelo=Pipeline([(ETAPA_ESTIMADOR, DummyRegressor(strategy="mean"))]),
            descricao="Prevê sempre a média do alvo no treino. Referência mínima: "
            "qualquer modelo útil precisa ganhar dela.",
        ),
        EspecificacaoModelo(
            nome="linear",
            rotulo="Regressão linear",
            fluxo_modelo=Pipeline([(ETAPA_ESTIMADOR, LinearRegression())]),
            descricao="Mínimos quadrados ordinários, sem penalidade. Não padroniza: "
            "a padronização não altera as previsões deste modelo.",
        ),
        EspecificacaoModelo(
            nome="ridge",
            rotulo="Ridge (L2)",
            fluxo_modelo=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (ETAPA_ESTIMADOR, Ridge(random_state=semente)),
                ]
            ),
            param_grid=montar_grade_parametros("alpha", VALORES_ALPHA_RIDGE),
            descricao="Regressão linear com penalidade L2. Como a penalidade depende da "
            "escala, os atributos são padronizados dentro do pipeline: a média e o desvio "
            "são aprendidos só no treino de cada parte da validação cruzada.",
        ),
        EspecificacaoModelo(
            nome="tree",
            rotulo="Árvore de regressão",
            fluxo_modelo=Pipeline([(ETAPA_ESTIMADOR, DecisionTreeRegressor(random_state=semente))]),
            param_grid={
                **montar_grade_parametros("max_depth", PROFUNDIDADES_MAX_ARVORE),
                **montar_grade_parametros("min_samples_leaf", MINIMO_AMOSTRAS_FOLHA),
            },
            descricao="Árvore de decisão para regressão. A profundidade máxima e o tamanho "
            "mínimo das folhas controlam o sobreajuste. Invariante à escala dos atributos.",
        ),
    ]
    return {s.nome: s for s in especificacoes}


# Aqui ficam a busca pelas melhores configurações e o cálculo das métricas.
def criar_validacao_cruzada() -> GroupKFold:
    """GroupKFold de 5 partes (determinístico): o mesmo imóvel nunca fica em partes diferentes."""
    return GroupKFold(n_splits=NUM_PARTES)


def executar_busca_grade(
    especificacao: EspecificacaoModelo,
    atributos: pd.DataFrame,
    alvo: pd.Series,
    grupos: pd.Series,
    trabalhos_paralelos: Optional[int] = None,
) -> GridSearchCV:
    """Busca em grade com GroupKFold sobre o desenvolvimento e reajusta o melhor no desenvolvimento todo.

    Modelos sem hiperparâmetros (baseline, linear) passam pelo mesmo procedimento com
    uma única configuração, para que todos tenham as mesmas métricas de validação.
    """
    busca = GridSearchCV(
        estimator=especificacao.fluxo_modelo,
        param_grid=especificacao.param_grid,
        scoring=METRICAS_AVALIACAO,
        refit=METRICA_ESCOLHA,
        cv=criar_validacao_cruzada(),
        return_train_score=True,
        n_jobs=trabalhos_paralelos,
        error_score="raise",
    )
    busca.fit(atributos, alvo, groups=grupos)
    return busca


def avaliar_regressao(fluxo_modelo: Pipeline, atributos: pd.DataFrame, alvo: pd.Series) -> dict[str, float]:
    """MAE, RMSE e R² na escala original do alvo (10.000 NTD por Ping)."""
    previsoes = fluxo_modelo.predict(atributos)
    return {
        "mae": float(mean_absolute_error(alvo, previsoes)),
        "rmse": float(root_mean_squared_error(alvo, previsoes)),
        "r2": float(r2_score(alvo, previsoes)),
    }


def formatar_parametros(parametros: dict[str, Any]) -> str:
    if not parametros:
        return "(sem hiperparâmetros)"
    return ", ".join(f"{k}={v}" for k, v in parametros.items())


def limpar_nome_parametro(nome: str) -> str:
    """'regressor__alpha' -> 'alpha'."""
    return nome.removeprefix(f"{ETAPA_ESTIMADOR}__")


def montar_tabela_validacao(busca: GridSearchCV, nome_modelo: str) -> pd.DataFrame:
    """Tabela do grid search: uma linha por configuração, métricas reais (não negativas) de validação e treino."""
    resultados = busca.cv_results_
    quantidade = len(resultados["params"])

    tabela = pd.DataFrame({"model": [nome_modelo] * quantidade})
    for i, parametros in enumerate(resultados["params"]):
        for key, valor in parametros.items():
            tabela.loc[i, limpar_nome_parametro(key)] = valor
    tabela["params"] = [
        formatar_parametros({limpar_nome_parametro(k): v for k, v in p.items()}) for p in resultados["params"]
    ]

    for metrica, sinal in SINAL_METRICAS.items():
        tabela[f"val_{metrica}_mean"] = sinal * resultados[f"mean_test_{metrica}"]
        tabela[f"val_{metrica}_std"] = resultados[f"std_test_{metrica}"]
        tabela[f"train_{metrica}_mean"] = sinal * resultados[f"mean_train_{metrica}"]
    tabela["rank"] = resultados[f"rank_test_{METRICA_ESCOLHA}"]
    tabela["selected"] = tabela["rank"] == 1
    tabela["mean_fit_seconds"] = resultados["mean_fit_time"]
    return tabela


def resumir_validacao_cruzada(busca: GridSearchCV) -> dict[str, float]:
    """Métricas de validação (média e desvio nas 5 partes) da melhor configuração."""
    i = int(busca.best_index_)
    resultado: dict[str, float] = {}
    for metrica, sinal in SINAL_METRICAS.items():
        resultado[f"{metrica}_mean"] = float(sinal * busca.cv_results_[f"mean_test_{metrica}"][i])
        resultado[f"{metrica}_std"] = float(busca.cv_results_[f"std_test_{metrica}"][i])
    return resultado


# Salvamos o modelo treinado e as informações necessárias para carregá-lo depois.
def calcular_hash_arquivo(caminho: Path) -> str:
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def converter_para_tipo_nativo(objeto: Any) -> Any:
    """Converte tipos numpy/pandas para tipos nativos para serializar em JSON."""
    if isinstance(objeto, dict):
        return {str(k): converter_para_tipo_nativo(v) for k, v in objeto.items()}
    if isinstance(objeto, (list, tuple)):
        return [converter_para_tipo_nativo(v) for v in objeto]
    if isinstance(objeto, np.generic):
        return objeto.item()
    if isinstance(objeto, Path):
        return str(objeto)
    return objeto


def salvar_pipeline(fluxo_modelo: Pipeline, caminho: Path) -> str:
    """Salva o pipeline ajustado com joblib e devolve o SHA-256 do arquivo."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fluxo_modelo, caminho)
    return calcular_hash_arquivo(caminho)


def salvar_metadados(metadados: dict, pasta_modelos: Path = PASTA_MODELOS) -> Path:
    caminho = Path(pasta_modelos) / ARQUIVO_METADADOS
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(
        json.dumps(converter_para_tipo_nativo(metadados), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return caminho


def carregar_metadados(pasta_modelos: Path = PASTA_MODELOS) -> dict:
    caminho = Path(pasta_modelos) / ARQUIVO_METADADOS
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não encontrado. Rode `python src/train.py` primeiro.")
    return json.loads(caminho.read_text(encoding="utf-8"))


def carregar_pipeline(
    nome: Optional[str] = None, pasta_modelos: Path = PASTA_MODELOS, verify: bool = True
) -> tuple[Pipeline, dict]:
    """Carrega um pipeline salvo e seus metadados.

    - name=None carrega o modelo selecionado na validação (metadata["selected_model"]).
    - verify=True confere o SHA-256 do arquivo antes de desserializá-lo (joblib usa pickle:
      só carregue arquivos de origem confiável).
    Devolve (pipeline, metadata_do_modelo), onde metadata_do_modelo já inclui as chaves
    globais úteis para a interface: features, target, feature_ranges, model_name, model_version.
    """
    pasta_modelos = Path(pasta_modelos)
    metadados = carregar_metadados(pasta_modelos)
    nome = nome or metadados["selected_model"]
    if nome not in metadados["models"]:
        raise KeyError(f"Modelo '{nome}' desconhecido. Disponíveis: {sorted(metadados['models'])}")

    informacoes = metadados["models"][nome]
    caminho = pasta_modelos / informacoes["file"]
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não encontrado. Rode `python src/train.py` primeiro.")
    if verify and calcular_hash_arquivo(caminho) != informacoes["sha256"]:
        raise ValueError(f"SHA-256 de {caminho.name} diverge do registrado em {ARQUIVO_METADADOS}.")

    versao_treinamento = metadados["environment"]["scikit_learn"]
    if versao_treinamento != sklearn.__version__:
        warnings.warn(
            f"Pipeline treinado com scikit-learn {versao_treinamento}; versão atual {sklearn.__version__}. "
            "Rode `python src/train.py` para regerar os modelos neste ambiente.",
            stacklevel=2,
        )

    fluxo_modelo = joblib.load(caminho)
    contexto = {
        "model_name": nome,
        "features": metadados["features"],
        "target": metadados["target"],
        "feature_ranges": metadados["feature_ranges"],
        "selected_model": metadados["selected_model"],
    }
    return fluxo_modelo, {**contexto, **informacoes}
