"""Modelagem (questão 9): modelos comparados, busca de hiperparâmetros e carregamento.

  baseline - prevê sempre a média do treino
  linear   - regressão linear
  ridge    - regressão linear com penalidade L2 (padroniza os atributos dentro do pipeline)
  tree     - árvore de regressão

Todos usam o mesmo protocolo: GroupKFold(5) só no desenvolvimento. Este módulo nunca lê o teste.
"""
import json
from pathlib import Path

import joblib
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.data import PASTA_RAIZ

PASTA_MODELOS = PASTA_RAIZ / "models"
PASTA_RESULTADOS = PASTA_RAIZ / "results"
SEMENTE = 42

# O scikit-learn usa sinal negativo em MAE/RMSE (maior = melhor); SINAL volta ao valor normal.
METRICAS = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
SINAL = {"mae": -1, "rmse": -1, "r2": 1}


def criar_modelos():
    """{nome: (rótulo, pipeline, grade)}. A etapa final de cada pipeline se chama "modelo".

    Só o Ridge padroniza, e dentro do pipeline: média e desvio vêm só do treino de cada parte.
    """
    return {
        "baseline": ("Baseline (média do treino)", Pipeline([("modelo", DummyRegressor())]), {}),
        "linear": ("Regressão linear", Pipeline([("modelo", LinearRegression())]), {}),
        "ridge": (
            "Ridge (L2)",
            Pipeline([("scaler", StandardScaler()), ("modelo", Ridge())]),
            {"modelo__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
        ),
        "tree": (
            "Árvore de regressão",
            Pipeline([("modelo", DecisionTreeRegressor(random_state=SEMENTE))]),
            {"modelo__max_depth": [2, 3, 4, 5, 6, 8, 10], "modelo__min_samples_leaf": [1, 5, 10, 15, 20]},
        ),
    }


def buscar_hiperparametros(pipeline, grade, atributos, alvo, grupos):
    """Testa a grade com GroupKFold(5) (o mesmo imóvel nunca fica no treino e na validação).

    Escolhe o menor RMSE e reajusta o melhor no desenvolvimento todo. Baseline e linear
    (grade vazia) passam pelo mesmo procedimento, com uma só configuração.
    """
    busca = GridSearchCV(pipeline, grade, scoring=METRICAS, refit="rmse", cv=GroupKFold(5), error_score="raise")
    return busca.fit(atributos, alvo, groups=grupos)


def resumir_validacao(busca):
    """Média e desvio das 5 partes da melhor configuração."""
    i, r = busca.best_index_, busca.cv_results_
    return {
        f"{m}_{estat}": float((SINAL[m] if estat == "mean" else 1) * r[f"{estat}_test_{m}"][i])
        for m in METRICAS
        for estat in ("mean", "std")
    }


def avaliar_regressao(modelo, atributos, alvo):
    """MAE, RMSE e R² na escala original (10.000 NTD por Ping)."""
    previsoes = modelo.predict(atributos)
    return {
        "mae": float(mean_absolute_error(alvo, previsoes)),
        "rmse": float(root_mean_squared_error(alvo, previsoes)),
        "r2": float(r2_score(alvo, previsoes)),
    }


def limpar_parametros(parametros):
    """{'modelo__alpha': 10} -> {'alpha': 10} (serve também para a grade)."""
    return {nome.removeprefix("modelo__"): valor for nome, valor in parametros.items()}


def formatar_parametros(parametros):
    return ", ".join(f"{k}={v}" for k, v in parametros.items()) or "(sem hiperparâmetros)"


def carregar_metadados(pasta_modelos=PASTA_MODELOS):
    caminho = Path(pasta_modelos) / "metadata.json"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não encontrado. Rode `python src/train.py` primeiro.")
    return json.loads(caminho.read_text(encoding="utf-8"))


def carregar_pipeline(nome=None, pasta_modelos=PASTA_MODELOS):
    """Carrega um pipeline salvo (nome=None: o escolhido na validação) e suas informações.

    .joblib é pickle: carregue só arquivos gerados pela própria equipe.
    """
    meta = carregar_metadados(pasta_modelos)
    nome = nome or meta["selected_model"]
    if nome not in meta["models"]:
        raise KeyError(f"Modelo '{nome}' desconhecido. Disponíveis: {sorted(meta['models'])}")
    info = {"model_name": nome, "selected_model": meta["selected_model"], **{
        k: meta[k] for k in ("features", "target", "feature_ranges")}, **meta["models"][nome]}
    return joblib.load(Path(pasta_modelos) / f"{nome}.joblib"), info