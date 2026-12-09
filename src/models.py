import json
from pathlib import Path

import joblib   #pra salvar e carregar objetos Python em arquivo
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler #serve pra padroniza os atributos
from sklearn.tree import DecisionTreeRegressor

from src.data import PASTA_RAIZ

PASTA_MODELOS = PASTA_RAIZ / "models"
PASTA_RESULTADOS = PASTA_RAIZ / "results"
SEMENTE = 42

METRICAS = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
SINAL = {"mae": -1, "rmse": -1, "r2": 1} 


def criar_modelos():

    
    return {
        "baseline": ("Baseline (média do treino)", Pipeline([("modelo", DummyRegressor())]), {}),
        "linear": ("Regressão linear", Pipeline([("modelo", LinearRegression())]), {}),
        "ridge": (
            "Ridge (L2)",
            #Nessa parte acontece a padronização dos atributos e a aplicação do Ridge que é o L2
            #O scaler dentro do pipeline aprende média/desvio só com o treino de cada parte
            Pipeline([("scaler", StandardScaler()), ("modelo", Ridge())]),
            {"modelo__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}, #alpha é a força da penalidade L2
        ),
        "tree": (
            "Árvore de regressão",
            Pipeline([("modelo", DecisionTreeRegressor(random_state=SEMENTE))]), #Aqui o random_state serve pra desempatar 
            
            #Agora tem duas listas. O GridSearchCV (que ajuda a achar a melhor combinação de hiperparametros) testa todas as combinações (7x5 = 35)
            #max_depth é a profundidade máxima e min_samples_leaf o mínimo de imóveis por folha
            {"modelo__max_depth": [2, 3, 4, 5, 6, 8, 10], "modelo__min_samples_leaf": [1, 5, 10, 15, 20]},
        ),
    }


def buscar_hiperparametros(pipeline, grade, atributos, alvo, grupos):
    #atributos = X (tabela dos 6 atributos), alvo = y (preço), grupos = imóvel de cada linha.
    #scoring=METRICAS
    #refit="rmse" (o melhor é o de menor RMSE que é retreinado com o dev inteiro)
    busca = GridSearchCV(pipeline, grade, scoring=METRICAS, refit="rmse", cv=GroupKFold(5), error_score="raise")
    return busca.fit(atributos, alvo, groups=grupos)


def resumir_validacao(busca):
    i, r = busca.best_index_, busca.cv_results_
    return {
        f"{m}_{estat}": float((SINAL[m] if estat == "mean" else 1) * r[f"{estat}_test_{m}"][i])
        for m in METRICAS
        for estat in ("mean", "std")
    }


def avaliar_regressao(modelo, atributos, alvo):
    previsoes = modelo.predict(atributos)
    return {
        "mae": float(mean_absolute_error(alvo, previsoes)),
        "rmse": float(root_mean_squared_error(alvo, previsoes)),
        "r2": float(r2_score(alvo, previsoes)),
    }


def limpar_parametros(parametros):
    return {nome.removeprefix("modelo__"): valor for nome, valor in parametros.items()}


def formatar_parametros(parametros):
    #Segundo o Claude, quando o dicionário for vazio, o texto fica vazio, que é o mesmo que falso, e o "or" devolve a mensagem alternativa
    return ", ".join(f"{k}={v}" for k, v in parametros.items()) or "(sem hiperparametros)"


def carregar_metadados(pasta_modelos=PASTA_MODELOS):
    caminho = Path(pasta_modelos) / "metadata.json"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} nao foi encontrado. Rode `python src/train.py` primeiro.")
    return json.loads(caminho.read_text(encoding="utf-8"))


def carregar_pipeline(nome=None, pasta_modelos=PASTA_MODELOS):

    meta = carregar_metadados(pasta_modelos)
    nome = nome or meta["selected_model"]
    if nome not in meta["models"]:
        raise KeyError(f"Modelo '{nome}' desconhecido. Disponíveis: {sorted(meta['models'])}")
    info = {"model_name": nome, "selected_model": meta["selected_model"], **{
        k: meta[k] for k in ("features", "target", "feature_ranges")}, **meta["models"][nome]}
    return joblib.load(Path(pasta_modelos) / f"{nome}.joblib"), info
