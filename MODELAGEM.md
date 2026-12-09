# Modelagem (`MODELAGEM.md`)

Parte de modelagem da questão 9 (estimador de preços de imóveis). Código em `src/models.py` e `src/train.py`; testes em `tests/test_models.py`.

## Como executar

```bash
python src/data.py      # prepara dev.csv / test.csv (já feito se data/processed/ existe)
python src/train.py     # grid search + avaliação final + salva pipelines e metadados (segundos)
python -m pytest        # testes de dados e de modelagem
```

Para usar o pipeline salvo (na interface, por exemplo):

```python
import pandas as pd
from src.models import load_pipeline

pipeline, info = load_pipeline()          # modelo selecionado; ou load_pipeline("ridge")
X = pd.DataFrame([[2013.25, 10.0, 500.0, 5, 24.98, 121.54]], columns=info["features"])
preco = pipeline.predict(X)[0]            # unidade: info["target"]["unit"] (10.000 NTD por Ping)
faixas = info["feature_ranges"]           # para o alerta de extrapolação
```

## Modelos e hiperparâmetros

| Modelo | Pipeline | Grade testada |
| :--- | :--- | :--- |
| `baseline` | `DummyRegressor(strategy="mean")` | – |
| `linear` | `LinearRegression` | – |
| `ridge` | `StandardScaler` → `Ridge` | `alpha` ∈ {0,01; 0,1; 1; 10; 100; 1000} |
| `tree` | `DecisionTreeRegressor` | `max_depth` ∈ {2, 3, 4, 5, 6, 8, 10} × `min_samples_leaf` ∈ {1, 5, 10, 15, 20} |

- A padronização fica **dentro** do pipeline do Ridge: média e desvio são aprendidos só no treino de cada parte da validação cruzada. Regressão linear e árvore não padronizam (a escala não altera suas previsões).
- `min_samples_leaf` entrou na grade da árvore porque, com 341 registros, só limitar a profundidade deixa folhas com 1 imóvel. A primeira grade ia até 10 e o melhor valor caiu na borda; ela foi ampliada até 20 (decisão só de validação) e o ótimo ficou no interior.
- As grades estão no topo de `src/models.py` (`RIDGE_ALPHAS`, `TREE_MAX_DEPTHS`, `TREE_MIN_SAMPLES_LEAF`).

## Protocolo

1. Divisão 80/20 por grupo de imóvel (coordenada), `random_state=42` (`src/data.py`).
2. `GridSearchCV` com `GroupKFold(5)` **somente no desenvolvimento**; métricas MAE, RMSE e R² em cada parte. Todos os modelos, inclusive baseline e linear, passam pelo mesmo procedimento.
3. Melhor configuração de cada modelo e melhor modelo geral: **menor RMSE médio na validação**. O teste não participa.
4. A melhor configuração é reajustada no desenvolvimento completo (sem o teste) e salva.
5. Avaliação única dos quatro modelos no teste, nas mesmas condições.
6. `train_all` aborta se houver imóvel (mesma coordenada) no desenvolvimento e no teste.

## Artefatos gerados

| Arquivo | Conteúdo |
| :--- | :--- |
| `models/{baseline,linear,ridge,tree}.joblib` | Pipelines ajustados (joblib) |
| `models/metadata.json` | Metadados (ver abaixo) |
| `results/grid_search_results.csv` | Todas as configurações: métricas de validação e de treino, desvio, ranking |
| `results/model_comparison.csv` | Melhor configuração de cada modelo: validação e teste |
| `results/test_predictions.csv` | Atributos, valor real e previsão de cada modelo no teste (para o gráfico observado × previsto, erros por faixa e os 5 maiores erros) |

**`metadata.json`** registra: alvo e unidade; atributos em ordem, rótulos em português e codificação da data; faixas do desenvolvimento (alerta de extrapolação); protocolo (divisão, validação cruzada, semente, métricas, regra de seleção); dados (SHA-256 do bruto, de `dev.csv` e de `test.csv`, nº de linhas e de grupos); ambiente (Python, scikit-learn, pandas, numpy, joblib, commit do Git quando existir); modelo selecionado; e, por modelo: arquivo, SHA-256, `model_version`, hiperparâmetros escolhidos, grade, métricas de validação (média e desvio) e de teste, tempos. `load_pipeline` confere o SHA-256 antes de carregar.

## Resultados (semente 42; valores em 10.000 NTD por Ping)

| Modelo | Melhor configuração | Val. MAE | Val. RMSE | Val. R² | Teste MAE | Teste RMSE | Teste R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Árvore | `max_depth=4`, `min_samples_leaf=10` | 6,16 | 8,70 | 0,551 | 5,83 | 7,26 | 0,724 |
| Ridge | `alpha=10` | 6,48 | 9,11 | 0,498 | 6,00 | 7,88 | 0,674 |
| Linear | – | 6,49 | 9,13 | 0,496 | 6,04 | 7,92 | 0,671 |
| Baseline | – | 10,58 | 13,32 | −0,044 | 11,62 | 14,19 | −0,057 |

Selecionado pela validação: **árvore de regressão**.

## Leitura e limitações

- Todos os modelos reais superam o baseline com folga (RMSE de teste cerca de metade).
- A vantagem da árvore sobre Ridge/linear (≈0,4 de RMSE na validação) é **menor que o desvio entre as partes** (≈1,9 a 2,4): a evidência a favor da árvore é moderada, não conclusiva. Ridge e linear ficam praticamente iguais; com 6 atributos e 341 registros a penalidade L2 ajuda pouco.
- O R² do baseline no teste é negativo porque a média do teste (35,3) é menor que a do desenvolvimento (38,6), ver `DADOS.md`.
- O teste tem 73 registros e preço máximo 78,3 (o desenvolvimento chega a 117,5): as métricas são sensíveis a poucos casos e não dizem nada sobre imóveis muito caros.
- Os resultados valem para o mesmo domínio (Sindian, 2012–2013); não demonstram capacidade de prever preços futuros nem de outras regiões.
- `models/*.joblib` são arquivos pickle: carregue apenas os gerados pela equipe. Se o ambiente tiver versões diferentes das registradas em `metadata.json`, rode `python src/train.py` para regenerá-los.
