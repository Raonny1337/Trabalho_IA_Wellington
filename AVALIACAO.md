# Avaliação (`AVALIACAO.md`)

Parte de avaliação da questão 9 (estimador de preços de imóveis). Código em `src/evaluate.py`; testes em `tests/test_evaluate.py`.

## Como executar

```bash
python src/data.py       # gera dev.csv e test.csv
python src/train.py      # treina, escolhe o modelo na validação e salva os pipelines
python src/evaluate.py   # avalia os 4 modelos no teste (menos de 1 segundo)
python -m pytest         # testes de dados, modelagem e avaliação
```

O `evaluate.py` **não treina nem escolhe nada**. Ele carrega os pipelines salvos em `models/`, aplica ao `test.csv` e mede. O modelo "selecionado" é o que o `train.py` já tinha escolhido pelo menor RMSE na validação cruzada. Antes de começar, ele confere se o `test.csv` é o mesmo que existia no treino (SHA-256 do `metadata.json`) e para com erro se não for.

Unidade de tudo: **10.000 NTD por Ping**. Convenção do erro: `erro = previsão − valor real` (positivo = o modelo superestimou; negativo = subestimou).

## Arquivos gerados (em `results/`)

| Arquivo | Conteúdo |
| :--- | :--- |
| `metrics_summary.csv` | MAE, RMSE e R² de cada modelo no teste, junto com as métricas de validação, o `n_test`, a redução do RMSE em relação ao baseline e qual modelo foi selecionado |
| `top_errors.csv` | Os 5 maiores erros absolutos do modelo selecionado: atributos, real, previsto, erro, direção, erro dos outros modelos nos mesmos imóveis e quantos atributos estavam fora da faixa do desenvolvimento |
| `errors_by_price_band.csv` | MAE, RMSE e viés (erro médio com sinal) de cada modelo em cada faixa de preço, com o `n` da faixa |
| `figures/observed_vs_predicted_all_models.png` | Observado × previsto, um painel por modelo |
| `figures/observed_vs_predicted_selected_model.png` | Observado × previsto da árvore, com os 5 maiores erros numerados e as faixas marcadas |
| `figures/mae_by_price_band.png` | MAE por faixa de preço, com o `n` de cada faixa |
| `evaluation_info.json` | Semente, versões das bibliotecas, hash do teste, faixas usadas e tempo da avaliação |

O arquivo `results/test_predictions.csv` continua sendo o gerado pelo `train.py`. Os testes conferem que as previsões refeitas pelo `evaluate.py` são iguais às dele.

## Métricas no teste (73 imóveis)

| Modelo | Teste MAE | Teste RMSE | Teste R² | RMSE vs baseline |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (média do treino) | 11,62 | 14,19 | −0,06 | – |
| Regressão linear | 6,04 | 7,92 | 0,67 | −44,2% |
| Ridge (`alpha=10`) | 6,00 | 7,88 | 0,67 | −44,5% |
| Árvore (`max_depth=4`, `min_samples_leaf=10`) | 5,83 | 7,26 | 0,72 | −48,9% |

A árvore foi a escolhida **na validação**, e no teste ela também ficou na frente. Mesmo assim a diferença é pequena perto da variação entre as partes da validação cruzada (desvio do RMSE entre 1,9 e 2,4, ver `MODELAGEM.md`), então não dá para afirmar que a árvore é claramente melhor que o Ridge. O R² negativo do baseline vem de a média do teste (35,3) ser menor que a do desenvolvimento (38,6).

## Os 5 maiores erros (árvore)

"Linha no teste" é a posição no `test.csv`, contando a partir de 0. Atributos resumidos: idade em anos, distância ao metrô em metros, lojas de conveniência. Os erros dos outros modelos são erros absolutos nos mesmos imóveis.

| # | Linha no teste | Real | Previsto | Erro | Idade | Dist. metrô | Lojas | Erro abs. linear | Erro abs. Ridge |
| -: | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| 1 | 46 | 78,3 | 48,9 | −29,4 | 37,2 | 186 | 9 | 33,6 | 33,6 |
| 2 | 67 | 45,3 | 59,8 | +14,5 | 10,3 | 211 | 1 | 4,4 | 4,8 |
| 3 | 62 | 62,1 | 49,4 | −12,7 | 4,1 | 56 | 7 | 12,9 | 13,4 |
| 4 | 6 | 47,9 | 59,8 | +11,9 | 10,1 | 279 | 7 | 0,2 | 0,2 |
| 5 | 22 | 29,8 | 41,1 | +11,3 | 38,2 | 552 | 2 | 3,7 | 3,7 |

O que dá para observar nesses casos:

- **Nenhum é extrapolação.** Todos os atributos dos 5 imóveis estão dentro da faixa do desenvolvimento (coluna `features_outside_dev_range` = 0). O erro não vem de entrada fora do domínio.
- **Casos 1 e 3 (preços altos subestimados): todos os modelos erram.** O imóvel 1 é o mais caro do teste (78,3) e o linear e o Ridge erram ainda mais que a árvore (33,6). O imóvel 3 é novo (4,1 anos) e está a 56 m do metrô, um dos mais próximos da base; o erro é parecido nos três modelos. A explicação mais provável é que faltam na base atributos que pesam no preço (área, andar, padrão), como já está em `DADOS.md`; isso é uma hipótese, não foi testada.
- **Casos 2, 4 e 5: o erro é bem maior na árvore.** Linear e Ridge erram pouco nesses imóveis (de 0,2 a 4,8). A árvore dá uma previsão constante por folha, e as folhas são heterogêneas. Os casos 2 e 4 caem na **mesma folha** (previsão 59,8), que tem 29 imóveis do desenvolvimento com preços entre 43,5 e 117,5 (desvio 13,3). Os dois imóveis de teste valem 45,3 e 47,9, bem abaixo da média da folha. Essa folha contém o maior preço do desenvolvimento (117,5), de um imóvel de perfil parecido com o caso 2 (10,8 anos, 253 m do metrô, 1 loja); só ele sobe a média da folha em cerca de 2 pontos.
- Esses números das folhas foram tirados do `tree.joblib` (`tree.apply` no desenvolvimento) numa checagem à parte; não são gerados pelo `evaluate.py`.

## Erro por faixa de preço

Faixas definidas pelo **preço observado**, em [mínimo, máximo): 0 a 30, 30 a 40, 40 a 50 e 50 ou mais. Os limites foram arredondados a partir dos quartis do **desenvolvimento** (28,5 / 39 / 47), sem olhar o teste.

| Faixa | n | MAE baseline | MAE linear | MAE Ridge | MAE árvore | Viés árvore | Viés linear |
| :--- | -: | -: | -: | -: | -: | -: | -: |
| 0 a 30 | 27 | 17,71 | 6,77 | 6,66 | **4,41** | +2,26 | +2,97 |
| 30 a 40 | 17 | 4,08 | 4,42 | 4,41 | 5,53 | +3,54 | +3,66 |
| 40 a 50 | 19 | 5,64 | 3,91 | **3,87** | 6,63 | −0,13 | +0,45 |
| 50 ou mais | 10 | 19,35 | 10,86 | 11,01 | **8,64** | −4,18 | −10,86 |

Leitura:

- Os modelos **superestimam os imóveis baratos e subestimam os caros** (viés positivo nas faixas de baixo, negativo na última). Isso é esperado em regressão: as previsões ficam puxadas para a média. Como as faixas usam o preço real, parte desse padrão aparece mesmo em modelo razoável.
- A árvore vai melhor nos extremos (0 a 30 e 50 ou mais) e **pior nas faixas do meio**, onde linear e Ridge têm MAE menor (3,9 contra 6,6 na faixa 40 a 50). Ou seja, "melhor no geral" não significa melhor em todas as faixas.
- Na faixa 50 ou mais há só 10 imóveis, e o maior erro do teste (29,4, imóvel 1) está nela. Sem esse imóvel, o MAE da árvore nessa faixa cairia de 8,6 para cerca de 6,3. Com n tão pequeno, os valores por faixa são frágeis e servem de indício, não de conclusão.
- O teste não tem nenhum imóvel acima de 78,3, enquanto o desenvolvimento chega a 117,5. Nada aqui diz como os modelos se saem em imóveis muito caros.

## Limitações da avaliação

- **Teste pequeno (73 imóveis).** Poucos casos mudam bastante o RMSE; um único imóvel (o de erro 29,4) responde por cerca de 22% da soma dos erros ao quadrado da árvore. Não calculamos intervalos de incerteza para as métricas.
- **Um único sorteio de treino/teste** (semente 42, por grupos de coordenada). Outra divisão poderia mudar o ranking entre árvore, Ridge e linear, já que a diferença entre eles é pequena.
- **Domínio:** Sindian (New Taipei), 2012–2013. A divisão aleatória só mede casos do mesmo domínio e não prova capacidade de prever preços futuros ou de outras regiões.
- **Não é avaliação imobiliária oficial.** A saída é uma estimativa pontual, não um intervalo de confiança.
- O agrupamento por coordenada é uma aproximação de "mesmo imóvel" (ver `DADOS.md`).

## Mudanças rápidas no código (`src/evaluate.py`)

| Quero... | Onde mexer |
| :--- | :--- |
| Mostrar outro número de maiores erros | `TOP_N_ERRORS` no topo do arquivo |
| Mudar os limites das faixas de preço | `PRICE_BAND_EDGES` no topo (os rótulos saem sozinhos de `make_band_labels`) |
| Inverter o sinal do erro (real − previsão) | `get_error`; o teste `test_error_is_prediction_minus_observed` vai falhar de propósito, porque ele confere a convenção atual |
| Ver outro modelo nos maiores erros | em `evaluate_all`, trocar `selected_model` por `"linear"`, `"ridge"`, etc. na chamada de `find_top_errors` |
| Usar a mediana em vez da média do erro por faixa | em `errors_by_price_band`, trocar `.mean()` por `.median()` na linha do `mae` |
| Mudar as cores dos gráficos | `MODEL_COLORS` |

## Observação sobre o hash do `test.csv`

O mesmo CSV muda de SHA-256 se for salvo com quebra de linha do Windows (CRLF) ou do Linux (LF). Por isso `sha256_ignoring_line_endings` ignora essa diferença na conferência do teste. Os hashes dos arquivos `.joblib` são binários e não sofrem com isso.
