# Avaliação experimental

## Protocolo

A avaliação foi feita no conjunto de teste, com 73 imóveis (20% dos grupos de coordenada, semente 42), que ficou guardado até o fim. Os quatro modelos (baseline pela média do treino, regressão linear, Ridge e árvore de regressão) já estavam treinados e com os hiperparâmetros escolhidos por validação cruzada de 5 partes no desenvolvimento. O modelo selecionado, a árvore, foi o de menor RMSE médio na validação; o teste não participou dessa escolha. Todos os modelos foram medidos nos mesmos 73 imóveis. As métricas foram MAE, RMSE e R², na escala original do alvo (10.000 NTD por Ping). O erro de cada imóvel é previsão menos valor real. O código está em `src/evaluate.py` e roda em menos de um segundo.

## Resultados

| Modelo | MAE | RMSE | R² |
| :--- | ---: | ---: | ---: |
| Baseline (média do treino) | 11,62 | 14,19 | −0,06 |
| Regressão linear | 6,04 | 7,92 | 0,67 |
| Ridge (`alpha=10`) | 6,00 | 7,88 | 0,67 |
| Árvore (`max_depth=4`, `min_samples_leaf=10`) | 5,83 | 7,26 | 0,72 |

Todos os modelos treinados reduzem o RMSE do baseline em 44% a 49%. A árvore teve o melhor resultado no teste, mas a diferença para o Ridge e a regressão linear é pequena perto da variação do erro entre as partes da validação cruzada, então o resultado não permite dizer que ela é claramente melhor. O R² negativo do baseline acontece porque a média do teste (35,3) é menor que a do desenvolvimento (38,6). O gráfico observado × previsto (`results/figures/observed_vs_predicted_all_models.png`) mostra que a árvore prevê valores em degraus, um por folha, enquanto linear e Ridge formam uma nuvem mais contínua em torno da diagonal.

## Cinco maiores erros

| # | Real | Previsto (árvore) | Erro | Erro abs. linear |
| -: | -: | -: | -: | -: |
| 1 | 78,3 | 48,9 | −29,4 | 33,6 |
| 2 | 45,3 | 59,8 | +14,5 | 4,4 |
| 3 | 62,1 | 49,4 | −12,7 | 12,9 |
| 4 | 47,9 | 59,8 | +11,9 | 0,2 |
| 5 | 29,8 | 41,1 | +11,3 | 3,7 |

Nenhum desses imóveis tem atributo fora da faixa do desenvolvimento, então os erros não vêm de extrapolação. Os casos 1 e 3 são imóveis caros que todos os modelos subestimam; o primeiro é o mais caro do teste. Provavelmente faltam à base atributos importantes para o preço, como área e andar, mas isso não foi testado. Nos casos 2, 4 e 5 a regressão linear erra bem menos que a árvore. Os casos 2 e 4 caem na mesma folha da árvore, com previsão de 59,8: ela reúne 29 imóveis do desenvolvimento com preços de 43,5 a 117,5 e, por isso, tem uma média pouco representativa dos dois imóveis de teste (45,3 e 47,9).

## Erro por faixa de preço

| Faixa de preço real | n | MAE baseline | MAE linear | MAE Ridge | MAE árvore |
| :--- | -: | -: | -: | -: | -: |
| 0 a 30 | 27 | 17,71 | 6,77 | 6,66 | 4,41 |
| 30 a 40 | 17 | 4,08 | 4,42 | 4,41 | 5,53 |
| 40 a 50 | 19 | 5,64 | 3,91 | 3,87 | 6,63 |
| 50 ou mais | 10 | 19,35 | 10,86 | 11,01 | 8,64 |

Os limites das faixas foram definidos a partir dos quartis do desenvolvimento, sem consultar o teste. Os modelos tendem a superestimar os imóveis baratos e a subestimar os caros, comportamento comum de regressão, em que as previsões se aproximam da média. A árvore vai melhor nos extremos e pior nas faixas do meio, onde linear e Ridge têm menor erro. A última faixa tem só 10 imóveis e inclui o maior erro do teste; por isso os valores por faixa são apenas indícios.

## Limitações

O teste é pequeno e um único imóvel (erro de 29,4) responde por cerca de 22% da soma dos erros ao quadrado da árvore. Foi usada uma única divisão treino/teste, e não calculamos intervalos de incerteza para as métricas. O teste não tem imóveis acima de 78,3, enquanto o desenvolvimento chega a 117,5, então nada se conclui sobre imóveis muito caros. Os dados são de Sindian (New Taipei), de 2012 e 2013: a divisão aleatória só mede casos desse mesmo domínio e não prova capacidade de prever preços futuros. O sistema é um protótipo acadêmico, não substitui avaliação imobiliária oficial, e sua saída é uma estimativa pontual, não um intervalo de confiança.

## Contribuição individual (Avaliação)

Implementação de `src/evaluate.py` (métricas no teste, cinco maiores erros, erro por faixa de preço com o n de cada faixa, gráficos e registro do ambiente), dos testes em `tests/test_evaluate.py`, de `AVALIACAO.md` e desta seção.
