# Uso de ferramentas

## Dados e bibliotecas

A equipe utilizou a base Real Estate Valuation, de I-Cheng Yeh, distribuída pelo UCI Machine Learning Repository. A referência bibliográfica, a data de acesso e a identificação do arquivo utilizado estão em [DADOS.md](DADOS.md).

| Ferramenta | Aplicação no projeto |
| --- | --- |
| pandas, NumPy e openpyxl | Leitura da planilha, tratamento tabular e cálculos numéricos. |
| scikit-learn e joblib | Divisão dos dados, pipelines de regressão, validação cruzada, métricas e gravação dos modelos treinados. |
| Matplotlib e Streamlit | Geração dos gráficos de avaliação e construção da aplicação interativa. |
| SQLite e módulos Python sqlite3, json e csv | Armazenamento local das previsões, serialização dos seis atributos e exportação do histórico. |
| pytest | Testes de dados, modelos, avaliação, inferência e persistência. |

As versões das dependências externas estão em `requirements.txt`.

## Uso declarado por João Kauê

João Kauê utilizou o ChatGPT com Codex para interpretar os contratos da equipe, gerar uma implementação inicial da persistência SQLite, preparar testes de aceitação e diagnosticar incompatibilidades entre os módulos de avaliação, dados e modelagem. A ferramenta também auxiliou na correção da dependência Pillow para instalação no WSL e na redação da documentação de entrega.

João Kauê instalou as dependências em um ambiente virtual, executou a interface, gerou previsões e observou os registros no histórico. Em seguida, executou os testes no próprio ambiente. O teste de persistência recuperou os dados por uma nova conexão com o banco, e a suíte completa registrou 50 testes aprovados.
