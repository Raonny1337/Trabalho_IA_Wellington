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

## Uso declarado por Kauã

Kauã utilizou o Gemini como ferramenta de aprendizado guiado na frente de Dados. O Gemini fazia perguntas sobre a lógica de cada etapa e auxiliou na escrita de `src/data.py` (importação, validação, deduplicação, agrupamento por coordenadas e divisão entre desenvolvimento e teste) e do `DADOS.md`. Utilizou o Claude (Anthropic) para interpretar os contratos entre as frentes e a funcionalidade do sistema e como revisor do repositório, com o código já escrito. 
Kauã criou um ambiente virtual, executou `src/data.py` e os testes de dados. Após obter o hash SHA-256 do arquivo bruto pela primeira vez, registrou-o no `DADOS.md`, e o `data.py` passou a verificá-lo a cada execução, conferiu os números do `DADOS.md` na planilha original. 

## Uso declarado por Natan

Natan utilizou o Claude (Anthropic) na frente de Interface. A ferramenta gerou a primeira versão de `app.py` e de `src/predict.py` a partir do enunciado e do plano de divisão da equipe, adaptou essa versão aos nomes e aos formatos reais de `src/data.py`, `src/models.py` e `models/metadata.json` depois que o código dos colegas foi compartilhado, e sugeriu a renomeação de variáveis e funções para nomes mais claros. O Claude também explicou o funcionamento de `models.py`, `train.py` e `predict.py`, e ajudou a diagnosticar erros de instalação do Streamlit no Windows.

As decisões de projeto da interface foram conferidas por Natan:

- Os campos numéricos não têm limite mínimo, para que um valor negativo chegue à validação de `predict.py` e gere uma mensagem de erro explícita, em vez de ser bloqueado em silêncio pelo campo.
- A data é informada por mês e ano e convertida para o formato `ano + mês/12` da base, com `codificar_data_transacao`.
- O alerta de extrapolação usa os mínimos e máximos do desenvolvimento gravados em `metadata.json`, e avisa sem bloquear a previsão.
- A previsão é exibida sempre com unidade, modelo e versão, e acompanhada dos avisos de que não é avaliação imobiliária oficial, não é intervalo de confiança e não prova capacidade de prever o mercado futuro.

Instalei as dependências no Windows, executei a interface e verifiquei manualmente os casos principais.

## Uso declarado por Raonny

Raonny utilizou o ChatGPT (GPT) e o Claude (Anthropic) como ferramentas de apoio durante o desenvolvimento do projeto. As ferramentas auxiliaram na compreensão e implementação de trechos de código, além de esclarecer dúvidas relacionadas ao funcionamento do sistema e às tecnologias utilizadas.

O uso foi mais frequente na elaboração e revisão dos arquivos Markdown e da documentação do projeto, incluindo a organização dos conteúdos, a melhoria da clareza dos textos e a adequação da escrita aos requisitos solicitados. Também foram utilizadas como apoio na elaboração e revisão do relatório, contribuindo para melhorar a estrutura, a coesão e a objetividade dos textos.

As sugestões geradas pelas ferramentas foram analisadas e adaptadas conforme as necessidades do projeto.

## Uso declarado por André

André utilizou o Claude (Anthropic) como ferramenta para implementar a etapa de modelagem, visto o conhecimento superficial na linguagem Pyhton e em aprendizado de máquina. Além disso, o Claude e o Gemini (Google) foram utilizados para tirar dúvidas sobre o trabalho e sobre a parte teórica. Eventuais erros ocorreram o Claude foi utilizado para que esses erros pudessem ser compreendidos e corrigidos.
