# Projeto 9 — Estimador de preço de imóveis

Aplicação acadêmica para estudantes e docentes explorarem a relação entre características de um imóvel e seu preço por unidade de área. A base Real Estate Valuation da UCI reúne 414 transações de Sindian, em New Taipei, Taiwan. A previsão é expressa em 10.000 novos dólares taiwaneses por Ping (aproximadamente 3,3 m²). A cobertura histórica de 2012–2013 limita o uso para estimar preços futuros. O sistema não substitui avaliação imobiliária oficial.

| Integrante | Frente |
| --- | --- |
| Kauã | Dados |
| André | Modelagem |
| Raonny | Avaliação |
| Natan | Interface |
| João Kauê | Persistência, testes e entrega |

## Instalação e execução no Ubuntu ou WSL

Use Git e Python 3.12 com suporte a ambientes virtuais. Execute os comandos a partir do diretório em que deseja clonar o projeto.

```bash
git clone https://github.com/Raonny1337/Trabalho_IA_Wellington.git
cd Trabalho_IA_Wellington
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abra o endereço local mostrado no terminal. Os modelos treinados estão em `models/`. Na aba **Estimar**, preencha mês e ano da transação, idade do imóvel, distância à estação de metrô, quantidade de lojas, latitude e longitude. A aplicação converte mês e ano em um único atributo. A aba **Comparar modelos** apresenta as métricas. A aba **Histórico** consulta as previsões em `data/historico.sqlite3` e permite exportá-las em CSV. A aplicação cria o banco local automaticamente.

## Reprodução do experimento

Na raiz do projeto, com o ambiente virtual ativo, os comandos abaixo regeneram dados tratados, modelos, tabelas e gráficos nas pastas do projeto.

```bash
python -m src.data
python -c "from src.train import treinar_todos_modelos; treinar_todos_modelos()"
python -m src.evaluate
```

A preparação agrupa registros por coordenadas antes de separar desenvolvimento e teste, com semente 42. A modelagem compara a média do treino, regressão linear, Ridge e árvore de regressão. A escolha usa o RMSE da validação cruzada em cinco partes no desenvolvimento. A avaliação mede MAE, RMSE e R² no teste. Consulte [DADOS.md](DADOS.md) para fonte, unidades e preparação, [MODELAGEM.md](MODELAGEM.md) para o treinamento e [AVALIACAO.md](AVALIACAO.md) para os resultados.

## Verificação

Execute `python -m pytest -q` na raiz. Na execução de João Kauê em 05/12/2026, os 50 testes passaram em 39,16 s. Para repetir a demonstração, use o modelo selecionado pela interface e altere somente o campo indicado em cada cenário.

| Cenário | Entrada | Saída esperada |
| --- | --- | --- |
| Previsão | Março/2013, idade 10 anos, distância 500 m, 5 lojas, latitude 24,97 e longitude 121,54 | Estimativa numérica com unidade, modelo e versão. Uma nova linha aparece no histórico. |
| Entrada inválida | Trocar a distância por −1 m | Mensagem de erro no campo distância. Nenhuma previsão é gravada. |
| Extrapolação | Trocar a distância por 6.500 m | Estimativa acompanhada de alerta. O máximo observado no desenvolvimento foi 6.488,021 m. |
| Persistência | Encerrar o Streamlit após uma previsão e abri-lo novamente na mesma cópia do projeto | A linha já gravada pode ser consultada antes de fazer outra previsão. |
