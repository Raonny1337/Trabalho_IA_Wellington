# Documentação da Base de Dados (`DADOS.md`)

## 1. Identificação e Origem
- **Nome da base:** Real Estate Valuation Data Set (UCI ID: 477)
- **Responsável / Criador:** I-Cheng Yeh (doada à UCI em 17/08/2018)
- **URL oficial:** https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set
- **DOI:** `10.24432/C5J30W`
- **Referência original indicada pela UCI:** Yeh, I. C.; Hsu, T. K. (2018). *Building real estate valuation models with comparative approach through case-based reasoning.* Applied Soft Computing, 65, 260-271.
- **Data de acesso:** 01/12/2026
- **Licença e condições de uso:** Creative Commons Attribution 4.0 International (CC BY 4.0) — permite redistribuição e adaptação com atribuição ao autor.
- **Arquivo bruto utilizado:** `data/raw/Real estate valuation data set.xlsx` (planilha com 414 linhas, 32 KB)
- **Hash SHA-256 (arquivo bruto):** `597d72fcc6c0539e6035a033ddb387db48fff3fb1f3c98fee31fe081c64a9059`
- **Obtenção:** o script `src/data.py` baixa o arquivo da UCI se ele não existir em `data/raw/` e interrompe a execução se o SHA-256 divergir.

## 2. Contexto, Recorte e Tratamento
- **Região e período:** imóveis do distrito de Sindian, New Taipei City (Taiwan). As datas da base vão de agosto/2012 a julho/2013 (12 valores distintos de `X1`).
- **Natureza do preço:** a UCI descreve os dados como um conjunto histórico de mercado ("market historical data set of real estate valuation"). A fonte não especifica se o preço é de anúncio ou de venda fechada; neste trabalho ele é tratado como preço de mercado histórico, sem alegar que seja preço de venda efetivo.
- **Registros antes do tratamento:** 414 observações.
- **Valores ausentes:** 0.
- **Validação de faixas e tipos** (`validar_dados`): todas as colunas numéricas; idade, distância e número de lojas ≥ 0; número de lojas inteiro; alvo > 0; data entre 2012 e 2014; latitude e longitude dentro de uma caixa ampla em torno de Taiwan. Nenhum registro foi reprovado; se algum for, o script interrompe e lista todos os problemas.
- **Duplicatas exatas removidas:** 0 linhas idênticas nas 7 colunas úteis.
- **Registros após tratamento:** 414 observações válidas.
- **Linhas com atributos idênticos e preço diferente:** 20 pares (40 linhas) compartilham todos os 6 atributos, mas têm preço distinto. Não são duplicatas exatas e foram mantidas; indicam que os atributos não distinguem todos os imóveis (ver limitações).
- **Prevenção de vazamento por imóvel:** a coluna `No` (índice sequencial) foi descartada. Há apenas **259 pares únicos de coordenadas** (`X5 latitude`, `X6 longitude`), o que indica várias transações no mesmo edifício ou terreno. Usou-se `GroupShuffleSplit` (`test_size=0.2`, `random_state=42`) agrupando pelas coordenadas, para que unidades do mesmo imóvel não apareçam ao mesmo tempo no desenvolvimento e no teste. **O agrupamento por coordenada é uma aproximação** de "mesmo imóvel": coordenadas iguais indicam provavelmente o mesmo prédio ou terreno, sem garantia.
  - **Desenvolvimento (`data/processed/dev.csv`):** 341 registros (82,4% das linhas / 80% dos grupos).
  - **Teste (`data/processed/test.csv`):** 73 registros (17,6% das linhas / 20% dos grupos). O teste fica reservado para a avaliação final.
- **Validação cruzada (5 partes) sobre o desenvolvimento:** deve usar `GroupKFold(n_splits=5)` com os grupos de `criar_grupos_imoveis` / `carregar_conjunto_desenvolvimento`, pelo mesmo motivo do agrupamento acima.
- **Faixas observadas dos atributos:** `data/processed/feature_ranges.json` guarda o mínimo e o máximo de cada atributo (e do alvo) calculados só no desenvolvimento. A interface usa esse arquivo para alertar quando uma entrada estiver fora do intervalo do treino.

## 3. Dicionário de Atributos
| Coluna | Papel | Unidade / Formato | Descrição |
| :--- | :--- | :--- | :--- |
| `No` | Descartada | Inteiro (1 a 414) | Índice original da planilha. Removido antes da divisão para evitar viés de ordem; não participa do modelo. |
| `X1 transaction date` | Entrada | Ano decimal (adimensional) | Data da transação codificada como `ano + mês/12` (ver abaixo). |
| `X2 house age` | Entrada | Anos | Idade do imóvel no momento da transação. |
| `X3 distance to the nearest MRT station` | Entrada | Metros | Distância até a estação de metrô (MRT) mais próxima. |
| `X4 number of convenience stores` | Entrada | Inteiro | Número de lojas de conveniência no entorno, a pé. |
| `X5 latitude` | Entrada | Graus | Latitude do imóvel. |
| `X6 longitude` | Entrada | Graus | Longitude do imóvel. |
| `Y house price of unit area` | **Alvo** | **10.000 NTD por Ping** | Preço por unidade de área, em 10.000 Novos Dólares Taiwaneses por Ping. 1 Ping ≈ 3,3 m². O sistema prevê esse valor na escala original, não um preço total em reais. |

Os rótulos em português usados na interface e no relatório estão no dicionário `ROTULOS_COLUNAS_PT` de `src/data.py`; os nomes originais das colunas não são alterados.

### Codificação de `X1` (data da transação)
A UCI dá os exemplos `2013.250 = março/2013` e `2013.500 = junho/2013`, ou seja, `X1 = ano + mês/12`. Os 12 valores distintos da base são consecutivos, de `2012.667` (agosto/2012) a `2013.583` (julho/2013). Consequência prática: **dezembro/2012 vale `2013.000`** (12/12 soma 1 ao ano), e janeiro/2013 vale `2013.083`.

As funções `codificar_data_transacao(ano, mês)` e `decodificar_data_transacao(valor)` em `src/data.py` fazem a conversão e são cobertas por testes. A interface deve pedir mês e ano ao usuário e converter com `codificar_data_transacao`.

## 4. Limitações do Recorte
- **Domínio histórico e geográfico restrito:** o conjunto reflete somente Sindian (New Taipei) entre agosto/2012 e julho/2013. A divisão aleatória por grupos avalia generalização nesse mesmo domínio e não comprova capacidade de prever preços futuros ou de outras cidades.
- **Atributos estruturais ausentes:** a base não informa área total, número de quartos, andar, vagas de garagem ou padrão de acabamento, o que explica variações de preço entre imóveis na mesma coordenada e os 20 pares de linhas com atributos idênticos e preços diferentes.
- **Teste sem preços muito altos:** o preço máximo do teste é 78,3, enquanto o desenvolvimento chega a 117,5 (médias do alvo: 38,6 no desenvolvimento e 35,3 no teste). A análise de erro por faixa de preço deve levar isso em conta.
- **Tamanho pequeno:** 73 registros no teste tornam as métricas sensíveis a poucos casos.
- **Agrupamento aproximado:** ver seção 2.

## 5. Reprodução do Processamento
Com o ambiente Python ativo e as dependências instaladas (`pip install -r requirements.txt`), execute na raiz do projeto:

```bash
python -m src.data
python -m pytest
```

O primeiro comando verifica o SHA-256, valida e limpa os dados e grava `dev.csv`, `test.csv` e `feature_ranges.json` em `data/processed/`. Saída esperada: 414 linhas brutas e limpas, 0 ausentes, 0 duplicatas exatas, 259 grupos, 341 registros de desenvolvimento e 73 de teste. O segundo comando roda os testes de dados.

Para os demais módulos:

```python
from src.data import carregar_conjunto_desenvolvimento, carregar_conjunto_teste, carregar_faixas_atributos

X_dev, y_dev, groups_dev = carregar_conjunto_desenvolvimento()  # usar groups_dev em GroupKFold(5)
X_test, y_test = carregar_conjunto_teste()             # só na avaliação final
faixas = carregar_faixas_atributos()               # faixas para o alerta de extrapolação
```

Versões usadas: ver `requirements.txt` (pandas 3.1.2, scikit-learn 1.9.1, openpyxl 3.1.5).