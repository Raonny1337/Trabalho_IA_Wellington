"""Preparação dos dados: Real Estate Valuation (UCI id 477).

Fluxo: obter/verificar o arquivo bruto -> validar e limpar -> dividir em
conjunto de desenvolvimento (80%) e conjunto de teste (20%) sem separar imóveis
da mesma coordenada -> salvar CSVs e as faixas de valores observadas.

Uso (a partir de qualquer pasta):  python src/data.py
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Aqui ficam os caminhos principais do projeto, sempre a partir da pasta raiz.
PASTA_RAIZ = Path(__file__).resolve().parents[1]
PASTA_DADOS_ORIGINAIS = PASTA_RAIZ / "data" / "raw"
PASTA_DADOS_TRATADOS = PASTA_RAIZ / "data" / "processed"
ARQUIVO_ORIGINAL = PASTA_DADOS_ORIGINAIS / "Real estate valuation data set.xlsx"
ARQUIVO_DESENVOLVIMENTO = "dev.csv"
ARQUIVO_TESTE = "test.csv"
ARQUIVO_FAIXAS_ATRIBUTOS = "feature_ranges.json"

ENDERECO_BASE_UCI = "https://archive.ics.uci.edu/static/public/477/real+estate+valuation+data+set.zip"
HASH_ESPERADO: Optional[str] = "597d72fcc6c0539e6035a033ddb387db48fff3fb1f3c98fee31fe081c64a9059"

# Nomes das colunas que vamos usar na base.
COLUNA_ALVO = "Y house price of unit area"  # 10.000 NTD por Ping
COLUNA_DATA = "X1 transaction date"
COLUNA_IDADE = "X2 house age"
COLUNA_DISTANCIA = "X3 distance to the nearest MRT station"
COLUNA_LOJAS = "X4 number of convenience stores"
COLUNA_LATITUDE = "X5 latitude"
COLUNA_LONGITUDE = "X6 longitude"
COLUNAS_ATRIBUTOS = [COLUNA_DATA, COLUNA_IDADE, COLUNA_DISTANCIA, COLUNA_LOJAS, COLUNA_LATITUDE, COLUNA_LONGITUDE]

# Rótulos em português para a interface e o relatório (os nomes originais das colunas não mudam).
ROTULOS_COLUNAS_PT = {
    COLUNA_DATA: "Data da transação (ano + mês/12)",
    COLUNA_IDADE: "Idade do imóvel (anos)",
    COLUNA_DISTANCIA: "Distância até a estação de metrô (m)",
    COLUNA_LOJAS: "Lojas de conveniência próximas (quantidade)",
    COLUNA_LATITUDE: "Latitude (graus)",
    COLUNA_LONGITUDE: "Longitude (graus)",
    COLUNA_ALVO: "Preço por unidade de área (10.000 NTD por Ping)",
}

# Faixas aceitas na validação dos dados brutos: (mínimo, máximo); None = sem limite.
# Latitude/longitude: caixa ampla em torno de Taiwan, só para pegar erros grosseiros.
FAIXAS_VALIDAS: dict[str, tuple[Optional[float], Optional[float]]] = {
    COLUNA_DATA: (2012.0, 2014.0),
    COLUNA_IDADE: (0.0, None),
    COLUNA_DISTANCIA: (0.0, None),
    COLUNA_LOJAS: (0.0, None),
    COLUNA_LATITUDE: (21.5, 25.5),
    COLUNA_LONGITUDE: (119.5, 122.5),
}

# Regras para separar os dados sem misturar os mesmos imóveis.
TAMANHO_TESTE = 0.2
SEMENTE_DIVISAO = 42


# Obtenção e integridade do arquivo bruto
def baixar_dados_originais_se_necessario(caminho_arquivo: Path = ARQUIVO_ORIGINAL) -> Path:
    """Usa o arquivo local em data/raw ou baixa da UCI caso não exista."""
    if caminho_arquivo.exists():
        return caminho_arquivo

    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ENDERECO_BASE_UCI) as resposta:
        with zipfile.ZipFile(io.BytesIO(resposta.read())) as arquivo_zip:
            nome_planilha = [quantidade for quantidade in arquivo_zip.namelist() if quantidade.endswith(".xlsx")][0]
            caminho_arquivo.write_bytes(arquivo_zip.read(nome_planilha))
    return caminho_arquivo


def verificar_hash_sha256(caminho_arquivo: Path, hash_esperado: Optional[str] = HASH_ESPERADO) -> str:
    """Calcula o SHA-256 do arquivo bruto e interrompe se houver divergência."""
    resumo_hash = hashlib.sha256(caminho_arquivo.read_bytes()).hexdigest()
    if hash_esperado and resumo_hash != hash_esperado:
        raise ValueError(f"SHA-256 inválido! Esperado: {hash_esperado} | Obtido: {resumo_hash}")
    return resumo_hash


# Validação e limpeza
def validar_dados(dados: pd.DataFrame) -> None:
    """Confere faixas e tipos. Levanta ValueError listando TODOS os problemas."""
    problemas: list[str] = []

    for coluna, (minimo, maximo) in FAIXAS_VALIDAS.items():
        serie = dados[coluna]
        if minimo is not None:
            quantidade = int((serie < minimo).sum())
            if quantidade:
                problemas.append(f"{coluna}: {quantidade} valor(es) abaixo de {minimo}")
        if maximo is not None:
            quantidade = int((serie > maximo).sum())
            if quantidade:
                problemas.append(f"{coluna}: {quantidade} valor(es) acima de {maximo}")

    quantidade = int((dados[COLUNA_LOJAS] != dados[COLUNA_LOJAS].round()).sum())
    if quantidade:
        problemas.append(f"{COLUNA_LOJAS}: {quantidade} valor(es) não inteiro(s)")

    quantidade = int((dados[COLUNA_ALVO] <= 0).sum())
    if quantidade:
        problemas.append(f"{COLUNA_ALVO}: {quantidade} valor(es) menor(es) ou igual(is) a zero")

    if problemas:
        raise ValueError("Dados inválidos: " + "; ".join(problemas))


def carregar_e_limpar_dados(caminho_arquivo: Path = ARQUIVO_ORIGINAL) -> tuple[pd.DataFrame, dict]:
    """Lê a planilha, remove 'No', trata ausentes, valida faixas e remove duplicatas exatas.

    Retorna (dados_limpos, cleaning_report), onde cleaning_report resume o que foi feito.
    """
    dados = pd.read_excel(caminho_arquivo)
    dados.columns = dados.columns.str.strip()
    linhas_originais = len(dados)

    colunas_ausentes = [c for c in COLUNAS_ATRIBUTOS + [COLUNA_ALVO] if c not in dados.columns]
    if colunas_ausentes:
        raise ValueError(f"Colunas ausentes na planilha: {colunas_ausentes}")

    # Primeiro, deixamos só as colunas que realmente entram no modelo.
    dados = dados[COLUNAS_ATRIBUTOS + [COLUNA_ALVO]]

    # Garantimos que os valores sejam numéricos.
    try:
        dados = dados.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Valor não numérico na planilha: {exc}") from exc

    # Conferimos se ficou algum campo vazio.
    valores_ausentes = int(dados.isna().sum().sum())
    if valores_ausentes > 0:
        dados = dados.dropna()

    # Checamos se os valores fazem sentido.
    validar_dados(dados)

    # Por fim, tiramos linhas repetidas.
    linhas_antes_duplicatas = len(dados)
    dados = dados.drop_duplicates().reset_index(drop=True)
    duplicatas_exatas = linhas_antes_duplicatas - len(dados)

    relatorio_limpeza = {
        "raw_rows": linhas_originais,
        "missing_values": valores_ausentes,
        "exact_duplicates": duplicatas_exatas,
        "clean_rows": len(dados),
    }
    return dados, relatorio_limpeza


# Grupos, divisão e faixas de valores
def criar_grupos_imoveis(dados: pd.DataFrame) -> pd.Series:
    """Grupo de imóvel = par (latitude, longitude). Aproxima 'mesmo prédio/terreno'.

    Use estes grupos na divisão desenvolvimento/teste E na validação cruzada
    (GroupKFold), para que o mesmo imóvel não apareça em partes diferentes.
    """
    return dados[COLUNA_LATITUDE].astype(str) + "_" + dados[COLUNA_LONGITUDE].astype(str)


def calcular_faixas_atributos(dados_desenvolvimento: pd.DataFrame) -> dict:
    """Mínimo e máximo de cada atributo (e do alvo) no conjunto de desenvolvimento."""
    def faixa(coluna: str) -> dict:
        return {"min": float(dados_desenvolvimento[coluna].min()), "max": float(dados_desenvolvimento[coluna].max())}

    return {
        "source": f"{ARQUIVO_DESENVOLVIMENTO} (80% de desenvolvimento)",
        "n_rows": int(len(dados_desenvolvimento)),
        "features": {coluna: faixa(coluna) for coluna in COLUNAS_ATRIBUTOS},
        "target": {"column": COLUNA_ALVO, "unit": "10.000 NTD por Ping", **faixa(COLUNA_ALVO)},
    }


def dividir_desenvolvimento_teste_e_salvar(dados: pd.DataFrame, pasta_saida: Path = PASTA_DADOS_TRATADOS) -> dict:
    """Divide em desenvolvimento (80%) e teste (20%), mantendo imóveis da mesma coordenada juntos.

    Salva dev.csv, test.csv e feature_ranges.json (calculado só no desenvolvimento).
    """
    grupos = criar_grupos_imoveis(dados)
    divisor = GroupShuffleSplit(n_splits=1, test_size=TAMANHO_TESTE, random_state=SEMENTE_DIVISAO)
    indices_desenvolvimento, indices_teste = next(divisor.split(dados, groups=grupos))

    dados_desenvolvimento = dados.iloc[indices_desenvolvimento].reset_index(drop=True)
    dados_teste = dados.iloc[indices_teste].reset_index(drop=True)

    pasta_saida.mkdir(parents=True, exist_ok=True)
    dados_desenvolvimento.to_csv(pasta_saida / ARQUIVO_DESENVOLVIMENTO, index=False)
    dados_teste.to_csv(pasta_saida / ARQUIVO_TESTE, index=False)
    (pasta_saida / ARQUIVO_FAIXAS_ATRIBUTOS).write_text(
        json.dumps(calcular_faixas_atributos(dados_desenvolvimento), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "total_groups": int(grupos.nunique()),
        "dev_rows": len(dados_desenvolvimento),
        "test_rows": len(dados_teste),
    }


# Funções de acesso para os demais módulos (modelagem, avaliação, interface)
def ler_dados_tratados(nome: str, pasta_dados_tratados: Path) -> pd.DataFrame:
    caminho = pasta_dados_tratados / nome
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não encontrado. Rode `python src/data.py` primeiro.")
    return pd.read_csv(caminho)


def carregar_conjunto_desenvolvimento(pasta_dados_tratados: Path = PASTA_DADOS_TRATADOS) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Retorna (X, y, groups) do desenvolvimento. Use groups em GroupKFold(5)."""
    dados = ler_dados_tratados(ARQUIVO_DESENVOLVIMENTO, pasta_dados_tratados)
    return dados[COLUNAS_ATRIBUTOS], dados[COLUNA_ALVO], criar_grupos_imoveis(dados)


def carregar_conjunto_teste(pasta_dados_tratados: Path = PASTA_DADOS_TRATADOS) -> tuple[pd.DataFrame, pd.Series]:
    """Retorna (X, y) do teste. Usar somente na avaliação final."""
    dados = ler_dados_tratados(ARQUIVO_TESTE, pasta_dados_tratados)
    return dados[COLUNAS_ATRIBUTOS], dados[COLUNA_ALVO]


def carregar_faixas_atributos(pasta_dados_tratados: Path = PASTA_DADOS_TRATADOS) -> dict:
    """Lê feature_ranges.json (faixas do desenvolvimento) para o alerta de extrapolação."""
    caminho = pasta_dados_tratados / ARQUIVO_FAIXAS_ATRIBUTOS
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não encontrado. Rode `python src/data.py` primeiro.")
    return json.loads(caminho.read_text(encoding="utf-8"))


# Codificação da data da transação (X1 = ano + mês/12)
def codificar_data_transacao(ano: int, mes: int) -> float:
    """Converte (ano, mês) para o formato da base: ano + mês/12.

    Exemplos da UCI: 2013.250 = março/2013; 2013.500 = junho/2013.
    Atenção: dezembro/2012 = 2013.000 (12/12 soma 1 ao ano).
    """
    if not 1 <= mes <= 12:
        raise ValueError("month deve estar entre 1 e 12")
    return ano + mes / 12


def decodificar_data_transacao(valor: float) -> tuple[int, int]:
    """Inverso de encode_transaction_date: retorna (ano, mês)."""
    ano = int(valor)
    mes = round((valor - ano) * 12)
    if mes == 0:  # valor inteiro = dezembro do ano anterior
        return ano - 1, 12
    return ano, mes


if __name__ == "__main__":
    caminho_original = baixar_dados_originais_se_necessario()
    sha256 = verificar_hash_sha256(caminho_original)
    dados_limpos, relatorio_limpeza = carregar_e_limpar_dados(caminho_original)
    split_report = dividir_desenvolvimento_teste_e_salvar(dados_limpos)

    print(f"SHA-256: {sha256}")
    print(f"Limpeza: {relatorio_limpeza}")
    print(f"Divisão: {split_report}")
    print(f"Faixas salvas em: {PASTA_DADOS_TRATADOS / ARQUIVO_FAIXAS_ATRIBUTOS}")
