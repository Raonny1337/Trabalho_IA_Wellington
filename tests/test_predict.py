import pytest

from src.data import (
    COLUNA_DATA, COLUNA_DISTANCIA, COLUNA_IDADE, COLUNA_LATITUDE,
    COLUNA_LOJAS, COLUNA_LONGITUDE, ROTULOS_COLUNAS_PT,
)
from src.models import carregar_metadados
from src.predict import predict_price


@pytest.fixture
def entrada_valida():
    return {
        COLUNA_DATA: 2013.25,
        COLUNA_IDADE: 10,
        COLUNA_DISTANCIA: 500,
        COLUNA_LOJAS: 5,
        COLUNA_LATITUDE: 24.97,
        COLUNA_LONGITUDE: 121.54,
    }


@pytest.mark.parametrize("campo", [COLUNA_IDADE, COLUNA_DISTANCIA, COLUNA_LOJAS])
def test_previsao_rejeita_campo_negativo(entrada_valida, campo):
    entrada_valida[campo] = -1
    with pytest.raises(ValueError) as erro:
        predict_price(entrada_valida)
    assert ROTULOS_COLUNAS_PT[campo] in str(erro.value)
    assert "negativo" in str(erro.value)


def test_identificador_no_nao_altera_previsao(entrada_valida):
    esperado = predict_price(entrada_valida)
    assert predict_price({**entrada_valida, "No": 999}) == esperado


def test_distancia_acima_do_treino_gera_previsao_com_alerta(entrada_valida):
    faixas = carregar_metadados()["feature_ranges"]["features"]
    entrada_valida[COLUNA_DISTANCIA] = faixas[COLUNA_DISTANCIA]["max"] + 1
    resultado = predict_price(entrada_valida)
    assert isinstance(resultado["prediction"], float)
    assert any(ROTULOS_COLUNAS_PT[COLUNA_DISTANCIA] in aviso
               for aviso in resultado["warnings"])
