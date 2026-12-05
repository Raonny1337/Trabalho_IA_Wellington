"""Inferência, validação de entrada e alerta de extrapolação (interface)."""
import math

import pandas as pd

from src import models as M
from src.data import (COLUNA_DISTANCIA, COLUNA_IDADE, COLUNA_LATITUDE,
                      COLUNA_LOJAS, COLUNA_LONGITUDE, COLUNAS_ATRIBUTOS,
                      ROTULOS_COLUNAS_PT)

# Os limites do metadata.json estão arredondados na 7ª casa (ex.: 2012 + 8/12).
TOLERANCIA_ARREDONDAMENTO = 1e-6


def validar_entrada(entrada):
    """Devolve os 6 valores como float ou levanta ValueError (uma linha por erro)."""
    valores, erros = {}, []
    for coluna in COLUNAS_ATRIBUTOS:
        rotulo = ROTULOS_COLUNAS_PT[coluna]
        try:
            valor = float(entrada[coluna])
        except (KeyError, TypeError, ValueError):
            erros.append(f"{rotulo}: preencha com um número.")
            continue
        if not math.isfinite(valor):
            erros.append(f"{rotulo}: valor inválido.")
        elif coluna in (COLUNA_IDADE, COLUNA_DISTANCIA, COLUNA_LOJAS) and valor < 0:
            erros.append(f"{rotulo}: não pode ser negativo.")
        elif coluna == COLUNA_LOJAS and not valor.is_integer():
            erros.append(f"{rotulo}: use um número inteiro.")
        elif coluna == COLUNA_LATITUDE and abs(valor) > 90:
            erros.append(f"{rotulo}: deve estar entre -90 e 90.")
        elif coluna == COLUNA_LONGITUDE and abs(valor) > 180:
            erros.append(f"{rotulo}: deve estar entre -180 e 180.")
        valores[coluna] = valor
    if erros:
        raise ValueError("\n".join(erros))
    return valores


def alertas_extrapolacao(valores, faixas):
    alertas = []
    for coluna, valor in valores.items():
        minimo, maximo = faixas[coluna]["min"], faixas[coluna]["max"]
        if not minimo - TOLERANCIA_ARREDONDAMENTO <= valor <= maximo + TOLERANCIA_ARREDONDAMENTO:
            alertas.append(f"{ROTULOS_COLUNAS_PT[coluna]}: {valor:g} está fora do "
                           f"intervalo do treino ({minimo:g} a {maximo:g}).")
    return alertas


def predict_price(entrada, nome_modelo=None):
    """Retorna {prediction, unit, model_name, model_label, model_version, warnings}.

    nome_modelo=None usa o modelo selecionado na validação cruzada.
    Chaves extras (como "No") são ignoradas.
    """
    valores = validar_entrada(entrada)
    modelo, info_modelo = M.carregar_pipeline(nome_modelo)  
    tabela_entrada = pd.DataFrame([valores])[info_modelo["features"]]
    return {
        "prediction": float(modelo.predict(tabela_entrada)[0]),
        "unit": info_modelo["target"]["unit"],
        "model_name": info_modelo["model_name"],
        "model_label": info_modelo["label"],
        "model_version": info_modelo["model_version"],
        "warnings": alertas_extrapolacao(valores, info_modelo["feature_ranges"]["features"]),
    }
