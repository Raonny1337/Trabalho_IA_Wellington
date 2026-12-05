"""Interface do estimador de preços de imóveis. Rodar: streamlit run app.py"""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src import models as M
from src.data import (COLUNA_DATA, COLUNA_DISTANCIA, COLUNA_IDADE,
                      COLUNA_LATITUDE, COLUNA_LOJAS, COLUNA_LONGITUDE,
                      ROTULOS_COLUNAS_PT, codificar_data_transacao)
from src.predict import predict_price

try:  # persistência: save_run(dict) e list_runs()
    from src import storage
except ImportError:
    storage = None

RESULTADOS = Path(__file__).parent / "results"


def salvar_execucao(registro):
    if storage:
        storage.save_run(registro)
    else:
        st.session_state.setdefault("historico", []).append(registro)


def listar_execucoes():
    if storage:
        return pd.DataFrame(storage.list_runs())
    return pd.DataFrame(st.session_state.get("historico", []))


st.set_page_config(page_title="Estimador de imóveis", page_icon="🏠")
st.title("Estimador de preço por unidade de área")
st.caption("Imóveis de Sindian (New Taipei, Taiwan), ago/2012 a jul/2013")
st.info(
    "Protótipo acadêmico: **não é uma avaliação imobiliária oficial**. "
    "O resultado é uma estimativa pontual, **não um intervalo de confiança**. "
    "A divisão aleatória dos dados **não comprova capacidade de prever o "
    "comportamento futuro do mercado imobiliário**."
)

try:
    metadados = M.carregar_metadados()
except Exception as erro:
    st.error(f"Modelo indisponível: {erro}")
    st.stop()

faixas = metadados["feature_ranges"]["features"]
modelos = metadados["models"]
nomes_modelos = list(modelos)
modelo_escolhido = metadados["selected_model"]

aba_estimar, aba_comparar, aba_historico = st.tabs(
    ["Estimar", "Comparar modelos", "Histórico"])


def texto_intervalo_treino(coluna):
    return f"Intervalo do treino: {faixas[coluna]['min']:g} a {faixas[coluna]['max']:g}."


with aba_estimar:
    with st.form("entradas"):
        nome_modelo = st.selectbox(
            "Modelo", nomes_modelos, index=nomes_modelos.index(modelo_escolhido),
            format_func=lambda nome: modelos[nome]["label"]
            + (" (escolhido na validação)" if nome == modelo_escolhido else ""))
        coluna_esquerda, coluna_direita = st.columns(2)
        mes = coluna_esquerda.selectbox("Mês da transação", range(1, 13), index=2)
        ano = coluna_direita.number_input("Ano da transação", value=2013, step=1)
        st.caption("A base codifica a data como ano + mês/12 "
                   "(março/2013 = 2013,250). Treino: ago/2012 a jul/2013.")
        # sem min_value: um valor negativo gera uma mensagem de erro explícita
        entrada = {
            COLUNA_IDADE: coluna_esquerda.number_input(
                ROTULOS_COLUNAS_PT[COLUNA_IDADE], value=10.0, step=1.0,
                help=texto_intervalo_treino(COLUNA_IDADE)),
            COLUNA_DISTANCIA: coluna_direita.number_input(
                ROTULOS_COLUNAS_PT[COLUNA_DISTANCIA], value=500.0, step=50.0,
                help=texto_intervalo_treino(COLUNA_DISTANCIA)),
            COLUNA_LOJAS: coluna_esquerda.number_input(
                ROTULOS_COLUNAS_PT[COLUNA_LOJAS], value=5, step=1,
                help=texto_intervalo_treino(COLUNA_LOJAS)),
            COLUNA_LATITUDE: coluna_direita.number_input(
                ROTULOS_COLUNAS_PT[COLUNA_LATITUDE], value=24.97, step=0.001,
                format="%.5f", help=texto_intervalo_treino(COLUNA_LATITUDE)),
            COLUNA_LONGITUDE: coluna_esquerda.number_input(
                ROTULOS_COLUNAS_PT[COLUNA_LONGITUDE], value=121.54, step=0.001,
                format="%.5f", help=texto_intervalo_treino(COLUNA_LONGITUDE)),
        }
        enviado = st.form_submit_button("Estimar preço", type="primary")

    if enviado:
        entrada = {COLUNA_DATA: codificar_data_transacao(int(ano), mes), **entrada}
        try:
            resultado = predict_price(entrada, nome_modelo)
        except ValueError as erro:
            for mensagem in str(erro).split("\n"):
                st.error(mensagem)
        except Exception as erro:
            st.error(f"Não foi possível usar o modelo: {erro}")
        else:
            for alerta in resultado["warnings"]:
                st.warning(f"Extrapolação. {alerta}")
            preco = f"{resultado['prediction']:.2f}".replace(".", ",")
            st.metric("Preço estimado por unidade de área", preco)
            st.write(f"**Unidade:** {resultado['unit']} (1 Ping ≈ 3,3 m²)")
            st.write(f"**Modelo:** {resultado['model_label']} · "
                     f"versão {resultado['model_version']}")
            try:
                salvar_execucao({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    **entrada,
                    "prediction": resultado["prediction"],
                    "unit": resultado["unit"],
                    "model_name": resultado["model_name"],
                    "model_version": resultado["model_version"],
                })
            except Exception as erro:
                st.warning(f"A estimativa não foi salva no histórico: {erro}")

with aba_comparar:
    st.subheader("Desempenho dos modelos")
    st.dataframe(pd.DataFrame([{
        "Modelo": dados["label"],
        "MAE validação": dados["cv"]["mae_mean"],
        "RMSE validação": dados["cv"]["rmse_mean"],
        "R² validação": dados["cv"]["r2_mean"],
        "MAE teste": dados["test"]["mae"],
        "RMSE teste": dados["test"]["rmse"],
        "R² teste": dados["test"]["r2"],
        "Escolhido": "sim" if nome == modelo_escolhido else "",
    } for nome, dados in modelos.items()]).round(3), hide_index=True)
    st.caption(f"MAE e RMSE em {metadados['target']['unit']}: quanto menor, "
               "melhor. R²: quanto maior, melhor. O modelo foi escolhido pelo "
               "RMSE da validação, sem consultar o teste.")

    arquivo_previsoes = RESULTADOS / "test_predictions.csv"
    if arquivo_previsoes.exists():
        previsoes = pd.read_csv(arquivo_previsoes)
        st.subheader("Observado × previsto (teste)")
        modelo_grafico = st.selectbox("Modelo do gráfico", nomes_modelos, index=nomes_modelos.index(modelo_escolhido),
                            format_func=lambda nome: modelos[nome]["label"])
        st.scatter_chart(previsoes, x="y_true", y=f"pred_{modelo_grafico}",
                         x_label="Observado", y_label="Previsto")

    for titulo, nome_csv in [("Maiores erros absolutos", "top_errors.csv"),
                        ("Erro por faixa de preço", "errors_by_price_band.csv")]:
        if (RESULTADOS / nome_csv).exists():
            with st.expander(titulo):
                st.dataframe(pd.read_csv(RESULTADOS / nome_csv), hide_index=True)

with aba_historico:
    historico = listar_execucoes()
    if historico.empty:
        st.write("Nenhuma estimativa registrada.")
    else:
        if not storage:
            st.caption("Histórico temporário: some ao recarregar a página.")
        st.dataframe(historico, hide_index=True)
        st.download_button("Exportar CSV", historico.to_csv(index=False),
                           "historico.csv", "text/csv")
