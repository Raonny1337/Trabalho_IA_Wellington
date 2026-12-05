from src.storage import list_runs, save_run


def test_historico_preserva_previsao_unidade_e_versao_do_modelo(tmp_path):
    banco_de_teste = tmp_path / "historico.sqlite3"
    registro = {
        "timestamp": "2026-12-05T14:30:00",
        "X1 transaction date": 2013.25,
        "X2 house age": 10.0,
        "X3 distance to the nearest MRT station": 500.0,
        "X4 number of convenience stores": 5,
        "X5 latitude": 24.97,
        "X6 longitude": 121.54,
        "prediction": 38.5,
        "unit": "10.000 NTD/Ping",
        "model_name": "ridge",
        "model_version": "versao-de-teste",
    }

    assert list_runs(banco_de_teste) == []

    save_run(registro, banco_de_teste)

    assert list_runs(banco_de_teste) == [registro]