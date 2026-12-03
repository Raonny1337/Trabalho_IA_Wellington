import json

import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.data import (
    COLUMN_LABELS_PT,
    DATE_COL,
    FEATURE_COLS,
    FEATURE_RANGES_FILENAME,
    TARGET_COL,
    decode_transaction_date,
    encode_transaction_date,
    load_and_clean_data,
    load_dev_set,
    load_feature_ranges,
    load_test_set,
    make_property_groups,
    split_dev_test_and_save,
    validate_data,
    verify_sha256,
)


def test_verify_sha256_blocks_corrupted_file(tmp_path):
    fake_file = tmp_path / "corrompido.xlsx"
    fake_file.write_bytes(b"dados alterados")

    with pytest.raises(ValueError):
        verify_sha256(fake_file)


def test_no_column_removed_and_no_group_leakage(tmp_path):
    clean_df, _ = load_and_clean_data()
    assert "No" not in clean_df.columns
    assert list(clean_df.columns) == FEATURE_COLS + [TARGET_COL]

    split_dev_test_and_save(clean_df, output_dir=tmp_path)
    dev_set = pd.read_csv(tmp_path / "dev.csv")
    test_set = pd.read_csv(tmp_path / "test.csv")

    dev_coords = set(zip(dev_set["X5 latitude"], dev_set["X6 longitude"]))
    test_coords = set(zip(test_set["X5 latitude"], test_set["X6 longitude"]))
    assert dev_coords.isdisjoint(test_coords)


def test_split_is_reproducible_and_complete(tmp_path):
    clean_df, cleaning_report = load_and_clean_data()
    assert cleaning_report == {
        "raw_rows": 414,
        "missing_values": 0,
        "exact_duplicates": 0,
        "clean_rows": 414,
    }

    first = split_dev_test_and_save(clean_df, output_dir=tmp_path / "a")
    second = split_dev_test_and_save(clean_df, output_dir=tmp_path / "b")
    assert first == second
    assert first["dev_rows"] + first["test_rows"] == 414
    assert first["total_groups"] == 259

    dev_a = pd.read_csv(tmp_path / "a" / "dev.csv")
    dev_b = pd.read_csv(tmp_path / "b" / "dev.csv")
    assert dev_a.equals(dev_b)


def test_validate_data_rejects_invalid_values():
    clean_df, _ = load_and_clean_data()
    validate_data(clean_df)  # base real é válida

    invalid_cases = {
        "X2 house age": -1.0,
        "X3 distance to the nearest MRT station": -10.0,
        "X4 number of convenience stores": 2.5,
        "X5 latitude": 90.0,
        TARGET_COL: 0.0,
    }
    for col, bad_value in invalid_cases.items():
        broken = clean_df.astype(float)  # permite inserir valor não inteiro em X4
        broken.loc[0, col] = bad_value
        with pytest.raises(ValueError):
            validate_data(broken)


def test_feature_ranges_json_matches_dev_set(tmp_path):
    clean_df, _ = load_and_clean_data()
    split_dev_test_and_save(clean_df, output_dir=tmp_path)

    X_dev, y_dev, _ = load_dev_set(tmp_path)
    ranges = load_feature_ranges(tmp_path)
    assert (tmp_path / FEATURE_RANGES_FILENAME).exists()
    assert set(ranges["features"]) == set(FEATURE_COLS)
    for col in FEATURE_COLS:
        assert ranges["features"][col]["min"] == X_dev[col].min()
        assert ranges["features"][col]["max"] == X_dev[col].max()
    assert ranges["target"]["max"] == y_dev.max()
    json.dumps(ranges)  # serializável


def test_loaders_and_groups_keep_test_isolated(tmp_path):
    clean_df, _ = load_and_clean_data()
    split_dev_test_and_save(clean_df, output_dir=tmp_path)

    X_dev, y_dev, groups_dev = load_dev_set(tmp_path)
    X_test, y_test = load_test_set(tmp_path)
    assert list(X_dev.columns) == FEATURE_COLS
    assert len(X_dev) == len(y_dev) == len(groups_dev)
    assert len(X_test) == len(y_test)

    groups_test = make_property_groups(X_test)
    assert set(groups_dev).isdisjoint(set(groups_test))


def test_groupkfold_does_not_split_a_building_across_folds(tmp_path):
    clean_df, _ = load_and_clean_data()
    split_dev_test_and_save(clean_df, output_dir=tmp_path)
    X_dev, y_dev, groups_dev = load_dev_set(tmp_path)

    for train_idx, val_idx in GroupKFold(n_splits=5).split(X_dev, y_dev, groups_dev):
        assert set(groups_dev.iloc[train_idx]).isdisjoint(set(groups_dev.iloc[val_idx]))


def test_paths_do_not_depend_on_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clean_df, cleaning_report = load_and_clean_data()
    assert cleaning_report["clean_rows"] == 414
    assert len(clean_df) == 414


def test_portuguese_labels_cover_all_columns():
    assert set(COLUMN_LABELS_PT) == set(FEATURE_COLS) | {TARGET_COL}
    assert all(label.strip() for label in COLUMN_LABELS_PT.values())


def test_transaction_date_encoding_roundtrip():
    assert encode_transaction_date(2013, 3) == 2013.25  # exemplo da UCI
    assert encode_transaction_date(2013, 6) == 2013.5  # exemplo da UCI
    assert encode_transaction_date(2012, 12) == 2013.0  # dezembro vira ano seguinte + 0
    assert decode_transaction_date(2013.0) == (2012, 12)

    for year, month in [(2012, 8), (2012, 12), (2013, 1), (2013, 7)]:
        assert decode_transaction_date(encode_transaction_date(year, month)) == (year, month)

    with pytest.raises(ValueError):
        encode_transaction_date(2013, 13)


def test_all_dates_in_dataset_decode_to_consecutive_months():
    clean_df, _ = load_and_clean_data()
    months = sorted({decode_transaction_date(v) for v in clean_df[DATE_COL]})
    assert months[0] == (2012, 8)
    assert months[-1] == (2013, 7)
    assert len(months) == 12
