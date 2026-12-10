"""Тесты препроцессинга: пайплайн обучается и трансформирует данные."""

import pandas as pd
import pytest

from src.config import TRAIN_FILE, TARGET_COL
from src.preprocessing.pipeline import build_pipeline


@pytest.fixture
def sample_df():
    """Первые 100 строк application_train - все колонки на месте."""
    return pd.read_csv(TRAIN_FILE, nrows=100)


def test_pipeline_fit_transform(sample_df):
    X = sample_df.drop(columns=["SK_ID_CURR", TARGET_COL])
    y = sample_df[TARGET_COL]

    pipe = build_pipeline()
    X_transformed = pipe.fit_transform(X, y)

    print(f"\nДо: {X.shape[1]} колонок, {len(X)} строк")
    print(f"После: {X_transformed.shape[1]} колонок, {len(X_transformed)} строк")
    print(f"NaN: {X_transformed.isna().sum().sum()}")

    str_cols = [c for c in X_transformed.columns if X_transformed[c].dtype == "object" or str(X_transformed[c].dtype) == "str"]
    print(f"Строковых колонок: {len(str_cols)}")

    assert X_transformed.shape[0] == len(X)
    assert X_transformed.isna().sum().sum() == 0
    assert len(str_cols) == 0