"""Трансформер Encoder для кодирования категориальных признаков."""

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder
import pandas as pd


class Encoder(BaseEstimator, TransformerMixin):
    """Кодирование Ordinal для NAME_EDUCATION_TYPE, Y/N к 1/0 для флагов, 
    one-hot для остальных."""

    EDUCATION_ORDER = {
        "Lower secondary": 0,
        "Secondary / secondary special": 1,
        "Incomplete higher": 2,
        "Higher education": 3,
        "Academic degree": 4,
    }

    YN_ORDER = {"N": 0, "Y": 1}

    def __init__(self, education_col, yn_cols, ohe_cols):
        self.education_col = education_col
        self.yn_cols = yn_cols
        self.ohe_cols = ohe_cols

    def fit(self, X, y=None):
        required = [self.education_col] + self.yn_cols + self.ohe_cols
        missing = [c for c in required if c not in X.columns]
        if missing:
            raise ValueError(f"Encoder: нет колонок {missing}")

        self.ohe_ = OneHotEncoder(
            handle_unknown="ignore",
            drop="first",
            sparse_output=False,
            dtype=int,
        )
        self.ohe_.fit(X[self.ohe_cols])
        return self

    def transform(self, X):
        X = X.copy()

        X[self.education_col] = X[self.education_col].map(self.EDUCATION_ORDER)
        
        for col in self.yn_cols:
            X[col] = X[col].map(self.YN_ORDER)

        ohe_array = self.ohe_.transform(X[self.ohe_cols])
        ohe_df = pd.DataFrame(
            ohe_array,
            columns=self.ohe_.get_feature_names_out(self.ohe_cols),
            index=X.index,
        )
        X = X.drop(columns=self.ohe_cols)
        X = pd.concat([X,ohe_df], axis=1)
        return X