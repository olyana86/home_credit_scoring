"""Трансформер NanReplacer для замены аномальных значений на NaN"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class NanReplacer(BaseEstimator, TransformerMixin):
    """Заменяет выбранные значения из списка на NaN"""

    REPLACEMENTS = {
        "AMT_INCOME_TOTAL": 117000000,
        "DAYS_EMPLOYED": 365243,
        "AMT_REQ_CREDIT_BUREAU_QRT": 261,
        "CODE_GENDER": "XNA",
        "NAME_FAMILY_STATUS": "Unknown"
    }

    def fit(self, X, y=None):
        missing = [c for c in self.REPLACEMENTS if c not in X.columns]
        if missing:
            raise ValueError(f"NanReplacer: нет колонок {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        for col, bad_value in self.REPLACEMENTS.items():
            X[col] = X[col].replace(bad_value, np.nan)
        return X