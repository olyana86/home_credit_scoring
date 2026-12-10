"""Трансформер Log1pTransformer для логарифмирования со сдвигом на 1 
колонки с большим разбросом числовых значений."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Log1pTransformer(BaseEstimator, TransformerMixin):
    """Применение log1p к числовой колонке."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f"Log1pTransformer: нет колонок {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            X[col] = np.log1p(X[col])
        return X