"""Трансформер ColumnNameCleaner: очистка имён колонок для LightGBM."""

import re
from sklearn.base import BaseEstimator, TransformerMixin


class ColumnNameCleaner(BaseEstimator, TransformerMixin):
    """Заменяет недопустимые для LightGBM символы в именах колонок на _."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X.columns = [re.sub(r"[^A-Za-z0-9_]", "_", col) for col in X.columns]
        return X