"""Трансформер ColumnDropper для удаления ненужных колонок."""

from sklearn.base import BaseEstimator, TransformerMixin

class ColumnDropper(BaseEstimator, TransformerMixin):
    """Удаляет колонки из полученного списка."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f"ColumnDropper: нет колонок {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        return X.drop(columns=self.columns)