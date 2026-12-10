"""Трансформер NumericScaler для масштабирования числовых колонок."""

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler


class NumericScaler(BaseEstimator, TransformerMixin):
    """Масштабирует числовые колонки по медиане и IQR, пропускает категориальные."""

    def fit(self, X, y=None):
        self.num_cols_ = X.select_dtypes(include="number").columns.tolist()
        self.scaler_ = RobustScaler()
        self.scaler_.fit(X[self.num_cols_])
        return self

    def transform(self, X):
        X = X.copy()
        X[self.num_cols_] = self.scaler_.transform(X[self.num_cols_])
        return X