"""Трансформер MissingIndicator - добавление индикатора is_missing 
к колонкам, где факт пропуска имеет значение."""

from sklearn.base import BaseEstimator, TransformerMixin


class MissingIndicator(BaseEstimator, TransformerMixin):
    "Создаёт бинарные индикаторы для колонок с информативными пропусками."

    def __init__(self, columns, housing_avg_cols):
        self.columns = columns
        self.housing_avg_cols = housing_avg_cols

    def fit(self, X, y=None):
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f"MissingIndicator: нет колонок {missing}")

        missing = [c for c in self.housing_avg_cols if c not in X.columns]
        if missing:
            raise ValueError(f"MissingIndicator: нет жилищных колонок {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            X[f"is_missing_{col}"] = X[col].isna().astype(int)
        for col in self.housing_avg_cols:
            group_name = col.replace("_AVG", "")
            X[f"is_missing_{group_name}"] = X[col].isna().astype(int)
        return X