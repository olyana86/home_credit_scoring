"""Трансформер Feature Engineer для создания новых признаков: 
- FLAG_NO_WORK 
- CREDIT_GOODS_DIFF"""

from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Создаёт признаки FLAG_NO_WORK и CREDIT_GOODS_DIFF по исходным значениям датасета."""

    REQUIRED_COLS = ["DAYS_EMPLOYED", "AMT_CREDIT", "AMT_GOODS_PRICE"]

    def fit(self, X, y=None):
        missing = [c for c in self.REQUIRED_COLS if c not in X.columns]
        if missing:
            raise ValueError(f"FeatureEngineer: нет колонок {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X["FLAG_NO_WORK"] = (X["DAYS_EMPLOYED"] == 365243).astype(int)
        X["CREDIT_GOODS_DIFF"] = X["AMT_CREDIT"] - X["AMT_GOODS_PRICE"]
        return X