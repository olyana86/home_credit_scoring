"""Трансформер NumericClipper объединяет числовые значения в пороговые."""

from sklearn.base import BaseEstimator, TransformerMixin


class NumericClipper(BaseEstimator, TransformerMixin):
    """Обрезает числовые значения выше порога до него."""

    CLIP_COLS = {
        "DEF_60_CNT_SOCIAL_CIRCLE": 4,
        "AMT_REQ_CREDIT_BUREAU_DAY": 1,
        "CNT_FAM_MEMBERS": 6,
    }

    def fit(self, X, y=None):
        missing = [c for c in self.CLIP_COLS if c not in X.columns]
        if missing:
            raise ValueError(f"NumericClipper: нет колонок {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        for col, upper in self.CLIP_COLS.items():
            X[col] = X[col].clip(upper=upper)
        return X