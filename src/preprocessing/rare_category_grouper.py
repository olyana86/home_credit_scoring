"""Трансформер RareCategoryGrouper объединяет редкие категории в новую."""

from sklearn.base import BaseEstimator, TransformerMixin


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Заменяет редкие категории NAME_INCOME_TYPE на Other."""

    COL = "NAME_INCOME_TYPE"
    RARE_CATEGORIES = ["Businessman", "Maternity leave", "Student", "Unemployed"]
    NEW_CATEGORY = "Other"

    def fit(self, X, y=None):
        if self.COL not in X.columns:
            raise ValueError(f"RareCategoryGrouper: нет колонки {self.COL}")
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X[self.COL] = X[self.COL].replace(self.RARE_CATEGORIES, self.NEW_CATEGORY)
        return X