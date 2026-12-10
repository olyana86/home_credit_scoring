"""Трансформер Imputer для заполнения пропусков:
- в категориальных признаках - модой;
- в количественных признаках - медианой."""

from sklearn.base import BaseEstimator, TransformerMixin


class Imputer(BaseEstimator, TransformerMixin):
    """Заполняет числовые пропуски медианой (в "OWN_CAR_AGE" - среди владельцев), 
    категориальные - модой."""

    def __init__(self, owner_car_col="FLAG_OWN_CAR", owner_car_age_col="OWN_CAR_AGE"):
        self.owner_car_col = owner_car_col
        self.owner_car_age_col = owner_car_age_col

    def fit(self, X, y=None):
        self.num_cols_ = X.select_dtypes(include=["number"]).columns.tolist()
        self.cat_cols_ = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype) == "str"]
        self.medians_ = X[self.num_cols_].median()

        # Медиана только среди владельцев автомобилей:
        owners = X[X[self.owner_car_col].isin([1, "Y"])]
        self.owner_car_age_median_ = owners[self.owner_car_age_col].median()
        self.medians_[self.owner_car_age_col] = self.owner_car_age_median_

        self.modes_ = X[self.cat_cols_].mode().iloc[0]
        return self
    
    def transform(self, X):
        X = X.copy()
        X[self.num_cols_] = X[self.num_cols_].fillna(self.medians_)
        X[self.cat_cols_] = X[self.cat_cols_].fillna(self.modes_)
        return X
        