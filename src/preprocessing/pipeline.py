"""Pipeline из всех трансформеров препроцессинга."""

from sklearn.pipeline import Pipeline

from src.config import (COLS_TO_DROP, EDUCATION_COL, HOUSING_AVG_COLS, 
                        MISSING_INDICATOR_COLS, OHE_COLS, YN_COLS)

from src.preprocessing.column_dropper import ColumnDropper
from src.preprocessing.encoder import Encoder
from src.preprocessing.feature_engineer import FeatureEngineer
from src.preprocessing.imputer import Imputer
from src.preprocessing.log1p_transformer import Log1pTransformer
from src.preprocessing.missing_indicator import MissingIndicator
from src.preprocessing.nan_replacer import NanReplacer
from src.preprocessing.numeric_clipper import NumericClipper
from src.preprocessing.rare_category_grouper import RareCategoryGrouper
from src.preprocessing.numeric_scaler import NumericScaler


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("feature_engineer", FeatureEngineer()),
        ("nan_replacer",NanReplacer()),
        ("numeric_clipper", NumericClipper()),
        ("rare_category_grouper", RareCategoryGrouper()),
        ("log1p_transformer", Log1pTransformer(columns=["AMT_INCOME_TOTAL"])),
        ("missing_indicator", MissingIndicator(
            columns=MISSING_INDICATOR_COLS,
            housing_avg_cols=HOUSING_AVG_COLS,
        )),
        ("imputer", Imputer()),
        ("column_dropper", ColumnDropper(columns=COLS_TO_DROP)),
        ("numeric_scaler", NumericScaler()),
        ("encoder", Encoder(
            education_col=EDUCATION_COL,
            yn_cols=YN_COLS,
            ohe_cols=OHE_COLS,
        )),
    ])