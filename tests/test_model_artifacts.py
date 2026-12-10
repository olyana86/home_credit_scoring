import os
import joblib

from src.config import MODELS_DIR


def test_artifacts_exist():
    for name in [
        "preprocessing_pipeline.joblib",
        "lightgbm_model.joblib",
        "model_columns.joblib",
        "feature_importance_shap.joblib",
    ]:
        path = os.path.join(MODELS_DIR, name)
        assert os.path.exists(path), f"Нет файла: {name}"


def test_model_and_columns_consistent():
    model = joblib.load(os.path.join(MODELS_DIR, "lightgbm_model.joblib"))
    columns = joblib.load(os.path.join(MODELS_DIR, "model_columns.joblib"))
    # model_columns - входные имена до one-hot (260), model.feature_name_ - выходные (342)
    assert len(columns) == 260
    assert len(model.feature_name_) == 342


def test_importance_covers_model_features():
    model = joblib.load(os.path.join(MODELS_DIR, "lightgbm_model.joblib"))
    importance = joblib.load(os.path.join(MODELS_DIR, "feature_importance_shap.joblib"))
    # Важность должна быть посчитана ровно по тем колонкам, что видит модель
    assert set(importance.index) == set(model.feature_name_)