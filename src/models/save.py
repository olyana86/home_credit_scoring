"""Сохранение обученных моделей и пайплайна."""

import os
import joblib


def save_artifacts(pipe, model, models_dir):
    """Сохраняет пайплайн и модель в models_dir."""
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(pipe, os.path.join(models_dir, "preprocessing_pipeline.joblib"))
    joblib.dump(model, os.path.join(models_dir, "lightgbm_model.joblib"))
    return os.listdir(models_dir)