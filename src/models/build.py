"""Сборка и обучение финальной модели."""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import TRAIN_FILE, TARGET_COL, RANDOM_SEED, DATA_RAW, MODELS_DIR
from src.preprocessing.pipeline import build_pipeline
from src.preprocessing.column_name_cleaner import ColumnNameCleaner
from src.features.bureau import build_bureau_features
from src.features.bureau_balance import build_bureau_balance_features
from src.features.previous_application import build_previous_features
from src.features.pos_cash import build_pos_cash_features
from src.features.credit_card_balance import build_credit_card_features
from src.features.installments import build_installments_features
from src.models.train import train_lightgbm
from src.models.save import save_artifacts


def build_and_save_model():
    """Загружает данные, обучает пайплайн + LightGBM, сохраняет в models/."""
    app = pd.read_csv(TRAIN_FILE)
    bureau = pd.read_csv(f"{DATA_RAW}/bureau.csv")
    bureau_balance = pd.read_csv(f"{DATA_RAW}/bureau_balance.csv")
    previous = pd.read_csv(f"{DATA_RAW}/previous_application.csv")
    pos_cash = pd.read_csv(f"{DATA_RAW}/POS_CASH_balance.csv")
    credit_card = pd.read_csv(f"{DATA_RAW}/credit_card_balance.csv")
    installments = pd.read_csv(f"{DATA_RAW}/installments_payments.csv")

    bureau_agg = build_bureau_features(bureau)
    bb_full = build_bureau_balance_features(bureau_balance, bureau, bureau_agg.index)
    bureau_all = bureau_agg.join(bb_full, how="left")
    previous_agg = build_previous_features(previous)
    pos_cash_agg = build_pos_cash_features(pos_cash)
    credit_card_agg = build_credit_card_features(credit_card)
    installments_agg = build_installments_features(installments)

    X = app.drop(columns=["SK_ID_CURR", TARGET_COL])
    y = app[TARGET_COL]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    app_all = (
        app
        .merge(bureau_all, on="SK_ID_CURR", how="left")
        .merge(previous_agg, on="SK_ID_CURR", how="left")
        .merge(pos_cash_agg, on="SK_ID_CURR", how="left")
        .merge(credit_card_agg, on="SK_ID_CURR", how="left")
        .merge(installments_agg, on="SK_ID_CURR", how="left")
    )
    X_all = app_all.drop(columns=[TARGET_COL])
    X_all_train = X_all.loc[X_train.index].drop(columns=["SK_ID_CURR"])

    prep_steps = list(build_pipeline().steps) + [("clean_names", ColumnNameCleaner())]
    pipe_prep = Pipeline(prep_steps)
    X_train_c = pipe_prep.fit_transform(X_all_train)

    model = train_lightgbm(X_train_c, y_train, random_state=RANDOM_SEED)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(X_all_train.columns.tolist(), os.path.join(MODELS_DIR, "model_columns.joblib"))
    files = save_artifacts(pipe_prep, model, MODELS_DIR)
    return files